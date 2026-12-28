#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Yagi-Uda antenna optimizer (receiving antenna)
===============================================

Physics / numerical model
-------------------------
* Every element is a thin straight wire along z, elements are side by side along
  the boom (x axis). The driven element sits at x = 0, reflectors at x < 0 and
  directors at x > 0, so the main beam points to +x (theta = 90 deg, phi = 0).
* Currents are computed with the Method of Moments (Pocklington/Harrington
  formulation, triangular basis functions, Galerkin testing, reduced thin-wire
  kernel, delta-gap source at the centre of the driven element).
  The self terms use a singularity-extraction substitution, so no external
  NEC engine is needed.
* By reciprocity the radiation pattern, directivity and input impedance of the
  transmitting antenna are exactly those of the receiving antenna, so we
  optimize in transmit mode. Receiver view: the effective aperture is
  A_e = D * lambda^2 / (4*pi) * (1 - |Gamma|^2) where Gamma is the mismatch
  between the antenna and the receiver/feed-line impedance Z0.

Design variables (the "degrees of freedom")
-------------------------------------------
  * number of reflectors           (outer loop, integer)
  * number of directors            (outer loop, integer)
  * spacing of every director      (continuous)
  * length  of every director      (continuous)
  * common director diameter       (continuous)
  plus (extra, can be frozen in the code) driven-element length,
  reflector length(s) and reflector spacing(s).
  All lengths are in wavelengths at the centre frequency.

Objective (minimized)
---------------------
  J = - G_realized[dBi]
      + w_fr   * max(0, FR_min - FR[dB])            front-to-rear penalty
      + w_swr  * max(0, SWR - SWR_max)              (only if --swr-max is given)
      + w_boom * max(0, boom - max_boom)            (only if --max-boom is given)
      + elem_cost * (number of elements)

Usage examples
--------------
  python yagi_optimizer.py --selftest
  python yagi_optimizer.py --n-ref 1 --n-dir 5 --freq 144 --out yagi6
  python yagi_optimizer.py --max-ref 2 --max-dir 8 --fr-min 20 --z0 50 --max-boom 3

Requires: numpy, scipy, matplotlib (matplotlib only for the plots).
"""
import argparse
import json
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

K = 2.0 * np.pi            # wavenumber, lengths in wavelengths
ETA = 376.730313668        # free-space impedance [ohm]

# ----------------------------------------------------------------------------
# search-space limits (in wavelengths) -- edit freely
# ----------------------------------------------------------------------------
B_DRIVEN_LEN = (0.40, 0.50)
B_REFL_LEN = (0.44, 0.56)
B_REFL_SP1 = (0.08, 0.35)      # reflector 1 <-> driven
B_REFL_SP2 = (0.05, 0.35)      # reflector 2 <-> reflector 1
B_DIR_LEN = (0.34, 0.49)
B_DIR_SP = (0.05, 0.45)

# ----------------------------------------------------------------------------
# Gauss-Legendre rules
# ----------------------------------------------------------------------------
NQ = 5
XQ, WQ = np.polynomial.legendre.leggauss(NQ)
NV = 12
XV, WV = np.polynomial.legendre.leggauss(NV)


# ----------------------------------------------------------------------------
# Method of moments for parallel z-directed wires
# ----------------------------------------------------------------------------
class Wire:
    """One element: centre x, length L, radius a (all in wavelengths)."""

    def __init__(self, x, L, a, nseg):
        self.x, self.L, self.a, self.nseg = x, L, a, nseg
        self.d = L / nseg
        self.edges = -L / 2 + self.d * np.arange(nseg + 1)
        self.nodes = self.edges[1:-1]                       # basis nodes
        mid = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.zq = (mid[:, None] + 0.5 * self.d * XQ[None, :]).ravel()
        self.wq = np.tile(0.5 * self.d * WQ, nseg)
        self.seg_of_q = np.repeat(np.arange(nseg), NQ)
        nb = nseg - 1
        n = np.arange(nb)[:, None]
        # triangle basis values and derivative at the quadrature points
        self.T = np.maximum(0.0, 1.0 - np.abs(self.zq[None, :] - self.nodes[:, None]) / self.d)
        s = self.seg_of_q[None, :]
        self.Td = ((s == n).astype(float) - (s == n + 1).astype(float)) / self.d
        self.nb = nb


def self_block(w):
    """Z block of one wire with itself (singularity extraction)."""
    a, d, ns = w.a, w.d, w.nseg
    zo = w.zq                                   # outer points (Nq,)
    za, zb = w.edges[:-1], w.edges[1:]          # inner segments
    u1 = za[None, :] - zo[:, None]              # (Nq, ns)
    u2 = zb[None, :] - zo[:, None]
    v1, v2 = np.arcsinh(u1 / a), np.arcsinh(u2 / a)
    hv = 0.5 * (v2 - v1)
    mv = 0.5 * (v2 + v1)
    v = mv[:, :, None] + hv[:, :, None] * XV[None, None, :]       # (Nq, ns, NV)
    wv = hv[:, :, None] * WV[None, None, :]
    R = a * np.cosh(v)
    g = wv * np.exp(-1j * K * R) / (4 * np.pi)                      # dz'/R = dv
    zp = zo[:, None, None] + a * np.sinh(v)
    # basis functions evaluated at inner points
    Tin = np.maximum(0.0, 1.0 - np.abs(zp[..., None] - w.nodes[None, None, None, :]) / d)
    H0 = np.einsum("qtv,qtvn->qn", g, Tin)
    tsum = g.sum(axis=2)                                            # (Nq, ns)
    nb = w.nb
    t_idx = np.arange(ns)[:, None]
    n_idx = np.arange(nb)[None, :]
    Tdin = ((t_idx == n_idx).astype(float) - (t_idx == n_idx + 1).astype(float)) / d
    H1 = tsum @ Tdin                                                # (Nq, nb)
    A = (w.T * w.wq[None, :]) @ H0
    Bm = (w.Td * w.wq[None, :]) @ H1
    return 1j * K * ETA * (A - Bm / K**2)


def cross_block(w1, w2):
    dx = w1.x - w2.x
    R = np.sqrt(dx**2 + (w1.zq[:, None] - w2.zq[None, :]) ** 2)
    G = np.exp(-1j * K * R) / (4 * np.pi * R)
    A = (w1.T * w1.wq) @ G @ (w2.T * w2.wq).T
    Bm = (w1.Td * w1.wq) @ G @ (w2.Td * w2.wq).T
    return 1j * K * ETA * (A - Bm / K**2)


def solve_antenna(xs, Ls, As, nseg, drive=0):
    """Returns wires, current vector I (per basis), index of the feed basis."""
    wires = [Wire(x, L, a, nseg) for x, L, a in zip(xs, Ls, As)]
    nb = wires[0].nb
    ne = len(wires)
    Z = np.zeros((ne * nb, ne * nb), dtype=complex)
    for i in range(ne):
        for j in range(i, ne):
            blk = self_block(wires[i]) if i == j else cross_block(wires[i], wires[j])
            Z[i * nb:(i + 1) * nb, j * nb:(j + 1) * nb] = blk
            if i != j:
                Z[j * nb:(j + 1) * nb, i * nb:(i + 1) * nb] = blk.T
    V = np.zeros(ne * nb, dtype=complex)
    feed = drive * nb + nseg // 2 - 1            # centre node of driven element
    V[feed] = 1.0
    I = np.linalg.solve(Z, V)
    return wires, I, feed


# ----------------------------------------------------------------------------
# far field
# ----------------------------------------------------------------------------
def radiation_intensity(wires, I, theta, phi):
    """U(theta, phi) [W/sr] for 1 V gap excitation. theta, phi: broadcastable arrays."""
    theta = np.asarray(theta, float)
    ct, st = np.cos(theta), np.sin(theta)
    S = 0.0
    nb = wires[0].nb
    for e, w in enumerate(wires):
        Ie = I[e * nb:(e + 1) * nb]
        ctt = ct[..., None]
        f = w.d * np.sinc(K * w.d * ctt / (2 * np.pi)) ** 2
        Q = (f * Ie * np.exp(1j * K * w.nodes * ctt)).sum(axis=-1)
        S = S + Q * np.exp(1j * K * w.x * st * np.cos(phi))
    return (K**2 * ETA / (32 * np.pi**2)) * st**2 * np.abs(S) ** 2


NT, NPHI = 40, 96
_CT, _WT = np.polynomial.legendre.leggauss(NT)
_TH = np.arccos(_CT)
_PH = np.arange(NPHI) * 2 * np.pi / NPHI
_REAR_TH = np.linspace(0.0, np.pi, 61)
_REAR_PH = np.radians(np.linspace(90.0, 270.0, 61))


def evaluate_one(xs, Ls, As, nseg, z0):
    wires, I, feed = solve_antenna(xs, Ls, As, nseg)
    Zin = 1.0 / I[feed]
    U = radiation_intensity(wires, I, _TH[:, None], _PH[None, :])
    prad = (U.sum(axis=1) * (2 * np.pi / NPHI) * _WT).sum()
    Uf = radiation_intensity(wires, I, np.pi / 2, 0.0)
    Ub = radiation_intensity(wires, I, np.pi / 2, np.pi)
    Ur = radiation_intensity(wires, I, _REAR_TH[:, None], _REAR_PH[None, :]).max()
    D = 4 * np.pi * Uf / prad
    gam = abs((Zin - z0) / (Zin + z0))
    return dict(D=float(D), Zin=complex(Zin), gamma=float(gam),
                G=float(D * (1 - gam**2)), FB=float(Uf / Ub), FR=float(Uf / Ur),
                prad=float(prad), pin=float(0.5 * (1.0 / np.conj(Zin)).real * 1.0 if False else 0.5 * (I[feed]).real))


# ----------------------------------------------------------------------------
# parameter space
# ----------------------------------------------------------------------------
class Space:
    """x = [L_driven | L_ref(nr) | s_ref(nr) | L_dir(nd) | s_dir(nd) | diam_dir]"""

    def __init__(self, nr, nd, dir_diam_range):
        self.nr, self.nd = nr, nd
        lo, hi = [B_DRIVEN_LEN[0]], [B_DRIVEN_LEN[1]]
        lo += [B_REFL_LEN[0]] * nr
        hi += [B_REFL_LEN[1]] * nr
        for i in range(nr):
            b = B_REFL_SP1 if i == 0 else B_REFL_SP2
            lo.append(b[0])
            hi.append(b[1])
        lo += [B_DIR_LEN[0]] * nd
        hi += [B_DIR_LEN[1]] * nd
        lo += [B_DIR_SP[0]] * nd
        hi += [B_DIR_SP[1]] * nd
        lo.append(dir_diam_range[0])
        hi.append(dir_diam_range[1])
        self.bounds = list(zip(lo, hi))

    def decode(self, x, a_driven, a_refl):
        nr, nd = self.nr, self.nd
        i = 0
        Ld = x[i]; i += 1
        Lr = x[i:i + nr]; i += nr
        sr = x[i:i + nr]; i += nr
        Ldir = x[i:i + nd]; i += nd
        sdir = x[i:i + nd]; i += nd
        ddir = x[i]
        # element order: driven, reflectors, directors
        xs = [0.0]
        Ls = [Ld]
        As = [a_driven]
        pos = 0.0
        for k in range(nr):
            pos -= sr[k]
            xs.append(pos); Ls.append(Lr[k]); As.append(a_refl)
        pos = 0.0
        for k in range(nd):
            pos += sdir[k]
            xs.append(pos); Ls.append(Ldir[k]); As.append(ddir / 2)
        boom = max(xs) - min(xs)
        return np.array(xs), np.array(Ls), np.array(As), boom


class Objective:
    def __init__(self, space, cfg):
        self.space, self.cfg = space, cfg

    def metrics(self, x):
        c = self.cfg
        xs, Ls, As, boom = self.space.decode(x, c["a_driven"], c["a_refl"])
        worst = None
        res_list = []
        for s in c["scales"]:                      # frequency scaling (wideband option)
            r = evaluate_one(xs * s, Ls * s, As * s, c["nseg"], c["z0"])
            res_list.append(r)
        key = (lambda r: r["G"])
        worst = min(res_list, key=key)
        worst_fr = min(r["FR"] for r in res_list)
        return worst, worst_fr, boom, res_list

    def __call__(self, x):
        c = self.cfg
        try:
            r, fr, boom, _ = self.metrics(x)
            if not np.isfinite(r["G"]) or r["Zin"].real <= 0:
                return 1e3
        except np.linalg.LinAlgError:
            return 1e3
        J = -10 * np.log10(max(r["G"], 1e-9))
        J += c["w_fr"] * max(0.0, c["fr_min"] - 10 * np.log10(max(fr, 1e-9)))
        if c["swr_max"] is not None:
            g = r["gamma"]
            swr = (1 + g) / max(1 - g, 1e-9)
            J += c["w_swr"] * max(0.0, swr - c["swr_max"])
        if c["max_boom"] is not None:
            J += c["w_boom"] * max(0.0, boom - c["max_boom"])
        J += c["elem_cost"] * (1 + self.space.nr + self.space.nd)
        return J


# ----------------------------------------------------------------------------
# reporting helpers
# ----------------------------------------------------------------------------
def beamwidths(xs, Ls, As, nseg):
    wires, I, _ = solve_antenna(xs, Ls, As, nseg)
    ang = np.linspace(-np.pi / 2, np.pi / 2, 3601)
    # E-plane: phi = 0 plane (theta from 0 to 180 => elevation from z axis)
    Ue = radiation_intensity(wires, I, np.pi / 2 + ang, 0.0)
    Uh = radiation_intensity(wires, I, np.pi / 2, ang)

    def hp(U):
        U = U / U.max()
        idx = np.where(U >= 0.5)[0]
        return np.degrees(ang[idx[-1]] - ang[idx[0]])
    return hp(Ue), hp(Uh)


def describe(space, x, cfg, freq_mhz=None):
    xs, Ls, As, boom = space.decode(x, cfg["a_driven"], cfg["a_refl"])
    order = np.argsort(xs)
    names = {0: "driven"}
    k = 1
    for i in range(space.nr):
        names[k] = f"reflector {i + 1}"; k += 1
    for i in range(space.nd):
        names[k] = f"director {i + 1}"; k += 1
    lam_mm = 299792.458 / freq_mhz if freq_mhz else None
    lines = []
    hdr = f"{'element':<12}{'x (lambda)':>12}{'length (lambda)':>17}{'diameter (lambda)':>19}"
    if lam_mm:
        hdr += f"{'x (mm)':>10}{'L (mm)':>10}{'d (mm)':>9}"
    lines.append(hdr)
    for i in order:
        s = f"{names[i]:<12}{xs[i]:>12.4f}{Ls[i]:>17.4f}{2 * As[i]:>19.5f}"
        if lam_mm:
            s += f"{(xs[i] - xs.min()) * lam_mm:>10.1f}{Ls[i] * lam_mm:>10.1f}{2 * As[i] * lam_mm:>9.2f}"
        lines.append(s)
    lines.append(f"boom length = {boom:.3f} lambda" + (f" = {boom * lam_mm:.0f} mm" if lam_mm else ""))
    return "\n".join(lines), (xs, Ls, As, boom)


def optimize_config(nr, nd, cfg, args, verbose=True):
    space = Space(nr, nd, cfg["dir_diam_range"])
    obj = Objective(space, cfg)
    t0 = time.time()
    res = differential_evolution(
        obj, space.bounds, popsize=args.popsize, maxiter=args.maxiter, tol=1e-7,
        mutation=(0.5, 1.0), recombination=0.8, seed=args.seed, polish=False,
        init="sobol", updating="deferred" if args.workers != 1 else "immediate",
        workers=args.workers, atol=1e-5)
    x = res.x
    if args.polish > 0:
        pr = minimize(obj, x, method="Powell", bounds=space.bounds,
                      options=dict(maxfev=args.polish, xtol=1e-4, ftol=1e-7))
        if pr.fun < res.fun:
            x, res.fun = pr.x, pr.fun
    r, fr, boom, _ = obj.metrics(x)
    out = dict(nr=nr, nd=nd, J=float(res.fun), x=[float(v) for v in x], D=r["D"],
               G=r["G"], FB=r["FB"], FR=fr, Zin=[r["Zin"].real, r["Zin"].imag],
               gamma=r["gamma"], boom=float(boom), time=time.time() - t0,
               nfev=int(res.nfev))
    if verbose:
        g = r["gamma"]
        print(f"  nr={nr} nd={nd:2d} | J={res.fun:7.3f} | D={10 * np.log10(r['D']):5.2f} dBi "
              f"G={10 * np.log10(r['G']):5.2f} dBi | F/R={10 * np.log10(fr):5.1f} dB | "
              f"Zin={r['Zin'].real:5.1f}{r['Zin'].imag:+6.1f}j | SWR={(1 + g) / (1 - g):4.2f} "
              f"| boom={boom:4.2f} lam | {out['time']:.0f}s", flush=True)
    return space, out


def make_plots(space, x, cfg, prefix, nseg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs, Ls, As, boom = space.decode(x, cfg["a_driven"], cfg["a_refl"])
    wires, I, _ = solve_antenna(xs, Ls, As, nseg)
    ang = np.linspace(0, 2 * np.pi, 721)
    Ue = radiation_intensity(wires, I, ang, 0.0)          # plane containing z and x (E-plane)
    Ue = np.where(ang <= np.pi, Ue, radiation_intensity(wires, I, 2 * np.pi - ang, np.pi))
    Uh = radiation_intensity(wires, I, np.pi / 2, ang)    # xy-plane (H-plane)
    Umax = max(Ue.max(), Uh.max())
    fig = plt.figure(figsize=(12, 4.2))
    for i, (U, t) in enumerate(((Ue, "E-plane (xz)"), (Uh, "H-plane (xy)"))):
        ax = fig.add_subplot(1, 3, i + 1, projection="polar")
        db = np.maximum(10 * np.log10(np.maximum(U / Umax, 1e-6)), -40)
        # E-plane: angle measured from +x (beam), H-plane: from +x
        a = ang if i == 1 else (np.pi / 2 - ang)
        ax.plot(a, db + 40, lw=1.5)
        ax.set_rlim(0, 40)
        ax.set_rticks([10, 20, 30, 40])
        ax.set_yticklabels(["-30", "-20", "-10", "0 dB"])
        ax.set_title(t)
    ax = fig.add_subplot(1, 3, 3)
    for xe, L, a in zip(xs, Ls, As):
        ax.plot([xe, xe], [-L / 2, L / 2], lw=max(2 * a * 400, 1.5), color="#1f4e79")
    ax.set_aspect("equal")
    ax.set_xlabel("x / lambda")
    ax.set_ylabel("z / lambda")
    ax.set_title("geometry (boom along x, beam to the right)")
    plt.tight_layout()
    plt.savefig(prefix + "_patterns.png", dpi=170)
    plt.close()


# ----------------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------------
def selftest():
    print("1) Half-wave dipole, a = 0.001 lambda: Zin vs number of segments")
    for ns in (8, 12, 16, 24, 32):
        wires, I, feed = solve_antenna([0.0], [0.5], [0.001], ns)
        print(f"   nseg={ns:2d}  Zin = {1 / I[feed]:.2f}")
    print("   (sinusoidal-current limit for an infinitely thin lambda/2 dipole: 73 + j42 ohm;")
    print("    MoM at finite radius is a few % higher. Check resonance instead:)")
    for L in (0.47, 0.475, 0.48):
        wires, I, feed = solve_antenna([0.0], [L], [0.001], 24)
        print(f"   L={L:.3f} lambda  Zin = {1 / I[feed]:.1f}   (resonance expected near 0.475 lambda, R about 70 ohm)")
    print("2) Power balance and directivity of lambda/2 dipole (expect D = 1.64 = 2.15 dBi)")
    r = evaluate_one([0.0], [0.5], [0.001], 16, 50.0)
    wires, I, feed = solve_antenna([0.0], [0.5], [0.001], 16)
    pin = 0.5 * I[feed].real
    print(f"   D = {r['D']:.3f} ({10 * np.log10(r['D']):.2f} dBi)   Prad = {r['prad']:.6f} W   Pin = {pin:.6f} W")
    print("3) Three-element Yagi (reflector 0.50, driven 0.47, director 0.44; spacing 0.25/0.25; a=0.002)")
    xs, Ls, As = [0, -0.25, 0.25], [0.47, 0.50, 0.44], [0.002] * 3
    for ns in (12, 16, 24):
        r = evaluate_one(xs, Ls, As, ns, 50.0)
        wires, I, feed = solve_antenna(xs, Ls, As, ns)
        pin = 0.5 * I[feed].real
        print(f"   nseg={ns:2d} D={10 * np.log10(r['D']):.2f} dBi  F/B={10 * np.log10(r['FB']):.1f} dB  "
              f"Zin={r['Zin']:.1f}  Prad/Pin={r['prad'] / pin:.4f}")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Yagi-Uda receiving-antenna optimizer (MoM + differential evolution)")
    p.add_argument("--selftest", action="store_true", help="validate the solver and exit")
    p.add_argument("--n-ref", type=int, help="fix number of reflectors")
    p.add_argument("--n-dir", type=int, help="fix number of directors")
    p.add_argument("--max-ref", type=int, default=2)
    p.add_argument("--min-dir", type=int, default=1)
    p.add_argument("--max-dir", type=int, default=8)
    p.add_argument("--freq", type=float, help="centre frequency [MHz] (only for mm output)")
    p.add_argument("--z0", type=float, default=50.0, help="receiver / feed impedance [ohm]")
    p.add_argument("--fr-min", type=float, default=15.0, help="required front-to-rear ratio [dB]")
    p.add_argument("--swr-max", type=float, default=None, help="optional SWR limit")
    p.add_argument("--max-boom", type=float, default=None, help="optional boom length limit [lambda]")
    p.add_argument("--w-fr", type=float, default=1.0)
    p.add_argument("--w-swr", type=float, default=2.0)
    p.add_argument("--w-boom", type=float, default=20.0)
    p.add_argument("--elem-cost", type=float, default=0.0, help="dB penalty per element")
    p.add_argument("--driven-diam", type=float, default=0.008, help="driven element diameter [lambda]")
    p.add_argument("--refl-diam", type=float, default=0.008, help="reflector diameter [lambda]")
    p.add_argument("--dir-diam", type=float, nargs=2, default=[0.003, 0.02], metavar=("MIN", "MAX"),
                   help="director diameter search range [lambda]")
    p.add_argument("--bandwidth-pct", type=float, default=0.0,
                   help="if >0, design for the worst case over f0*(1 +- pct/100)")
    p.add_argument("--nseg", type=int, default=12, help="segments per element (even)")
    p.add_argument("--popsize", type=int, default=10)
    p.add_argument("--maxiter", type=int, default=150)
    p.add_argument("--polish", type=int, default=400, help="max evaluations of the final Powell polish (0 = off)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=-1, help="processes for DE (-1 = all cores)")
    p.add_argument("--out", default="yagi_result", help="prefix of output files")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    if args.selftest:
        selftest()
        return
    if args.nseg % 2:
        sys.exit("--nseg must be even (the feed must sit on a node)")

    pct = args.bandwidth_pct / 100.0
    scales = [1.0] if pct == 0 else [1 - pct, 1.0, 1 + pct]
    cfg = dict(a_driven=args.driven_diam / 2, a_refl=args.refl_diam / 2, nseg=args.nseg, z0=args.z0,
               fr_min=args.fr_min, swr_max=args.swr_max, max_boom=args.max_boom, w_fr=args.w_fr,
               w_swr=args.w_swr, w_boom=args.w_boom, elem_cost=args.elem_cost,
               dir_diam_range=tuple(args.dir_diam), scales=scales)

    refs = [args.n_ref] if args.n_ref is not None else range(1, args.max_ref + 1)
    dirs = [args.n_dir] if args.n_dir is not None else range(args.min_dir, args.max_dir + 1)
    print("Optimizing (this can take a while)...  J = -Gain[dBi] + penalties")
    results = []
    best = None
    for nr in refs:
        for nd in dirs:
            space, out = optimize_config(nr, nd, cfg, args)
            results.append(out)
            if best is None or out["J"] < best[1]["J"]:
                best = (space, out)

    space, out = best
    x = np.array(out["x"])
    text, (xs, Ls, As, boom) = describe(space, x, cfg, args.freq)
    hpe, hph = beamwidths(xs, Ls, As, args.nseg)
    g = out["gamma"]
    print("\n================ BEST DESIGN ================")
    print(f"reflectors = {out['nr']}, directors = {out['nd']}  (total {1 + out['nr'] + out['nd']} elements)")
    print(text)
    print(f"Directivity D  = {10 * np.log10(out['D']):.2f} dBi")
    print(f"Realized gain  = {10 * np.log10(out['G']):.2f} dBi  (mismatch to Z0 = {args.z0:g} ohm included)")
    print(f"F/B = {10 * np.log10(out['FB']):.1f} dB,  F/R = {10 * np.log10(out['FR']):.1f} dB")
    print(f"Zin = {out['Zin'][0]:.1f} {out['Zin'][1]:+.1f}j ohm,  SWR = {(1 + g) / (1 - g):.2f}")
    print(f"HPBW: E-plane = {hpe:.1f} deg, H-plane = {hph:.1f} deg")
    with open(args.out + ".json", "w") as f:
        json.dump(dict(best=out, all=results, config={k: v for k, v in cfg.items() if k != "scales"},
                       elements=dict(x=xs.tolist(), length=Ls.tolist(), radius=As.tolist())), f, indent=1)
    print(f"\nsaved: {args.out}.json")
    if not args.no_plot:
        make_plots(space, x, cfg, args.out, args.nseg)
        print(f"saved: {args.out}_patterns.png")


if __name__ == "__main__":
    main()
