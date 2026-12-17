"""Regression checks of the operator on the second-order host (learned/SPEC2.md, section 7).

    python learned_dissipation/experiments/verify_ldo2.py      # about 9 min on 4 cores

1. ldo2 slope=minmod dose=host|mec is bit-identical to host2|mec2 (imex1d::run2 without/with MEC) on 15
   configurations (Riemann problems, smooth advection at cfl 0.95 and 0.4, a contact, colliding streams, the blast
   wave, noise, an acoustic wave, the MK closure).
2. The base configuration BASE (flux form, dose=opt, FCT with relaxed bounds and the relative floor, the pressure
   update of the first-order operator with positivity, the positivity fail-safe pfs=2; SPEC2 sections 2-5 and 11) on
   the 10 Riemann problems of run_suite
   (N = 200), smooth (N = 100, cfl 0.95 and 0.4), contacts (p = 1 and 1e5), colliding streams, blast and noise: finite
   state, FCT bounds kept (fct_viol < 1e-12), no stage density raised to RHO_MIN, no p-floor clip, no face outside the
   box's nu range [0, 1] unless a stage velocity exceeds it (max nu > 1: next to near-vacuum, where the stage
   velocities exceed those of the step's initial state that set dt; those faces take (1, 0, 1), SPEC2 section 3); on
   the periodic problems mass, momentum and energy conserved to 1e-12 (relative to max(1, |total|)); the dumped faces
   of the last stage carry exactly the opt dose of SPEC2 section 3: m_h = m_lo(nu) of the box, mu_l = 0,
   s2 = 1 + nu^2 ((1, 0, 1) outside the box's range), and the FCT factor lies in [0, 1].
3. dose=net with a zero last layer and output biases (-0.5, -0.5, 0) (12 inputs, random hidden layers) is
   bit-identical to dose=opt (SPEC2 section 3) on Sod, RP0 (N = 200), smooth (cfl 0.95) and blast.
4. dose=net with random networks (12 inputs, seeds 1 and 2; 8 inputs, seed 3) on Sod, Toro 3, colliding streams and
   smooth: the dumped (m_h, mu_l, s2) equal the mapping of SPEC2 section 3 applied to netio.forward of the dumped
   features and the Python box lookup (1e-12), lie in the box, and the periodic runs conserve to 1e-12.
5. The features of a single step of length 1e-12 (dose=net, 8 inputs; Sod and colliding streams) agree with an
   independent numpy implementation of SPEC.md section 2 on the initial state (1e-8; the dumped features are those of
   the explicit state of the last stage, which differs from the initial state by O(1e-12)), and the dumped nu with
   smax dt/dx (as a velocity: |nu - nu_spec| dx/dt <= 1e-9 max(1, max |u|)).
6. The refused configurations exit with status 2.
7. The resolution gate (SPEC2 section 10): random networks (12, 10 and 9 inputs) under a gate closed at every face
   (gate8=2 gate8lo=1.5, x8 <= 1) are bit-identical to dose=opt on Sod, RP0, smooth, DoubleRare123 and blast, with and
   without the window; under open gates (the gate of the face, the window, the window with the dead zone; Sod, Toro
   3, colliding streams, smooth) the dumped (m_h, mu_l, s2) equal the mapping of SPEC2 section 3 applied to the
   network's outputs scaled by the gate computed from the dumped x8 with an independent numpy window mean (1e-12),
   lie in the box, the periodic runs conserve to 1e-12, and the driver's gate line reports the mean scale of the
   faces. The flatness floor (gate8flat): gate8flat=0 is bit-identical to no key; with the gate of phase 3
   (gate8=0.75 gate8win=8 gate8lo=0.45) and gate8flat=0.03 the gate is closed at every face of the smooth test (N =
   100 at cfl 0.95 and 0.4, N = 200) and the runs are bit-identical to dose=opt; under open gates with the floor
   (the window with the dead zone and kappa = 0.03; the face's gate with kappa = 0.01 over 8 cells; Sod, Toro 3,
   colliding streams, smooth) the dumped dose equals the mapping with the gate computed from the dumped stage state
   (dumpstate=) by an independent numpy x8 with the floor (1e-12), in the box, conserving on the periodic runs. The
   floor faded on monotone windows (gate8flatmono=1): gate8flatmono=0 is bit-identical to no key; under open gates
   (the window with the dead zone, and the gate of phase 3; kappa = 0.03) the dumped dose equals the mapping with the
   floor of each face from an independent numpy x9 of the dumped stage state (1e-12), in the box, conserving.
8. The positivity fail-safe (SPEC2 section 11): where no cell reaches the threshold (Sod, Lax, Toro 4, smooth,
   contacts, colliding streams, noise) BASE is bit-identical to BASE with pfs=-1 and the driver's pfs line reports no
   cell; on DoubleRare123 (T = 0.03), a stronger symmetric expansion (u = -+3, T = 0.04) and a periodic expansion
   (T = 0.01; the expansion at the boundary), with windows 0, 2 and 5 and thresholds 10 and 1 p_eps, the dumped
   stage state of the last stage has cells whose pressure (numpy, imex1d::pres) is at most the threshold, and the
   dumped FCT factor is 0 on every face within the window of them; the least dissipative corner of the box
   (dose=const m=0 s2=2: (m_lo, 0, 2)) leaves the FCT bounds on DoubleRare123 and the u = -+3 expansion without the
   fail-safe and keeps them with it (finite, fct_viol < 1e-12, no stage density raised to RHO_MIN, max nu <= 1).

    --parts 2,4     run only some of the parts (default: all)
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_suite as S          # noqa: E402
import verify_prototype as VP  # noqa: E402  (spec_features: SPEC.md section 2 in numpy)
sys.path.insert(0, os.path.join(S.ROOT, "learned"))
import netio                   # noqa: E402
sys.path.insert(0, os.path.join(S.ROOT, "bands"))
import json                    # noqa: E402

PRESS = ["ce=1", "warm=1", "picard=3", "pos=1", "prelax=1"]
BASE = ["slope=flux", "dose=opt", "fct=1", "fctrelax=0.25", "fctratio=0.5", "relfloor=0.5", "pfs=2"] + PRESS
KDUMP = 6   # dump record: f, nu, m_h, mu_l, s2, alpha, then the features

with open(os.path.join(S.ROOT, "bands", "tables", "second_order_flux_box.json")) as _f:
    NODES = json.load(_f)["nodes"]
DNU = 0.01


def lookup(nu):
    """The box lookup of bands_second_order_flux.hpp at one nu: the bracket of coupled_second_order.lookup, then linear
    interpolation between the two nodes (flux_box_second_order.lookup_lerp)."""
    nus = NODES["nu"]
    n = len(nus)
    if not (0.0 <= nu <= nus[-1]):
        return None
    k = min(max(int(np.floor(nu / DNU + 1e-12)), 0), n - 2)
    while k > 0 and nu < nus[k]:
        k -= 1
    while k < n - 2 and nu >= nus[k + 1]:
        k += 1
    if k > 0 and nu == nus[k] and not NODES["valid"][k + 1]:
        k -= 1
    if not (NODES["valid"][k] and NODES["valid"][k + 1]):
        return None
    w = (nu - nus[k]) / (nus[k + 1] - nus[k])
    m_lo, m_hi, mu_hi = (NODES[key][k] + w * (NODES[key][k + 1] - NODES[key][k]) for key in ("m_lo", "m_hi", "mu_hi"))
    return (m_lo, m_hi, mu_hi) if (m_lo < m_hi and mu_hi > 0.0) else None


def build():
    S.build()   # host1d/main_ldo1d.cpp with all its headers (run_suite.build lists ldo2_1d.hpp and the flux box)


def run(test, N, method, opts, tag, dump=False, dstate=False):
    """main_ldo1d: dict of the output file (header fields, rho, u, p; with dstate the dumped stage state 'dstate',
    (3, N): rho, q, E), stdout, the dump (records) or None; None if the run failed (status != 0)."""
    out = os.path.join(S.RUNS, f"v2_{tag}.bin")
    dfile = os.path.join(S.RUNS, f"v2_{tag}.dump")
    sfile = os.path.join(S.RUNS, f"v2_{tag}.dstate")
    args = [S.BIN, test, str(N), method, *opts, f"out={out}"] + ([f"dump={dfile}"] if dump else []) \
        + ([f"dumpstate={sfile}"] if dstate else [])
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stdout + p.stderr, None
    raw = np.fromfile(out)
    h = raw[:20]
    n = int(h[0])
    a = raw[20:]
    d = dict(raw=raw, n=n, xlo=h[1], xhi=h[2], eps=h[3], steps=int(h[4]), tot0=h[5:8], tot1=h[8:11], limited=h[11],
             mean_m=h[14], clip_p=h[15], fct_viol=h[16], mean_s2=h[18], rho=a[:n], u=a[n:2 * n], p=a[2 * n:3 * n])
    rec = None
    if dump:
        w = np.fromfile(dfile)
        nrec = n + 1
        rec = w.reshape(nrec, -1) if w.size else np.zeros((0, KDUMP))
    if dstate:
        d["dstate"] = np.fromfile(sfile).reshape(3, n)
    return d, p.stdout, rec


def field(stdout, key):
    """A number from the 'ldo2:' line of the driver (e.g. 'invalid', 'rho clamps')."""
    for line in stdout.splitlines():
        if line.startswith("ldo2:"):
            tail = line.split(key, 1)[1].split(",")[0]
            return float(tail.strip().split()[-1] if "=" not in tail else tail.split("=")[1])
    raise ValueError(f"no ldo2 line with {key}")


def conserved(d, tol=1e-12):
    rel = np.abs(d["tot1"] - d["tot0"]) / np.maximum(1.0, np.abs(d["tot0"]))
    return bool(np.all(rel < tol)), float(rel.max())


def net_mapping(x, nu, layers, optc=1.0, g8=None):
    z = netio.forward(x, layers)
    if g8 is not None:   # SPEC2 section 10: the outputs scaled by the gate (none of them where it is closed)
        z = np.where(g8[:, None] > 0.0, g8[:, None] * z, 0.0)
    out = np.empty((len(nu), 3))
    for i, v in enumerate(nu):
        b = lookup(float(v))
        if b is None:
            out[i] = (1.0, 0.0, 1.0)
            continue
        m_lo, m_hi, mu_hi = b
        out[i, 0] = min(max(m_lo + z[i, 0], m_lo), m_hi)
        out[i, 1] = min(max(v * z[i, 1], 0.0), mu_hi)
        out[i, 2] = min(max(1.0 + optc * v * v + z[i, 2], 1.0), 2.0)
    return out


def window_mean(x8, periodic, W):
    """The gate's argument with gate8win = W (SPEC2 section 10), written independently of the C++: per face f of
    0..N, the mean of x8 over the faces f-W..f+W (periodic: indices modulo N, the face itself included once;
    otherwise only the faces 0..N)."""
    N = len(x8) - 1
    out = np.empty(N + 1)
    for f in range(N + 1):
        if periodic:
            vals = [x8[f]] + [x8[(f + k) % N] for k in range(-W, W + 1) if k != 0]
        else:
            vals = [x8[g] for g in range(max(0, f - W), min(N, f + W) + 1)]
        out[f] = np.sum(vals) / len(vals)
    return out


def gate_scale(x8, periodic, gate8, W=0, lo=0.0):
    x8g = window_mean(x8, periodic, W) if W > 0 else x8
    if lo > 0.0:
        return np.clip((x8g - lo) / (gate8 - lo), 0.0, 1.0)
    return np.minimum(1.0, x8g / gate8)


def flat_x8(rho, periodic, kappa, K):
    """The gate's x8 with the flatness floor (SPEC2 section 10), written independently of the C++ from SPEC.md
    section 2 (x8) with its grouping of the operations: per face f of 0..N, from the cells f-3..f+2 of
    v = max(rho, RHO_MIN), R4 = (1/4) sqrt((T^2 + Q^2) / (D_C^2 + S^2 + t^2 + (kappa r)^2)), r = max - min of v over
    the cells f-K..f+K-1 (periodic: modulo N; otherwise clamped to the domain), x8 = min(1, 1 + log2(R4) / 10) for
    R4 > 2^-10, else 0."""
    N = rho.size
    v = np.maximum(rho, 1e-12)
    kap = np.broadcast_to(np.asarray(kappa, dtype=float), (N + 1,))   # one floor per face, or one for all

    def c(j):
        return v[j % N] if periodic else v[min(max(j, 0), N - 1)]
    out = np.empty(N + 1)
    for f in range(N + 1):
        vm, v0, v1, v2, v3, v4 = (c(f + o) for o in range(-3, 3))
        DL, DC, DR = v1 - v0, v2 - v1, v3 - v2
        T = (DR + DL) - 2.0 * DC
        Sm = 0.5 * (DR - DL)
        e0, e1, e2, e3 = (vm + v1) - 2.0 * v0, (v0 + v2) - 2.0 * v1, (v1 + v3) - 2.0 * v2, (v2 + v4) - 2.0 * v3
        Q = 0.5 * ((e3 + e0) - (e2 + e1))
        t = 1e-6 * (0.5 * (v1 + v2))
        w = [c(j) for j in range(f - K, f + K)]
        fl = kap[f] * (max(w) - min(w))
        R4 = 0.25 * np.sqrt((T * T + Q * Q) / ((DC * DC + Sm * Sm + t * t) + fl * fl))
        out[f] = min(1.0, 1.0 + np.log2(R4) / 10.0) if R4 > 2.0 ** -10 else 0.0
    return out


def mono_kappa(rho, periodic, kappa):
    """The floor per face with gate8flatmono=1 (SPEC2 section 10), written independently of the C++ from SPEC.md
    section 2: kappa (1 - clamp(10 (x9 - 0.8), 0, 1)), x9 = |v(f+8) - v(f-9)| / (TV + 1e-6 (v(f-1) + v(f)) / 2) over
    the cells f-9..f+8 of v = max(rho, RHO_MIN) (periodic: modulo N; otherwise clamped to the domain), TV the sum of
    the moduli of their 17 differences, at most 1."""
    N = rho.size
    v = np.maximum(rho, 1e-12)
    out = np.empty(N + 1)
    for f in range(N + 1):
        w = np.array([v[j % N] if periodic else v[min(max(j, 0), N - 1)] for j in range(f - 9, f + 9)])
        tv = float(np.sum(np.abs(np.diff(w))))
        x9 = min(1.0, abs(w[-1] - w[0]) / (tv + 1e-6 * 0.5 * (w[8] + w[9])))
        out[f] = kappa * (1.0 - min(1.0, max(0.0, 10.0 * (x9 - 0.8))))
    return out


def gate_line(stdout):
    """(mean g8, closed fraction) from the driver's 'gate:' line, or None."""
    for line in stdout.splitlines():
        if line.startswith("gate:"):
            return float(line.split("g8=")[1].split(",")[0]), float(line.split("closed ")[1])
    return None


def pfs_line(stdout):
    """(cells, faces) from the driver's 'pfs:' line, or None."""
    for line in stdout.splitlines():
        if line.startswith("pfs:"):
            return int(line.split("cells ")[1].split(",")[0]), int(line.split("faces ")[1])
    return None


def pfs_mask(dstate, eps, periodic, W, thr):
    """SPEC2 section 11, written independently of the C++: the faces (0..N) within W faces of a cell of the stage
    state whose pressure max((gamma-1) (E - eps q^2 / (2 max(rho, RHO_MIN))), P_MIN) is at most thr, i.e. the faces
    i-W..i+1+W of such a cell i (periodic: modulo N, face N is face 0; otherwise the faces 0..N); and the cell count."""
    r, q, E = dstate
    N = r.size
    p = np.maximum((S.G - 1.0) * (E - eps * 0.5 * q * q / np.maximum(r, 1e-12)), 1e-12)
    cells = np.flatnonzero(p <= thr)
    zf = np.zeros(N + 1, dtype=bool)
    for i in cells:
        for f in range(i - W, i + 2 + W):
            if periodic:
                zf[f % N] = True
                if f % N == 0:
                    zf[N] = True
            elif 0 <= f <= N:
                zf[f] = True
    return zf, cells.size


def in_box(rec):
    bad = 0
    for r in rec:
        b = lookup(float(r[1]))
        if b is None:   # outside the box's nu range: the fallback (1, 0, 1)
            bad += 0 if (r[2] == 1.0 and r[3] == 0.0 and r[4] == 1.0 and 0.0 <= r[5] <= 1.0) else 1
            continue
        m_lo, m_hi, mu_hi = b
        ok = m_lo <= r[2] <= m_hi and 0.0 <= r[3] <= mu_hi and 1.0 <= r[4] <= 2.0 and 0.0 <= r[5] <= 1.0
        bad += 0 if ok else 1
    return bad


BIT_TESTS = [("sod", 200, []), ("lax", 200, []), ("toro3", 100, []), ("toro5", 100, []), ("rpcontact", 400, []),
             ("rptwoshocks", 100, []), ("dblrare", 100, []), ("smooth", 100, []), ("smooth", 100, ["cfl=0.4"]),
             ("contact", 100, []), ("colliding", 200, []), ("blast", 100, []), ("noise", 64, ["T=2"]),
             ("wave", 64, ["k=3", "M=0.1", "T=0.3"]), ("sod", 100, ["closure=mk"])]
PERIODIC = {"smooth", "colliding", "blast", "noise"}
BASE_CASES = [(t, 200, []) for t in ("sod", "lax", "toro3", "toro4", "toro5", "toromod", "rpcontact", "rptwoshocks",
                                     "dblrare", "rptworare")] + [
    ("smooth", 100, []), ("smooth", 100, ["cfl=0.4"]), ("contact", 100, []), ("contact1e5", 100, []),
    ("colliding", 200, []), ("blast", 100, []), ("noise", 64, ["T=2"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3,4,5,6,7,8")
    parts = {int(p) for p in ap.parse_args().parts.split(",")}
    build()
    os.makedirs(S.RUNS, exist_ok=True)
    fails = []

    def check(ok, what):
        print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
        if not ok:
            fails.append(what)

    print("1. ldo2 slope=minmod dose=host|mec against host2|mec2 (bit for bit)")
    for test, N, o in (BIT_TESTS if 1 in parts else []):
        for up, mine in (("host2", ["dose=host"]), ("mec2", ["dose=mec"])):
            a, ta, _ = run(test, N, up, o, "a")
            b, tb, _ = run(test, N, "ldo2", o + mine + ["slope=minmod"], "b")
            if a is None or b is None:
                check(False, f"{test} N={N} {o} {up}: run failed ({(ta if a is None else tb).strip()[:120]})")
                continue
            same = np.array_equal(a["raw"][20:], b["raw"][20:]) and a["steps"] == b["steps"] \
                and np.array_equal(a["tot1"], b["tot1"])
            check(same, f"{test:11s} N={N:3d} {' '.join(o):18s} {up:5s} steps={a['steps']:4d} bit-identical")

    print("2. base configuration (slope=flux dose=opt fct=1 fctrelax=0.25 relfloor=0.5 pfs=2, ce warm picard=3 pos "
          "prelax)")
    for test, N, o in (BASE_CASES if 2 in parts else []):
        d, txt, rec = run(test, N, "ldo2", o + BASE, "base", dump=True)
        lab = f"{test:11s} N={N:3d} {' '.join(o):8s}"
        if d is None:
            check(False, f"{lab}: run failed ({txt.strip()[:160]})")
            continue
        fin = bool(np.all(np.isfinite(d["rho"])) and np.all(np.isfinite(d["p"])) and np.all(np.isfinite(d["u"])))
        inv, rcl, numax = field(txt, "invalid"), field(txt, "rho clamps"), field(txt, "max nu")
        msg = (f"{lab} steps={d['steps']:4d} finite={fin} fct_viol={d['fct_viol']:.1e} max_nu={numax:.3f} "
               f"invalid={inv:.0f} rho_clamps={rcl:.0f} clips={d['clip_p']:.0f}")
        ok = fin and d["fct_viol"] < 1e-12 and (inv == 0 or numax > NODES["nu_max"]) and rcl == 0 \
            and d["clip_p"] == 0
        if test in PERIODIC:
            c, worst = conserved(d)
            ok = ok and c
            msg += f" conservation {worst:.1e}"
        # the opt dose on the dumped faces, exactly
        exact = True
        for r in rec:
            b = lookup(float(r[1]))
            m_ref, s2_ref = (b[0], 1.0 + r[1] * r[1]) if b is not None else (1.0, 1.0)
            exact = exact and r[2] == m_ref and r[3] == 0.0 and r[4] == s2_ref and 0.0 <= r[5] <= 1.0
        msg += f" opt dose exact on the dump={exact}"
        check(ok and exact, msg)

    print("3. dose=net with a zero last layer and biases (-0.5, -0.5, 0) against dose=opt (bit for bit)")
    layers = netio.init_random((12, 32, 32, 3), seed=3)
    layers[-1] = (np.zeros_like(layers[-1][0]), np.array([-0.5, -0.5, 0.0]))
    wzero = os.path.join(S.BUILD, "v2_net_zero12.txt")
    netio.save(wzero, layers)
    for test, N, o in ((("sod", 200, []), ("rpcontact", 200, []), ("smooth", 100, []), ("dblrare", 200, []),
                        ("blast", 100, [])) if 3 in parts else []):
        a, ta, _ = run(test, N, "ldo2", o + BASE, "opt")
        b, tb, _ = run(test, N, "ldo2", o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={wzero}"],
                       "net0")
        if a is None or b is None:
            check(False, f"{test}: run failed")
            continue
        check(np.array_equal(a["raw"][20:], b["raw"][20:]) and a["steps"] == b["steps"],
              f"{test:11s} N={N:3d} zero network == opt (steps {a['steps']})")

    print("4. dose=net with random networks: mapping of SPEC2 section 3, box, conservation")
    nets = []
    for seed, n_in in ((1, 12), (2, 12), (3, 8)):
        lay = netio.init_random((n_in, 32, 32, 3), seed=seed)
        w = os.path.join(S.BUILD, f"v2_net_rand{n_in}_{seed}.txt")
        netio.save(w, lay)
        nets.append((seed, n_in, w, lay))
    for seed, n_in, w, lay in (nets if 4 in parts else []):
        for test, N, o in (("sod", 200, []), ("toro3", 200, []), ("colliding", 200, []), ("smooth", 100, [])):
            opts = o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w}"]
            d, txt, rec = run(test, N, "ldo2", opts, "rnd", dump=True)
            lab = f"seed {seed} ({n_in} inputs) {test:10s}"
            if d is None:
                check(False, f"{lab}: run failed ({txt.strip()[:160]})")
                continue
            ref = net_mapping(rec[:, KDUMP:KDUMP + n_in], rec[:, 1], lay)
            err = float(np.max(np.abs(rec[:, 2:5] - ref) / np.maximum(1.0, np.abs(ref))))
            nb = in_box(rec)
            fin = bool(np.all(np.isfinite(d["rho"])))
            ok = fin and err < 1e-12 and nb == 0 and d["fct_viol"] < 1e-12
            msg = f"{lab} finite={fin} mapping error {err:.1e} faces outside the box {nb} fct_viol={d['fct_viol']:.1e}"
            if test in PERIODIC:
                c, worst = conserved(d)
                ok = ok and c
                msg += f" conservation {worst:.1e}"
            mean = rec[:, 2:5].mean(0)
            msg += f" (dump means m_h {mean[0]:.3f} mu_l {mean[1]:.3f} s2 {mean[2]:.3f})"
            check(ok, msg)

    print("5. features of a single step of length 1e-12 against SPEC.md section 2 on the initial state")
    seed, n_in, w8, lay8 = nets[2]
    for test, N in ((("sod", 100), ("colliding", 128)) if 5 in parts else ()):
        d0, _, _ = run(test, N, "ldo2", BASE + ["T=0"], "init")
        T = 1e-12
        opts = [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w8}", f"T={T:.17g}"]
        d, txt, rec = run(test, N, "ldo2", opts, "feat", dump=True)
        if d0 is None or d is None:
            check(False, f"{test}: run failed")
            continue
        r0, u0, p0, eps = d0["rho"], d0["u"], d0["p"], d0["eps"]
        q0 = r0 * u0
        E0 = p0 / (S.G - 1.0) + 0.5 * eps * r0 * u0 * u0
        dx = (d0["xhi"] - d0["xlo"]) / d0["n"]
        x, nu = VP.spec_features(r0, q0, E0, eps, T / dx, test in PERIODIC)
        ex = float(np.max(np.abs(rec[:, KDUMP:KDUMP + 8] - x)))
        # nu = smax dt/dx of the last stage's state, which differs from the initial one by O(dt): compared as a
        # velocity, |nu - nu_spec| dx/dt <= 1e-9 max(1, max |u|) (relative to nu it is ill-conditioned where u = 0)
        en = float(np.max(np.abs(rec[:, 1] - nu)) * dx / T / max(1.0, float(np.max(np.abs(u0)))))
        check(ex < 1e-8 and en < 1e-9 and d["steps"] == 1,
              f"{test:10s} N={N}: max |x - x_spec| = {ex:.1e}, max |nu - nu_spec| dx/dt / max(1, max |u|) = {en:.1e}")

    print("6. refused configurations (exit status 2)")
    w2 = os.path.join(S.ROOT, "learned", "weights", "round8", "r8d_it200.txt")
    bad_in = netio.init_random((7, 8, 3), seed=4)
    wbad = os.path.join(S.BUILD, "v2_net_bad7.txt")
    netio.save(wbad, bad_in)
    refused = [("ldo2", ["slope=minmod", "dose=opt"]), ("ldo2", ["slope=flux", "dose=host"]),
               ("ldo2", ["slope=flux", "dose=mec"]), ("ldo2", ["slope=minmod", "fct=1"]),
               ("ldo2", ["slope=flux", "dose=net"]), ("ldo2", ["slope=flux", "dose=net", f"weights={wzero}", "box=0"]),
               ("ldo2", ["slope=flux", "dose=opt", f"weights={wzero}"]),
               ("ldo2", ["slope=flux", "fct=0", "fctrelax=0.25"]), ("ldo2", ["slope=flux", "fctrelax=0", "relfloor=0.5"]),
               ("ldo2", ["slope=flux", "fctratio=1.5"]), ("ldo2", ["slope=flux", "relfloor=1.5"]),
               ("ldo2", ["slope=flux", "closure=mk"]), ("ldo2", ["slope=flux", "ce=1"]),
               ("ldo2", ["slope=flux", "pos=1", "picard=3"]), ("ldo2", ["slope=flux", "prelax=1"]),
               ("ldo2", ["slope=flux", "cfl=1.2"]), ("ldo2", ["slope=flux", "startup=-1"]),
               ("ldo2", ["slope=flux", "startup=1.5"]), ("ldo2", ["slope=bad"]), ("ldo2", ["dose=bad"]),
               ("ldo2", ["slope=flux", "box=2"]), ("ldo2", ["slope=flux", "a=0.3"]),
               ("ldo2", ["slope=flux", "m=nan"]), ("ldo", ["slope=flux"]), ("ldo", ["dose=lw", "mu=0.1"]),
               ("host2", ["relfloor=0.5"]), ("ldo2", ["slope=flux", "dose=net", f"weights={wbad}"]),
               ("ldo", [f"dumpstate={os.path.join(S.RUNS, 'v2_x.bin')}"]),
               ("host2", [f"dumpstate={os.path.join(S.RUNS, 'v2_x.bin')}"])]
    netk = ["slope=flux", "dose=net", f"weights={wzero}"]
    w8 = nets[2][2]   # 8 inputs: no x8
    refused += [("ldo2", ["slope=flux", "dose=net", f"weights={w8}", "gate8=0.4"]),     # SPEC2 section 10
                ("ldo2", ["slope=flux", "dose=opt", "gate8=0.4"]), ("ldo2", ["slope=minmod", "gate8=0.4"]),
                ("ldo2", netk + ["gate8=-0.1"]), ("ldo2", netk + ["gate8=nan"]), ("ldo2", netk + ["gate8=inf"]),
                ("ldo2", netk + ["gate8win=8"]), ("ldo2", netk + ["gate8=0.4", "gate8win=-1"]),
                ("ldo2", netk + ["gate8=0.4", "gate8win=1.5"]), ("ldo2", netk + ["gate8lo=0.1"]),
                ("ldo2", netk + ["gate8=0.4", "gate8lo=0.4"]), ("ldo2", netk + ["gate8=0.4", "gate8lo=-0.1"]),
                ("ldo2", netk + ["gate8=0.4", "gate8lo=nan"]), ("ldo2", netk + ["gate8=0.4x"])]
    refused += [("ldo2", netk + ["gate8flat=0.03"]), ("ldo2", ["slope=flux", "dose=opt", "gate8flat=0.03"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=-0.1"]), ("ldo2", netk + ["gate8=0.4", "gate8flat=nan"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=inf"]), ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03x"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flatw=8"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatw=0"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatw=65"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatw=2.5"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatw=-1"]),
                ("ldo", ["gate8flat=0.03"]), ("host2", ["gate8flatw=8"])]   # the flatness floor (SPEC2 section 10)
    refused += [("ldo2", netk + ["gate8=0.4", "gate8flatmono=1"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatmono=2"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatmono=0.5"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatmono=-1"]),
                ("ldo2", netk + ["gate8=0.4", "gate8flat=0.03", "gate8flatmono=1x"]),
                ("ldo", ["gate8flatmono=1"]), ("host2", ["gate8flatmono=0"])]   # the floor faded on monotone windows
    refused += [("ldo2", ["slope=flux", "fct=0", "pfs=2"]), ("ldo2", ["slope=minmod", "pfs=2"]),   # SPEC2 section 11
                ("ldo2", ["slope=flux", "pfs=17"]), ("ldo2", ["slope=flux", "pfs=-2"]),
                ("ldo2", ["slope=flux", "pfs=1.5"]), ("ldo2", ["slope=flux", "pfs=2x"]),
                ("ldo2", ["slope=flux", "pfsk=5"]), ("ldo2", ["slope=flux", "pfs=2", "pfsk=0"]),
                ("ldo2", ["slope=flux", "pfs=2", "pfsk=-1"]), ("ldo2", ["slope=flux", "pfs=2", "pfsk=nan"]),
                ("ldo2", ["slope=flux", "pfs=2", "pfsk=inf"]), ("ldo", ["pfs=2"]), ("host2", ["pfsk=10"])]
    if os.path.exists(w2):
        refused.append(("ldo2", ["slope=flux", "dose=net", f"weights={w2}"]))   # 2 outputs (round 8)
    for method, opts in (refused if 6 in parts else []):
        p = subprocess.run([S.BIN, "sod", "50", method, *opts, f"out={os.path.join(S.RUNS, 'v2_ref.bin')}"],
                           capture_output=True, text=True)
        msg = (p.stderr.strip().splitlines() or [""])[-1][:110]
        check(p.returncode == 2, f"{method} {' '.join(o.split('/')[-1] for o in opts):38s} -> {p.returncode}: {msg}")

    print("7. the resolution gate (SPEC2 section 10)")
    gnets = []
    for seed, sizes in ((11, (12, 16, 16, 3)), (12, (10, 16, 3)), (13, (9, 32, 32, 3))):
        lay = netio.init_random(sizes, seed=seed)
        w = os.path.join(S.BUILD, f"v2_net_gate{sizes[0]}_{seed}.txt")
        netio.save(w, lay)
        gnets.append((seed, sizes[0], w, lay))
    closed = ["gate8=2", "gate8lo=1.5"]
    for test, N, o in ((("sod", 200, []), ("rpcontact", 200, []), ("smooth", 100, []), ("dblrare", 200, []),
                        ("blast", 100, [])) if 7 in parts else []):
        a, ta, _ = run(test, N, "ldo2", o + BASE, "opt")
        for seed, n_in, w, lay in gnets:
            for win in ("0", "8"):
                opts = o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w}"] + closed \
                    + [f"gate8win={win}"]
                b, tb, _ = run(test, N, "ldo2", opts, "gate0")
                if a is None or b is None:
                    check(False, f"{test} closed gate: run failed ({(ta if a is None else tb).strip()[:120]})")
                    continue
                gl = gate_line(tb)
                check(np.array_equal(a["raw"][20:], b["raw"][20:]) and a["steps"] == b["steps"]
                      and gl is not None and gl[1] == 1.0,
                      f"{test:11s} N={N:3d} {n_in:2d} inputs W={win}: closed gate == opt (steps {a['steps']}, "
                      f"gate line {gl})")
    gates = (("face", 0.4, 0, 0.0), ("window", 0.4, 8, 0.0), ("window+dead zone", 0.4, 8, 0.15),
             ("window 3 + dead zone", 0.3, 3, 0.1))
    for seed, n_in, w, lay in (gnets if 7 in parts else []):
        for test, N, o in (("sod", 200, []), ("toro3", 200, []), ("colliding", 200, []), ("smooth", 100, [])):
            for gname, g, W, lo in gates:
                opts = o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w}", f"gate8={g}",
                                                                    f"gate8win={W}", f"gate8lo={lo}"]
                d, txt, rec = run(test, N, "ldo2", opts, "gate", dump=True)
                lab = f"seed {seed} ({n_in:2d} inputs) {test:10s} {gname:20s}"
                if d is None:
                    check(False, f"{lab}: run failed ({txt.strip()[:160]})")
                    continue
                x = rec[:, KDUMP:KDUMP + n_in]
                g8 = gate_scale(x[:, 8], test in PERIODIC, g, W, lo)
                ref = net_mapping(x, rec[:, 1], lay, g8=g8)
                err = float(np.max(np.abs(rec[:, 2:5] - ref) / np.maximum(1.0, np.abs(ref))))
                nb = in_box(rec)
                fin = bool(np.all(np.isfinite(d["rho"])))
                gl = gate_line(txt)
                ok = fin and err < 1e-12 and nb == 0 and d["fct_viol"] < 1e-12 and gl is not None \
                    and 0.0 <= gl[0] <= 1.0
                msg = (f"{lab} mapping error {err:.1e} outside the box {nb} fct_viol={d['fct_viol']:.1e} "
                       f"gate mean {gl[0] if gl else float('nan'):.3f} closed {gl[1] if gl else float('nan'):.3f} "
                       f"(last stage: closed {np.mean(g8 == 0.0):.3f})")
                if test in PERIODIC:
                    c, worst = conserved(d)
                    ok = ok and c
                    msg += f" conservation {worst:.1e}"
                check(ok, msg)
    # the flatness floor of the gate (SPEC2 section 10)
    p3gate = ["gate8=0.75", "gate8win=8", "gate8lo=0.45"]
    for test, N, o in ((("sod", 200, []), ("smooth", 100, [])) if 7 in parts else []):
        seed, n_in, w, lay = gnets[0]
        opts = o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w}"] + p3gate
        a, ta, _ = run(test, N, "ldo2", opts, "flat_nokey")
        b, tb, _ = run(test, N, "ldo2", opts + ["gate8flat=0"], "flat_zero")
        check(a is not None and b is not None and np.array_equal(a["raw"][20:], b["raw"][20:])
              and a["steps"] == b["steps"], f"{test:11s} N={N:3d} gate8flat=0 == no key (steps "
              f"{a['steps'] if a else None})")
        a, ta, _ = run(test, N, "ldo2", opts + ["gate8flat=0.03"], "flat_nomono")
        b, tb, _ = run(test, N, "ldo2", opts + ["gate8flat=0.03", "gate8flatmono=0"], "flat_mono0")
        check(a is not None and b is not None and np.array_equal(a["raw"][20:], b["raw"][20:])
              and a["steps"] == b["steps"], f"{test:11s} N={N:3d} gate8flatmono=0 == no key (steps "
              f"{a['steps'] if a else None})")
    for test, N, o in ((("smooth", 100, []), ("smooth", 100, ["cfl=0.4"]), ("smooth", 200, [])) if 7 in parts else []):
        a, ta, _ = run(test, N, "ldo2", o + BASE, "opt")
        for seed, n_in, w, lay in gnets:
            opts = o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w}"] + p3gate \
                + ["gate8flat=0.03"]
            b, tb, _ = run(test, N, "ldo2", opts, "flat_closed")
            if a is None or b is None:
                check(False, f"{test} floor: run failed ({(ta if a is None else tb).strip()[:120]})")
                continue
            gl = gate_line(tb)
            check(np.array_equal(a["raw"][20:], b["raw"][20:]) and a["steps"] == b["steps"]
                  and gl is not None and gl[1] == 1.0,
                  f"{test:11s} N={N:3d} {' '.join(o):7s} {n_in:2d} inputs: the floor closes the phase-3 gate, == opt "
                  f"(steps {a['steps']}, gate line {gl})")
    fgates = (("window+dead zone, kappa 0.03", 0.4, 8, 0.15, 0.03, 16, 0),
              ("face, kappa 0.01 K 4", 0.4, 0, 0.0, 0.01, 4, 0),
              ("window+dead zone, mono", 0.4, 8, 0.15, 0.03, 16, 1), ("phase 3, mono", 0.75, 8, 0.45, 0.03, 16, 1))
    for seed, n_in, w, lay in (gnets if 7 in parts else []):
        for test, N, o in (("sod", 200, []), ("toro3", 200, []), ("colliding", 200, []), ("smooth", 100, [])):
            for gname, g, W, lo, kap, K, mono in fgates:
                opts = o + [x for x in BASE if x != "dose=opt"] + ["dose=net", f"weights={w}", f"gate8={g}",
                                                                    f"gate8win={W}", f"gate8lo={lo}",
                                                                    f"gate8flat={kap}", f"gate8flatw={K}"] \
                    + (["gate8flatmono=1"] if mono else [])
                d, txt, rec = run(test, N, "ldo2", opts, "gateflat", dump=True, dstate=True)
                lab = f"seed {seed} ({n_in:2d} inputs) {test:10s} {gname:28s}"
                if d is None:
                    check(False, f"{lab}: run failed ({txt.strip()[:160]})")
                    continue
                x = rec[:, KDUMP:KDUMP + n_in]
                kf = mono_kappa(d["dstate"][0], test in PERIODIC, kap) if mono else kap
                x8f = flat_x8(d["dstate"][0], test in PERIODIC, kf, K)
                g8 = gate_scale(x8f, test in PERIODIC, g, W, lo)
                ref = net_mapping(x, rec[:, 1], lay, g8=g8)
                err = float(np.max(np.abs(rec[:, 2:5] - ref) / np.maximum(1.0, np.abs(ref))))
                nb = in_box(rec)
                fin = bool(np.all(np.isfinite(d["rho"])))
                gl = gate_line(txt)
                ok = fin and err < 1e-12 and nb == 0 and d["fct_viol"] < 1e-12 and gl is not None
                msg = (f"{lab} mapping error {err:.1e} outside the box {nb} fct_viol={d['fct_viol']:.1e} "
                       f"gate mean {gl[0] if gl else float('nan'):.3f} (last stage: closed {np.mean(g8 == 0.0):.3f}, "
                       f"x8 floored below the network's on {np.mean(x8f < x[:, 8]):.2f} of the faces)")
                if test in PERIODIC:
                    c, worst = conserved(d)
                    ok = ok and c
                    msg += f" conservation {worst:.1e}"
                check(ok, msg)

    print("8. the positivity fail-safe (SPEC2 section 11)")
    off = [x for x in BASE if x != "pfs=2"] + ["pfs=-1"]
    for test, N, o in ((("sod", 200, []), ("lax", 200, []), ("toro4", 200, []), ("smooth", 100, []),
                        ("contact", 100, []), ("contact1e5", 100, []), ("colliding", 200, []), ("noise", 64, ["T=2"]))
                       if 8 in parts else []):
        a, ta, _ = run(test, N, "ldo2", o + BASE, "pfs_on")
        b, tb, _ = run(test, N, "ldo2", o + off, "pfs_off")
        if a is None or b is None:
            check(False, f"{test}: run failed ({(ta if a is None else tb).strip()[:120]})")
            continue
        pl = pfs_line(ta)
        check(np.array_equal(a["raw"][20:], b["raw"][20:]) and a["steps"] == b["steps"] and pl == (0, 0)
              and pfs_line(tb) is None,
              f"{test:11s} N={N:3d} {' '.join(o):6s} no cell at the threshold: pfs=2 == pfs=-1 (pfs line {pl})")
    expand3 = ["rL=1", "uL=-3", "pL=0.4", "rR=1", "uR=3", "pR=0.4"]
    perexp = ["bc=periodic", "rL=1", "rR=1", "pL=0.1", "pR=0.1", "uL=2", "uR=-2"]
    peps = 1e-7   # the default p_eps of the driver
    # T: a time at which the last stage has cells at the threshold (the near-vacuum recovers later)
    for test, N, o, T in ((("dblrare", 200, [], 0.03), ("rp", 200, expand3, 0.04), ("rp", 128, perexp, 0.01))
                          if 8 in parts else []):
        for W, k in ((2, 10.0), (0, 10.0), (5, 10.0), (2, 1.0)):
            opts = o + [x for x in BASE if x != "pfs=2"] + [f"pfs={W}", f"T={T:g}"] \
                + ([f"pfsk={k:g}"] if k != 10.0 else [])
            d, txt, rec = run(test, N, "ldo2", opts, "pfs", dump=True, dstate=True)
            lab = f"{test:7s} N={N:3d} {'u=-+3' if o is expand3 else ('periodic' if o is perexp else ''):8s} " \
                  f"T={T:<4g} W={W} k={k:<4g}"
            if d is None:
                check(False, f"{lab}: run failed ({txt.strip()[:160]})")
                continue
            zf, nc = pfs_mask(d["dstate"], d["eps"], "bc=periodic" in o, W, k * peps)
            pl = pfs_line(txt)
            fin = bool(np.all(np.isfinite(d["rho"])) and np.all(np.isfinite(d["p"])))
            zero = bool(np.all(rec[zf, 5] == 0.0))
            ok = fin and zero and nc > 0 and pl is not None and pl[0] > 0 and d["fct_viol"] < 1e-12
            check(ok, f"{lab} finite={fin} fct_viol={d['fct_viol']:.1e}; last stage: {nc} cells, "
                      f"{int(zf.sum())} faces, alpha = 0 on all of them: {zero}; pfs line {pl}")
    corner = ["dose=const", "m=0", "s2=2"]   # m_h clamped to m_lo: the box corner (m_lo, 0, 2)
    for test, N, o in ((("dblrare", 200, []), ("rp", 200, expand3)) if 8 in parts else []):
        base_c = o + [x for x in BASE if x not in ("dose=opt", "pfs=2")] + corner
        a, ta, _ = run(test, N, "ldo2", base_c + ["pfs=-1"], "corner_off")
        b, tb, _ = run(test, N, "ldo2", base_c + ["pfs=2"], "corner_on")
        lab = f"{test:11s} N={N:3d} {'u=-+3' if o is expand3 else '':6s} corner (m_lo, 0, 2)"
        if a is None or b is None:
            check(False, f"{lab}: run failed ({(ta if a is None else tb).strip()[:120]})")
            continue
        broke = a["fct_viol"] > 1e-6
        fin = bool(np.all(np.isfinite(b["rho"])) and np.all(np.isfinite(b["p"])) and np.all(np.isfinite(b["u"])))
        rcl, numax = field(tb, "rho clamps"), field(tb, "max nu")
        check(broke and fin and b["fct_viol"] < 1e-12 and rcl == 0 and numax <= 1.0,
              f"{lab}: pfs=-1 fct_viol={a['fct_viol']:.1e} max nu {field(ta, 'max nu'):.3g} rho clamps "
              f"{field(ta, 'rho clamps'):.0f}; pfs=2 finite={fin} fct_viol={b['fct_viol']:.1e} max nu {numax:.3f} "
              f"rho clamps {rcl:.0f}")

    print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    for f in fails:
        print("  failed:", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
