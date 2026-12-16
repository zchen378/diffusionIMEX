"""Regression checks of the operator on the second-order host (learned/SPEC2.md, section 7).

    python learned_dissipation/experiments/verify_ldo2.py      # about 6 min on 4 cores

1. ldo2 slope=minmod dose=host|mec is bit-identical to host2|mec2 (imex1d::run2 without/with MEC) on 15
   configurations (Riemann problems, smooth advection at cfl 0.95 and 0.4, a contact, colliding streams, the blast
   wave, noise, an acoustic wave, the MK closure).
2. The base configuration BASE (flux form, dose=opt, FCT with relaxed bounds and the relative floor, the pressure
   update of the first-order operator with positivity; SPEC2 sections 2-5) on the 10 Riemann problems of run_suite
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
BASE = ["slope=flux", "dose=opt", "fct=1", "fctrelax=0.25", "fctratio=0.5", "relfloor=0.5"] + PRESS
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


def run(test, N, method, opts, tag, dump=False):
    """main_ldo1d: dict of the output file (header fields, rho, u, p), stdout, the dump (records) or None; None if the
    run failed (status != 0)."""
    out = os.path.join(S.RUNS, f"v2_{tag}.bin")
    dfile = os.path.join(S.RUNS, f"v2_{tag}.dump")
    args = [S.BIN, test, str(N), method, *opts, f"out={out}"] + ([f"dump={dfile}"] if dump else [])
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


def net_mapping(x, nu, layers, optc=1.0):
    z = netio.forward(x, layers)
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
    ap.add_argument("--parts", default="1,2,3,4,5,6")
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

    print("2. base configuration (slope=flux dose=opt fct=1 fctrelax=0.25 relfloor=0.5, ce warm picard=3 pos prelax)")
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
    if os.path.exists(w2):
        refused.append(("ldo2", ["slope=flux", "dose=net", f"weights={w2}"]))   # 2 outputs (round 8)
    for method, opts in (refused if 6 in parts else []):
        p = subprocess.run([S.BIN, "sod", "50", method, *opts, f"out={os.path.join(S.RUNS, 'v2_ref.bin')}"],
                           capture_output=True, text=True)
        msg = (p.stderr.strip().splitlines() or [""])[-1][:110]
        check(p.returncode == 2, f"{method} {' '.join(o.split('/')[-1] for o in opts):38s} -> {p.returncode}: {msg}")

    print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    for f in fails:
        print("  failed:", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
