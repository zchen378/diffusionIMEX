"""Evaluate the operator on the second-order host with the C++ (main_ldo1d ldo2, learned/SPEC2.md) on the 1D suite.

    python learned/evaluate2.py [<weights.txt> ...] [--label NET[,NET2,...]] [--keys gate8=0.4,gate8win=8]
                                [--out results.json] [--md table.md] [--extra-N 100,200,800] [--extra-cfl 0.2,0.8]
                                [--jobs 4] [--timeout 1200] [--grestart full|production|<k>]
    python learned/evaluate2.py --from-json results.json [--md table.md]

--grestart: the restart length of the GMRES of the pressure solves. full (default): N + 8, so that GMRES does not
restart; production: the driver's default 30 (imex1d::Params, as upstream). On RP0 (rpcontact: density ratio 1e5,
acoustic Courant number about 1500 in the light gas) GMRES(30) stagnates (SPEC2 section 5): in the runs of OPT2 at
N = 150, 180, 220 and 300, 20 to 33 % of the solves stop at the iteration cap, and stability changes irregularly
with N: OPT2 blows up at N = 120, 200 and 250 but not at 150, 180, 220, 300, 400 and 800, host2 at N = 100. With
exact solves (the twin) OPT2 is stable at N = 100, 120, 200 and 250, and with grestart=N+8 so is the C++ (no solve
at the cap; also host2, MEC2 and host2+P at N = 100 and 200).
--timeout: seconds after which a run is stopped and counted as failed (a run whose time step collapses never ends).

Methods, run by one copy of build/main_ldo1d (GMRES as --grestart):
  host2    the upstream second-order host (host1d/upstream/1d/imex2.hpp: SSP2(3,3,2), MUSCL-minmod Rusanov), unchanged;
  MEC2     host2 with the published MEC correction;
  host2+P  host2 (ldo2 slope=minmod dose=host) with the operator's pressure update (ce=1 warm=1 picard=3 pos=1
           prelax=1), which separates the effect of the pressure update from that of the flux form;
  OPT2     the operator's base configuration (experiments/verify_ldo2.BASE: flux form, the box, FCT with relaxed
           bounds and the relative floor, the positivity fail-safe pfs=2, the pressure update) with the non-learned
           dose OPT2 = (m_lo(nu), 0, 1 + nu^2);
  <label>  per weights file: the base configuration with dose=net and those weights (12, 10, 9 or 8 inputs,
           3 outputs), and the ldo2 keys of --keys (e.g. the resolution gate of SPEC2 section 10, with which the
           networks were trained); labels from --label, comma-separated (default NET, or NET1, NET2, ...).
Without weights only the four non-learned methods run.

Every case of experiments/run_suite.py (the same references: exact Riemann solutions, the exact smooth and contact
solutions, the MUSCL references of the colliding pulses and the blast) and, with --extra-N / --extra-cfl, the
Riemann problems at other resolutions (cfl as in the suite) and at N = 400 with other cfl. Per run: L1(rho); for the
Riemann problems also L1(u), L1(p), the density overshoot, TV(rho) and TV(p) relative to the exact solution's and
min p; for the operator the means of m_h, mu_l (= nu mu) and s2 over the faces, the FCT-limited fraction, the
floored pressures (in the solves and final, summed over the steps) and relaxed cells of the positivity update, the
faces outside the box's nu range, the largest face Courant number and the cells and faces of the positivity
fail-safe (SPEC2 section 11; summed over the stages); under the gate its mean scale and the fraction of closed
faces. Checks (ok): finite state; for ldo2 also the
FCT bounds (fct_viol < 1e-12) and no stage density raised to the minimum (rho clamps 0). The summary gives geometric
means of L1(rho) ratios over the 21 suite cases, per group (smooth, contacts, Riemann, other) and with the three
near-identical contact cases counted once; a case where either method's L1 is not finite is left out and counted.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import evaluate as EV      # noqa: E402  (suite names, groups, TV ratios; the first-order evaluation)
import run_suite as RS     # noqa: E402
import verify_ldo2 as V2   # noqa: E402  (BASE and PRESS: the base configuration of the operator)
import exact_riemann       # noqa: E402  (experiments/upstream, put on the path by run_suite)
import config as ucfg      # noqa: E402

BASE_LABELS = ("host2", "MEC2", "host2+P", "OPT2")
LDO2 = {"mean_mu_l": (re.compile(r"mu_l=(\S+)"), float), "invalid": (re.compile(r"invalid (\d+)"), int),
        "max_nu": (re.compile(r"max nu (\S+?),"), float), "rho_clamps": (re.compile(r"rho clamps (\d+)"), int),
        "fct_relaxed": (re.compile(r"relaxed cells (\d+)"), int)}
POS2 = re.compile(r"pos_floored_solve=(\d+) pos_floored_final=(\d+).*pos_relax_cells=(\d+)")
GATE2 = re.compile(r"^gate: mean g8=(\S+), closed (\S+)$", re.M)
PFS2 = re.compile(r"^pfs: cells (\d+), faces (\d+)$", re.M)
_CHILDREN = set()            # the main_ldo1d processes running now (killed on SIGTERM)
_LOCK = threading.Lock()
_STOP = threading.Event()    # set on SIGTERM: no new runs start


def _on_sigterm(*_):
    with _LOCK:
        _STOP.set()
        for proc in _CHILDREN:
            proc.kill()
    sys.exit(128 + signal.SIGTERM)   # the finally blocks of evaluate() drop the queued runs and the run directory


def _spawn(cmd, timeout):
    """subprocess.run(cmd, capture_output=True, text=True, timeout=timeout), the process registered so that SIGTERM
    kills it."""
    with _LOCK:
        if _STOP.is_set():
            raise RuntimeError("evaluation stopped (SIGTERM)")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _CHILDREN.add(proc)
    try:
        so, se = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    finally:
        with _LOCK:
            _CHILDREN.discard(proc)
    return subprocess.CompletedProcess(cmd, proc.returncode, so, se)


def methods(weights=(), labels=(), keys=()):
    m = {"host2": ("host2", []), "MEC2": ("mec2", []),
         "host2+P": ("ldo2", ["slope=minmod", "dose=host"] + V2.PRESS),
         "OPT2": ("ldo2", list(V2.BASE))}
    for w, lab in zip(weights, labels, strict=True):
        m[lab] = ("ldo2", [o for o in V2.BASE if o != "dose=opt"] + ["dose=net", f"weights={w}"] + list(keys))
    return m


def net_labels(label, n):
    """--label: the labels of n networks (comma-separated; default NET, or NET1, NET2, ...)."""
    if n == 0:
        return []
    labs = label.split(",") if label else (["NET"] if n == 1 else [f"NET{i + 1}" for i in range(n)])
    if len(labs) != n or len(set(labs)) != n or any(not lab or lab in BASE_LABELS for lab in labs):
        raise SystemExit(f"--label: {n} distinct labels, comma-separated, none of {BASE_LABELS}")
    return labs


def run(test, N, method, opts, outdir, name, binary, timeout=None):
    """One main_ldo1d run (its output file in this evaluation's directory, removed after reading); stopped and
    counted as failed after `timeout` seconds."""
    out = os.path.join(outdir, re.sub(r"[^A-Za-z0-9_.+-]", "_", name) + ".bin")
    try:
        p = _spawn([binary, test, str(N), method, *opts, f"out={out}"], timeout)
    except subprocess.TimeoutExpired:
        if os.path.exists(out):
            os.remove(out)
        return dict(failed=True, finite=False, msg=f"stopped after {timeout:g} s (collapsed time step?)")
    if p.returncode != 0 or not os.path.exists(out):
        return dict(failed=True, finite=False, msg=(p.stdout + p.stderr)[-2000:])
    raw = np.fromfile(out)
    os.remove(out)
    h, a = raw[:20], raw[20:]
    n = int(h[0])
    d = dict(rho=a[:n], u=a[n:2 * n], p=a[2 * n:3 * n], steps=int(h[4]), limited=float(h[11]),
             mean_m=float(h[14]), clips=int(h[15]), fct_viol=float(h[16]), mean_s2=float(h[18]),
             finite=bool(np.all(np.isfinite(a[:3 * n]))))
    s = EV.SOLVES.search(p.stdout)
    d.update(solves=int(s.group(1)) if s else 0, capped=int(s.group(2)) if s else 0,
             relres=float(s.group(3)) if s else 0.0)
    ps = POS2.search(p.stdout)
    d.update(floored_solve=int(ps.group(1)) if ps else 0, floored=int(ps.group(2)) if ps else 0,
             relaxed=int(ps.group(3)) if ps else 0)
    if method == "ldo2":
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("ldo2:")), None)
        if line is None:
            raise RuntimeError(f"{name}: no 'ldo2:' line in the output of main_ldo1d:\n{p.stdout}")
        for k, (rx, typ) in LDO2.items():
            mm = rx.search(line)
            if mm is None:
                raise RuntimeError(f"{name}: no {k} in the line {line!r}")
            d[k] = typ(mm.group(1))
        g = GATE2.search(p.stdout)
        if g:
            d.update(gate_mean=float(g.group(1)), gate_closed=float(g.group(2)))
        f = PFS2.search(p.stdout)
        if f:
            d.update(pfs_cells=int(f.group(1)), pfs_faces=int(f.group(2)))
    return d


def check(d, method):
    if d.get("failed") or not d["finite"]:
        return False
    return method != "ldo2" or (d["fct_viol"] < 1e-12 and d["rho_clamps"] == 0)


def suite_cases(extra_N, extra_cfl):
    cases = RS.cases(False)
    if [c["name"] for c in cases] != EV.suite_names():
        raise RuntimeError("evaluate.suite_names() is out of date with run_suite.cases()")
    riemann_ids = {v[0] for v in RS.RIEMANN.values()}
    for c in cases:                       # the suite's Riemann cases with u, p references
        if c["test"] in riemann_ids:
            tid, L, R, x0, T = RS.RIEMANN[c["name"]]
            x = (np.arange(c["N"]) + 0.5) / c["N"]
            ucfg.EPS = 1.0
            _, c["ref_u"], c["ref_p"] = exact_riemann.solve(x, T, x0, L, R)
    for N in extra_N:
        for c in EV.riemann_cases(N):
            c["name"], c["extra_case"] = f"{c['name']}_N{N}", True
            cases.append(c)
    for cfl in extra_cfl:   # the Riemann problems at N = 400, other cfl
        for c in EV.riemann_cases(400):
            c["name"], c["extra"], c["extra_case"] = f"{c['name']}_cfl{cfl:g}", [f"cfl={cfl!r}"], True
            cases.append(c)
    return cases


def metrics(c, d, meth):
    ok = check(d, meth)
    if d.get("failed"):
        return dict(L1=float("nan"), ok=False, failed=True, msg=d["msg"])
    rho = d["rho"][: c["N"]] if c.get("half") else d["rho"]
    r = dict(L1=float(np.mean(np.abs(rho - c["ref"]))), over=float(RS.overshoot(rho, c["ref"])), steps=d["steps"],
             ok=ok, capped=d["capped"], solves=d["solves"], relres=d["relres"], clips=d["clips"])
    if "ref_p" in c:
        r.update(L1u=float(np.mean(np.abs(d["u"] - c["ref_u"]))), L1p=float(np.mean(np.abs(d["p"] - c["ref_p"]))),
                 tv_rho=EV.tv_ratio(rho, c["ref"]), tv_p=EV.tv_ratio(d["p"], c["ref_p"]),
                 minp=float(d["p"].min()), minp_exact=float(c["ref_p"].min()))
    if meth == "ldo2":
        r.update(mean_m=d["mean_m"], mean_mu_l=d["mean_mu_l"], mean_s2=d["mean_s2"], limited=d["limited"],
                 fct_viol=d["fct_viol"], floored=d["floored"], floored_solve=d["floored_solve"],
                 relaxed=d["relaxed"], fct_relaxed=d["fct_relaxed"], invalid=d["invalid"], max_nu=d["max_nu"],
                 rho_clamps=d["rho_clamps"])
        if "gate_mean" in d:
            r.update(gate_mean=d["gate_mean"], gate_closed=d["gate_closed"])
        if "pfs_cells" in d:
            r.update(pfs_cells=d["pfs_cells"], pfs_faces=d["pfs_faces"])
    return r


def gmres_keys(grestart, N):
    """--grestart: the driver keys of the GMRES restart length for a run on N cells."""
    if grestart == "full":
        return [f"grestart={N + 8}"]
    if grestart == "production":
        return []
    k = int(grestart)
    if k < 1:
        raise SystemExit("--grestart: full, production or a positive integer")
    return [f"grestart={k}"]


def net_keys(s):
    """--keys: comma-separated ldo2 keys for the network method (each key=value)."""
    keys = [k for k in (s or "").split(",") if k]
    bad = [k for k in keys if "=" not in k or k.split("=", 1)[0] in ("dose", "weights")]
    if bad:
        raise SystemExit(f"--keys: not key=value or a key set by the evaluation: {bad}")
    return keys


def evaluate(args):
    RS.build()
    os.makedirs(RS.RUNS, exist_ok=True)
    W = [os.path.abspath(w) for w in args.weights]
    nets = net_labels(args.label, len(W))
    meths = methods(W, nets, net_keys(args.keys))
    cases = suite_cases([int(v) for v in args.extra_N.split(",") if v],
                        [float(v) for v in args.extra_cfl.split(",") if v])
    outdir = tempfile.mkdtemp(prefix="eval2_", dir=RS.RUNS)   # per process: concurrent evaluations do not collide
    signal.signal(signal.SIGTERM, _on_sigterm)
    res = {}
    try:
        binary = os.path.join(outdir, "main_ldo1d")
        shutil.copy2(RS.BIN, binary)
        jobs = [(c, lab) for c in cases for lab in meths]

        def one(job):
            c, lab = job
            meth, opts = meths[lab]
            keys = opts + c.get("extra", []) + gmres_keys(args.grestart, c["N"])
            return metrics(c, run(c["test"], c["N"], meth, keys, outdir, f"{c['name']}_{lab}", binary, args.timeout),
                           meth)
        ex = ThreadPoolExecutor(max_workers=args.jobs)
        try:
            out = list(ex.map(one, jobs))
        finally:   # after SIGTERM or an error: the queued runs do not start
            ex.shutdown(wait=True, cancel_futures=True)
        for (c, lab), r in zip(jobs, out):
            res.setdefault(c["name"], {"_extra": bool(c.get("extra_case"))})[lab] = r
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
    for name, row in res.items():
        labs = [lab for lab in meths if lab in row]
        o = row["OPT2"]["L1"]
        print(f"{name:26s} " + "  ".join(f"{lab} {row[lab]['L1']:.4e}" + ("" if row[lab]["ok"] else " (FAILED)")
                                         for lab in labs)
              + "".join(f"  {lab} vs OPT2 {100 * (row[lab]['L1'] / o - 1):+.1f}%" for lab in nets), flush=True)
    return res, W, nets


def geo(res, keys, num, den, dedup_contacts=False):
    """(geometric mean of L1(num) / L1(den) over keys, cases used, cases left out: either L1 not finite)."""
    logs, out = {}, 0
    for k in keys:
        a, b = res[k].get(num, {}).get("L1", float("nan")), res[k].get(den, {}).get("L1", float("nan"))
        if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0:
            logs[k] = math.log(a / b)
        else:
            out += 1
    vals = [v for k, v in logs.items() if not (dedup_contacts and EV.group_of(k) == "contacts")]
    if dedup_contacts:
        cv = [v for k, v in logs.items() if EV.group_of(k) == "contacts"]
        vals += [float(np.mean(cv))] if cv else []
    return (float(math.exp(np.mean(vals))) if vals else float("nan")), len(logs), out


def summarize(res, labels):
    suite = [k for k, v in res.items() if not v["_extra"]]
    extra = [k for k, v in res.items() if v["_extra"]]
    s = {}
    for den in ("OPT2", "host2"):
        for num in labels:
            if num == den:
                continue
            g, n, out = geo(res, suite, num, den)
            rec = dict(all=g, n=n, left_out=out, all_dedup=geo(res, suite, num, den, True)[0])
            for grp in EV.GROUPS:
                rec[grp] = geo(res, [k for k in suite if EV.group_of(k) == grp], num, den)[0]
            if extra:
                rec["extra"] = geo(res, extra, num, den)[0]
            s[f"{num}/{den}"] = rec
    s["failed"] = {lab: sorted(k for k in res if lab in res[k] and not res[k][lab]["ok"]) for lab in labels}
    return s


def fmt(v, f="{:.3e}"):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f.format(v)


def write_md(res, labels, summary, path, title):
    net = [lab for lab in labels if lab not in BASE_LABELS]
    L = [f"# {title}", "", "Geometric means of L1(rho) ratios over the 21 suite cases (contacts once: the three "
         "contact cases as one); per group; extra: the Riemann problems at the extra N and cfl.", "",
         "| ratio | all | contacts once | smooth | contacts | riemann | other | extra | cases (left out) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, r in summary.items():
        if key == "failed":
            continue
        L.append(f"| {key} | {r['all']:.4f} | {r['all_dedup']:.4f} | " + " | ".join(
            fmt(r.get(g), "{:.4f}") for g in EV.GROUPS) + f" | {fmt(r.get('extra'), '{:.4f}')} | {r['n']} "
            f"({r['left_out']}) |")
    bad = {k: v for k, v in summary["failed"].items() if v}
    L += ["", "Failed checks: " + (", ".join(f"{k}: {v}" for k, v in bad.items()) if bad else "none"), ""]
    head = ["case"] + list(labels) + [f"{n} vs {d}" for n in net for d in ("OPT2", "host2")]
    L += ["## L1(rho) per case", "", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for name, row in res.items():
        cells = [fmt(row[lab]["L1"]) + ("" if row[lab]["ok"] else " (!)") for lab in labels]
        for n in net:
            cells += [fmt(100 * (row[n]["L1"] / row[d]["L1"] - 1), "{:+.1f}%") for d in ("OPT2", "host2")]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Riemann problems: L1(u), L1(p), TV(p) / TV(exact p), min p", "",
          "| case | " + " | ".join(f"{lab} L1(u) | {lab} L1(p) | {lab} TV(p) | {lab} min p" for lab in labels) + " |",
          "|---" * (1 + 4 * len(labels)) + "|"]
    for name, row in res.items():
        if "L1u" not in row["OPT2"]:
            continue
        cells = []
        for lab in labels:
            r = row[lab]
            cells += [fmt(r.get("L1u")), fmt(r.get("L1p")), fmt(r.get("tv_p"), "{:.3f}"), fmt(r.get("minp"), "{:.2e}")]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    ops = [lab for lab in labels if lab == "OPT2" or lab in net]
    L += ["", "## Operator diagnostics (means over the faces and stages; counts summed over the steps)", "",
          "| case | " + " | ".join(f"{lab} m_h | {lab} mu_l | {lab} s2 | {lab} limited | {lab} floored | "
                                   f"{lab} invalid | {lab} max nu | {lab} pfs cells" for lab in ops) + " |",
          "|---" * (1 + 8 * len(ops)) + "|"]
    for name, row in res.items():
        cells = []
        for lab in ops:
            r = row[lab]
            cells += [fmt(r.get("mean_m"), "{:.4f}"), fmt(r.get("mean_mu_l"), "{:.4f}"),
                      fmt(r.get("mean_s2"), "{:.4f}"), fmt(r.get("limited"), "{:.3f}"), str(r.get("floored", "-")),
                      str(r.get("invalid", "-")), fmt(r.get("max_nu"), "{:.3f}"), str(r.get("pfs_cells", "-"))]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    gated = [lab for lab in net if any("gate_mean" in row[lab] for row in res.values())]
    if gated:
        L += ["", "## Resolution gate (SPEC2 section 10): mean scale g8 and fraction of closed faces", "",
              "| case | " + " | ".join(f"{lab} mean g8 | {lab} closed" for lab in gated) + " |",
              "|---" * (1 + 2 * len(gated)) + "|"]
        for name, row in res.items():
            cells = []
            for lab in gated:
                cells += [fmt(row[lab].get("gate_mean"), "{:.3f}"), fmt(row[lab].get("gate_closed"), "{:.3f}")]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="*", default=[])
    ap.add_argument("--label", default=None, help="labels of the networks, comma-separated (default NET, NET1, ...)")
    ap.add_argument("--keys", default="", help="ldo2 keys for the network method, comma-separated")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--extra-N", default="")
    ap.add_argument("--extra-cfl", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=1200.0, help="seconds per run before it counts as failed")
    ap.add_argument("--grestart", default="full", help="GMRES restart: full (N + 8), production (30) or an integer")
    ap.add_argument("--from-json", default=None)
    a = ap.parse_args()
    if a.from_json:
        with open(a.from_json) as f:
            d = json.load(f)
        res, labels, W = d["results"], d["labels"], d.get("weights")
        W = [W] if isinstance(W, str) else (W or [])     # one weights file (a string) in older results
    else:
        res, W, nets = evaluate(a)
        labels = list(BASE_LABELS) + nets
    summary = summarize(res, labels)
    for key, r in summary.items():
        if key != "failed":
            print(f"{key:16s} all {r['all']:.4f} (contacts once {r['all_dedup']:.4f}; {r['n']} cases, {r['left_out']} "
                  f"left out)  " + "  ".join(f"{g} {fmt(r.get(g), '{:.4f}')}" for g in EV.GROUPS)
                  + (f"  extra {r['extra']:.4f}" if "extra" in r else ""))
    print("failed checks:", {k: v for k, v in summary["failed"].items() if v} or "none")
    if a.out and not a.from_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(dict(weights=W, labels=labels, methods=methods(W, nets, net_keys(a.keys)), summary=summary,
                           results=res), f, indent=1)
    if a.md:
        os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True)
        write_md(res, labels, summary, a.md, f"Second-order host: {', '.join(labels)}"
                 + (f" ({', '.join(os.path.basename(w) for w in W)})" if W else ""))


if __name__ == "__main__":
    main()
