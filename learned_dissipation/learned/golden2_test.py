"""Golden test of the operator on the second-order host (learned/SPEC2.md, section 8): the C++ (main_ldo1d ldo2,
host1d/ldo2_1d.hpp) against the JAX twin (learned/twin2.py).

    python learned_dissipation/learned/golden2_test.py                     # everything (about 35 min on 4 cores)
    python learned_dissipation/learned/golden2_test.py --parts 1 --only sod,blast
        --parts <1,2,3,4>  run only some of the parts (default: all)
        --only <s,...>     parts 1 and 2: only the cases whose label contains one of the substrings
        --json <file>      where to write every number (default build/golden2/golden2_results.json)

Builds learned_dissipation/build/main_ldo1d (experiments/run_suite.build()), prints a table per part and exits with
status 0 iff every check passes.

1. Teacher forcing. Each case is one C++ run with trace= and dump= (gtol=1e-14 grestart=N+8 gmaxit=100000; rpcontact
   3e-10 and contact1e5 2e-11, the smallest relative residuals the GMRES of the pressure update attains there, as in
   golden_test.py). From the C++ state before every step: the twin's dt rule against the C++'s dt (relative error
   <= 1e-14) and one twin step against the C++'s next state, per field rho, q, E, p relative to max |field|:
   <= max(1e-11, 1e3 gtol) (the twin solves the pressure systems exactly, the C++ to gtol; on the second-order host
   the density of the later stages depends on the velocities of the earlier ones, so the density gets the same
   tolerance as q, E, p). A step that fails under jit is evaluated once more op by op with the C++ arithmetic (no
   FMA contraction; the network as ldo1d::Net::eval with libm's tanh; mlp_cpp) and that error is checked; such steps
   are listed. Every C++ pressure solve must converge (capped 0).
   The last stage of the last step (C++ dump=: face, nu, m_h, mu_l, s2, FCT factor alpha, features), op by op with the
   C++ arithmetic: (a) the dose (m_h, mu_l, s2) of every face from the dump's own nu and features, bit for bit;
   (b) every dumped field from the C++'s own explicit stage state (dumpstate=), bit for bit (up to subnormals, which
   XLA flushes to zero: values below 2.2e-308 in both count as equal, and the faces within 10 cells of a subnormal
   stage value are reported but not required to match, see subnormal_faces). The jitted twin from the same stage
   state is reported only: XLA may contract a*b + c into an FMA, and the features x4..x8 (ratios of differences
   regularised at 1e-6 of the cell values) amplify such 1-ulp differences (8.6e-9 on rpcontact with net r10s4).
   Why from the stage state: the twin's last stage from the C++ state before the step differs from the C++'s by the
   GMRES error of the two earlier pressure solves, amplified in the same way (1.9e-10 in s2 on Sod with net r12s1;
   changing the twin's state before the step by at most one ulp per value moved its dumped m_h by up to 1.6e-8, s2 by
   1.8e-9, the features by up to 8.9e-9 (x8) and the FCT factor of a face by 1).
   Seven cases run the network under the resolution gate (SPEC2 section 10): a window with a dead zone, the face's
   own x8, a window of 4 with a dead zone, two with the flatness floor (gate8flat; Sod with the range over the
   default 32 cells, the periodic smooth wave with the range over 8) and two with the floor faded on monotone windows
   (gate8flatmono=1; Sod, and the colliding streams under the gate of phase 3); the dose check (a) then includes the
   gate (with the floor, the gate's x8 from the C++'s explicit stage state, dumpstate=, since the dump holds the
   network's x8).
   Every case runs the positivity fail-safe pfs=2 of the base configuration (SPEC2 section 11) except smooth fct0 and
   dblrare nopfs (pfs=-1); four cases exercise it: DoubleRare123 with pfs=-1, with the window 0 and threshold 3 p_eps,
   with the least dissipative corner of the box (dose=const m=0 s2=2), and a periodic expansion at the boundary with a
   network and the window 3 (the last three end where the last stage has cells at the threshold, so that check (b)
   covers the factor 0).
2. Whole runs: final rho, u, p (max |twin - C++| / max |C++| per field) <= max(1e-9, 10 spread), where the spread is
   the largest final-state change of the C++ under cfl + 1 ulp, cfl + 2 ulp and a 10x looser gtol, and of the twin
   under cfl + 1 ulp (the FCT and the box clamp are discontinuous at round-off level; see golden_test.py, part 2a).
   Equal step counts are required where the spread is <= 1e-9.
3. Twin internals: the box lookup (twin2.box_lookup) equals the 507 lookups of
   bands/tables/second_order_flux_lookup_checks.json bit for bit; on three cases the rollout (lax.scan) takes the steps
   of run() and its final state differs from run()'s by at most max(1e-12, 10 spread) (the rollout and the per-step jit
   are different XLA programs, which can round differently, e.g. contract a*b + c into an FMA; spread: run() under
   cfl + 1 ulp); a network whose last layer is zero with output biases (-0.5, -0.5, 0) equals dose=opt bit for bit in
   run() and within the same bound in the rollout; a random 12-input network under a gate closed at every face
   (gate8=2, gate8lo=1.5 > max x8, gate8win=8) equals dose=opt bit for bit in run(), with every face counted closed;
   the batched rollout (vmap) equals the single rollouts (<= 1e-13).
4. Gradients of a rollout loss with respect to the network parameters (dt frozen: dt_seq of the unperturbed run;
   fct_grad_delta = 1e-10, where the derivative of the Zalesak ratios is exact), on Sod (FCT active), a smooth wave
   and a mild asymmetric expansion (RP_FLOORS, the full time) whose run with the 8-input network (seed 17) floors
   final pressures (required; 1 here, with 3 cells under the fail-safe pfs=2; 9 with pfs=-1), each with an 8-input
   and a 12-input network, and Sod with the 12-input network under the gate (gate8=0.4, gate8win=8, gate8lo=0.15;
   the gate is a function of x8 and carries no derivative either), along three random unit directions. On stronger
   expansions OPT2 and random networks floor hundreds to thousands of final pressures, and there the loss is not
   smooth (measured without the fail-safe): on rL=1 uL=-2.8 pL=0.4 rR=0.8 uR=3.1 pR=0.3, an 8-input network with
   4140 floored final pressures gave central differences between -3.6 and 56 along one direction over
   h = 1e-3 .. 1e-6.
   (a) op by op (jax.disable_jit), the reverse-mode gradient (jax.grad, used for training) against jvp <= 1e-12;
   (b) spread = |jvp jitted - jvp op by op| / |jvp|: how much the derivative depends on round-off. Where the
       antidiffusive flux A of a face is at round-off level, its FCT factor is a ratio of round-off quantities (SPEC2
       section 4) while dA is not small, so the derivative alpha dA of the face's flux changes with the rounding
       (measured on Sod: 1.6e-4 and 3.5e-4 with the 8-input network; the smooth wave: 1e-15);
   (c) 8 inputs (every input differentiable): central differences of the jitted loss for h in {1e-3, ..., 1e-6}
       against the jitted jvp, best relative error <= max(1e-5, 10 spread);
   (d) 12 inputs: (c) is reported only: x8..x11 are under stop_gradient (twin.py; SPEC2 section 8), so the gradient
       leaves out the paths through them by design;
   (e) the gradient finite op by op and, jitted, with the default pad 1e-6.
"""
import argparse
import contextlib
import dataclasses
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import run_suite as RS   # noqa: E402  (build() and the binary path)
import netio             # noqa: E402
import twin2 as T2       # noqa: E402  (enables jax_enable_x64)
import jax               # noqa: E402
import jax.numpy as jnp  # noqa: E402

BIN = RS.BIN
OUT = os.path.join(ROOT, "build", "golden2")
PRESS = ["ce=1", "warm=1", "picard=3", "pos=1", "prelax=1"]
BASEK = ["slope=flux", "pfs=2"] + PRESS   # the base configuration (SPEC2 sections 2-5 and 11; the driver defaults)
PEREXP = ["bc=periodic", "rL=1", "rR=1", "pL=0.1", "pR=0.1", "uL=2", "uR=-2"]   # an expansion at the boundary
GTOL = 1e-14
GTOL_FIX = {"rpcontact": 3e-10, "contact1e5": 2e-11}   # smallest attainable (golden_test.py)
TOL_DT = 1e-14
TOL_STEP_FLOOR, TOL_STEP_GTOL = 1e-11, 1e3
TOL_FINAL = 1e-9
CHAOS_FACTOR = 10.0
TOL_GRAD = 1e-5
CHUNK = 32          # teacher-forced steps per vmapped call
MAX_OP = 12         # failing steps evaluated op by op per case
FIELDS = ("rho", "u", "p")
STATE_FIELDS = ("rho", "q", "E", "p")


def relmax(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def ulp_up(x, n=1):
    """cfl moved up by n ulp, or down where up would leave (0, 1]."""
    y = x
    for _ in range(n):
        y = math.nextafter(y, math.inf)
    if y <= 1.0:
        return y
    for _ in range(n):
        x = math.nextafter(x, -math.inf)
    return x


# ------------------------------------------------------------------------------------------------------------------
# cases
# ------------------------------------------------------------------------------------------------------------------
def net_files():
    """Random networks (netio.init_random, gain 2: outputs of O(1), every clamp of the dose active somewhere)."""
    os.makedirs(OUT, exist_ok=True)
    files = {}
    for name, sizes, seed in (("r12s1", (12, 32, 32, 3), 1), ("r12s2", (12, 32, 32, 3), 2),
                              ("r8s3", (8, 32, 32, 3), 3), ("r10s4", (10, 16, 3), 4)):
        fn = os.path.join(OUT, f"net_{name}.txt")
        netio.save(fn, netio.init_random(sizes, seed=seed))
        files[name] = fn
    return files


def case_list(nets):
    C = []

    def add(label, test, N, keys=(), net=None):
        C.append(dict(label=label, test=test, N=N, keys=list(keys), net=net))
    add("sod opt", "sod", 200)
    add("sod const", "sod", 200, ["dose=const", "m=1", "mu=0.05", "s2=1.5"])
    add("sod opt mfac optc mu", "sod", 200, ["mfac=2", "optc=0.5", "mu=0.02"])
    add("sod opt box0", "sod", 200, ["box=0"])
    add("sod opt norelax", "sod", 200, ["fctrelax=0", "relfloor=0"])
    add("sod opt pos0", "sod", 200, ["pos=0", "prelax=0"])
    add("smooth opt startup0", "smooth", 64, ["startup=0"])   # not Sod: at rest, startup=0 gives dt = T
    add("toro3 opt", "toro3", 200)
    add("rpcontact opt", "rpcontact", 200)
    add("contact1e5 opt", "contact1e5", 200)
    add("dblrare opt", "dblrare", 200)
    add("smooth opt cfl0.95", "smooth", 64, ["cfl=0.95"])
    add("smooth opt cfl0.4", "smooth", 64, ["cfl=0.4"])
    add("smooth opt fct0", "smooth", 64, ["fct=0", "pfs=-1"])
    add("colliding opt", "colliding", 400)
    add("blast opt", "blast", 400)
    add("sod net r12s1", "sod", 200, ["dose=net"], nets["r12s1"])
    add("blast net r12s2", "blast", 400, ["dose=net"], nets["r12s2"])
    add("dblrare net r12s1", "dblrare", 200, ["dose=net"], nets["r12s1"])
    add("smooth net r8s3", "smooth", 64, ["dose=net"], nets["r8s3"])
    add("rpcontact net r10s4", "rpcontact", 200, ["dose=net"], nets["r10s4"])
    add("toro3 net r12s2", "toro3", 200, ["dose=net"], nets["r12s2"])
    # the resolution gate (SPEC2 section 10): window and dead zone, the gate of the face itself, a periodic window
    add("sod net r12s1 gate", "sod", 200, ["dose=net", "gate8=0.4", "gate8win=8", "gate8lo=0.15"], nets["r12s1"])
    add("smooth net r10s4 gate", "smooth", 64, ["dose=net", "gate8=0.4"], nets["r10s4"])
    add("colliding net r12s2 gate", "colliding", 400, ["dose=net", "gate8=0.3", "gate8win=4", "gate8lo=0.1"],
        nets["r12s2"])
    # the flatness floor of the gate (SPEC2 section 10): transmissive with the default range window (closes 10 more
    # faces of the last stage than without), periodic with the window 4 (the range wraps; reduces the gate everywhere)
    add("sod net r12s1 gate flat", "sod", 200,
        ["dose=net", "gate8=0.4", "gate8win=8", "gate8lo=0.15", "gate8flat=0.03"], nets["r12s1"])
    add("smooth net r10s4 gate flat", "smooth", 64, ["dose=net", "gate8=0.4", "gate8flat=0.01", "gate8flatw=4"],
        nets["r10s4"])
    # the floor faded on monotone windows (gate8flatmono=1): Sod (the floor of each face from x9) and the colliding
    # streams with the gate of phase 3
    add("sod net r12s1 gate flat mono", "sod", 200,
        ["dose=net", "gate8=0.4", "gate8win=8", "gate8lo=0.15", "gate8flat=0.03", "gate8flatmono=1"], nets["r12s1"])
    add("colliding net r12s2 gate flat mono", "colliding", 400,
        ["dose=net", "gate8=0.75", "gate8win=8", "gate8lo=0.45", "gate8flat=0.03", "gate8flatmono=1"], nets["r12s2"])
    # the positivity fail-safe (SPEC2 section 11): without it, the window 0 with threshold 3 p_eps, the least
    # dissipative corner of the box, a periodic expansion with a network and the window 3 (the times put cells at the
    # threshold into the last stage, the stage of the dump)
    add("dblrare opt nopfs", "dblrare", 200, ["pfs=-1"])
    add("dblrare opt pfs0 k3", "dblrare", 200, ["pfs=0", "pfsk=3", "T=0.05"])
    add("dblrare corner", "dblrare", 200, ["dose=const", "m=0", "s2=2", "T=0.05"])
    add("perexp net r12s1 pfs3", "rp", 128, PEREXP + ["dose=net", "pfs=3", "T=0.08"], nets["r12s1"])
    return C


def full_keys(c):
    """The C++ keys of a case: the base configuration BASEK (slope=flux pfs=2, the driver defaults) with PRESS,
    overridden by the case's keys."""
    kv = dict(k.split("=", 1) for k in BASEK)
    for k in c["keys"]:
        a, b = k.split("=", 1)
        kv[a] = b
    if c["net"]:
        kv["weights"] = c["net"]
    return [f"{a}={b}" for a, b in kv.items()]


def gtol_of(c):
    return GTOL_FIX.get(c["test"], GTOL)


def cpp_run(c, tag, extra=(), gtol=None, trace=False, dump=False, timeout=900):
    out = os.path.join(OUT, f"{tag}.bin")
    g = gtol_of(c) if gtol is None else gtol
    args = [BIN, c["test"], str(c["N"]), "ldo2", *full_keys(c), f"gtol={g:g}", f"grestart={c['N'] + 8}",
            "gmaxit=100000", *extra, f"out={out}"]
    if trace:
        args.append(f"trace={os.path.join(OUT, tag + '.trace')}")
    if dump:
        args += [f"dump={os.path.join(OUT, tag + '.dump')}", f"dumpstate={os.path.join(OUT, tag + '.dstate')}"]
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed ({r.returncode}): {r.stderr.strip()}")
    d = T2.load_cpp_output(out)
    d["time"] = time.time() - t0
    d["capped"], d["relres"], d["solves"] = 0, 0.0, 0
    for line in r.stdout.splitlines():
        if line.startswith("pressure solves"):
            parts = line.replace(",", " ").split()
            d["solves"] = int(parts[2])
            d["capped"] = int(parts[parts.index("capped") + 1])
            d["relres"] = float(parts[parts.index("residual") + 1])
        if line.startswith("ldo2:"):
            d["invalid"] = int(line.split("invalid ")[1].split(",")[0])
            d["max_nu"] = float(line.split("max nu ")[1].split(",")[0])
            d["limited"] = float(line.split("limited ")[1].split(",")[0])
    n = d["N"]
    if trace:
        R = np.fromfile(os.path.join(OUT, tag + ".trace")).reshape(-1, 3 + 4 * n)
        d["trace"] = dict(steps=R[:, 0].astype(np.int64), t=R[:, 1], dt=R[:, 2], S=R[:, 3:].reshape(-1, 4, n))
    if dump:
        raw = np.fromfile(os.path.join(OUT, tag + ".dump"))
        d["dump"] = raw.reshape(n + 1, -1)
        d["dump_state"] = np.fromfile(os.path.join(OUT, tag + ".dstate")).reshape(3, n)
    return d


def twin_setup(c, cfl=None):
    opts, over, weights = T2.opts_from_keys(full_keys(c))
    if cfl is not None:
        over["cfl"] = cfl
    S0, su = T2.init_test(c["test"], c["N"], **over)
    params = T2.load_net(weights) if weights else None
    return S0, su, opts, params


# ------------------------------------------------------------------------------------------------------------------
# op-by-op evaluation with the C++ arithmetic
# ------------------------------------------------------------------------------------------------------------------
def mlp_cpp(x, layers):
    """The network with the arithmetic of ldo1d::Net::eval: acc = b[k], then acc += h[m] W[m][k] for m = 0, 1, ...
    (one rounding per product and per sum), tanh from libm (math.tanh). Concrete values only."""
    h = np.asarray(x, dtype=np.float64)
    tanh = np.vectorize(math.tanh, otypes=[np.float64])
    for l, (W, b) in enumerate(layers):
        W, b = np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64)
        acc = np.broadcast_to(b, h.shape[:-1] + b.shape).copy()
        for m in range(W.shape[0]):
            acc = acc + h[..., m:m + 1] * W[m]
        h = acc if l == len(layers) - 1 else tanh(acc)
    return jnp.asarray(h)


@contextlib.contextmanager
def cpp_arithmetic():
    """No jit (XLA cannot contract a*b + c into an FMA op by op, as g++ -O2 on x86-64 does not either) and the
    network as ldo1d::Net::eval (twin2.mlp replaced; the output mapping of SPEC2 has no tanh). Yields a call
    counter of the replaced network."""
    calls = [0]
    orig = T2.mlp

    def mlp(x, layers):
        calls[0] += 1
        return mlp_cpp(x, layers)
    T2.mlp = mlp
    try:
        with jax.disable_jit():
            yield calls
    finally:
        T2.mlp = orig


# ------------------------------------------------------------------------------------------------------------------
# part 1: teacher forcing and the dump of the last step
# ------------------------------------------------------------------------------------------------------------------
_TF_CACHE = {}
kDUMP = 6   # dump record: face, nu, m_h, mu_l, s2, alpha, then the features (ldo2::kDumpBase)


TINY = 2.2250738585072014e-308   # the smallest normal double
SUB_REACH = 10                   # cells from a stage value to the farthest face whose dump it enters (x9: 9)


def same_bits(a, b):
    """Equal, or both below the smallest normal double in magnitude (XLA flushes subnormals to zero)."""
    return (a == b) | ((np.abs(a) < TINY) & (np.abs(b) < TINY))


def subnormal_faces(state, bc):
    """Faces within SUB_REACH cells of a cell whose stage value (rho, q or E) is subnormal.  XLA on the CPU treats
    subnormal inputs as zero, the C++ does not, and a discrete decision can follow: on Toro 3 the momentum of the
    resting gas decays through the subnormal range (-2.8e-313), the antidiffusive fluxes of a face there are
    subnormal in the C++ and exactly zero in the twin, and the face's FCT factor is 0 in the C++ (limited) and 1 in
    the twin (skipped), with the flux equal either way.  These faces are compared, but not required to match."""
    N = state.shape[1]
    sub = np.nonzero(np.any((state != 0.0) & (np.abs(state) < TINY), axis=0))[0]
    faces = np.zeros(N + 1, dtype=bool)
    for i in sub:
        for f in range(i - SUB_REACH + 1, i + SUB_REACH + 1):
            if bc == "periodic":
                faces[f % N] = True
                if f % N == 0:
                    faces[N] = True
            else:
                faces[min(max(f, 0), N)] = True
    return faces


def stage_dump(info, N):
    """The C++ dump records (ldo2::advective_div with want_dump) from the info of twin2.advective_div(want='diag')."""
    cols = [np.arange(N + 1, dtype=np.float64)] + [np.asarray(info[k]) for k in ("nu", "m", "mu", "s2", "alpha")]
    if info["feats"] is not None:
        F = np.asarray(info["feats"])
        cols += [F[:, k] for k in range(F.shape[1])]
    return np.stack(cols, axis=-1)


def tf_fn(grid, key):
    k = (grid, key)
    if k not in _TF_CACHE:
        def one(Sv, t, dt, steps, consts, params, dv):
            S = T2.State(Sv[0], Sv[1], Sv[2], Sv[3])
            dt_rule = jnp.minimum(T2._dt_cfl(S, consts, steps, key), consts.T - t)
            S1, _ = T2._step(S, dt, consts, params, dv, grid, key, None)
            return jnp.stack(list(S1)), dt_rule
        _TF_CACHE[k] = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, None, None)))
    return _TF_CACHE[k]


def teacher_forcing(c, d):
    S0, su, opts, params = twin_setup(c)
    key, dv = T2._static(opts), T2._dv(opts)
    tr = d["trace"]
    K = len(tr["dt"]) - 1
    S_in, S_out = tr["S"][:K], tr["S"][1:]
    f = tf_fn(su.grid, key)
    S1 = np.empty_like(S_in)
    dt_rule = np.empty(K)
    for a in range(0, K, CHUNK):
        b = min(a + CHUNK, K)
        idx = np.arange(a, a + CHUNK).clip(max=K - 1)   # padded with the last step (one compile per grid)
        s1, dr = f(jnp.asarray(S_in[idx]), jnp.asarray(tr["t"][idx]), jnp.asarray(tr["dt"][idx]),
                   jnp.asarray(tr["steps"][idx]), su.consts, params, dv)
        S1[a:b], dt_rule[a:b] = np.asarray(s1)[:b - a], np.asarray(dr)[:b - a]
    err = np.abs(S1 - S_out).max(axis=2) / np.maximum(np.abs(S_out).max(axis=2), 1e-300)   # (K, 4)
    err_jit = err.copy()
    tol = max(TOL_STEP_FLOOR, TOL_STEP_GTOL * gtol_of(c))
    bad = np.nonzero(err.max(axis=1) > tol)[0]
    op_steps = []
    net_calls = 0
    for i in bad[:MAX_OP]:
        with cpp_arithmetic() as calls:
            S_i = T2.State(*[jnp.asarray(v) for v in S_in[i]])
            S_o, _ = T2._step(S_i, jnp.float64(tr["dt"][i]), su.consts, params, dv, su.grid, key, None)
        net_calls += calls[0]
        S_o = np.stack([np.asarray(v) for v in S_o])
        err[i] = np.abs(S_o - S_out[i]).max(axis=1) / np.maximum(np.abs(S_out[i]).max(axis=1), 1e-300)
        op_steps.append(int(i))
    if opts.dose == "net" and op_steps and net_calls == 0:
        raise RuntimeError("the op-by-op evaluation did not use mlp_cpp (twin2.face_dose no longer calls twin2.mlp)")
    dt_err = float(np.max(np.abs(dt_rule - tr["dt"][:K]) / tr["dt"][:K]))
    D = d["dump"]
    # the dose of every dumped face from the dump's own nu and features, op by op
    nu_d = jnp.asarray(D[:, 1])
    X_d = jnp.asarray(D[:, kDUMP:]) if D.shape[1] > kDUMP else None
    rho_e, q_e, E_e = (jnp.asarray(v) for v in d["dump_state"])
    N, bc = su.grid.N, su.grid.bc
    with cpp_arithmetic():
        g8 = None
        if float(key.gate8) > 0.0:   # with the flatness floor the gate's x8 is not the dumped (network's) x8
            rc_e, ix_e = jnp.maximum(rho_e, T2.RHO_MIN), T2.T1._indices(N, bc)
            x8 = (T2.gate_resolution(rc_e, ix_e, N, bc, T2.gate_flat_kappa(rc_e, ix_e, key), int(key.gate8flatw))
                  if float(key.gate8flat) > 0.0 else X_d[:, 8])
            g8 = T2.gate_scale(x8, N, bc, key)
        m, mu, s2, _, _ = T2.face_dose(nu_d, X_d, params, key, dv, g8)
    dose_mis = int(sum(np.sum(~same_bits(np.asarray(a), D[:, j])) for j, a in ((2, m), (3, mu), (4, s2))))
    # the last stage of the last step from the C++'s own explicit stage state (dumpstate=), op by op and jitted
    dtl = jnp.float64(tr["dt"][K - 1])
    lam, lamf = dtl / su.consts.dx, (0.5 * dtl) / su.consts.dx
    eps, dx = su.consts.eps, su.consts.dx

    def last_stage(r, q, E, lam, lamf):
        return T2.advective_div(r, q, E, lam, lamf, eps, dx, su.grid, key, params, dv, "diag")[3]
    with cpp_arithmetic():
        dump_op = stage_dump(last_stage(rho_e, q_e, E_e, lam, lamf), su.grid.N)
    dump_jit = stage_dump(jax.jit(last_stage)(rho_e, q_e, E_e, lam, lamf), su.grid.N)
    if D.shape != dump_op.shape:
        raise RuntimeError(f"{c['label']}: C++ dump {D.shape}, twin dump {dump_op.shape}")
    sub = subnormal_faces(d["dump_state"], su.grid.bc)
    op_mis = int(np.sum(~same_bits(dump_op[~sub], D[~sub])))
    sub_mis = int(np.sum(~same_bits(dump_op[sub], D[sub])))
    dj = np.abs(dump_jit[~sub] - D[~sub]).max(axis=0)
    unresolved = [int(i) for i in bad if err[i].max() > tol]
    return dict(K=K, tol=tol, dt_err=dt_err, dt_bitwise=int(np.sum(dt_rule == tr["dt"][:K])),
                step_err=err.max(axis=0).tolist(), step_err_jit=err_jit.max(axis=0).tolist(),
                step_err_median=float(np.median(err.max(axis=1))), worst_step=int(np.argmax(err.max(axis=1))),
                n_bad_jit=int(bad.size), op_steps=op_steps, unresolved=unresolved,
                dose_mismatch=dose_mis, dump_mismatch_op=op_mis, dump_err_jit=dj.tolist(),
                dump_mismatch_jit=int(np.sum(~same_bits(dump_jit[~sub], D[~sub]))), dump_fields=int(D.shape[1]),
                subnormal_faces=int(sub.sum()), subnormal_mismatch_op=sub_mis,
                passed=bool(dt_err <= TOL_DT and not unresolved and bad.size <= MAX_OP and dose_mis == 0
                            and op_mis == 0 and d["capped"] == 0))


def part1(cases):
    rows = []
    print("\n== 1. teacher forcing: from the C++ state before every step, the twin's dt (<= 1e-14 relative) and step "
          "(rho, q, E, p <= max(1e-11, 1e3 gtol) relative to max |field|; failing jit steps op by op with the C++ "
          "arithmetic); the dose from the dumped nu and features, op by op (bit for bit); the dumped faces of the last "
          "stage from the C++'s own stage state, op by op (bit for bit; jitted: reported) ==")
    for c in cases:
        tag = "tf_" + c["label"].replace(" ", "_").replace(".", "p")
        d = cpp_run(c, tag, trace=True, dump=True)
        r = teacher_forcing(c, d)
        r.update(label=c["label"], cpp_steps=d["steps"], capped=d["capped"], relres=d["relres"],
                 invalid=d.get("invalid", 0), max_nu=d.get("max_nu", 0.0), gtol=gtol_of(c))
        rows.append(r)
        print(f"  {c['label']:22s} N={c['N']:3d} steps {r['K']:4d}  dt {r['dt_err']:.0e} ({r['dt_bitwise']} bitwise)  "
              f"step rho {r['step_err'][0]:.1e} q {r['step_err'][1]:.1e} E {r['step_err'][2]:.1e} "
              f"p {r['step_err'][3]:.1e} (tol {r['tol']:.0e}; median {r['step_err_median']:.0e}; jit-fail "
              f"{r['n_bad_jit']}{' op ' + str(r['op_steps']) if r['op_steps'] else ''})  dose mismatches "
              f"{r['dose_mismatch']}  stage op mismatches {r['dump_mismatch_op']} jit {max(r['dump_err_jit']):.1e} "
              f"({r['dump_mismatch_jit']} differ)"
              f"{'' if not r['subnormal_faces'] else ' [%d faces by subnormals: %d op mismatches]' % (r['subnormal_faces'], r['subnormal_mismatch_op'])}"
              f"  capped {r['capped']} invalid {r['invalid']}  {'PASS' if r['passed'] else 'FAIL'}", flush=True)
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


# ------------------------------------------------------------------------------------------------------------------
# part 2: whole runs
# ------------------------------------------------------------------------------------------------------------------
def prim(d):
    return {k: np.asarray(d[k]) for k in FIELDS}


def twin_final(c, cfl=None):
    S0, su, opts, params = twin_setup(c, cfl)
    S1, n, info = T2.run(S0, su, opts, params)
    r, u, p = T2.primitives(S1)
    return dict(rho=np.asarray(r), u=np.asarray(u), p=np.asarray(p), steps=n, t=info["t"])


def part2(cases):
    rows = []
    print("\n== 2. whole runs: final rho, u, p of the twin against the C++ (max |diff| / max |C++| per field) <= "
          "max(1e-9, 10 spread); spread = C++ under cfl + 1, 2 ulp and 10x gtol, twin under cfl + 1 ulp ==")
    for c in cases:
        tag = "run_" + c["label"].replace(" ", "_").replace(".", "p")
        S0, su, _, _ = twin_setup(c)
        cfl = float(su.consts.cfl)
        base = cpp_run(c, tag)
        pert = [cpp_run(c, tag + "_u1", extra=[f"cfl={ulp_up(cfl, 1)!r}"]),
                cpp_run(c, tag + "_u2", extra=[f"cfl={ulp_up(cfl, 2)!r}"]),
                cpp_run(c, tag + "_g10", gtol=10.0 * gtol_of(c))]
        tw = twin_final(c)
        tw1 = twin_final(c, ulp_up(cfl, 1))
        spread = max([max(relmax(prim(p)[k], prim(base)[k]) for k in FIELDS) for p in pert]
                     + [max(relmax(tw1[k], tw[k]) for k in FIELDS)])
        diff = {k: relmax(tw[k], prim(base)[k]) for k in FIELDS}
        target = max(TOL_FINAL, CHAOS_FACTOR * spread)
        steps_ok = tw["steps"] == base["steps"] or spread > TOL_FINAL
        ok = max(diff.values()) <= target and steps_ok
        rows.append(dict(label=c["label"], N=c["N"], steps_cpp=base["steps"], steps_twin=tw["steps"], diff=diff,
                         spread=spread, target=target, passed=bool(ok)))
        print(f"  {c['label']:22s} N={c['N']:3d} steps C++ {base['steps']:4d} twin {tw['steps']:4d}  diff rho "
              f"{diff['rho']:.1e} u {diff['u']:.1e} p {diff['p']:.1e}  spread {spread:.1e} (target {target:.1e})  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


# ------------------------------------------------------------------------------------------------------------------
# part 3: twin internals
# ------------------------------------------------------------------------------------------------------------------
def bitwise(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def part3():
    res = {}
    print("\n== 3. twin internals ==")
    with open(os.path.join(ROOT, "bands", "tables", "second_order_flux_lookup_checks.json")) as f:
        chk = json.load(f)
    checks = chk["checks"] if isinstance(chk, dict) else chk
    nu = np.array([float(x["nu"]) for x in checks])
    m_lo, m_hi, mu_hi, valid = (np.asarray(a) for a in T2.box_lookup(jnp.asarray(nu)))
    mism = 0
    for i, x in enumerate(checks):
        if bool(x["valid"]) != bool(valid[i]):
            mism += 1
        elif x["valid"] and (float(x["m_lo"]) != m_lo[i] or float(x["m_hi"]) != m_hi[i]
                             or float(x["mu_hi"]) != mu_hi[i]):
            mism += 1
    res["lookup"] = dict(n=len(checks), mismatches=mism, passed=mism == 0)
    print(f"  box lookup: {len(checks)} lookups of second_order_flux_lookup_checks.json, {mism} mismatches  "
          f"{'PASS' if mism == 0 else 'FAIL'}")
    # rollout == run; zero network == opt
    rows = []
    for test, N, over in (("sod", 100, {}), ("smooth", 64, {"cfl": 0.95}), ("dblrare", 100, {})):
        S0, su = T2.init_test(test, N, **over)
        S_run, n_run, info = T2.run(S0, su, T2.BASE)
        S0u, suu = T2.init_test(test, N, **dict(over, cfl=ulp_up(float(su.consts.cfl))))
        S_u, n_u, _ = T2.run(S0u, suu, T2.BASE)
        spread = max(relmax(a, b) for a, b in zip(S_u, S_run))
        tol = max(1e-12, CHAOS_FACTOR * spread)
        roll = T2.make_rollout(su.grid, T2.BASE, n_run + 3)
        S_rol, t_rol, k_rol = roll(None, S0, su.consts)
        p0 = T2.init_params(n_in=12, seed=5)
        S_zero, n_zero, _ = T2.run(S0, su, dataclasses.replace(T2.BASE, dose="net"), p0)
        # a random network under a gate closed at every face (x8 <= 1 < gate8lo; SPEC2 section 10) == opt
        p_rand = T2.as_params(netio.init_random((12, 16, 16, 3), seed=9, gain=0.5))
        S_cl, n_cl, info_cl = T2.run(S0, su, dataclasses.replace(T2.BASE, dose="net", gate8=2.0, gate8lo=1.5,
                                                                  gate8win=8), p_rand)
        roll_net = T2.make_rollout(su.grid, dataclasses.replace(T2.BASE, dose="net"), n_run + 3)
        S_zr, t_zr, k_zr = roll_net(p0, S0, su.consts)
        d_rol = max(relmax(a, b) for a, b in zip(S_rol, S_run))
        d_zr = max(relmax(a, b) for a, b in zip(S_zr, S_rol))
        r = dict(test=test, N=N, steps=n_run, spread=spread, tol=tol, rollout_vs_run=d_rol,
                 zero_net_rollout_vs_opt_rollout=d_zr,
                 rollout_ok=bool(d_rol <= tol and int(k_rol) == n_run and abs(float(t_rol) - info["t"]) <= 1e-12),
                 zero_net_eq_opt=bool(bitwise(S_zero, S_run) and n_zero == n_run),
                 zero_net_rollout_ok=bool(d_zr <= tol and int(k_zr) == n_run),
                 closed_gate_eq_opt=bool(bitwise(S_cl, S_run) and n_cl == n_run
                                         and info_cl["gate_closed"] == info_cl["faces"]))
        r["passed"] = r["rollout_ok"] and r["zero_net_eq_opt"] and r["zero_net_rollout_ok"] and r["closed_gate_eq_opt"]
        rows.append(r)
        print(f"  {test} N={N} ({n_run} steps, spread {spread:.1e}): rollout vs run {d_rol:.1e} (steps {int(k_rol)}), "
              f"zero network == opt in run() {r['zero_net_eq_opt']}, zero-network rollout vs opt rollout {d_zr:.1e} "
              f"(tol {tol:.0e}), random network under a closed gate == opt in run() {r['closed_gate_eq_opt']}  "
              f"{'PASS' if r['passed'] else 'FAIL'}")
    res["rollout"] = rows
    # batched rollout == single rollouts (two Riemann problems of the same grid, different data and cfl)
    probs = [T2.init_test("rp", 100, rL=1.0, uL=0.5, pL=1.0, rR=0.3, uR=0.1, pR=0.2),
             T2.init_test("rp", 100, rL=0.4, uL=-1.0, pL=0.3, rR=1.0, uR=1.0, pR=1.0, cfl=0.6)]
    p1 = T2.as_params(netio.init_random((12, 32, 32, 3), seed=7, gain=0.5))
    opts = dataclasses.replace(T2.BASE, dose="net")
    n_steps = max(T2.run(S0, su, opts, p1)[1] for S0, su in probs) + 2
    roll = T2.make_rollout(probs[0][1].grid, opts, n_steps)
    rollb = T2.make_rollout(probs[0][1].grid, opts, n_steps, batched=True)
    singles = [roll(p1, S0, su.consts) for S0, su in probs]
    Sb, tb, kb = rollb(p1, T2.stack_states([S0 for S0, _ in probs]), T2.stack_consts([su.consts for _, su in probs]))
    berr = max(float(np.max(np.abs(np.asarray(Sb[f])[i] - np.asarray(singles[i][0][f]))))
               for i in range(2) for f in range(4))
    ok_b = berr <= 1e-13 and all(int(kb[i]) == int(singles[i][2]) for i in range(2))
    res["batched"] = dict(max_abs=berr, passed=bool(ok_b))
    print(f"  batched rollout (vmap, 2 Riemann problems, random 12-input network) vs single: max abs diff "
          f"{berr:.1e}, steps {[int(k) for k in kb]} vs {[int(s[2]) for s in singles]}  {'PASS' if ok_b else 'FAIL'}")
    res["passed"] = res["lookup"]["passed"] and all(r["passed"] for r in rows) and res["batched"]["passed"]
    return res


# ------------------------------------------------------------------------------------------------------------------
# part 4: gradients
# ------------------------------------------------------------------------------------------------------------------
RP_FLOORS = dict(rL=1.0, uL=-1.0, pL=0.4, rR=0.8, uR=1.2, pR=0.3)
GRAD_CASES = (   # label, test, N, overrides, steps (None: full T + 2), (sizes, seed) of netio.init_random (gain 0.5)
                 # [, Opts2 fields]
    ("sod 30 steps", "sod", 64, {}, 30, ((8, 16, 16, 3), 11)),
    ("sod 30 steps", "sod", 64, {}, 30, ((12, 16, 16, 3), 13)),
    ("smooth 20 steps", "smooth", 32, {"cfl": 0.9}, 20, ((8, 16, 16, 3), 11)),
    ("smooth 20 steps", "smooth", 32, {"cfl": 0.9}, 20, ((12, 16, 16, 3), 13)),
    ("rp floors full T", "rp", 64, RP_FLOORS, None, ((8, 16, 16, 3), 17)),   # floors final pressures (checked)
    ("rp floors full T", "rp", 64, RP_FLOORS, None, ((12, 16, 16, 3), 13)),
    # with the resolution gate (SPEC2 section 10; options of Opts2)
    ("sod 30 steps gate", "sod", 64, {}, 30, ((12, 16, 16, 3), 13), dict(gate8=0.4, gate8win=8, gate8lo=0.15)),
)
TOL_REV = 1e-12    # reverse mode against jvp, both op by op


def _dot(g, v):
    return sum(float(jnp.sum(gW * vW) + jnp.sum(gb * vb)) for (gW, gb), (vW, vb) in zip(g, v))


def _finite(tree):
    return all(bool(np.all(np.isfinite(np.asarray(x)))) for x in jax.tree_util.tree_leaves(tree))


def part4(n_dir=3, hs=(1e-3, 1e-4, 1e-5, 1e-6)):
    rows = []
    print(f"\n== 4. gradients of a rollout loss (fct_grad_delta = 1e-10, dt frozen), {n_dir} random unit directions: "
          f"reverse mode against jvp op by op <= {TOL_REV:g}; spread = |jvp jitted - jvp op by op| / |jvp|; jitted "
          f"jvp against central differences <= max({TOL_GRAD:g}, {CHAOS_FACTOR:g} spread) with 8 inputs (12 inputs: "
          f"reported, x8..x11 carry no derivative); the gradient finite op by op and, jitted, with the default pad ==")
    for case in GRAD_CASES:
        label, test, N, over, n_steps, (sizes, seed) = case[:6]
        S0, su = T2.init_test(test, N, **over)
        if True:
            opts = dataclasses.replace(T2.BASE, dose="net", fct_grad_delta=1e-10, **(case[6] if len(case) > 6 else {}))
            p0 = T2.as_params(netio.init_random(sizes, seed=seed, gain=0.5))
            _, n_run, info = T2.run(S0, su, opts, p0)
            floored = int(info["pos_floored_final"])
            ns = n_steps if n_steps is not None else n_run + 2
            _, t_end, k_end, dts = T2.rollout(p0, S0, su.consts, su.grid, opts, ns, return_dts=True)

            def mkloss(o):
                def loss(params):
                    S, _, _ = T2.rollout(params, S0, su.consts, su.grid, o, ns, dt_seq=dts)
                    return jnp.mean((S.rho - S0.rho) ** 2) + jnp.mean((S.p - S0.p) ** 2) + jnp.mean((S.q - S0.q) ** 2)
                return loss
            loss = mkloss(opts)
            loss_j = jax.jit(loss)
            jvp_j = jax.jit(lambda p, v: jax.jvp(loss, (p,), (v,)))
            grad_d = jax.jit(jax.grad(mkloss(dataclasses.replace(opts, fct_grad_delta=1e-6))))(p0)
            with jax.disable_jit():
                grad_o = jax.grad(loss)(p0)
            finite, finite_d = _finite(grad_o), _finite(grad_d)
            rng = np.random.default_rng(2024)
            for dno in range(n_dir):
                v = [(rng.normal(size=W.shape), rng.normal(size=b.shape)) for W, b in p0]
                nrm = math.sqrt(sum(float(np.sum(W * W) + np.sum(b * b)) for W, b in v))
                v = [(jnp.asarray(W / nrm), jnp.asarray(b / nrm)) for W, b in v]
                dL = float(jvp_j(p0, v)[1])
                with jax.disable_jit():
                    dL_o = float(jax.jvp(loss, (p0,), (v,))[1])
                rev = abs(_dot(grad_o, v) - dL_o) / max(abs(dL_o), 1e-300)
                spread = abs(dL - dL_o) / max(abs(dL), 1e-300)

                def shifted(h):
                    return [(W + h * vW, b + h * vb) for (W, b), (vW, vb) in zip(p0, v)]
                fd = {h: (float(loss_j(shifted(h))) - float(loss_j(shifted(-h)))) / (2.0 * h) for h in hs}
                rel = {h: abs(fd[h] - dL) / max(abs(dL), 1e-300) for h in hs}
                best = min(hs, key=lambda h: rel[h])
                tol = max(TOL_GRAD, CHAOS_FACTOR * spread)
                checked = sizes[0] == 8
                ok = (rev <= TOL_REV and finite and finite_d and (rel[best] <= tol or not checked)
                      and (floored > 0 or not (checked and test == "rp")))
                rows.append(dict(problem=label, n_in=sizes[0], seed=seed, floored_final=floored, steps=int(k_end),
                                 t=float(t_end), direction=dno,
                                 jvp=dL, jvp_op=dL_o, spread=spread, rel={f"{h:g}": rel[h] for h in hs}, best_h=best,
                                 rel_best=rel[best], tol=tol, fd_checked=checked, rel_reverse_op=rev, finite=finite,
                                 finite_default_pad=finite_d, passed=bool(ok)))
                print(f"  {label:16s} n_in {sizes[0]:2d} ({int(k_end)} steps, {floored} floored) dir {dno}: jvp "
                      f"{dL:+.6e}  spread "
                      f"{spread:.1e}  FD rel err " + " ".join(f"{e:.1e}" for e in rel.values())
                      + (f" (tol {tol:.1e})" if checked else " (reported)")
                      + f"  reverse vs jvp {rev:.0e}  finite {finite}/{finite_d}  {'PASS' if ok else 'FAIL'}",
                      flush=True)
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


# ------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1,2,3,4")
    ap.add_argument("--only", default=None)
    ap.add_argument("--json", default=os.path.join(OUT, "golden2_results.json"))
    a = ap.parse_args()
    parts = {int(x) for x in a.parts.split(",")}
    RS.build()
    os.makedirs(OUT, exist_ok=True)
    cases = case_list(net_files())
    if a.only:
        keys = a.only.split(",")
        cases = [c for c in cases if any(k in c["label"] for k in keys)]
    t0 = time.time()
    res = {}
    if 1 in parts:
        res["teacher_forcing"] = part1(cases)
    if 2 in parts:
        res["runs"] = part2(cases)
    if 3 in parts:
        res["twin"] = part3()
    if 4 in parts:
        res["grad"] = part4()
    ok = all(v["passed"] for v in res.values())
    res["passed"] = ok
    res["seconds"] = time.time() - t0
    with open(a.json, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(f"\n{'ALL PASS' if ok else 'FAILED: ' + ', '.join(k for k, v in res.items() if isinstance(v, dict) and not v['passed'])}"
          f" ({res['seconds']:.0f} s; {a.json})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
