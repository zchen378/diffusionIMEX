"""Training of the learned dose on the second-order host (phase 3; learned/SPEC2.md).

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train2.py \\
        --out learned_dissipation/build/train/p3a [--seed 0] [--iters 400] [--save-ckpts]

The data, the window loss, the optimiser and the loop of train.py from round 4 on, on the twin of the second-order
operator (twin2.py): the five buckets of train.BUCKETS4 (periodic and Riemann problems at N = 100 and 200 and the long
bucket of collisions), the round-3 generators with slow problems (probability 0.25, cfl log-uniform in [0.02, 0.3]),
truncated backpropagation over windows of K steps with the error of each window's end against the exact solution
(train._error, the velocity error weighted by the density), per-problem gradient clipping at 5 times the running
median of the bucket's per-problem norms and global clipping at 5 times the running median of the batch norms, both
from the first iteration (round 4's --clip-early), and Adam with a warm-up and a cosine decay (train.lr_at).

What differs from train.py:
- the operator: twin2.Opts2(dose='net', clamp_grad='pass') on the base configuration of SPEC2 (flux form, the box,
  FCT with relaxed bounds and the relative floor, the positivity fail-safe pfs=2 of SPEC2 section 11 (--pfs, --pfsk;
  OPT2, the baseline of the loss and of the selection, with the same), the pressure update ce=1 picard=3 pos=1
  prelax=1);
- the network has 3 outputs (z0, z1, z2) -> (m_h, mu_l, s2) (SPEC2 section 3) and starts as OPT2: hidden layers
  Glorot with gain 0.5 and zero biases (as netio.init_lw), the last layer zero with output biases (-margin, -margin,
  0) (--init-margin, default 0), so that m_h = m_lo(nu), mu_l = 0 and s2 = 1 + nu^2 at every face: OPT2's dose bit
  for bit (the training rollouts of the two doses are different XLA programs, so their errors can differ at round-off
  level). OPT2 is the lower corner of the box in m_h and mu_l: those two channels can only add dissipation; s2 moves
  both ways in [1, 2]. With clamp_grad='pass' a clamped output still receives the part of the gradient that moves it
  back inside (twin.clamp_pass);
- with --gate8 > 0 (and --gate8win, --gate8lo; --gate8flat, --gate8flatw, --gate8flatmono: the flatness floor of
  the gate's x8) the network's outputs are scaled by the resolution gate of SPEC2 section 10: where it is closed the
  dose is OPT2's and the face contributes no gradient;
- the loss of a problem is the sum of its window errors over that of OPT2 on the same problem (es_base), and the
  checkpoint is chosen by the geometric mean over a selection set (train.SELECTION_SETS, run to the final time with
  twin2.run at --sel-N cells) of L1(rho) / L1(rho) of OPT2;
- no --resume (the run is short); the pools are not saved (they are drawn again from the seed).
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train as TR    # noqa: E402  (data, loss and optimiser; enables float64 through twin)
import twin as T      # noqa: E402
import twin2 as T2    # noqa: E402
import netio          # noqa: E402
import jax            # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax   # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec as Pspec  # noqa: E402

BUCKETS = TR.BUCKETS4
SLOW = 0.25                  # the probability of a slow problem (train.SLOW_CFL), as from round 4 on
DATA_ROUND = 8               # train.GENERATORS[8]: the round-3 families (round 4's data)
OPTS_NET = T2.Opts2(dose="net", clamp_grad="pass")
OPTS_OPT = T2.Opts2(dose="opt")     # OPT2, the control: (m_lo(nu), 0, 1 + nu^2)
HIDDEN = (32, 32)
OUTPUTS = ("config.json", "log.jsonl", "best.txt", "last.txt")


# ------------------------------------------------------------------------------------------------------------
# rollout with window losses
# ------------------------------------------------------------------------------------------------------------
def rollout_errors(params, state, cfl, prob, bucket, opts, remat=True):
    """train.rollout_errors on twin2: window-end errors (n_seg,), window-end times (n_seg,) and validity."""
    grid = bucket.grid
    N = bucket.N
    x = (jnp.arange(N, dtype=jnp.float64) + 0.5) / N
    consts = T.Consts(jnp.float64(1.0), jnp.float64(1.0 / N), jnp.float64(1e30), cfl)
    S0 = T.State(state[0], state[1], state[2], state[3])
    key, dv = T2._static(opts), T2._dv(opts)

    def core(S, dt, params):
        return T2._step(S, dt, consts, params, dv, grid, key, None)[0]

    if remat:
        core = jax.checkpoint(core)

    def inner(c, _):
        S, t, k = c
        dt = lax.stop_gradient(T2._dt_cfl(S, consts, k, key))
        return (core(S, dt, params), t + dt, k + 1), None

    def seg(c, _):
        S, t, k = c
        S = jax.tree_util.tree_map(lax.stop_gradient, S)      # truncated backpropagation
        (S, t, k), _ = lax.scan(inner, (S, t, k), None, length=bucket.K)
        return (S, t, k), (TR._error(bucket, S, t, prob, x, rho_weighted=True), t)

    (S, t, k), (es, ts) = lax.scan(seg, (S0, jnp.float64(0.0), jnp.int64(0)), None, length=bucket.n_seg)
    return es, ts, TR._valid(bucket, prob, t)


def make_forward(bucket, opts, n_dev):
    """jit: (params, state, cfl, prob) batched -> (es, ts, valid) per problem (no gradient)."""
    f = jax.vmap(lambda p, s, c, q: rollout_errors(p, s, c, q, bucket, opts, remat=False), in_axes=(None, 0, 0, 0))
    g = jax.shard_map(f, mesh=TR._mesh(n_dev), in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b")),
                      out_specs=(Pspec("b"), Pspec("b"), Pspec("b")), check_vma=False)
    return jax.jit(g)


def make_train_step(bucket, n_dev, opts):
    """train.make_train_step2 on twin2: (params, state, cfl, prob, es_base, cap) -> (sum of valid losses, number
    valid, sum of the per-problem gradients each clipped to the global norm cap, losses, valid, es, norms)."""
    def local(params, state, cfl, prob, es_base, cap):
        def one(s, c, q, eb):
            def loss(params):
                es, ts, valid = rollout_errors(params, s, c, q, bucket, opts)
                return jnp.sum(es) / jnp.sum(eb), (es, valid)
            (L, (es, valid)), g = jax.value_and_grad(loss, has_aux=True)(params)
            gn = T.global_norm(g)
            ok = valid & jnp.isfinite(L) & jnp.isfinite(gn)
            scale = jnp.where(ok, jnp.minimum(1.0, cap / jnp.maximum(gn, 1e-300)), 0.0)
            g = jax.tree_util.tree_map(lambda a: jnp.where(ok, a, 0.0) * scale, g)
            return jnp.where(ok, L, 0.0), ok, g, jnp.where(ok, gn, 0.0), es
        L, ok, g, gn, es = jax.vmap(one)(state, cfl, prob, es_base)
        gsum = jax.tree_util.tree_map(lambda a: jnp.sum(a, axis=0), g)
        return (lax.psum(jnp.sum(L), "b"), lax.psum(jnp.sum(ok), "b"),
                jax.tree_util.tree_map(lambda a: lax.psum(a, "b"), gsum), L, ok, es, gn)
    sm = jax.shard_map(local, mesh=TR._mesh(n_dev),
                       in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b"), Pspec("b"), Pspec()),
                       out_specs=(Pspec(), Pspec(), Pspec(), Pspec("b"), Pspec("b"), Pspec("b"), Pspec("b")),
                       check_vma=False)
    return jax.jit(sm)


def baseline(bucket, pool, n_dev, opts=OPTS_OPT, key="es_base", chunk=64):
    """Window-end errors of a non-learned dose on every problem of the pool; problems whose run is invalid or not
    finite, or whose error is below 1e-10, are dropped (train.lw_baseline)."""
    if not len(pool["cfl"]):
        return {**pool, key: np.zeros((0, bucket.n_seg))}, 0
    fwd = make_forward(bucket, opts, n_dev)
    es, valid = [], []
    for k, ix in TR._chunks(len(pool["cfl"]), chunk, n_dev):
        e, t, v = fwd(None, jnp.asarray(pool["state"][ix]), jnp.asarray(pool["cfl"][ix]), jnp.asarray(pool["prob"][ix]))
        es.append(np.asarray(e)[:k])
        valid.append(np.asarray(v)[:k])
    es, valid = np.concatenate(es), np.concatenate(valid)
    keep = valid & np.all(np.isfinite(es), axis=1) & (es.sum(1) > 1e-10)
    return {k: v[keep] for k, v in pool.items()} | {key: es[keep]}, int((~keep).sum())


def selection_errors(probs, opts, params=None):
    """L1(rho) of every selection problem at its final time with twin2.run (inf for a non-finite run)."""
    errs = []
    for label, st, setup, re_ in probs:
        S, steps, info = T2.run(st, setup, opts, params=params)
        rho = np.asarray(S.rho)
        errs.append(float(np.mean(np.abs(rho - re_))) if np.all(np.isfinite(rho)) else float("inf"))
    return np.array(errs)


def init_layers(n_in, seed, hidden=HIDDEN, gain=0.5, margin=0.0):
    """OPT2 at every face: hidden layers Glorot (gain 0.5) with zero biases, the last layer zero with output biases
    (-margin, -margin, 0) (margin >= 0: below the lower edge of m_h and mu_l, where the clamps hold the dose at OPT2's
    and clamp_pass lets through only the part of the gradient that raises the output)."""
    rng = np.random.default_rng(seed)
    sizes = (n_in,) + tuple(hidden)
    layers = [(netio._glorot(rng, a, b, gain), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]
    layers.append((np.zeros((sizes[-1], T2.N_OUT)), np.array([-margin, -margin, 0.0])))
    return layers


def code_fingerprint():
    """sha256 of the training code (this file, train.py, the twins and the modules they use, the box table) and of
    the jax, jaxlib and numpy versions (recorded in config.json)."""
    import jaxlib
    h = hashlib.sha256()
    files = ["train2.py", "train.py", "twin2.py", "twin.py", "exact.py", "netio.py", "bands_jax.py",
             os.path.join("..", "bands", "tables", "second_order_flux_box.json")]
    for name in files:
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(name.encode() + b"\0" + f.read())
    h.update(f"jax {jax.__version__} jaxlib {jaxlib.__version__} numpy {np.__version__}".encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pool", type=int, default=1024)
    ap.add_argument("--val", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", type=int, choices=(8, 9, 10, 12), default=12)
    ap.add_argument("--buckets", default=None, help="comma separated (default: all of train.BUCKETS4)")
    ap.add_argument("--sel-set", choices=sorted(TR.SELECTION_SETS), default="disjoint4s")
    ap.add_argument("--sel-N", type=int, default=200)
    ap.add_argument("--sel-alt", action="store_true", help="also score every checkpoint on the other selection set")
    ap.add_argument("--save-ckpts", action="store_true", help="save the weights at every validation (ckpt/)")
    ap.add_argument("--init-from", default=None, help="start from these weights (netio format, 3 outputs)")
    ap.add_argument("--init-margin", type=float, default=0.0,
                    help="output biases (-margin, -margin, 0) of the initial network (still OPT2's dose)")
    ap.add_argument("--gate8", type=float, default=0.0, help="the resolution gate (SPEC2 section 10; 0: none)")
    ap.add_argument("--gate8win", type=int, default=0, help="the gate's window (faces on each side)")
    ap.add_argument("--gate8lo", type=float, default=0.0, help="the gate's dead zone")
    ap.add_argument("--gate8flat", type=float, default=0.0, help="the flatness floor kappa of the gate's x8 (0: off)")
    ap.add_argument("--gate8flatw", type=int, default=16, help="the floor's range: the cells within this many faces")
    ap.add_argument("--gate8flatmono", type=int, default=0, choices=(0, 1),
                    help="1: no floor where the density is monotone over the x9 window")
    ap.add_argument("--pfs", type=int, default=2, help="the positivity fail-safe's window (SPEC2 section 11; -1: off)")
    ap.add_argument("--pfsk", type=float, default=10.0, help="its threshold in units of p_eps")
    ap.add_argument("--overwrite", action="store_true", help="replace the run in --out")
    args = ap.parse_args()
    n_dev = len(jax.devices())
    known = [b.name for b in BUCKETS]
    if args.buckets is None:
        args.buckets = ",".join(known)
    for bad, msg in ((args.batch % n_dev, f"--batch must be a multiple of the number of devices, {n_dev}"),
                     (any(n not in known for n in args.buckets.split(",")), f"--buckets: one of {known}"),
                     (args.val < 1 or args.val_every < 1, "--val and --val-every must be >= 1"),
                     (not 1 <= args.batch <= args.pool, "--batch must be in [1, --pool]"),
                     (args.iters < 0 or args.seed < 0, "--iters and --seed must be >= 0"),
                     (not (math.isfinite(args.lr) and args.lr >= 0.0), "--lr must be finite and >= 0"),
                     (not (math.isfinite(args.init_margin) and args.init_margin >= 0.0), "--init-margin must be >= 0"),
                     (args.init_from is not None and args.init_margin != 0.0, "--init-margin is for a fresh network"),
                     (args.gate8 > 0.0 and args.features < 9, "--gate8 needs x8, its argument (--features 9, 10 or 12)")):
        if bad:
            ap.error(msg)
    try:
        opts_net = dataclasses.replace(OPTS_NET, gate8=args.gate8, gate8win=args.gate8win, gate8lo=args.gate8lo,
                                       gate8flat=args.gate8flat, gate8flatw=args.gate8flatw,
                                       gate8flatmono=args.gate8flatmono, pfs=args.pfs, pfsk=args.pfsk)
        opts_opt = dataclasses.replace(OPTS_OPT, pfs=args.pfs, pfsk=args.pfsk)
    except ValueError as e:
        ap.error(str(e))
    if os.path.exists(os.path.join(args.out, "config.json")) and not args.overwrite:
        ap.error(f"--out {args.out} holds a run (config.json): replace it with --overwrite or choose another")
    layers0 = None
    if args.init_from:
        layers0 = [(np.array(W, dtype=np.float64), np.array(b, dtype=np.float64)) for W, b in netio.load(args.init_from)]
        sizes = [layers0[0][0].shape[0]] + [W.shape[1] for W, _ in layers0]
        if sizes[0] != args.features or sizes[-1] != T2.N_OUT:
            ap.error(f"--init-from {args.init_from}: layer sizes {sizes}, the run needs {args.features} inputs and "
                     f"{T2.N_OUT} outputs")
    else:
        layers0 = init_layers(args.features, args.seed, margin=args.init_margin)
    os.makedirs(args.out, exist_ok=True)
    if args.overwrite:
        for n in OUTPUTS:
            if os.path.exists(os.path.join(args.out, n)) and n != "config.json":
                os.remove(os.path.join(args.out, n))
        ck = os.path.join(args.out, "ckpt")
        if os.path.isdir(ck):
            for n in os.listdir(ck):
                if re.fullmatch(r"it\d{5,}\.txt", n):
                    os.remove(os.path.join(ck, n))
    buckets = [b for b in BUCKETS if b.name in args.buckets.split(",")]
    bsize = {b.name: TR.bucket_size(b, args.batch, n_dev) for b in buckets}
    cfg = dict(vars(args), n_dev=n_dev, buckets=[dataclasses.asdict(b) for b in buckets],
               opts_net=dataclasses.asdict(opts_net), opts_base=dataclasses.asdict(opts_opt),
               sizes=[args.features] + list(HIDDEN) + [T2.N_OUT], slow_problems=dict(p=SLOW, cfl=list(TR.SLOW_CFL)),
               data_round=DATA_ROUND, code=code_fingerprint())
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    log = open(os.path.join(args.out, "log.jsonl"), "w")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    t0 = time.time()
    pools, vals, steps, fwds = {}, {}, {}, {}
    for i, b in enumerate(buckets):
        n_pool, n_val = TR.bucket_size(b, args.pool), TR.bucket_size(b, args.val)
        pools[b.name], dropped = baseline(b, TR.make_pool(b, n_pool, 1000 * args.seed + 10 * i + 1, DATA_ROUND,
                                                          slow=SLOW), n_dev, opts=opts_opt)
        vals[b.name], dropped_v = baseline(b, TR.make_pool(b, n_val, 1000 * args.seed + 10 * i + 2, DATA_ROUND,
                                                           slow=SLOW), n_dev, opts=opts_opt)
        steps[b.name] = make_train_step(b, n_dev, opts_net)
        fwds[b.name] = make_forward(b, opts_net, n_dev)
        emit(dict(event="pool", bucket=b.name, n=len(pools[b.name]["cfl"]), dropped=dropped,
                  n_val=len(vals[b.name]["cfl"]), dropped_val=dropped_v, time=round(time.time() - t0, 1)))
        if len(pools[b.name]["cfl"]) < bsize[b.name] or not len(vals[b.name]["cfl"]):
            raise SystemExit(f"bucket {b.name}: too few problems left after the dropped ones: use a larger --pool "
                             f"or --val")

    # replicated on the mesh from the start: the parameters Adam returns are (the gradient is a replicated output of
    # the shard_map), and a change of the input sharding would compile every jitted function a second time
    params = jax.device_put(T2.as_params(layers0), NamedSharding(TR._mesh(n_dev), Pspec()))
    st = TR.adam_init(params)
    rng = np.random.default_rng(12345 + args.seed)

    sets = [("sel", args.sel_set)] + ([("alt", TR.SELECTION_ALT[args.sel_set])] if args.sel_alt else [])
    sel = {}
    for role, which in sets:
        probs = TR.selection_problems(args.sel_N, which)
        base = selection_errors(probs, opts_opt)
        if not np.all(np.isfinite(base) & (base > 0.0)):
            raise RuntimeError(f"OPT2 run of the selection set {which!r} failed: errors {base.tolist()}")
        sel[role] = (probs, base)
        emit(dict(event="selection" if role == "sel" else "selection_alt", set=which, labels=[p[0] for p in probs],
                  opt2=base.tolist(), time=round(time.time() - t0, 1)))

    def set_score(role):
        probs, base = sel[role]
        e = selection_errors(probs, opts_net, T2.as_params(TR.to_numpy(params)))   # one device (twin2.run)
        return float(np.exp(np.mean(np.log(e / base)))), e / base

    def validate(it):
        rec = dict(event="val", it=it)
        tot = []
        for b in buckets:
            m, gm, bad = TR.evaluate(fwds[b.name], params, vals[b.name], n_dev, key="es_base")
            rec[b.name], rec[b.name + "_geo"], rec[b.name + "_bad"] = round(m, 5), round(gm, 5), bad
            tot.append(m)
        rec["val"] = float(np.mean(tot))
        g, r = set_score("sel")
        rec["sel"], rec["sel_ratios"] = round(g, 5), [round(float(v), 4) for v in r]
        if "alt" in sel:
            ga, ra = set_score("alt")
            rec["sel_alt"], rec["sel_alt_ratios"] = round(ga, 5), [round(float(v), 4) for v in ra]
        rec["time"] = round(time.time() - t0, 1)
        emit(rec)
        return g if np.isfinite(g) else float("inf")

    def save_ckpt(it):
        if args.save_ckpts:
            os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
            netio.save(os.path.join(args.out, "ckpt", f"it{it:05d}.txt"), TR.to_numpy(params))

    norms, pnorms = [], {}
    best = validate(0)
    netio.save(os.path.join(args.out, "best.txt"), TR.to_numpy(params))
    save_ckpt(0)
    for it in range(1, args.iters + 1):
        lr = TR.lr_at(it - 1, args.iters, args.lr)
        g_tot, rec = None, dict(event="it", it=it, lr=float(lr))
        losses = []
        for b in buckets:
            P = pools[b.name]
            idx = rng.choice(len(P["cfl"]), size=bsize[b.name], replace=False)
            pn = pnorms.setdefault(b.name, [])
            cap = 5.0 * float(np.median(pn[-500:])) if len(pn) >= 16 else float("inf")
            batch = (jnp.asarray(P["state"][idx]), jnp.asarray(P["cfl"][idx]), jnp.asarray(P["prob"][idx]),
                     jnp.asarray(P["es_base"][idx]))
            if not np.isfinite(cap):   # the first iterations: the cap from this batch's own median
                out0 = steps[b.name](params, *batch, jnp.float64(np.inf))
                gn0, ok0 = np.asarray(out0[6]), np.asarray(out0[4])
                fin = ok0 & np.isfinite(gn0)
                cap = 5.0 * float(np.median(gn0[fin])) if np.any(fin) else float("inf")
            s, nv, g, L, ok, es, gn_p = steps[b.name](params, *batch, jnp.float64(cap))
            gn_p, ok_np = np.asarray(gn_p), np.asarray(ok)
            pn.extend(gn_p[ok_np].tolist())
            rec[b.name + "_pclip"] = int(np.sum(gn_p[ok_np] > cap))
            nv = max(int(nv), 1)
            gb = jax.tree_util.tree_map(lambda a: a / nv / len(buckets), g)
            g_tot = gb if g_tot is None else jax.tree_util.tree_map(jnp.add, g_tot, gb)
            losses.append(float(s) / nv)
            rec[b.name] = round(float(s) / nv, 5)
        gn = float(T.global_norm(g_tot))
        rec["loss"], rec["gnorm"] = float(np.mean(losses)), gn
        if not np.isfinite(gn):
            rec["skipped"] = True
            emit(rec)
            continue
        cap = 5.0 * float(np.median(norms[-100:])) if norms else float("inf")
        if gn > cap:
            g_tot = T.clip_by_global_norm(g_tot, cap)
            rec["clipped"] = round(gn / cap, 2)
        norms.append(min(gn, cap))
        params, st = TR.adam_update(params, g_tot, st, lr)
        rec["time"] = round(time.time() - t0, 1)
        emit(rec)
        if it % args.val_every == 0 or it == args.iters:
            v = validate(it)
            netio.save(os.path.join(args.out, "last.txt"), TR.to_numpy(params))
            save_ckpt(it)
            if v < best:
                best = v
                netio.save(os.path.join(args.out, "best.txt"), TR.to_numpy(params))
                emit(dict(event="best", it=it, sel=v))
    emit(dict(event="done", best_sel=best, time=round(time.time() - t0, 1)))


if __name__ == "__main__":
    main()
