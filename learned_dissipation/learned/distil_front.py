"""Round 6: the hand rule on the front inputs x10, x11 and its distillation into a 12-input network
(ROUND6.md, section 2; SPEC.md, section 18).

The rule adds  A x10 + B x11  to the dose of a network G in units of s2 / (1 - x0^2) at an open gate, between RLO
and the cap 1.45.  On the second raw output z1 of G:

    base = z1 (z1 >= 0)  |  z1 k (z1 < 0),      k = 0.75 + 3 / (1 - x0^2)
    d    = clip(base + A x10 + B x11, RLO - 0.75, 0.70)
    z1'  = d (d >= 0)  |  d / k (d < 0)

(the mapping of SPEC section 12 with the gate of section 15 turns z1' into s2 = (1 - x0^2) (0.75 + g z1') for
z1' >= 0 and (1 - x0^2) (0.75 + k g z1') below).  Defaults: A = 0.6, B = -0.35, RLO = 0.2.

Three steps, each on the twin:

    python learned/distil_front.py collect <run dir> <G weights> <out.npz> <n per bucket> <train|val>
        rollouts of the run's training or validation pools under G with the rule; for every problem the
        19-field face records (twin.DUMP_FIELDS12) after 10, 25, 50, 75 and 100 % of the bucket's steps
    python learned/distil_front.py fit <train.npz> <val.npz> <G weights> <out weights>
        regression of a 12-input network (all weights free, from G with two rows of zeros) on the mapped level of
        G and on the mapped s2 / (1 - x0^2) of G with the rule
    python learned/distil_front.py select <run dir> <weights> [--rule]
        the selection set of the run (N = 200) for a network as it is, or with the rule on its second output

<run dir> is a train.py run (config.json, pools.npz, log.jsonl) whose operator options are used; a network with
10 inputs is widened to 12 with rows of zeros (netio.widen)."""
import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jax
import jax.numpy as jnp
import netio
import twin as T
import train as TR

jax.config.update("jax_enable_x64", True)


def z1_rule(xp, x, z1, add, rlo):
    """The rule on the raw second output (xp: numpy or jax.numpy; x: the 12 inputs by rows)."""
    n = xp.maximum(1.0 - x[:, 0] ** 2, 1e-12)
    k = 0.75 + 3.0 / n
    base = xp.where(z1 >= 0.0, z1, z1 * k)
    d = xp.clip(base + add[0] * x[:, 10] + add[1] * x[:, 11], rlo - 0.75, 0.70)
    return xp.where(d >= 0.0, d, d / k)


def load12(path):
    return [(jnp.asarray(a), jnp.asarray(b)) for a, b in netio.widen(netio.load(path), 12)]


def run_opts(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    fields = {f.name for f in dataclasses.fields(T.Opts)}
    return cfg, T.Opts(**{k: v for k, v in cfg["opts_net"].items() if k in fields})


def patch_rule(add, rlo):
    """twin.mlp with the rule on its second output (the twin calls mlp once per step with the faces by rows)."""
    mlp0 = T.mlp

    def mlp_rule(x, layers):
        z = mlp0(x, layers)
        return jnp.stack([z[:, 0], z1_rule(jnp, x, z[:, 1], add, rlo)], axis=1)

    T.mlp = mlp_rule


# ------------------------------------------------------------------------------------------------------------
def collect(args):
    _, opts = run_opts(args.run)
    opts = dataclasses.replace(opts, clamp_grad="exact")
    PG = load12(args.weights)
    patch_rule(args.add, args.rlo)
    z = np.load(os.path.join(args.run, "pools.npz"))
    pre = "val_" if args.which == "val" else ""
    out = {}
    for b in TR.BUCKETS4:
        pool = {k: z[f"{pre}{b.name}_{k}"][:args.n] for k in ("state", "cfl")}
        n = len(pool["cfl"])
        js = sorted({max(0, int(round(fr * b.S)) - 1) for fr in args.fracs})
        grid = b.grid

        def one(state, cfl):
            consts = T.Consts(jnp.float64(1.0), jnp.float64(1.0 / b.N), jnp.float64(1e30), cfl)
            S0 = T.State(state[0], state[1], state[2], state[3])
            S, t, k, traj = T.rollout(T.as_params(PG), S0, consts, grid, opts, b.S, remat=False, return_traj=True)
            dumps = []
            for j in js:
                Sj = jax.tree_util.tree_map(lambda a: a[j], traj)
                dt = T._dt_cfl(Sj, consts, j + 1, opts, grid)
                dumps.append(T.step(Sj, dt, consts, grid, opts, T.as_params(PG), steps=j + 1, diag=True)[1])
            return jnp.stack(dumps)

        f = jax.jit(jax.vmap(one))
        D = np.concatenate([np.asarray(f(jnp.asarray(pool["state"][i:i + 32]), jnp.asarray(pool["cfl"][i:i + 32])))
                            for i in range(0, n, 32)])
        assert D.shape[3] == len(T.DUMP_FIELDS12), D.shape
        out[b.name] = D.astype(np.float64)
        nz = (D[..., 17] != 0.0) | (D[..., 18] != 0.0)
        print(f"{b.name}: {n} problems x {len(js)} levels {js} x {D.shape[2]} faces; a nonzero front input at "
              f"{nz.mean():.3f} of the faces; finite {np.isfinite(D).all()}", flush=True)
    np.savez_compressed(args.out, **out)
    print("saved", args.out)


# ------------------------------------------------------------------------------------------------------------
def mlp(x, layers):
    h = x
    for l, (W, b) in enumerate(layers):
        h = jnp.dot(h, W) + b
        if l < len(layers) - 1:
            h = jnp.tanh(h)
    return h


def mapped(z, x):
    """The mapped level a' = g (clamp(z0, -1, 1) + 1) - 1 and the mapped s2 / (1 - x0^2), gate g = min(1, x8 / 0.4)
    (SPEC sections 12 and 15)."""
    x0, x8 = x[:, 0], x[:, 8]
    g = jnp.minimum(1.0, x8 / 0.4)
    n = jnp.maximum(1.0 - x0 * x0, 1e-12)
    a = g * (jnp.clip(z[:, 0], -1.0, 1.0) + 1.0) - 1.0
    z1 = g * z[:, 1]
    s2n = jnp.where(z1 >= 0.0, 0.75 + z1, 0.75 + (0.75 + 3.0 / n) * z1)
    s2n = jnp.clip(s2n, -3.0 / n, 1.45)
    return a, s2n


def fit(args):
    PG = load12(args.weights)
    P0 = load12(args.init) if args.init else PG

    def data(path):
        z = np.load(path)
        D = np.concatenate([z[k].reshape(-1, z[k].shape[-1]) for k in z.files])
        D = D[np.all(np.isfinite(D), axis=1)]
        x = np.concatenate([D[:, 1:9], D[:, 15:19]], axis=1)            # x0..x7, x8..x11 of the 19-field record
        m = (x[:, 10] != 0.0) | (x[:, 11] != 0.0)
        w = np.clip((x[:, 2] + x[:, 3] + np.abs(x[:, 1])) / 1e-3, args.wmin, 1.0)
        X = jnp.asarray(x)
        zg = mlp(X, PG)
        zt = jnp.stack([zg[:, 0], z1_rule(jnp, X, zg[:, 1], args.add, args.rlo)], axis=1)
        at, st = mapped(zt, X)
        return dict(x=X, m=jnp.asarray(m), w=jnp.asarray(w), zt=zt, at=at, st=st)

    def loss_fn(P, d, idx):
        x = d["x"][idx]
        z = mlp(x, P)
        a, s = mapped(z, x)
        w = d["w"][idx]
        e = (s - d["st"][idx]) ** 2 + (a - d["at"][idx]) ** 2 + args.raw * jnp.sum((z - d["zt"][idx]) ** 2, axis=1)
        return jnp.sum(w * e) / jnp.sum(w)

    def report(P, d, tag):
        z = mlp(d["x"], P)
        a, s = mapped(z, d["x"])
        w, m = np.asarray(d["w"]), np.asarray(d["m"])
        es, ea = np.asarray(s - d["st"]), np.asarray(a - d["at"])
        act = w >= 0.5
        rms = lambda e, k: float(np.sqrt(np.mean(e[k] ** 2))) if k.any() else float("nan")
        print(f"{tag:6s} rows {len(w)}  active {act.mean():.3f}  front among active {m[act].mean():.3f} | rms of s2/n at "
              f"the active faces: front {rms(es, m & act):.4f}  other {rms(es, ~m & act):.4f} | of a': front "
              f"{rms(ea, m & act):.4f}  other {rms(ea, ~m & act):.4f} | largest |ds2n| among active "
              f"{np.abs(es[act]).max():.3f}", flush=True)

    dtr, dva = data(args.train), data(args.val)
    report(P0, dtr, "init")
    report(P0, dva, "init v")
    P = [(W, b) for W, b in P0]
    m1 = jax.tree_util.tree_map(jnp.zeros_like, P)
    v1 = jax.tree_util.tree_map(jnp.zeros_like, P)
    grad = jax.jit(jax.value_and_grad(loss_fn))
    rng = np.random.default_rng(args.seed)
    n = dtr["x"].shape[0]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(1, args.steps + 1):
        lr = args.lr * 0.5 * (1.0 + np.cos(np.pi * it / args.steps)) + 1e-5
        idx = jnp.asarray(rng.integers(0, n, args.batch))
        L, g = grad(P, dtr, idx)
        m1 = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, m1, g)
        v1 = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, v1, g)
        P = jax.tree_util.tree_map(lambda p, a, b: p - lr * (a / (1 - b1 ** it)) / (jnp.sqrt(b / (1 - b2 ** it)) + eps),
                                   P, m1, v1)
        if it % max(args.steps // 6, 1) == 0 or it == 1:
            print(f"it {it:5d} loss {float(L):.5f} lr {lr:.2e}", flush=True)
    report(P, dtr, "fit")
    report(P, dva, "fit v")
    netio.save(args.out, [(np.asarray(W), np.asarray(b)) for W, b in P])
    print("saved", args.out)


# ------------------------------------------------------------------------------------------------------------
def select(args):
    cfg, opts = run_opts(args.run)
    P = T.as_params(load12(args.weights))
    if args.rule:
        patch_rule(args.add, args.rlo)
    rec = next(json.loads(l) for l in open(os.path.join(args.run, "log.jsonl")) if '"event": "selection"' in l)
    base = np.asarray(rec["s2max"])
    probs = TR.selection_problems(200, cfg["sel_set"])
    assert [p[0] for p in probs] == rec["labels"]
    r = TR.selection_errors(probs, opts, P) / base
    print(f"rule {args.rule} add {args.add[0]},{args.add[1]} rlo {args.rlo} net={args.weights}")
    print("  ".join(f"{lab} {v:.4f}" for lab, v in zip(rec["labels"], r)), f"  | geo {np.exp(np.mean(np.log(r))):.4f}",
          flush=True)


def main():
    pair = lambda s: tuple(float(v) for v in s.split(","))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", type=pair, default=(0.6, -0.35), help="the rule's coefficients A,B of x10 and x11")
    ap.add_argument("--rlo", type=float, default=0.2, help="lower bound of the rule's s2 / (1 - x0^2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("run"); c.add_argument("weights"); c.add_argument("out"); c.add_argument("n", type=int)
    c.add_argument("which", choices=("train", "val"))
    c.add_argument("--fracs", type=lambda s: [float(v) for v in s.split(",")], default=[0.1, 0.25, 0.5, 0.75, 1.0])
    f = sub.add_parser("fit")
    f.add_argument("train"); f.add_argument("val"); f.add_argument("weights"); f.add_argument("out")
    f.add_argument("--init", default=None, help="initial weights (default: G with two rows of zeros)")
    f.add_argument("--steps", type=int, default=6000); f.add_argument("--lr", type=float, default=2e-3)
    f.add_argument("--batch", type=int, default=16384); f.add_argument("--seed", type=int, default=0)
    f.add_argument("--raw", type=float, default=0.01, help="weight of the squared difference of the raw outputs")
    f.add_argument("--wmin", type=float, default=0.02, help="smallest face weight")
    s = sub.add_parser("select")
    s.add_argument("run"); s.add_argument("weights"); s.add_argument("--rule", action="store_true")
    args = ap.parse_args()
    {"collect": collect, "fit": fit, "select": select}[args.cmd](args)


if __name__ == "__main__":
    main()
