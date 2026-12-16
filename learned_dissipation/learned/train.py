"""Training of the learned dose (learned/SPEC.md) on the differentiable twin (learned/twin.py).

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --out <dir> [--iters 2000] [--round 2]

--round 2 (learned/ROUND2.md): the round-2 host (ce=1 picard=3, pressure positivity with the floor
relaxation, SPEC section 11) and the output mapping on the exact joint set (map2, SPEC section 12); the loss is
normalised by S2MAX (the corner; the initial network outputs it at every face: output biases (-1, 0), zero output
weights, so each step is S2MAX's to round-off);
stronger problems (collisions with each side up to 10 times the mean sound speed, pressure ratios up to 1e6,
expansions up to 87 % of the vacuum limit, cfl down to 0.1), jumps on faces, the velocity error weighted by the exact
density, longer truncation windows, per-problem gradient clipping (at 5x the running median of the bucket's
per-problem gradient norms), and the checkpoint chosen on a selection set of problems run to their final time:
--sel-set disjoint (default) shares no initial-value problem with the evaluation suite of evaluate.py; --sel-set suite
is the set of run r2b, which is not held out (SELECTION_SUITE). --sel-alt also scores every checkpoint on the other
set, --save-ckpts keeps the weights of every validation.

--round 3 (the default; learned/ROUND3.md): round 2 with three changes.
  * The derivative of the map2 clamps passes a gradient that moves a clamped value back inside (twin
    Opts.clamp_grad = 'pass'; forward values unchanged). With the plain clamp the level channel died below the
    frontier, so the network could not learn to add dissipation where it helps.
  * A quarter of the periodic problems are 1-3 low Fourier modes (PERIODIC_MIX3), well resolved, where the corner is
    best.
  * A tenth of the Riemann problems are stagnation problems (RIEMANN_MIX3): equal and opposite streams whose collision
    point stays at rest, where the loss rewards dissipation behind the shocks.
--clamp-grad, --periodic and --riemann select the changes one by one (ablations). --resume continues an interrupted
run from its last validation, bit for bit as without the interruption if the code is unchanged (resume.pkl records the
run's configuration, which a resume must have, and a fingerprint of the training code and the jax, jaxlib and numpy
versions, whose change is reported, not refused; a resume.pkl written before these records is resumed unchecked, with
a warning). A fresh run refuses a --out that holds a run (its config.json), unless --overwrite replaces it.

--round 4 (learned/ROUND4.md): round 3 with eight changes.
  * A ninth input, the resolution feature x8 (SPEC section 2): the 9-32-32-2 network (--features 8: without it).
  * The level is a floor on the dissipation (map4, SPEC section 15): it acts at stagnation, where the round-3 level
    did nothing up to its midpoint, and it changes nothing where the frontier's own dissipation exceeds the floor.
    --level-map 3 is the first round-4 mapping (map3, SPEC section 14: linear over the whole band; run r4a), 2 is
    round 3's. In training an inactive floor asks for dissipation only below the level -0.9 (twin floor_pass; with
    round 3's clamp_pass in its place run r4b_pass diverged).
  * The floor is in units of a Courant number of the gas nearby (--floor-nu 1, SPEC section 16): mu >= nuw MU4(a),
    a viscosity that does not depend on the time step. With the floor per step (--floor-nu 0) the dissipation per
    unit time grows like 1/dt: run r4c (--floor-nu 0 --slow 0 --sel-set disjoint4), trained at cfl 0.3-0.99, lost a
    factor 2 to 3 on a contact advected at cfl 0.02-0.08 and 9 % on the suite's blast. The unit nuw is the velocity
    range of the gas within --floor-w faces (4 by default), lam (max u - min u): zero where the gas moves as a
    whole, so the level cannot act on a contact. With the largest face Courant number as the unit (--floor-du 0,
    with --floor-w 8 by default: run r4f; of the whole domain, --floor-w 0: run r4e) the network raises the level
    at the feet of a moving contact as it does behind a shock, and loses 4 to 8 % there; and with the unit of the
    whole domain the floor is not local: the slower of the two waves of the blast gets three times the floor that
    the same wave gets alone, and loses 9 % again.
  * The network's deviation from the corner is scaled by min(1, x8 / 0.4) (--gate8, SPEC section 15): where the
    density profile is resolved the dose is S2MAX.
  * The FCT bounds relaxed at smooth extrema are part of the host (--fct-relax 0.25 by default; SPEC section 13).
  * A fifth bucket, long200: collisions run for 360 steps (the others: 60 to 120), with half the batch, pool and
    validation set (LONG_MIX: stagnation problems, near-stagnation problems, general collisions, and a few general
    states and tubes). The gain from dissipation behind the shocks of a stagnation problem grows with the plateau
    between them, and so does the damage it does behind those of an asymmetric collision: over the 60-120 steps of
    the Riemann buckets the loss shows little of either. The selection set has two stagnation problems (--sel-set
    disjoint4).
  * Clipping from the first iterations (--clip-early; --no-clip-early: as in round 3).
  * Slow problems (--slow, default 0.25): a quarter of the problems of every bucket draw their cfl log-uniformly from
    [0.02, 0.3] (SLOW_CFL): the data of rounds 2 and 3 has cfl >= 0.25, so a contact never moves at a small nu
    there. The selection set has a slow contact and a slow shock tube as well (--sel-set disjoint4s, 17 problems;
    its first 15 are disjoint4). Slow problems with the floor per step (run r4d: --floor-nu 0) kept the network from
    learning any dissipation at rest.

--round 5 (learned/ROUND5.md): round 4 with a tenth input, the monotonicity feature x9 (SPEC sections 2 and 17): the
10-32-32-2 network (--features 9: round 4's network). x9 is the net change of the density over the 17 faces around
the face as a fraction of its total variation there: 1 where the density is monotone over the window (a contact, a
shock, a ramp), less where the window holds an extremum (a pulse, a wave, a box narrower than the window). The
six-cell stencil of x4..x8 cannot tell an isolated front from the flank of a pulse, and the two want different
doses (ROUND4.md section 5). Everything else is round 4's: host, mapping, gate, data, loss and selection.

--round 6 (learned/ROUND6.md): round 5 with two more inputs, the front features x10 and x11 (SPEC sections 2 and
18): the 12-32-32-2 network (--features 10: round 5's network). At the faces of an isolated monotone density front
carried by a uniform flow (x9 near 1 and no velocity change over its window) x10 = 1 - x5 and x11 = 1 - x4, the
departures of the downwind and of the upwind density smoothness from 1; elsewhere both are 0. Round 3's gain on
contacts was a grading of s2 across the front by these two numbers; trained on the relaxed FCT bounds the network
gives the grading up everywhere, because on the six-cell stencil a front's foot looks like the neighbourhood of an
extremum, where the grading costs (ROUND5.md). With x10 and x11 the grading is a linear function of the inputs that
is zero away from such fronts. Everything else is round 5's.

--round 7 (learned/ROUND7.md): round 6 with the gate on a window (--gate8win 8, SPEC section 19): the scale of the
network's deviation from the corner is min(1, m / 0.4) with m the mean of x8 over the 17 faces within 8 faces of the
face, in place of x8 of the face itself. On a resolved wave x8 of a single face is raised by perturbations of the
order of 1e-5 of the wave's amplitude at the extrema, where its denominator is small: the gate of round 4 opened in
patches there, by itself, and the networks lost up to 50% against S2MAX on waves of 65 to 100 cells per wavelength
at cfl 0.1 (ROUND4.md, section 4.5; ROUND7.md). The mean over the window cannot change by more than 1/17 from a face
to the next. Everything else is round 6's. (--gate8lo, a dead zone of the gate, is off: alone it moves the loss to
the waves at its threshold.)

--round 8 (learned/ROUND8.md): round 7 with two changes of the operator (SPEC section 20); the network and the data
are round 7's.
  * The dose from the first step (--sdose 1). In the rounds before, the first five steps of every run took the
    host's dose (upwind) at the acoustic time step, for the network and for the baselines alike. On a resolved wave
    at a large time step those five steps carry most of the error of a run to T = 1 (at cfl 0.9 and 100 cells per
    wavelength 83 % of S2MAX's), so a ratio of two errors compared mostly the same five steps. The problems of the
    training data, 60 to 360 steps long, start with the same five steps. With --sdose 1 every method of the run
    takes its own dose from the first step: the network, the loss normalisation, LW-FCT and the selection
    baselines.
  * Under the closed gate the dispersion coefficient is the one-step control of a resolved wave,
    v1(x0, Rw) (1 - x0^2), in place of the corner's 0.75 (1 - x0^2) (--gate-opt 1; Rw is the resolution of the
    density over the faces within --opt-win 8 faces). The control and its inputs carry no gradient. Where the gate
    is open the network's output decides alone, as before; in between the two are blended by the gate.
--baseline s2opt normalises the loss with LW-FCT under that control at every face (S2OPT) in place of S2MAX; the
default stays s2max, and the selection events log S2OPT's score against S2MAX.

--in-scale, --in-spread, --hidden-bias and --feat-grad are training-only experiments on the first layer (per-input
scales of its weights and of their Adam steps, initial hidden biases, no derivative through the inputs); no stored
network uses them.

--round 2 reproduces round 2 (learned/ROUND2.md); --round 1 reproduces round 1 (learned/ROUND1.md), as described below.

Every problem runs the host fix (ce=1 picard=3, Mach guard on) with the network dose for a fixed number of steps S
(no masked steps); its reference is the exact solution at the time t reached (dt is under stop_gradient, so t is a
constant for the gradient).  Four buckets (static grid and S):

    (round 1; round 2: K = 40 in the periodic buckets, transmissive S = 60 / 120 with K = 30 / 40 (BUCKETS2))
    periodic N=100 S=80, periodic N=200 S=120  entropy waves: u, p uniform (|u| in [0.3, 2], p in [0.05, 1e5]; the
                                               per-problem max Mach number of the training pools is 6e-4 to 11,
                                               median 0.11), rho a random mix of Fourier modes, boxes
                                               (contact pairs) and Gaussian pulses, density ratios 1.01..10;
                                               cfl in [0.3, 0.99]
    transmissive N=100 S=40, N=200 S=80        random Riemann problems: shock tubes, general states, colliding
                                               (two shocks) and expanding (two rarefactions) flows, pure contacts
                                               with p up to 1e5; cfl in [0.25, 0.95] and below the bound that keeps
                                               every wave inside the domain (checked again after the run)

Loss of a problem: the error e summed over the ends of the S/K truncation windows, divided by the same sum for
LW-FCT (dose=lw, computed once per problem), so 1 means "as good as LW-FCT":

    e = mean|rho - rho_ex| / D_rho + 0.5 (mean|u - u_ex| / D_u + mean|p - p_ex| / D_p),   D_v = range of v_ex

The batch loss is the mean over the valid problems of each bucket, averaged over the buckets.  Truncated
backpropagation: the state entering each window of K steps is under stop_gradient, and each window end carries
its own loss term.  Adam (written out below), warm-up and cosine decay, global-norm clipping at 5x the running
median norm.  Initialisation netio.init_lw with output biases (-4, 0): a = tanh(-4) = -0.99933, s2 ~ 0, i.e. LW-FCT
up to 7e-4 nu (1 - nu) of extra dissipation.  Outputs in <out>: config.json, log.jsonl, best.txt / last.txt
(netio format, read by host1d/ldo_net.hpp), pools.npz (the LW baselines of the pools), resume.pkl (the state after the
last validation; --resume needs it, pools.npz, config.json and log.jsonl), ckpt/ (--save-ckpts).
"""
import argparse
import dataclasses
import json
import math
import os
import pickle
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin as T      # noqa: E402  (enables float64)
import netio          # noqa: E402
import exact as X     # noqa: E402
import jax            # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax   # noqa: E402
from jax.sharding import Mesh, PartitionSpec as Pspec  # noqa: E402

G = 1.4


@dataclasses.dataclass(frozen=True)
class Bucket:
    name: str
    kind: str      # 'periodic' | 'riemann'
    N: int
    S: int         # steps
    K: int         # truncation window

    @property
    def n_seg(self):
        return self.S // self.K

    @property
    def grid(self):
        return T.Grid(self.N, "periodic" if self.kind == "periodic" else "transmissive")


BUCKETS = (Bucket("per100", "periodic", 100, 80, 20), Bucket("per200", "periodic", 200, 120, 20),
           Bucket("rp100", "riemann", 100, 40, 20), Bucket("rp200", "riemann", 200, 80, 20))
NPROB = {"periodic": X.NPP + 3, "riemann": len(X.RP_FIELDS) + 5}   # packed problem + (s_min, s_max | -) + D_rho, D_u, D_p

OPTS_NET = T.Opts(dose="net", **T.HOST_FIX)
OPTS_LW = T.Opts(dose="lw", **T.HOST_FIX)
# non-learned control: LW-FCT with s2 = 0.75 clamped per face to s2_hi = 0.75 (1 - nu^2), the corner (nu^2, s2_hi) of
# the product set (learned/SPEC.md, section 4) at every face
OPTS_S2MAX = T.Opts(dose="lw", s2_const=0.75, **T.HOST_FIX)
BASELINES = {"lw": OPTS_LW, "s2max": OPTS_S2MAX}

# round 2: the round-2 host (SPEC section 11) and the round-2 mapping (SPEC section 12)
BUCKETS2 = (Bucket("per100", "periodic", 100, 80, 40), Bucket("per200", "periodic", 200, 120, 40),
            Bucket("rp100", "riemann", 100, 60, 30), Bucket("rp200", "riemann", 200, 120, 40))
# round 4: a fifth bucket of collisions over 360 steps, 9 windows of 40 (LONG_MIX below). Behind the shocks of a
# stagnation problem the flow is at rest, the frontier has no dissipation there (nu = 0), and the grid-scale noise the
# shocks leave stays where it is; the plateau, and with it the gain from damping that noise, grows with time. Behind
# the shocks of an asymmetric collision the plateau moves (nu > 0 damps the noise) and carries a contact, which more
# dissipation smears: a run with stagnation problems only in this bucket (r4_stagonly) learned to dissipate behind
# every collision, and its selection problems collide and collide_strong got 8-11 % worse
BUCKETS4 = BUCKETS2 + (Bucket("long200", "riemann", 200, 360, 40),)
LONG_SHARE = 2   # the long bucket's batch, pool and validation set: this fraction of the other buckets'


def bucket_size(b, n, n_dev=1):
    """Batch (with n_dev: a multiple of the devices), pool or validation size n of bucket b."""
    if not b.name.startswith("long"):
        return n
    return max(n_dev, (n // LONG_SHARE) // n_dev * n_dev)
OPTS_NET2 = T.Opts(dose="net", map2=True, **T.HOST_FIX2)
OPTS_NET3 = T.Opts(dose="net", map2=True, clamp_grad="pass", **T.HOST_FIX2)   # round 3: the level channel stays live
OPTS_LW2 = T.Opts(dose="lw", **T.HOST_FIX2)
OPTS_S2MAX2 = T.Opts(dose="lw", s2_const=0.75, **T.HOST_FIX2)
OPTS_FRONT2 = T.Opts(dose="lw", s2_frontier=0.85, **T.HOST_FIX2)   # the best constant on the exact set
# round 8: LW-FCT with the one-step control at every face (SPEC section 20; its window is set by the run, --opt-win)
OPTS_S2OPT2 = T.Opts(dose="lw", s2opt=True, **T.HOST_FIX2)
BASELINES2 = {"lw": OPTS_LW2, "s2max": OPTS_S2MAX2, "front085": OPTS_FRONT2, "s2opt": OPTS_S2OPT2}


# ------------------------------------------------------------------------------------------------------------
# problem generators (numpy)
# ------------------------------------------------------------------------------------------------------------
def _cells(N):
    return (np.arange(N) + 0.5) / N


PERIODIC_MIX1 = (("fourier", "box", "pulse", "fourier+box", "fourier+pulse"), (0.35, 0.2, 0.15, 0.15, 0.15))
# round 3: a quarter of the periodic problems are a few low modes only (k <= 3, steep spectrum), well resolved (33 to
# 200 cells per wavelength at N = 100, 200), where the corner, not a larger dispersion coefficient, is best
PERIODIC_MIX3 = (("fourier", "mode", "box", "pulse", "fourier+box", "fourier+pulse"), (0.25, 0.25, 0.15, 0.1, 0.15, 0.1))


# round 4: slow problems. A face has nu = cfl |u| / max|u|: small for gas next to a much faster stream (the two blast
# waves of the Woodward-Colella problem), and at every face of a run at low cfl. In the data of rounds 2 and 3
# cfl >= 0.25 and a contact always moves at nu = cfl (uniform flow, or the fastest gas of a shock tube), so the only
# gas at small nu is the plateau of a collision or gas at rest ahead of a shock. Run r4c, trained on that data with
# the floor per step, lost a factor 2 to 3 on a contact advected at cfl 0.02-0.08 and 9 % on the blast
# (learned/ROUND4.md): the cause was the floor per step (SPEC section 16), and no problem of the data could show it.
# With probability `slow` a problem of either kind draws its cfl log-uniformly from SLOW_CFL instead (capped by the
# bound that keeps the waves of a Riemann problem inside the domain).
SLOW_CFL = (0.02, 0.3)

# Round 7 (SPEC section 19, learned/ROUND7.md): the window of the gate, in faces. The gate reads the mean of x8 over
# the faces within GATE8WIN7 faces of the face (the window of x9). The gate of round 4 reads x8 of the face itself,
# which perturbations of 1e-5 of a resolved wave's amplitude raise at the wave's extrema: on waves of 65 to 100 cells
# per wavelength at cfl 0.1 it opened by itself, in patches (ROUND4.md, section 4.5).
GATE8WIN7 = 8
# Round 8 (SPEC section 20, learned/ROUND8.md): the window of the resolution Rw of the one-step control, in faces
OPTWIN8 = 8


def _slow_cfl(rng, cfl_max=1.0):
    return 10 ** rng.uniform(np.log10(SLOW_CFL[0]), np.log10(min(SLOW_CFL[1], cfl_max)))


def gen_periodic(rng, N, mix=PERIODIC_MIX1, slow=0.0):
    """Entropy wave on [0, 1): returns (rho0, u0, p0 arrays, cfl, packed problem).  mix: (kinds, probabilities);
    'mode' (round 3) is 1-3 Fourier modes with the decay exponent in [1.5, 3]. slow (round 4): the probability of a
    cfl from SLOW_CFL (0: no draw is made, the problems of rounds 1 to 3)."""
    pp = np.zeros(X.NPP)
    rmax = 10 ** rng.uniform(-0.5, 0.5)
    rmin = rmax * 10 ** rng.uniform(-1.0, -0.005)
    u0 = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 2.0)
    p0 = 10 ** rng.uniform(np.log10(0.05), 5.0)
    pp[:4] = rmin, rmax, u0, p0
    kind = rng.choice(list(mix[0]), p=list(mix[1]))
    o = 6
    if "fourier" in kind or kind == "mode":
        if kind == "mode":
            kmax = int(rng.integers(1, 4))
            alpha = rng.uniform(1.5, 3.0)
        else:
            kmax = int(rng.integers(1, X.KMAX + 1))
            alpha = rng.uniform(0.5, 2.0)
        for k in range(1, kmax + 1):
            pp[o + k - 1] = rng.normal() * k ** -alpha
            pp[o + X.KMAX + k - 1] = rng.normal() * k ** -alpha
    o += 2 * X.KMAX
    if "box" in kind:
        for j in range(int(rng.integers(1, X.NBOX + 1))):
            pp[o + 3 * j:o + 3 * j + 3] = rng.uniform(0, 1), rng.uniform(0.05, 0.5), rng.choice([-1, 1]) * rng.uniform(0.3, 1)
    o += 3 * X.NBOX
    for j in range(X.NPULSE):
        pp[o + 3 * j + 1] = 1.0                      # disabled pulse: s = 1, d = 0
    if "pulse" in kind:
        for j in range(int(rng.integers(1, X.NPULSE + 1))):
            pp[o + 3 * j:o + 3 * j + 3] = rng.uniform(0, 1), rng.uniform(1.5, 8.0) / N, rng.choice([-1, 1]) * rng.uniform(0.3, 1)
    Fmin, Fmax = X.shape_range(pp)
    if not Fmax - Fmin > 1e-6:
        return None
    pp[4], pp[5] = Fmin, Fmax
    x = _cells(N)
    rho = X.profile_np(x, pp)
    cfl = rng.uniform(0.3, 0.99)
    if slow > 0.0 and rng.uniform() < slow:
        cfl = _slow_cfl(rng)
    D = (rmax - rmin, 1e-3 * abs(u0), 1e-3 * p0)
    return rho, np.full(N, u0), np.full(N, p0), cfl, np.concatenate([pp, D])


def gen_riemann(rng, N, S):
    """Riemann problem on [0, 1] (transmissive): returns (rho0, u0, p0 arrays, cfl, packed problem) or None."""
    fam = rng.choice(["tube", "general", "collide", "expand", "contact"], p=[0.3, 0.3, 0.1, 0.1, 0.2])
    rL, rR = 10 ** rng.uniform(-1, 1, size=2)
    pL, pR = 10 ** rng.uniform(-2, 2, size=2)
    am = 0.5 * (np.sqrt(G * pL / rL) + np.sqrt(G * pR / rR))
    uL = uR = 0.0
    if fam == "general":
        uL, uR = am * rng.uniform(-1.5, 1.5, size=2)
    elif fam == "collide":
        uL, uR = am * rng.uniform(0.2, 3.0), -am * rng.uniform(0.2, 3.0)
    elif fam == "expand":
        lim = 0.8 * 2.0 * (np.sqrt(G * pL / rL) + np.sqrt(G * pR / rR)) / (G - 1.0)
        tot = lim * rng.uniform(0.05, 1.0)
        w = rng.uniform(0.2, 0.8)
        uL, uR = -w * tot, (1 - w) * tot
    elif fam == "contact":
        rL, rR = 10 ** rng.uniform(-2, 1, size=2)
        pL = pR = 10 ** rng.uniform(-1, 5)
        uL = uR = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 2.0)
    L, R = (rL, uL, pL), (rR, uR, pR)
    if X.vacuum(L, R):
        return None
    ps, us = X.star_state(L, R)
    s_min, s_max, umax = X.wave_extent(L, R, ps, us)
    if ps < 1e-3 * min(pL, pR) or umax < 1e-8:
        return None
    rsL = rL * ((ps / pL + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pL + 1) if ps > pL else (ps / pL) ** (1 / G))
    rsR = rR * ((ps / pR + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pR + 1) if ps > pR else (ps / pR) ** (1 / G))
    if min(rsL, rsR) < 1e-2 * min(rL, rR):
        return None
    # time reached ~ S cfl dx / umax (convective steps); keep [x0 + s_min t, x0 + s_max t] inside [0.1, 0.9]
    ds = s_max - s_min
    cfl_max = 0.95 if ds <= 0 else min(0.95, 0.8 * N * umax / (S * ds))
    if fam == "contact":
        cfl_max = min(cfl_max, 0.8 * N / S)
    if cfl_max < 0.25:
        return None
    cfl = rng.uniform(0.25, cfl_max)
    t_est = S * cfl / (N * umax)
    x0 = float(np.clip(0.5 - 0.5 * (s_min + s_max) * t_est, 0.1, 0.9)) + rng.uniform(-0.02, 0.02)
    if x0 + s_min * t_est < 0.05 or x0 + s_max * t_est > 0.95:
        return None
    x = _cells(N)
    left = x < x0
    rho, u, p = np.where(left, rL, rR), np.where(left, uL, uR), np.where(left, pL, pR)
    rv, uv, pv = [rL, rR, rsL, rsR], [uL, uR, us], [pL, pR, ps]
    D = [max(max(v) - min(v), 1e-3 * max(abs(a) for a in v), 1e-12) for v in (rv, uv, pv)]
    return rho, u, p, cfl, np.concatenate([X.pack_rp(L, R, ps, us, x0), [s_min, s_max], D])


def gen_periodic2(rng, N, mix=PERIODIC_MIX1, slow=0.0):
    """Round 2: the entropy waves of round 1 with the box edges on faces (no sub-cell offset between the discrete
    initial data and the exact profile).  Round 3 (gen_periodic3): the same with PERIODIC_MIX3; slow: gen_periodic."""
    out = gen_periodic(rng, N, mix, slow)
    if out is None:
        return None
    rho, u, p, cfl, prob = out
    pp = prob[:X.NPP].copy()
    o = 6 + 2 * X.KMAX
    moved = False
    for j in range(X.NBOX):
        l, w, c = pp[o + 3 * j:o + 3 * j + 3]
        if c != 0.0:
            pp[o + 3 * j] = np.round(l * N) / N
            pp[o + 3 * j + 1] = max(1.0, np.round(w * N)) / N
            moved = True
    if moved:
        Fmin, Fmax = X.shape_range(pp)
        if not Fmax - Fmin > 1e-6:
            return None
        pp[4], pp[5] = Fmin, Fmax
        rho = X.profile_np(_cells(N), pp)
        D = (pp[1] - pp[0], prob[X.NPP + 1], prob[X.NPP + 2])
        prob = np.concatenate([pp, D])
    return rho, u, p, cfl, prob


RIEMANN_MIX2 = (("tube", "general", "collide", "expand", "contact"), (0.3, 0.2, 0.2, 0.15, 0.15))
# round 3: a tenth of the Riemann problems are stagnation problems: equal and opposite streams (half of them with equal
# states, half with densities within a factor 1.26), whose collision point, and its start-up error, stays (nearly) at
# rest. The
# random collisions of round 2 are asymmetric (moving contact), and round 2's loss gives no reward there for
# dissipation behind the shocks; on stagnation problems it does (learned/ROUND3.md)
RIEMANN_MIX3 = (("tube", "general", "collide", "expand", "contact", "stagnation"),
                (0.27, 0.18, 0.18, 0.135, 0.135, 0.1))
# round 4, the long bucket (BUCKETS4): collisions of every asymmetry. nearstag lies between stagnation and collide:
# opposite streams whose speeds, densities and pressures differ by up to a factor 2, so that the plateau behind the
# shocks moves at 0 to ~0.4 of the faster stream (with two strong shocks u* = (sqrt(rL) uL + sqrt(rR) uR) / (sqrt(rL) +
# sqrt(rR))); general states and tubes keep the long horizon from being a collision-only objective
LONG_MIX = (("stagnation", "nearstag", "collide", "general", "tube"), (0.3, 0.3, 0.2, 0.1, 0.1))


def gen_riemann2(rng, N, S, mix=RIEMANN_MIX2, slow=0.0):
    """Round 2: stronger Riemann problems on [0, 1] (transmissive), the jump on a face.  Families: shock tubes with
    pressure ratios up to 1e6, general states, collisions (each side up to 10 times the mean sound speed), expansions
    drawn up to 98 % of the vacuum limit, contacts (density jumps up to 1e4); draws with a star pressure below 1e-6 of
    the initial pressure or a star density below 1e-4 of the initial density are rejected, so the pools of run r2b
    reach 87 % of the vacuum limit (learned/ROUND2.md). Their initial density ratios reach 5.9e3 (the contacts; 825
    otherwise), and with the star states the solutions span density ratios up to ~2e6; cfl down to 0.1."""
    fam = rng.choice(list(mix[0]), p=list(mix[1]))
    rL, rR = 10 ** rng.uniform(-1.5, 1.5, size=2)
    pL, pR = 10 ** rng.uniform(-2, 2, size=2)
    if fam == "tube":
        hi = 10 ** rng.uniform(-1, 5)
        pL, pR = (hi, hi * 10 ** -rng.uniform(0, 6)) if rng.uniform() < 0.5 else (hi * 10 ** -rng.uniform(0, 6), hi)
    if fam == "stagnation":
        pR = pL
        rR = rL if rng.uniform() < 0.5 else rL * 10 ** rng.uniform(-0.1, 0.1)
    if fam == "nearstag":   # (round 4, LONG_MIX; the families above draw as before)
        pR = pL * 10 ** rng.uniform(-0.3, 0.3)
        rR = rL * 10 ** rng.uniform(-0.3, 0.3)
    am = 0.5 * (np.sqrt(G * pL / rL) + np.sqrt(G * pR / rR))
    uL = uR = 0.0
    if fam == "stagnation":
        uL = am * 10 ** rng.uniform(-0.5, 1.0)
        uR = -uL
    elif fam == "nearstag":
        uL = am * 10 ** rng.uniform(-0.5, 1.0)
        uR = -uL * 10 ** rng.uniform(-0.3, 0.3)
    elif fam == "general":
        uL, uR = am * rng.uniform(-2.0, 2.0, size=2)
    elif fam == "collide":
        uL, uR = am * 10 ** rng.uniform(-0.7, 1.0), -am * 10 ** rng.uniform(-0.7, 1.0)
    elif fam == "expand":
        lim = 2.0 * (np.sqrt(G * pL / rL) + np.sqrt(G * pR / rR)) / (G - 1.0)
        tot = lim * rng.uniform(0.05, 0.98)
        w = rng.uniform(0.2, 0.8)
        uL, uR = -w * tot, (1 - w) * tot
    elif fam == "contact":
        rL, rR = 10 ** rng.uniform(-3, 1, size=2)
        pL = pR = 10 ** rng.uniform(-1, 5)
        uL = uR = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 2.0)
    L, R = (rL, uL, pL), (rR, uR, pR)
    if X.vacuum(L, R):
        return None
    ps, us = X.star_state(L, R)
    s_min, s_max, umax = X.wave_extent(L, R, ps, us)
    if ps < 1e-6 * min(pL, pR) or umax < 1e-8:
        return None
    rsL = rL * ((ps / pL + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pL + 1) if ps > pL else (ps / pL) ** (1 / G))
    rsR = rR * ((ps / pR + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pR + 1) if ps > pR else (ps / pR) ** (1 / G))
    if min(rsL, rsR) < 1e-4 * min(rL, rR):
        return None
    ds = s_max - s_min
    cfl_max = 0.95 if ds <= 0 else min(0.95, 0.8 * N * umax / (S * ds))
    if fam == "contact":
        cfl_max = min(cfl_max, 0.8 * N / S)
    if cfl_max < 0.1:
        return None
    lo = 0.1 if (cfl_max < 0.25 or rng.uniform() < 0.2) else 0.25
    cfl = rng.uniform(lo, cfl_max)
    if slow > 0.0 and rng.uniform() < slow:   # (round 4; slow = 0 makes no draw: the problems of rounds 2 and 3)
        cfl = _slow_cfl(rng, cfl_max)
    t_est = S * cfl / (N * umax)
    x0 = float(np.clip(0.5 - 0.5 * (s_min + s_max) * t_est, 0.1, 0.9)) + rng.uniform(-0.02, 0.02)
    x0 = float(np.round(x0 * N)) / N                    # the jump on a face
    if x0 + s_min * t_est < 0.05 or x0 + s_max * t_est > 0.95:
        return None
    x = _cells(N)
    left = x < x0
    rho, u, p = np.where(left, rL, rR), np.where(left, uL, uR), np.where(left, pL, pR)
    rv, uv, pv = [rL, rR, rsL, rsR], [uL, uR, us], [pL, pR, ps]
    D = [max(max(v) - min(v), 1e-3 * max(abs(a) for a in v), 1e-12) for v in (rv, uv, pv)]
    return rho, u, p, cfl, np.concatenate([X.pack_rp(L, R, ps, us, x0), [s_min, s_max], D])


def gen_periodic3(rng, N, slow=0.0):
    return gen_periodic2(rng, N, PERIODIC_MIX3, slow)


def gen_riemann3(rng, N, S, slow=0.0):
    return gen_riemann2(rng, N, S, RIEMANN_MIX3, slow)


def gen_long(rng, N, S, slow=0.0):
    """The long bucket of round 4 (BUCKETS4): LONG_MIX."""
    return gen_riemann2(rng, N, S, LONG_MIX, slow)


GENERATORS = {1: (gen_periodic, gen_riemann), 2: (gen_periodic2, gen_riemann2), 3: (gen_periodic3, gen_riemann3),
              4: (gen_periodic3, gen_riemann3),   # round 4: round 3's families in the four buckets it shares with
              5: (gen_periodic3, gen_riemann3),   # it, and slow problems in every bucket (make_pool's slow); rounds
              6: (gen_periodic3, gen_riemann3),   # 5 to 8: round 4's data
              7: (gen_periodic3, gen_riemann3),
              8: (gen_periodic3, gen_riemann3)}


def make_pool(bucket, n, seed, rnd=1, periodic=None, riemann=None, slow=0.0):
    """periodic, riemann: the round (2 or 3) of the periodic / Riemann generator when it differs from rnd
    (ablations). A long bucket (name long...) draws from gen_long. slow (rounds 3 and 4 generators): the probability
    of a slow problem (SLOW_CFL)."""
    rng = np.random.default_rng(seed)
    rows, probs, cfls = [], [], []
    gp, gr = GENERATORS[rnd]
    if periodic is not None:
        gp = GENERATORS[periodic][0]
    if riemann is not None:
        gr = GENERATORS[riemann][1]
    if bucket.name.startswith("long"):
        gr = gen_long
    if slow > 0.0:
        if gp is not gen_periodic3 or gr not in (gen_riemann3, gen_long):
            raise ValueError("slow problems need the generators of round 3 or 4")
        gp0, gr0 = gp, gr
        gp, gr = (lambda rng, N: gp0(rng, N, slow)), (lambda rng, N, S: gr0(rng, N, S, slow))
    while len(rows) < n:
        out = gp(rng, bucket.N) if bucket.kind == "periodic" else gr(rng, bucket.N, bucket.S)
        if out is None:
            continue
        rho, u, p, cfl, prob = out
        q = rho * u
        E = p / (G - 1.0) + 0.5 * rho * u * u
        rows.append(np.stack([rho, q, E, p]))
        probs.append(prob)
        cfls.append(cfl)
    return dict(state=np.array(rows), prob=np.array(probs), cfl=np.array(cfls))


# ------------------------------------------------------------------------------------------------------------
# rollout with window losses (jax)
# ------------------------------------------------------------------------------------------------------------
def _exact(bucket, prob, t, x):
    if bucket.kind == "riemann":
        rp = prob[:len(X.RP_FIELDS)]
        return X.riemann_sample((x - rp[8]) / t, rp)
    pp = prob[:X.NPP]
    re = X.profile(jnp.mod(x - pp[2] * t, 1.0)[None, :], pp[None, :])[0]
    return re, pp[2], pp[3]


def _error(bucket, S, t, prob, x, rho_weighted=False):
    """Round 1: mean|rho - rho_ex| / D_rho + 0.5 (mean|u - u_ex| / D_u + mean|p - p_ex| / D_p).  Round 2
    (rho_weighted): the velocity error weighted by rho_ex / mean(rho_ex), so that near-vacuum cells, where the velocity
    carries neither mass nor momentum, do not dominate it."""
    re, ue, pe = _exact(bucket, prob, t, x)
    rho, u, p = T.primitives(S)
    Dr, Du, Dp = prob[-3], prob[-2], prob[-1]
    eu = jnp.abs(u - ue)
    if rho_weighted:
        eu = eu * (re / jnp.mean(re))
    return (jnp.mean(jnp.abs(rho - re)) / Dr
            + 0.5 * (jnp.mean(eu) / Du + jnp.mean(jnp.abs(p - pe)) / Dp))


def _valid(bucket, prob, t):
    if bucket.kind != "riemann":
        return jnp.bool_(True)
    x0, s_min, s_max = prob[8], prob[len(X.RP_FIELDS)], prob[len(X.RP_FIELDS) + 1]
    return (x0 + s_min * t >= 0.02) & (x0 + s_max * t <= 0.98)


def rollout_errors(params, state, cfl, prob, bucket, opts, remat=True, rho_weighted=False):
    """Window-end errors (n_seg,), window-end times (n_seg,) and validity of one problem."""
    grid = bucket.grid
    N = bucket.N
    x = (jnp.arange(N, dtype=jnp.float64) + 0.5) / N
    consts = T.Consts(jnp.float64(1.0), jnp.float64(1.0 / N), jnp.float64(1e30), cfl)
    S0 = T.State(state[0], state[1], state[2], state[3])
    dv = (opts.a_const, opts.s2_const)   # (as twin.step: the level of dose=const, the constant s2 of the non-net doses)

    def core(S, dt, k, params):
        return T._step(S, dt, consts, params, dv, k, grid, opts, None)[0]

    if remat:
        core = jax.checkpoint(core)

    def inner(c, _):
        S, t, k = c
        dt = lax.stop_gradient(T._dt_cfl(S, consts, k, opts, grid))
        return (core(S, dt, k, params), t + dt, k + 1), None

    def seg(c, _):
        S, t, k = c
        S = jax.tree_util.tree_map(lax.stop_gradient, S)      # truncated backpropagation
        (S, t, k), _ = lax.scan(inner, (S, t, k), None, length=bucket.K)
        return (S, t, k), (_error(bucket, S, t, prob, x, rho_weighted), t)

    (S, t, k), (es, ts) = lax.scan(seg, (S0, jnp.float64(0.0), jnp.int64(0)), None, length=bucket.n_seg)
    return es, ts, _valid(bucket, prob, t)


def _mesh(n_dev):
    return Mesh(np.array(jax.devices()[:n_dev]), ("b",))


def make_forward(bucket, opts, n_dev, rho_weighted=False):
    """jit: (params, state, cfl, prob) batched -> (es, ts, valid) per problem (no gradient)."""
    f = jax.vmap(lambda p, s, c, q: rollout_errors(p, s, c, q, bucket, opts, remat=False, rho_weighted=rho_weighted),
                 in_axes=(None, 0, 0, 0))
    g = jax.shard_map(f, mesh=_mesh(n_dev), in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b")),
                      out_specs=(Pspec("b"), Pspec("b"), Pspec("b")), check_vma=False)
    return jax.jit(g)


def make_train_step(bucket, n_dev):
    """jit: (params, state, cfl, prob, es_base) -> (sum of valid losses, number valid, gradient of the sum, losses,
    valid, es); the loss of a problem is sum(es) / sum(es_base); the gradient is summed over the devices inside the
    shard_map."""
    def local(params, state, cfl, prob, es_lw):
        def lsum(params):
            es, ts, valid = jax.vmap(lambda s, c, q: rollout_errors(params, s, c, q, bucket, OPTS_NET))(state, cfl, prob)
            L = jnp.sum(es, axis=1) / jnp.sum(es_lw, axis=1)
            ok = valid & jnp.isfinite(L)
            return jnp.sum(jnp.where(ok, L, 0.0)), (L, ok, es)
        (s, (L, ok, es)), g = jax.value_and_grad(lsum, has_aux=True)(params)
        return (lax.psum(s, "b"), lax.psum(jnp.sum(ok), "b"), jax.tree_util.tree_map(lambda a: lax.psum(a, "b"), g),
                L, ok, es)
    sm = jax.shard_map(local, mesh=_mesh(n_dev),
                       in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b"), Pspec("b")),
                       out_specs=(Pspec(), Pspec(), Pspec(), Pspec("b"), Pspec("b"), Pspec("b")), check_vma=False)
    return jax.jit(sm)


def make_train_step2(bucket, n_dev, opts):
    """Round 2, jit: (params, state, cfl, prob, es_base, cap) -> (sum of valid losses, number valid, sum of the
    per-problem gradients each clipped to the global norm cap, losses, valid, es, per-problem gradient norms)."""
    def local(params, state, cfl, prob, es_base, cap):
        def one(s, c, q, eb):
            def loss(params):
                es, ts, valid = rollout_errors(params, s, c, q, bucket, opts, rho_weighted=True)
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
    sm = jax.shard_map(local, mesh=_mesh(n_dev),
                       in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b"), Pspec("b"), Pspec()),
                       out_specs=(Pspec(), Pspec(), Pspec(), Pspec("b"), Pspec("b"), Pspec("b"), Pspec("b")),
                       check_vma=False)
    return jax.jit(sm)


# ------------------------------------------------------------------------------------------------------------
# round 2: model-selection sets (problems run to their final time with the twin's run(); score: geometric mean over the
# set of L1(rho) / L1(rho) of S2MAX)
# ------------------------------------------------------------------------------------------------------------
# SELECTION_SUITE (--sel-set suite; the set of run r2b) is not held out: 11 of its 13 problems are initial-value problems
# of the evaluation suite of evaluate.py (sod, lax, toro3, toro4, toromod = MovingSod, dblrare, rptworare, contact,
# contact1e5, and smooth at cfl 0.95 and 0.4), and 9 of its runs are evaluation runs done by the twin: the two smooth
# runs at N = 200 are suite runs, the seven Riemann runs at N = 200 and cfl 0.4 are runs of the N sweep. The other two
# are rp at u = -+3: an expansion to 80 % of the vacuum limit and a collision.
SELECTION_SUITE = (("sod", "sod", {}), ("lax", "lax", {}), ("toro3", "toro3", {}), ("toro4", "toro4", {}),
                   ("toromod", "toromod", {}), ("dblrare", "dblrare", {}), ("rptworare", "rptworare", {}),
                   ("contact", "contact", {}), ("contact1e5", "contact1e5", {}), ("smooth", "smooth", {}),
                   ("smooth_cfl0.4", "smooth", {"cfl": 0.4}),
                   ("rp_uL-3", "rp", dict(rL=1, uL=-3, pL=0.4, rR=1, uR=3, pR=0.4, T=0.11)),
                   ("rp_uL3", "rp", dict(rL=1, uL=3, pL=0.1, rR=1, uR=-3, pR=0.1, T=0.12)))
# SELECTION_DISJOINT (--sel-set disjoint, the default) shares no initial-value problem with the evaluation suite (nor with
# its N and cfl sweeps) or with SELECTION_SUITE, and covers the same kinds of problem: shock tubes with pressure ratios
# 10, 100 and 1e4, a general rp, a transonic rarefaction (sonic point inside the left fan), an asymmetric shock
# collision and a strong one, a moderate expansion and one to 76 % of the vacuum limit (p* = 1.7e-5), a moving contact
# and a low-Mach contact (p = 1e4, M = 0.006), and two smooth entropy waves (the test 'wave', exact: advection), one at
# cfl 0.9 moving left and one at M = 0.05. End times of the Riemann problems: 0.76-0.80 of the time at which the first
# wave reaches 0.05 from a boundary; the contacts end at T = 0.5 and 0.8, on a face. x0 on a face at N = 200.
SELECTION_DISJOINT = (
    ("tube_p10", "rp", dict(rL=1, uL=0, pL=2, rR=0.25, uR=0, pR=0.2, x0=0.5, T=0.18)),
    ("tube_p100", "rp", dict(rL=2, uL=0, pL=50, rR=1, uR=0, pR=0.5, x0=0.4, T=0.045)),
    ("tube_p1e4", "rp", dict(rL=1, uL=0, pL=1e3, rR=0.5, uR=0, pR=0.1, x0=0.4, T=0.0075)),
    ("general", "rp", dict(rL=0.8, uL=0.5, pL=1.5, rR=0.4, uR=-0.3, pR=0.3, x0=0.5, T=0.22)),
    ("transonic", "rp", dict(rL=1.5, uL=0.5, pL=2, rR=0.3, uR=0.1, pR=0.1, x0=0.3, T=0.22)),
    ("collide", "rp", dict(rL=1, uL=1.2, pL=1, rR=0.6, uR=-0.8, pR=0.6, x0=0.5, T=0.26)),
    ("collide_strong", "rp", dict(rL=1, uL=4, pL=0.5, rR=2, uR=-1, pR=1, x0=0.5, T=0.21)),
    ("expand", "rp", dict(rL=1, uL=-0.8, pL=1, rR=0.5, uR=0.6, pR=0.6, x0=0.5, T=0.18)),
    ("expand_vac76", "rp", dict(rL=1, uL=-3.5, pL=0.6, rR=0.5, uR=3.5, pR=0.3, x0=0.5, T=0.08)),
    ("contact_moving", "rp", dict(rL=1, uL=-0.6, pL=3, rR=0.2, uR=-0.6, pR=3, x0=0.7, T=0.5)),
    ("contact_lowmach", "rp", dict(rL=0.5, uL=0.5, pL=1e4, rR=2, uR=0.5, pR=1e4, x0=0.3, T=0.8)),
    ("wave_k3", "wave", dict(var="rho", k=3, amp=0.4, u0=-0.7, T=1.0, cfl=0.9)),
    ("wave_M0.05", "wave", dict(var="rho", k=1, amp=0.3, u0=1.0, M=0.05, T=1.0, cfl=0.5)))
# SELECTION_DISJOINT4 (--sel-set disjoint4, round 4): SELECTION_DISJOINT and two stagnation problems, equal and
# opposite streams at Mach 1.27 (u* = 0) and at Mach 4.0 / 4.4 with a density ratio 1.2 (u* = -0.14). The suite's
# CollidingStreams is of this family (Mach 5.35, other states). End times: 0.78 of the time at which the first shock
# reaches 0.05 from a boundary.
SELECTION_DISJOINT4 = SELECTION_DISJOINT + (
    ("stagnation", "rp", dict(rL=1, uL=1.5, pL=1, rR=1, uR=-1.5, pR=1, x0=0.5, T=0.40)),
    ("stagnation_strong", "rp", dict(rL=0.5, uL=3, pL=0.2, rR=0.6, uR=-3, pR=0.2, x0=0.5, T=0.39)))
# SELECTION_DISJOINT4S (--sel-set disjoint4s, the round-4 default): SELECTION_DISJOINT4 and two slow problems (SLOW_CFL
# above), which run r4c, selected on disjoint4, failed unseen: a contact (density ratio 3.75) advected over 12 cells at
# cfl 0.06 (200 steps), and a shock tube of pressure ratio 1e3 at cfl 0.1 (about 320 steps; end time as for the other
# tubes). Neither is an initial-value problem of the evaluation suite. The first 15 ratios are those of disjoint4.
SELECTION_DISJOINT4S = SELECTION_DISJOINT4 + (
    ("contact_slow", "rp", dict(rL=1.5, uL=0.8, pL=2, rR=0.4, uR=0.8, pR=2, x0=0.4, T=0.075, cfl=0.06)),
    ("tube_slow", "rp", dict(rL=1, uL=0, pL=100, rR=1, uR=0, pR=0.1, x0=0.45, T=0.026, cfl=0.1)))
SELECTION_SETS = {"disjoint": SELECTION_DISJOINT, "suite": SELECTION_SUITE, "disjoint4": SELECTION_DISJOINT4,
                  "disjoint4s": SELECTION_DISJOINT4S}
SELECTION_ALT = {"disjoint": "suite", "suite": "disjoint", "disjoint4": "disjoint",
                 "disjoint4s": "disjoint"}   # the set scored by --sel-alt
_SUITE_RP = {"sod": ((1, 0, 1), (0.125, 0, 0.1), 0.5), "lax": ((0.445, 0.698, 3.528), (0.5, 0, 0.571), 0.5),
             "toro3": ((1, 0, 1000), (1, 0, 0.01), 0.5), "toro4": ((1, 0, 0.01), (1, 0, 100), 0.5),
             "toromod": ((1, 0.75, 1), (0.125, 0, 0.1), 0.3), "dblrare": ((1, -2, 0.4), (1, 2, 0.4), 0.5),
             "rptworare": ((1, -1, 0.4), (1, 1, 0.4), 0.5), "contact": ((1, 1, 1), (0.1, 1, 1), 0.5),
             "contact1e5": ((1, 1, 1e5), (0.1, 1, 1e5), 0.5)}


def selection_problems(N, which="disjoint"):
    """(label, initial state, setup, exact density at the final time) of a selection set (SELECTION_SETS) at
    resolution N."""
    out = []
    for label, name, ov in SELECTION_SETS[which]:
        st, setup = T.init_test(name, N, **ov)
        T_end = float(setup.consts.T)
        if name == "smooth":
            x = -1.0 + (np.arange(N) + 0.5) * 2.0 / N
            re = 2.0 + np.sin(np.pi * (x - T_end)) ** 4
        elif name == "wave":     # entropy wave: rho advected with u0 (u and p constant)
            assert ov.get("var", "rho") == "rho"
            x = (np.arange(N) + 0.5) / N
            re = 1.0 + ov["amp"] * np.cos(2.0 * np.pi * ov["k"] * (x - ov.get("u0", 1.0) * T_end))
        else:
            if name == "rp":
                L, R, x0 = (ov["rL"], ov["uL"], ov["pL"]), (ov["rR"], ov["uR"], ov["pR"]), ov.get("x0", 0.5)
            else:
                L, R, x0 = _SUITE_RP[name]
            x = (np.arange(N) + 0.5) / N
            ps, us = X.star_state(L, R)
            re = X.riemann_sample_np((x - x0) / T_end, X.pack_rp(L, R, ps, us, x0))[0]
        out.append((label, st, setup, np.asarray(re)))
    return out


def selection_errors(probs, opts, params=None):
    """L1(rho) of every selection problem (inf for a non-finite run)."""
    errs = []
    for label, st, setup, re in probs:
        S, steps, info = T.run(st, setup, opts, params=params)
        rho = np.asarray(S.rho)
        errs.append(float(np.mean(np.abs(rho - re))) if np.all(np.isfinite(rho)) else float("inf"))
    return np.array(errs)


def _chunks(n, chunk, n_dev):
    """(rows, indices) of a pool of n problems in chunks of at most `chunk` rows, each padded with its last row to a
    multiple of the devices, over which shard_map splits it (the problems are independent; the padding is dropped)."""
    for i in range(0, n, chunk):
        k = min(chunk, n - i)
        yield k, np.minimum(np.arange(i, i + k + (-k) % n_dev), i + k - 1)


def lw_baseline(bucket, pool, n_dev, chunk=64, opts=OPTS_LW, key="es_lw", rho_weighted=False):
    """Window-end errors of a baseline dose for every problem of the pool (key 'es_lw': LW-FCT); problems whose
    baseline run is invalid or not finite are dropped."""
    if not len(pool["cfl"]):   # (every problem dropped by an earlier pass)
        return {**pool, key: np.zeros((0, bucket.n_seg))}, 0
    fwd = make_forward(bucket, opts, n_dev, rho_weighted)
    es, valid = [], []
    for k, ix in _chunks(len(pool["cfl"]), chunk, n_dev):
        e, t, v = fwd(None, jnp.asarray(pool["state"][ix]), jnp.asarray(pool["cfl"][ix]), jnp.asarray(pool["prob"][ix]))
        es.append(np.asarray(e)[:k])
        valid.append(np.asarray(v)[:k])
    es, valid = np.concatenate(es), np.concatenate(valid)
    keep = valid & np.all(np.isfinite(es), axis=1) & (es.sum(1) > 1e-10)
    return {k: v[keep] for k, v in pool.items()} | {key: es[keep]}, int((~keep).sum())


def evaluate(fwd, params, pool, n_dev, chunk=64, key="es_lw"):
    """Mean and geometric mean of sum(es) / sum(pool[key]) over the valid problems, and the number of invalid ones."""
    L, V = [], []
    for k, ix in _chunks(len(pool["cfl"]), chunk, n_dev):
        e, t, v = fwd(params, jnp.asarray(pool["state"][ix]), jnp.asarray(pool["cfl"][ix]),
                      jnp.asarray(pool["prob"][ix]))
        L.append(np.asarray(e)[:k].sum(1) / pool[key][ix[:k]].sum(1))
        V.append(np.asarray(v)[:k])
    L, V = np.concatenate(L), np.concatenate(V)
    ok = V & np.isfinite(L)
    return float(L[ok].mean()), float(np.exp(np.log(L[ok]).mean())), int((~ok).sum())


# ------------------------------------------------------------------------------------------------------------
# Adam
# ------------------------------------------------------------------------------------------------------------
def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return dict(m=z, v=z, t=0)


def adam_update(params, grads, st, lr, b1=0.9, b2=0.999, eps=1e-8, scale=None):
    """One Adam step. scale (a tree like params, or None): each parameter's step is multiplied by its entry; Adam's
    step does not depend on the size of a parameter's gradient, so with a weight w = scale w' this is Adam on w' (up
    to eps), i.e. on a network whose input is multiplied by scale (--in-scale)."""
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st["v"], grads)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    if scale is None:
        params = jax.tree_util.tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    else:
        params = jax.tree_util.tree_map(lambda p, m, v, sc: p - lr * sc * (m / c1) / (jnp.sqrt(v / c2) + eps),
                                        params, m, v, scale)
    return params, dict(m=m, v=v, t=t)


def first_layer_scale(in_scale, in_spread, n_hidden, seed):
    """--in-scale, --in-spread: the factors of the first-layer weights, one per (input, hidden unit):
    in_scale[i] 10^(in_spread[i] u), u uniform in [-1/2, 1/2] per entry (a stream of its own, from the seed)."""
    u = np.random.default_rng([seed, 78]).uniform(-0.5, 0.5, size=(len(in_scale), n_hidden))
    return np.asarray(in_scale)[:, None] * 10.0 ** (np.asarray(in_spread)[:, None] * u)


def lr_at(it, iters, lr, warm=30, final=0.05):
    if it < warm:
        return lr * (0.1 + 0.9 * it / warm)
    s = (it - warm) / max(1, iters - warm)
    return lr * (final + (1 - final) * 0.5 * (1 + np.cos(np.pi * s)))


def to_numpy(params):
    return [(np.asarray(W), np.asarray(b)) for W, b in params]


OUTPUTS = ("config.json", "log.jsonl", "log.jsonl.tmp", "best.txt", "last.txt", "pools.npz", "resume.pkl",
           "resume.pkl.tmp")   # a run's files in --out, with ckpt/itNNNNN.txt


def code_fingerprint():
    """sha256 of the training code (this file, the twin and the modules it uses) and of the jax, jaxlib and numpy
    versions: recorded in resume.pkl and compared on --resume, which is bit for bit only with the same code."""
    import hashlib
    import jaxlib
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("train.py", "twin.py", "exact.py", "netio.py", "bands_jax.py"):
        with open(os.path.join(here, name), "rb") as f:
            h.update(name.encode() + b"\0" + f.read())
    h.update(f"jax {jax.__version__} jaxlib {jaxlib.__version__} numpy {np.__version__}".encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pool", type=int, default=2048)
    ap.add_argument("--val", type=int, default=128)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, choices=(1, 2, 3, 4, 5, 6, 7, 8), default=3,
                    help="8: round 7 with the dose from the first step (--sdose 1) and the one-step control under "
                         "the closed gate (--gate-opt 1, --opt-win 8); "
                         "7: round 6 with the gate on the window mean of x8 (--gate8win 8); "
                         "6: round 5 with the front features x10, x11 (the 12-32-32-2 network); 5: round 4 with the "
                         "monotonicity feature x9 (the 10-32-32-2 network); 4: round 3 with the resolution feature "
                         "x8, the level as a dissipation floor (map4), the "
                         "gate on the deviation from the corner, the relaxed FCT bounds, a long-horizon bucket of "
                         "collisions and early clipping; 3: round 2 with clamp_grad=pass, the "
                         "periodic mix with 1-3 low modes and the Riemann mix with stagnation problems; 2: round-2 "
                         "host, map2, round-2 data and loss, selection set; 1: reproduces round 1")
    ap.add_argument("--clamp-grad", choices=("exact", "pass"), default=None,
                    help="rounds 2-8: gradient of the map2 clamps (twin Opts.clamp_grad; default pass from round 3 on, "
                         "exact in round 2)")
    ap.add_argument("--periodic", type=int, choices=(2, 3), default=None,
                    help="rounds 2-8: the periodic data of round 2 or 3 (default: the round's own; round 4 uses 3's)")
    ap.add_argument("--riemann", type=int, choices=(2, 3), default=None,
                    help="rounds 2-8: the Riemann data of round 2 or 3 (round 3 adds stagnation problems; round 4 "
                         "uses 3's)")
    ap.add_argument("--slow", type=float, default=None,
                    help="rounds 3-8: the probability that a problem of any bucket draws its cfl log-uniformly from "
                         "[0.02, 0.3] (SLOW_CFL) instead of its family's range (default 0.25 in round 4, 0 before; "
                         "0 is the data of run r4c)")
    ap.add_argument("--features", type=int, choices=(8, 9, 10, 12), default=None,
                    help="rounds 2-8: the network's inputs: 8 (x0..x7), 9 with the resolution feature x8, 10 with "
                         "the monotonicity feature x9 as well, or 12 with the front features x10 and x11 too "
                         "(default 12 in round 6, 10 in round 5, 9 in round 4, 8 before)")
    ap.add_argument("--level-map", type=int, choices=(2, 3, 4), default=None,
                    help="rounds 2-8: the level mapping: 2 (map2: the host level at a = 0), 3 (map3: linear over the "
                         "whole band, live at stagnation) or 4 (map4: a floor on the dissipation, on an exponential "
                         "scale; default in round 4)")
    ap.add_argument("--gate8", type=float, default=None,
                    help="rounds 2-8, with --features 9, 10 or 12: the deviation of the network outputs from the "
                         "corner is scaled by min(1, x8 / this) (twin Opts.gate8; 0: no gate; default 0.4 with map4 "
                         "from round 4 on, 0 otherwise)")
    ap.add_argument("--gate8win", type=int, default=None,
                    help="with a gate (--gate8 > 0): the gate reads the mean of x8 over the faces within this many "
                         "faces of the face (twin Opts.gate8win, SPEC section 19; default 8 in round 7, 0 before: "
                         "x8 of the face itself, the gate of round 4)")
    ap.add_argument("--gate8lo", type=float, default=None,
                    help="with a gate (--gate8 > 0): its dead zone, the scale is clamp((x8 - this) / (gate8 - this), "
                         "0, 1), so that the dose is S2MAX up to x8 = this (twin Opts.gate8lo, SPEC section 19; "
                         "default 0: no dead zone)")
    ap.add_argument("--sdose", type=int, choices=(0, 1), default=None,
                    help="rounds 2-8: 1: the dose of the operator from the first step on, for every method of the "
                         "run: the network, the loss normalisation, LW-FCT and the selection baselines (twin "
                         "Opts.startup_dose, SPEC section 20; default 1 in round 8); 0: the host's dose in the "
                         "first `startup` steps (the default before round 8)")
    ap.add_argument("--gate-opt", type=int, choices=(0, 1), default=None,
                    help="with a gate (--gate8 > 0): 1: under the closed gate the dispersion coefficient is the "
                         "one-step control v1(x0, Rw) (1 - x0^2) in place of the corner's (twin Opts.gate_opt, SPEC "
                         "section 20; default 1 in round 8, 0 before)")
    ap.add_argument("--opt-win", type=int, default=None,
                    help="with --gate-opt 1 or --baseline s2opt: the window of the resolution Rw of the one-step "
                         "control, in faces (twin Opts.opt_win, SPEC section 20; default 8)")
    ap.add_argument("--floor-nu", type=int, choices=(0, 1), default=None,
                    help="with --level-map 4: 1 (the round-4 default): the floor in units of the step's largest face "
                         "Courant number, mu >= numax MU4(a) (twin Opts.floor_nu, SPEC section 16); 0: the floor "
                         "per step, mu >= MU4(a) (runs r4c and r4d)")
    ap.add_argument("--floor-w", type=int, default=None,
                    help="with --floor-nu 1: the window of the floor's unit in faces (twin Opts.floor_w; default in "
                         "round 4: 4, and 8 with --floor-du 0); 0: all faces (run r4e)")
    ap.add_argument("--floor-du", type=int, choices=(0, 1), default=None,
                    help="with --floor-nu 1: 1 (the round-4 default): the unit of the floor is the velocity range of "
                         "the window, lam (max u - min u) (twin Opts.floor_du, SPEC section 16); 0: its largest face "
                         "Courant number (runs r4e and r4f)")
    ap.add_argument("--no-clip-early", action="store_true", help="round 4: without --clip-early, its default there")
    ap.add_argument("--in-scale", default=None,
                    help="rounds 2-8: scales of the network inputs, one per feature, comma separated (e.g. "
                         "10,200,200,200,4,4,4,4,6 for x0..x8). The initial first-layer weights of input i are "
                         "multiplied by its scale and their Adam steps too, which is training on the inputs "
                         "scale_i x_i with the weights file holding the plain network (first_layer_scale). Without "
                         "it (runs up to r4c) the weights of every input start at about 0.18 and move by the learning "
                         "rate, so jump features of 1e-3..1e-2 (x1, x2, x3) reach the hidden layer as 1e-3")
    ap.add_argument("--in-spread", default=None,
                    help="with --in-scale: per feature, the decades over which the scale varies from hidden unit to "
                         "hidden unit (log-uniform about the feature's scale, drawn from the seed; default 0 for "
                         "every feature), for features with a wide range of magnitudes")
    ap.add_argument("--hidden-bias", type=float, default=0.0,
                    help="rounds 2-8: the initial biases of the hidden layers are uniform in [-this, this] (drawn "
                         "from the seed; default 0, the biases of netio.init_lw), so that the hidden units switch at "
                         "different input values from the start")
    ap.add_argument("--feat-grad", choices=("exact", "frozen"), default="exact",
                    help="rounds 2-8: twin Opts.feat_grad: 'frozen' takes no derivative through the network inputs "
                         "(the loss gradient is then the effect of each step's dose with the later doses held "
                         "fixed); with scaled inputs the derivative through the smoothness and jump features is what "
                         "explodes")
    ap.add_argument("--init-from", default=None,
                    help="start from these weights (netio format, read as host1d/ldo_net.hpp reads it, the sizes "
                         "of netio.SIZES; not a file this run or a --resume of it overwrites or deletes in --out, nor "
                         "one linked to such a file) instead of netio.init_lw; "
                         "with --init-s2-corner the s2 channel's output weights and bias are set to 0, i.e. s2 = s2_c "
                         "under map2 (rounds 2-8; e.g. round 1's R2: its level channel, which adds dissipation behind "
                         "strong shocks, with the corner). --init-bias, --init-bias-s2 and --init-gain do not apply "
                         "(refused; config.json records them as null)")
    ap.add_argument("--init-s2-corner", action="store_true", help="see --init-from (rounds 2-8)")
    ap.add_argument("--clip-early", action="store_true",
                    help="rounds 2-8: clip from the first iterations: per-problem clipping from iteration 1 (its cap "
                         "from the batch's own median there, then from >= 16 norms), global clipping from iteration 2, "
                         "with the clipped norms in the history (an outlier cannot raise the cap). Without it, as in "
                         "runs r2b-r3: per-problem clipping after 64 norms, global after 20, so an outlier gradient in "
                         "the first iterations reaches Adam unclipped (run r3w_poisoned: a batch gradient of 1.2e21 at "
                         "iteration 3 stopped its learning). On by default in round 4 (--no-clip-early)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run in --out from its last validation (resume.pkl), with the run's own "
                         "arguments except --overwrite (and XLA_FLAGS: the number of devices is part of the "
                         "configuration); bit for bit as without the interruption if the code is unchanged (the "
                         "environment variable TRAIN_STOP_AFTER=<it> stops a run after that validation, to test this)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the run in --out: its outputs (config.json, log.jsonl, best.txt, last.txt, pools.npz, "
                         "resume.pkl, ckpt/itNNNNN.txt) are deleted first, config.json last. Without it a fresh run "
                         "refuses a --out that holds a run's config.json")
    ap.add_argument("--init-bias", type=float, default=None,
                    help="output bias of the level channel (default: -4 in round 1 (a = tanh), -1 in rounds 2-8 "
                         "(a = z0))")
    ap.add_argument("--init-bias-s2", type=float, default=None, help="output bias of the s2 channel (default 0)")
    ap.add_argument("--init-gain", type=float, default=None,
                    help="scale of the initial output weights (default 0.05 in round 1; 0 in rounds 2-8: the initial "
                         "network outputs the corner at every face, so each step is S2MAX's to round-off)")
    ap.add_argument("--baseline", choices=sorted(BASELINES2), default=None,
                    help="normalisation of the loss: lw (LW-FCT), s2max (LW-FCT with s2 at the corner at every face), "
                         "front085 (rounds 2-8: s2f = 0.85 on the exact set) or s2opt (rounds 2-8: the one-step "
                         "control at every face, SPEC section 20); default lw in round 1, s2max from round 2 on")
    ap.add_argument("--buckets", default=None,
                    help="the buckets, comma separated (default: all of the round's; round 4 adds long200)")
    ap.add_argument("--sel-N", type=int, default=200, help="rounds 2-8: resolution of the selection set")
    ap.add_argument("--sel-set", choices=sorted(SELECTION_SETS), default=None,
                    help="rounds 2-8: the selection set that chooses best.txt: disjoint (no problem of the evaluation "
                         "suite; the default up to round 3), disjoint4 (disjoint and two stagnation problems; run "
                         "r4c), disjoint4s (disjoint4 and two slow problems; the default in round 4) or suite (run "
                         "r2b: suite problems, not held out)")
    ap.add_argument("--sel-alt", action="store_true",
                    help="rounds 2-8: also score every checkpoint on the other selection set (diagnostic, logged as "
                         "sel_alt)")
    ap.add_argument("--save-ckpts", action="store_true", help="save the weights at every validation (ckpt/itNNNNN.txt)")
    ap.add_argument("--fct-relax", type=float, default=None,
                    help="rounds 2-8: relax the FCT bounds at smooth extrema by this kappa (SPEC section 13; twin "
                         "Opts.fct_relax) for every method of the run: the network, the loss normalisation, LW-FCT and "
                         "the selection baselines (0: off, the runs of r2b-r3 and the default up to round 3; default "
                         "0.25 in round 4)")
    ap.add_argument("--fct-ratio", type=float, default=0.5,
                    help="with --fct-relax: the curvature ratio sigma of the relaxation (Opts.fct_relax_ratio)")
    args = ap.parse_args()
    rnd = args.round
    if rnd == 1 and (args.clamp_grad is not None or args.periodic is not None or args.riemann is not None
                     or args.features is not None or args.level_map is not None or args.gate8 is not None):
        ap.error("--clamp-grad, --periodic, --riemann, --features, --level-map and --gate8 apply to rounds 2 to 8")
    if args.clamp_grad is None:
        args.clamp_grad = "pass" if rnd >= 3 else "exact"
    if args.no_clip_early and (rnd < 4 or args.clip_early):
        ap.error("--no-clip-early turns off round 4's default --clip-early")
    if rnd >= 4 and not args.no_clip_early:
        args.clip_early = True
    if args.fct_relax is None:
        args.fct_relax = 0.25 if rnd >= 4 else 0.0
    if args.sel_set is None:
        args.sel_set = "disjoint4s" if rnd >= 4 else "disjoint"
    if args.slow is not None and (rnd < 3 or not (0.0 <= args.slow <= 1.0)):
        ap.error("--slow is a probability and applies to rounds 3 to 8")
    slow = args.slow if args.slow is not None else (0.25 if rnd >= 4 else 0.0)   # (not written back, as below)
    if slow > 0.0 and (args.periodic == 2 or args.riemann == 2):
        ap.error("slow problems need the round-3 generators: add --slow 0 to --periodic 2 or --riemann 2")
    # (not written back into args: the configurations of the runs before these options have no such keys)
    n_feat = args.features if args.features is not None else {4: 9, 5: 10, 6: 12, 7: 12, 8: 12}.get(rnd, 8)
    level_map = args.level_map if args.level_map is not None else (4 if rnd >= 4 else 2)
    gate8 = args.gate8 if args.gate8 is not None else (0.4 if (rnd >= 4 and level_map == 4 and n_feat >= 9) else 0.0)
    if args.floor_nu is not None and (rnd == 1 or (args.floor_nu and level_map != 4)):
        ap.error("--floor-nu scales the floor of --level-map 4 (rounds 2 to 8)")
    floor_nu = bool(args.floor_nu) if args.floor_nu is not None else (rnd >= 4 and level_map == 4)
    if args.floor_du and not floor_nu:
        ap.error("--floor-du is the unit of --floor-nu 1")
    floor_du = bool(args.floor_du) if args.floor_du is not None else (floor_nu and rnd >= 4)
    if args.floor_w is not None and (args.floor_w < 0 or (args.floor_w > 0 and not floor_nu)):
        ap.error("--floor-w is the window of --floor-nu 1, an integer >= 0")
    floor_w = args.floor_w if args.floor_w is not None else ((4 if floor_du else 8) if (floor_nu and rnd >= 4) else 0)
    if not (math.isfinite(gate8) and gate8 >= 0.0):
        ap.error("--gate8 must be finite and >= 0")
    if gate8 > 0.0 and n_feat < 9:
        ap.error("--gate8 needs --features 9, 10 or 12 (the gate is a function of x8)")
    # (not written back into args, as above: the configurations of the runs before the option have no such key)
    gate8win = args.gate8win if args.gate8win is not None else (GATE8WIN7 if (rnd >= 7 and gate8 > 0.0) else 0)
    if gate8win < 0 or (gate8win > 0 and not gate8 > 0.0):
        ap.error("--gate8win is the window of the gate (--gate8 > 0), an integer >= 0")
    gate8lo = args.gate8lo if args.gate8lo is not None else 0.0
    if not (math.isfinite(gate8lo) and gate8lo >= 0.0) or (gate8lo > 0.0 and not gate8lo < gate8):
        ap.error("--gate8lo is the dead zone of the gate: 0 <= gate8lo < gate8")
    # round 8 (not written back into args either)
    if rnd == 1 and (args.sdose is not None or args.gate_opt is not None or args.opt_win is not None):
        ap.error("--sdose, --gate-opt and --opt-win apply to rounds 2 to 8")
    sdose = bool(args.sdose) if args.sdose is not None else (rnd >= 8)
    gate_opt = bool(args.gate_opt) if args.gate_opt is not None else (rnd >= 8 and gate8 > 0.0)
    if gate_opt and not gate8 > 0.0:
        ap.error("--gate-opt 1 sets the value under the closed gate (--gate8 > 0)")
    opt_on = gate_opt or args.baseline == "s2opt"
    opt_win = args.opt_win if args.opt_win is not None else (OPTWIN8 if opt_on else 0)
    if opt_win < 0 or (opt_win > 0 and not opt_on):
        ap.error("--opt-win is the window of --gate-opt 1 and of --baseline s2opt, an integer >= 0")
    sizes_net = {8: netio.SIZES, 9: netio.SIZES9, 10: netio.SIZES10, 12: netio.SIZES12}[n_feat]
    if args.resume and args.overwrite:
        ap.error("--overwrite and --resume exclude each other (resume a run started with --overwrite without it)")
    if not args.resume and not args.overwrite and os.path.exists(os.path.join(args.out, "config.json")):
        missing = [n for n in ("resume.pkl", "log.jsonl", "pools.npz") if not os.path.exists(os.path.join(args.out, n))]
        ap.error(f"--out {args.out} holds a run (config.json): "
                 + (f"it has no {', '.join(missing[:-1]) + ' or ' if missing[:-1] else ''}{missing[-1]} to continue "
                    f"from; " if missing else "continue it with --resume, ")
                 + "replace it with --overwrite, or choose another directory")
    if args.resume:   # what a resume reads (checked before anything is written)
        if not os.path.exists(os.path.join(args.out, "config.json")):
            raise SystemExit(f"--resume: --out {args.out} holds no run (no config.json)")
        if not os.path.exists(os.path.join(args.out, "resume.pkl")):
            raise SystemExit(f"--resume: no {os.path.join(args.out, 'resume.pkl')}: the run stopped before its first "
                             f"validation, predates resume.pkl, or an interrupted --overwrite deleted it. Start it "
                             f"again with --overwrite (which deletes its outputs) or in another directory")
        for name in ("log.jsonl", "pools.npz"):
            if not os.path.exists(os.path.join(args.out, name)):
                raise SystemExit(f"--resume: no {os.path.join(args.out, name)}, which a resume needs")
    if rnd == 1 and (args.clip_early or args.init_s2_corner):
        ap.error("--clip-early and --init-s2-corner apply to rounds 2 to 8")
    if args.init_s2_corner and not args.init_from:
        ap.error("--init-s2-corner needs --init-from")
    if args.init_from:   # the output layer comes from the file: the init_lw options do not apply
        if args.init_bias is not None or args.init_bias_s2 is not None or args.init_gain is not None:
            ap.error("--init-bias, --init-bias-s2 and --init-gain do not apply with --init-from")
    else:
        if args.init_bias is None:
            args.init_bias = -4.0 if rnd == 1 else -1.0
        if args.init_bias_s2 is None:
            args.init_bias_s2 = 0.0
        if args.init_gain is None:
            args.init_gain = 0.05 if rnd == 1 else 0.0
    if args.baseline is None:
        args.baseline = "lw" if rnd == 1 else "s2max"
    if rnd == 1 and args.baseline not in BASELINES:
        ap.error("--baseline front085 and s2opt need --round 2 to 8")
    if rnd == 1 and args.fct_relax != 0.0:
        ap.error("--fct-relax applies to rounds 2 to 8")
    if not (args.fct_relax >= 0.0 and math.isfinite(args.fct_relax)) or not (0.0 <= args.fct_ratio <= 1.0):
        ap.error("--fct-relax must be finite and >= 0, --fct-ratio in [0, 1]")
    if args.fct_relax == 0.0 and args.fct_ratio != 0.5:
        ap.error("--fct-ratio needs --fct-relax")
    relax = dict(fct_relax=args.fct_relax, fct_relax_ratio=args.fct_ratio) if args.fct_relax != 0.0 else {}
    n_dev = len(jax.devices())
    round_buckets = BUCKETS if rnd == 1 else BUCKETS4 if rnd >= 4 else BUCKETS2
    known = [b.name for b in round_buckets]
    if args.buckets is None:
        args.buckets = ",".join(known)
    init_values = [v for v in (args.init_bias, args.init_bias_s2, args.init_gain) if v is not None]
    in_scale = in_spread = None
    if args.in_scale is not None or args.in_spread is not None or args.hidden_bias != 0.0 or args.feat_grad != "exact":
        if rnd == 1:
            ap.error("--in-scale, --in-spread, --hidden-bias and --feat-grad apply to rounds 2 to 8")
        if args.init_from and (args.in_scale is not None or args.hidden_bias != 0.0):
            ap.error("--in-scale and --hidden-bias shape the initial network: not with --init-from")
        if args.in_spread is not None and args.in_scale is None:
            ap.error("--in-spread needs --in-scale")
        if not (math.isfinite(args.hidden_bias) and args.hidden_bias >= 0.0):
            ap.error("--hidden-bias must be finite and >= 0")
        try:
            if args.in_scale is not None:
                in_scale = [float(v) for v in args.in_scale.split(",")]
                in_spread = [float(v) for v in args.in_spread.split(",")] if args.in_spread is not None \
                    else [0.0] * len(in_scale)
        except ValueError:
            ap.error("--in-scale and --in-spread are comma-separated numbers")
        if in_scale is not None and (len(in_scale) != n_feat or len(in_spread) != n_feat
                                     or not all(math.isfinite(v) and v > 0.0 for v in in_scale)
                                     or not all(math.isfinite(v) and 0.0 <= v <= 4.0 for v in in_spread)):
            ap.error(f"--in-scale needs {n_feat} finite numbers > 0 (one per feature), --in-spread {n_feat} numbers "
                     f"in [0, 4]")
    for bad, msg in (   # invalid values, refused before anything is written (most would fail only later)
            (args.batch % n_dev, f"--batch must be a multiple of the number of devices, {n_dev} (XLA_FLAGS)"),
            (any(n not in known for n in args.buckets.split(",")),
             f"--buckets {args.buckets}: the buckets are {','.join(known)}"),
            (args.val < 1, "--val must be >= 1"),
            (args.val_every < 1, "--val-every must be >= 1"),
            (not 1 <= args.batch <= args.pool, "--batch must be in [1, --pool] (a batch draws its problems without "
                                               "replacement)"),
            (args.iters < 0 or args.seed < 0, "--iters and --seed must be >= 0"),
            (rnd >= 2 and args.sel_N < 3, "--sel-N must be >= 3 (the selection baselines fail on fewer cells)"),
            (not (math.isfinite(args.lr) and args.lr >= 0.0), "--lr must be finite and >= 0"),
            (not all(math.isfinite(v) for v in init_values) or (args.init_gain or 0.0) < 0.0,
             "--init-bias and --init-bias-s2 must be finite, --init-gain finite and >= 0")):
        if bad:
            ap.error(msg)
    init_layers = None
    if args.init_from and not args.resume:   # read and checked before anything is written (a resumed run takes its
        # parameters from resume.pkl and does not read the file)
        def written(n):   # a checkpoint of this run: one of its validations
            k = int(n[2:-4])
            return n == f"it{k:05d}.txt" and k <= args.iters and (k % args.val_every == 0 or k == args.iters)
        # the files this run, or a --resume of it (log.jsonl.tmp), overwrites or deletes
        outs = [os.path.join(args.out, n) for n in OUTPUTS
                if args.overwrite or not (n == "last.txt" and args.iters < 1)]
        ck = os.path.join(args.out, "ckpt")
        if (args.overwrite or args.save_ckpts) and os.path.isdir(ck):
            outs += [os.path.join(ck, n) for n in sorted(os.listdir(ck))
                     if re.fullmatch(r"it\d{5,}\.txt", n) and (args.overwrite or written(n))]
        same = [o for o in outs if os.path.exists(args.init_from) and os.path.exists(o)
                and os.path.samefile(args.init_from, o)]   # (also through a symbolic or hard link)
        if same:
            ap.error(f"--init-from {args.init_from} is, or is linked to, {same[0]}, which this run (or a --resume of "
                     f"it) overwrites or deletes: copy it elsewhere first")
        try:   # the checks of ldo_net.hpp
            init_layers = [(np.array(W, dtype=np.float64), np.array(b, dtype=np.float64))
                           for W, b in netio.load(args.init_from)]
        except (OSError, ValueError) as e:   # (the messages name the file)
            ap.error(f"--init-from: {e}")
        sizes = [init_layers[0][0].shape[0]] + [W.shape[1] for W, _ in init_layers]
        if sizes != list(sizes_net):
            ap.error(f"--init-from {args.init_from}: layer sizes {sizes}, the training needs {list(sizes_net)}")

    def host(o):   # the run's host: the round-2 host, with the relaxed FCT bounds if asked (SPEC section 13) and
        # with the operator's dose from the first step if asked (SPEC section 20)
        o = dataclasses.replace(o, **relax) if relax else o
        return dataclasses.replace(o, startup_dose=True) if sdose else o
    opts_net = OPTS_NET if rnd == 1 else host(T.Opts(dose="net", map2=(level_map == 2), map3=(level_map == 3),
                                                     map4=(level_map == 4), gate8=gate8, gate8win=gate8win,
                                                     gate8lo=gate8lo, floor_nu=floor_nu,
                                                     floor_w=floor_w, floor_du=floor_du,
                                                     gate_opt=gate_opt, opt_win=(opt_win if gate_opt else 0),
                                                     clamp_grad=args.clamp_grad, feat_grad=args.feat_grad,
                                                     **T.HOST_FIX2))
    opts_lw = OPTS_LW if rnd == 1 else host(OPTS_LW2)
    opts_s2opt = None if rnd == 1 else host(dataclasses.replace(OPTS_S2OPT2, opt_win=opt_win if opt_on else OPTWIN8))
    base_opts = (BASELINES if rnd == 1 else {k: host(v) for k, v in BASELINES2.items()})[args.baseline]
    if args.baseline == "s2opt":
        base_opts = opts_s2opt
    rho_w = (rnd >= 2)
    os.makedirs(args.out, exist_ok=True)
    buckets = [b for b in round_buckets if b.name in args.buckets.split(",")]
    bsize = {b.name: bucket_size(b, args.batch, n_dev) for b in buckets}   # the batch of each bucket

    def opts_dict(o):   # without the fields of options that are off: the configurations of runs before they existed
        d = dataclasses.asdict(o)
        if not relax:
            d.pop("fct_relax", None), d.pop("fct_relax_ratio", None)
        if not o.map3:
            d.pop("map3", None)
        if not o.map4:
            d.pop("map4", None)
        if not o.gate8:
            d.pop("gate8", None)
        if not o.gate8win:
            d.pop("gate8win", None)
        if not o.gate8lo:
            d.pop("gate8lo", None)
        if not o.floor_nu:
            d.pop("floor_nu", None)
        if not o.floor_w:
            d.pop("floor_w", None)
        if not o.floor_du:
            d.pop("floor_du", None)
        if not o.startup_dose:
            d.pop("startup_dose", None)
        if not o.s2opt:
            d.pop("s2opt", None)
        if not o.gate_opt:
            d.pop("gate_opt", None)
        if not o.opt_win:
            d.pop("opt_win", None)
        return d
    cfg = dict(vars(args), n_dev=n_dev, buckets=[dataclasses.asdict(b) for b in buckets],
               opts_net=opts_dict(opts_net), opts_base=opts_dict(base_opts), sizes=sizes_net)
    if slow > 0.0:   # (the configurations of the runs without slow problems have no such key)
        cfg["slow_problems"] = dict(p=slow, cfl=list(SLOW_CFL))
    if not relax:
        cfg.pop("fct_relax"), cfg.pop("fct_ratio")
    code_fp = code_fingerprint()
    rs_path = os.path.join(args.out, "resume.pkl")
    resume = None
    if args.resume:   # the saved state of the last validation; the configuration must be the run's own
        with open(rs_path, "rb") as f:
            resume = pickle.load(f)
        with open(os.path.join(args.out, "config.json")) as f:
            old = json.load(f)
        # a key the run's configuration lacks is no difference where the new value is the option's default (an option
        # added after the run started, e.g. --clip-early for runs started before it existed)
        # (what a default means can change with the code: run r3a predates the stagnation problems, so its
        # configuration, without a 'riemann' key, is reproduced from scratch by --round 3 --riemann 2; a resume needs
        # no such argument, its pools come from pools.npz). Not compared: 'out', where the run is, whatever its
        # spelling, and 'resume' and 'overwrite', how it was started. init_from, which a resume does not read, may be
        # spelled as recorded or be another path to the same file, a relative recorded one taken from a directory the
        # run may have been started from.
        defaults = {a.dest: a.default for a in ap._actions}
        defaults["sel_set"] = "disjoint"   # (its default before round 4, where None now stands for the round's own)
        defaults["floor_nu"] = 0           # (runs before the option: the floor per step; resume them with --floor-nu 0)
        defaults["floor_w"] = 0            # (runs before the option: all faces; resume them with --floor-w 0)
        defaults["floor_du"] = 0           # (runs before the option: the largest x0; resume them with --floor-du 0)

        def start_dirs():   # the current directory and every directory above --out, as given and with its links
            # resolved (build/ may be a link to another disk; the run directory may have been renamed)
            dirs = [os.getcwd()]
            for p in (os.path.abspath(args.out), os.path.realpath(args.out)):
                while os.path.dirname(p) != p:
                    p = os.path.dirname(p)
                    dirs.append(p)
            return dirs

        def same(k):
            a, b = cfg.get(k), old.get(k)
            if k == "init_from" and a and b:
                return a == b or any(os.path.realpath(a) == os.path.realpath(os.path.join(d, b)) for d in start_dirs())
            return json.dumps(a) == json.dumps(b)
        # with --init-from the init_lw options are unused (null now; earlier configurations recorded their defaults)
        unused = ("init_bias", "init_bias_s2", "init_gain") if args.init_from else ()
        diff = sorted(k for k in set(cfg) | set(old) if k not in ("resume", "overwrite", "out") + unused and not same(k)
                      and not (k not in old and k in defaults and json.dumps(cfg[k]) == json.dumps(defaults[k])))
        if diff:
            shown = "; ".join(f"{k}: {old.get(k)!r} in the run, {cfg.get(k)!r} now" for k in diff
                              if not isinstance(old.get(k), (dict, list)) and not isinstance(cfg.get(k), (dict, list)))
            raise SystemExit(f"--resume: the configuration differs from the run's in {diff}"
                             + (f" ({shown})" if shown else ""))
        if resume.get("config") is not None and resume["config"] != json.dumps(old, sort_keys=True):
            raise SystemExit("--resume: resume.pkl belongs to another run than config.json")
        with open(os.path.join(args.out, "log.jsonl")) as f:
            lines = f.read().splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):   # a record cut off by the interruption (e.g. a full disk)
            lines.pop()
        recs = [json.loads(line) for line in lines]
        if not any(r.get("event") == "val" and r.get("it") == resume["it"] for r in recs):   # it is logged before
            # resume.pkl is written
            raise SystemExit(f"--resume: log.jsonl has no validation at the iteration of resume.pkl, "
                             f"{resume['it']}: they belong to different runs")
        if resume.get("code") is not None and resume["code"] != code_fp:   # (the warnings come after the refusals)
            print("warning: --resume with training code or jax/jaxlib/numpy versions that differ from the run's "
                  "(resume.pkl code fingerprint): the continuation need not be bit for bit the uninterrupted run",
                  file=sys.stderr, flush=True)
            resume["code_changed"] = True
        if resume.get("config") is None or resume.get("code") is None:   # written before these records (rounds 1-3)
            print("warning: resume.pkl predates its configuration and code records: whether it belongs to config.json "
                  "and whether the code changed are not checked (logged as unchecked)", file=sys.stderr, flush=True)
            resume["unchecked"] = True
        keep = [line for line, r in zip(lines, recs)
                if r.get("event") not in ("it", "val", "best") or r["it"] <= resume["it"]]
        tmp = os.path.join(args.out, "log.jsonl.tmp")   # atomic: an interruption here leaves the old log intact
        with open(tmp, "w") as f:
            f.writelines(keep)
        os.replace(tmp, os.path.join(args.out, "log.jsonl"))
    else:
        # an earlier run's state must not be resumed under this run's configuration; with --overwrite, none of the
        # replaced run's outputs may stay next to this run's (its checkpoints of later iterations, say), and
        # config.json goes last: a directory left by an interrupted --overwrite still holds a run
        names = ["resume.pkl", "resume.pkl.tmp"]
        if args.overwrite:
            names += [n for n in OUTPUTS if n not in names + ["config.json"]]
            ck = os.path.join(args.out, "ckpt")
            if os.path.isdir(ck):
                names += [os.path.join("ckpt", n) for n in sorted(os.listdir(ck)) if re.fullmatch(r"it\d{5,}\.txt", n)]
            names.append("config.json")
        for name in names:
            if os.path.exists(os.path.join(args.out, name)):
                os.remove(os.path.join(args.out, name))
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(cfg, f, indent=1)
    cfg_json = json.dumps(old if resume else cfg, sort_keys=True)   # the run's configuration, as in config.json
    log = open(os.path.join(args.out, "log.jsonl"), "a" if resume else "w")   # a fresh run starts its own log

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    # pools and LW-FCT baselines
    t0 = time.time() - (resume["elapsed"] if resume else 0.0)
    pools, vals, steps, fwds = {}, {}, {}, {}
    if resume:
        z = np.load(os.path.join(args.out, "pools.npz"))
        for b in buckets:
            pools[b.name] = {k[len(b.name) + 1:]: z[k] for k in z.files if k.startswith(b.name + "_")}
            vals[b.name] = {k[len(b.name) + 5:]: z[k] for k in z.files if k.startswith("val_" + b.name + "_")}
            steps[b.name] = make_train_step(b, n_dev) if rnd == 1 else make_train_step2(b, n_dev, opts_net)
            fwds[b.name] = make_forward(b, opts_net, n_dev, rho_w)
        emit(dict(event="resume", it=resume["it"], time=round(time.time() - t0, 1),
                  **{k: True for k in ("code_changed", "unchecked") if resume.get(k)}))
    for i, b in enumerate(buckets if not resume else ()):
        n_pool, n_val = bucket_size(b, args.pool), bucket_size(b, args.val)
        pools[b.name], dropped = lw_baseline(b, make_pool(b, n_pool, 1000 * args.seed + 10 * i + 1, rnd,
                                                          args.periodic, args.riemann, slow), n_dev,
                                             opts=opts_lw, rho_weighted=rho_w)
        vals[b.name], dropped_v = lw_baseline(b, make_pool(b, n_val, 1000 * args.seed + 10 * i + 2, rnd,
                                                           args.periodic, args.riemann, slow), n_dev,
                                              opts=opts_lw, rho_weighted=rho_w)
        for P_, nm in ((pools, "pool"), (vals, "val")):   # the training baseline (--baseline)
            P_[b.name], d_ = lw_baseline(b, P_[b.name], n_dev, opts=base_opts, key="es_base", rho_weighted=rho_w)
            if nm == "pool":
                dropped += d_
            else:
                dropped_v += d_
        steps[b.name] = make_train_step(b, n_dev) if rnd == 1 else make_train_step2(b, n_dev, opts_net)
        fwds[b.name] = make_forward(b, opts_net, n_dev, rho_w)
        emit(dict(event="pool", bucket=b.name, n=len(pools[b.name]["cfl"]), dropped=dropped, n_val=len(vals[b.name]["cfl"]),
                  dropped_val=dropped_v, time=round(time.time() - t0, 1)))
        n_p, n_v = len(pools[b.name]["cfl"]), len(vals[b.name]["cfl"])
        if n_p < bsize[b.name] or not n_v:   # (a batch draws its problems without replacement)
            raise SystemExit(f"bucket {b.name}: after the dropped problems, {n_p} of the pool are left (its batch: "
                             f"{bsize[b.name]}) and {n_v} of the validation set: use a larger --pool or --val")
    if not resume:
        np.savez_compressed(os.path.join(args.out, "pools.npz"),
                            **{f"{b}_{k}": v for b, p in pools.items() for k, v in p.items()},
                            **{f"val_{b}_{k}": v for b, p in vals.items() for k, v in p.items()})

    if init_layers is not None:
        if args.init_s2_corner:
            init_layers[-1][0][:, 1] = 0.0
            init_layers[-1][1][1] = 0.0
        params = T.as_params(init_layers)
    elif args.init_from:
        params = T.as_params(resume["params"])   # set again below with the rest of the state
    else:
        init = {8: netio.init_lw, 9: netio.init_lw9, 10: netio.init_lw10, 12: netio.init_lw12}[n_feat]
        layers0 = init(seed=args.seed, out_bias=(args.init_bias, args.init_bias_s2), out_gain=args.init_gain)
        if in_scale is not None:   # the first layer on the scaled inputs
            layers0[0] = (layers0[0][0] * first_layer_scale(in_scale, in_spread, layers0[0][0].shape[1], args.seed),
                          layers0[0][1])
        if args.hidden_bias > 0.0:
            rb = np.random.default_rng([args.seed, 77])
            for l in range(len(layers0) - 1):
                layers0[l] = (layers0[l][0], rb.uniform(-args.hidden_bias, args.hidden_bias, layers0[l][1].shape))
        params = T.as_params(layers0)
    # --in-scale: the Adam steps of the first-layer weights carry the scale of their input
    step_scale = None
    if in_scale is not None:
        step_scale = jax.tree_util.tree_map(jnp.ones_like, params)
        step_scale[0] = (jnp.asarray(first_layer_scale(in_scale, in_spread, params[0][0].shape[1], args.seed)),
                         step_scale[0][1])
    st = adam_init(params)
    rng = np.random.default_rng(12345 + args.seed)
    if resume:
        params = T.as_params(resume["params"])
        st = dict(m=T.as_params(resume["adam_m"]), v=T.as_params(resume["adam_v"]), t=resume["adam_t"])
        rng.bit_generator.state = resume["rng"]

    sel, alt = None, None
    if rnd >= 2:   # selection set: L1(rho) at the final time relative to S2MAX, geometric mean
        sets = [("sel", args.sel_set)]
        if args.sel_alt:
            sets.append(("alt", SELECTION_ALT[args.sel_set]))
        for role, which in sets:
            probs = selection_problems(args.sel_N, which)
            if resume:   # the baselines the run scored with (recomputing them gives the same values with the same code)
                if role == "sel":
                    sel, sel_base = probs, np.asarray(resume["sel_base"])
                else:
                    alt, alt_base = probs, np.asarray(resume["alt_base"])
                continue
            base = selection_errors(probs, host(OPTS_S2MAX2))
            front = selection_errors(probs, host(OPTS_FRONT2))
            lwe = selection_errors(probs, host(OPTS_LW2))
            if not np.all(np.isfinite(base) & (base > 0.0)):   # a ratio to an inf or 0 baseline is no score
                raise RuntimeError(f"S2MAX run of the selection set {which!r} failed: errors {base.tolist()}")
            opt = {}
            if opt_on:   # round 8: the one-step control at every face (S2OPT) against S2MAX, problem by problem
                oe = selection_errors(probs, opts_s2opt)
                opt = dict(s2opt_vs_s2max=float(np.exp(np.mean(np.log(oe / base)))),
                           s2opt_ratios=[round(float(v), 4) for v in oe / base])
            emit(dict(event="selection" if role == "sel" else "selection_alt", set=which,
                      labels=[p[0] for p in probs], s2max=base.tolist(), lw=lwe.tolist(),
                      front085_vs_s2max=float(np.exp(np.mean(np.log(front / base)))),
                      lw_vs_s2max=float(np.exp(np.mean(np.log(lwe / base)))), **opt,
                      time=round(time.time() - t0, 1)))
            if role == "sel":
                sel, sel_base = probs, base
            else:
                alt, alt_base = probs, base

    def set_score(probs, base):
        e = selection_errors(probs, opts_net, params)
        return float(np.exp(np.mean(np.log(e / base)))), e

    def validate(it):
        rec = dict(event="val", it=it)
        tot = []
        for b in buckets:
            m, gm, bad = evaluate(fwds[b.name], params, vals[b.name], n_dev, key="es_base")
            rec[b.name] = round(m, 5)
            rec[b.name + "_geo"] = round(gm, 5)
            rec[b.name + "_bad"] = bad
            if args.baseline != "lw":
                rec[b.name + "_vs_lw"] = round(evaluate(fwds[b.name], params, vals[b.name], n_dev, key="es_lw")[0], 5)
            tot.append(m)
        rec["val"] = float(np.mean(tot))
        score = rec["val"]
        if sel is not None:   # round 2: the checkpoint is chosen on the selection set
            g, e = set_score(sel, sel_base)
            rec["sel"] = round(g, 5)
            rec["sel_ratios"] = [round(float(v), 4) for v in e / sel_base]
            score = g if np.isfinite(g) else float("inf")
        if alt is not None:   # the other set, for comparison only
            g, e = set_score(alt, alt_base)
            rec["sel_alt"] = round(g, 5)
            rec["sel_alt_ratios"] = [round(float(v), 4) for v in e / alt_base]
        rec["time"] = round(time.time() - t0, 1)
        emit(rec)
        return score

    def save_ckpt(it):
        if args.save_ckpts:
            os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
            netio.save(os.path.join(args.out, "ckpt", f"it{it:05d}.txt"), to_numpy(params))

    def save_state(it):
        """resume.pkl: everything the loop carries from one iteration to the next (atomic replace)."""
        tmp = rs_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(dict(it=it, params=to_numpy(params), adam_m=to_numpy(st["m"]), adam_v=to_numpy(st["v"]),
                             adam_t=st["t"], rng=rng.bit_generator.state, norms=list(norms),
                             pnorms={k: list(v) for k, v in pnorms.items()}, best=best,
                             sel_base=None if sel is None else np.asarray(sel_base).tolist(),
                             alt_base=None if alt is None else np.asarray(alt_base).tolist(),
                             elapsed=time.time() - t0, config=cfg_json, code=code_fp), f)
        os.replace(tmp, rs_path)

    if resume:
        it0, best, norms = resume["it"], resume["best"], list(resume["norms"])
        pnorms = {k: list(v) for k, v in resume["pnorms"].items()}
    else:
        it0, norms, pnorms = 0, [], {}
        best = validate(0)
        netio.save(os.path.join(args.out, "best.txt"), to_numpy(params))
        save_ckpt(0)
        save_state(0)
    for it in range(it0 + 1, args.iters + 1):
        lr = lr_at(it - 1, args.iters, args.lr)
        g_tot, rec = None, dict(event="it", it=it, lr=float(lr))
        losses = []
        for b in buckets:
            P = pools[b.name]
            idx = rng.choice(len(P["cfl"]), size=bsize[b.name], replace=False)
            if rnd == 1:
                s, nv, g, L, ok, es = steps[b.name](params, jnp.asarray(P["state"][idx]), jnp.asarray(P["cfl"][idx]),
                                                    jnp.asarray(P["prob"][idx]), jnp.asarray(P["es_base"][idx]))
            else:   # per-problem clipping at 5x the running median of this bucket's per-problem gradient norms
                pn = pnorms.setdefault(b.name, [])
                cap = 5.0 * float(np.median(pn[-500:])) if len(pn) >= (16 if args.clip_early else 64) else float("inf")
                batch = (jnp.asarray(P["state"][idx]), jnp.asarray(P["cfl"][idx]), jnp.asarray(P["prob"][idx]),
                         jnp.asarray(P["es_base"][idx]))
                if args.clip_early and not np.isfinite(cap):   # first iteration: the cap from this batch's median
                    out0 = steps[b.name](params, *batch, jnp.float64(np.inf))   # (s, nv, g, L, ok, es, gn_p)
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
        rec["loss"] = float(np.mean(losses))
        rec["gnorm"] = gn
        if not np.isfinite(gn):
            rec["skipped"] = True
            emit(rec)
            continue
        if len(norms) >= (1 if args.clip_early else 20):
            cap = 5.0 * float(np.median(norms[-100:]))
            if gn > cap:
                g_tot = T.clip_by_global_norm(g_tot, cap)
                rec["clipped"] = round(gn / cap, 2)
        norms.append(min(gn, cap) if args.clip_early and len(norms) >= 1 else gn)
        params, st = adam_update(params, g_tot, st, lr, scale=step_scale)
        rec["time"] = round(time.time() - t0, 1)
        emit(rec)
        if it % args.val_every == 0 or it == args.iters:
            v = validate(it)
            netio.save(os.path.join(args.out, "last.txt"), to_numpy(params))
            save_ckpt(it)
            if v < best:
                best = v
                netio.save(os.path.join(args.out, "best.txt"), to_numpy(params))
                # the score is the validation loss in round 1 and the selection score in round 2
                emit(dict(event="best", it=it, **({"sel": v} if sel is not None else {"val": v})))
            save_state(it)
            if it >= int(os.environ.get("TRAIN_STOP_AFTER", "0") or 0) > 0:   # test hook: an interruption here
                emit(dict(event="stopped", it=it))
                return
    emit(dict(event="done", **({"best_sel": best} if sel is not None else {"best": best}), time=round(time.time() - t0, 1)))


if __name__ == "__main__":
    main()
