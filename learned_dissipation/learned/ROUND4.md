# Round 4 of the learned dose

Round 3 (`ROUND3.md`, section 8) left five items for this round:
1. the relaxed FCT bounds as part of the host;
2. a resolution-aware input feature and a preference for the corner on resolved smooth flow;
3. dissipation behind strong shocks, through the objective;
4. a regularisation of the pressure-feature derivative, so that `--clip-early` is not needed;
5. every learned result as a mean over at least three seeds.

Round 4 does items 1, 2, 3 and 5. Item 4 was not done: the round clips from the first iteration instead
(section 6).

- **Operator.** A ninth network input and three groups of keys (`SPEC.md` sections 2, 14, 15, 16), all off by
  default, so every earlier result is unchanged.
- **Training.** `train.py --round 4`; evaluation `evaluate.py --round 4`.
- **Weights, configurations and logs** of every run reported here: `learned/weights/round4/`.

## Summary

- **Diagnosis (section 1).** Under the round-3 mapping the level gives no dissipation and no derivative where the
  gas is at rest, up to the middle of its range. A hand-made rule that adds dissipation there gains 15-26 % on
  symmetric collisions, but in the round-3 objective (60-120 steps) that is 0.1-0.25 % of a bucket's loss.
- **Changes (section 2).**
  - Operator: the resolution feature `x8`; a gate that returns the dose to S2MAX where the density profile is
    resolved; the level as a floor on the dissipation, in units of the velocity range within 4 faces, which is an
    artificial viscosity `MU4(a) (max u - min u) dx / 2` with a learned coefficient.
  - Host: the relaxed FCT bounds.
  - Training: a bucket of collisions over 360 steps, slow problems (cfl 0.02-0.3), 17 selection problems, clipping
    from the first iteration.
- **Five mappings were tried (section 3).** Each of the first four failed in a measured way:
  - a linear level (map3) adds dissipation in proportion at every face: the level channel alone costs up to 2 % on
    the tubes and 2-3 % on the contacts and the shock collisions;
  - a floor per step is a viscosity that grows like `1/dt`: a contact at cfl 0.02 had 3 times S2MAX's error;
  - a unit taken over the whole domain makes one wave's floor depend on a faster wave elsewhere: the blast at 1.10;
  - the largest Courant number nearby as the unit acts on contacts in a uniform flow: 4-8 % lost there.

  With the velocity range within 4 faces the two contact failures are gone (0.84-0.94 at small cfl; the level
  alone leaves a contact at 1.000). The other two are reduced, not removed: the blast is at 0.999-1.049 (the level
  alone 1.044-1.061), and the level alone still costs up to 2 % on the tubes.
- **Result, three seeds (section 4; C++, 21 cases, round-4 host, relative to S2MAX).**
  - Suite **0.910** (0.906-0.916); the round-3 networks on the same host 0.932 (0.929-0.936); FRONT 0.972.
  - **The gain over round 3 is one case**: CollidingStreams 0.374 against 1.046. On the other 20 cases round 4 is
    at 0.951 and round 3 at 0.927.
  - Round 4 is better for every seed on CollidingStreams, Toro5 (0.839 against 0.980), Lax, and four of the six
    smooth cases (smooth flow 0.982 against 1.023).
  - Round 3 is better for every seed on the three contacts (0.906 against 0.790), RP0 (a contact; 0.880 against
    0.682), Toro3, Toro4, Sod (1.031 against 0.994), TwoRare and the blast (1.021 against 0.934).
- **Small time steps (section 4.4).** A contact in a uniform flow is at 0.84-0.94 of S2MAX from cfl 0.6 down to
  0.02, and nine selection problems improve as cfl falls from 0.4 to 0.05.
- **Resolved waves (section 4.5).** At 200 cells per wavelength the network is S2MAX to three digits at every cfl
  and Mach number tested (round 3, mean of three seeds: 1.06-1.62). The largest failure: at 100 cells per
  wavelength and cfl 0.1 it loses 49-52 %, through a feedback between the network's output and the gate's input
  (beside it: 5-6 % at 67 cells per wavelength, and 26 % for one seed at 100 cells, Mach 0.05, cfl 0.5). A
  gate with a dead zone removes it on the twin, at a cost of 1-2 % on the periodic validation pools (no
  retraining; not adopted).
- **What the network does (section 5).**
  - On the 17 selection problems: both channels 0.900, the level alone 0.940, `s2` alone 0.973.
  - The level acts at shocks beside gas at rest and on the noise behind them, and nowhere on a contact in a
    uniform flow.
  - The contact gain of round 3 is partly lost, in the `s2` channel. A test on the twin that gives the round-3
    `s2` to the faces of isolated density fronts in a uniform flow recovers it (selection 0.889). Why training
    gave it up is a reading, not a measurement (section 5.4); round 5 takes it up (`ROUND5.md`).
- **Noise (section 4.6).** The three seeds agree to 1.1 % on the suite and to 0.4 % on the selection set.
- **Not done, and limits of these numbers (section 6).** The pressure-feature regularisation; the suite and the
  selection problems were used in this round's design decisions, so neither is a held-out test of it.

## 1. Diagnosis

### 1.1 The round-3 level cannot act where the gas is at rest

Under the round-2 mapping (map2, `SPEC.md` section 12) the level `a` is piecewise linear between the frontier
(`a = -1`), the host level `mu_mid = clamp(x0, mu_lo, mu_top)` (`a = 0`) and the top of the band (`a = +1`). At rest
`x0 = nu = 0`, so `mu_lo = mu_mid = 0`: every `a` in [-1, 0] gives no dissipation at all, and no derivative either.
Measured in the C++ on a uniform state at rest, `a` = -1, -0.5, 0, 0.5, 1 give `mu` = 2.5e-29, 2.5e-15, 5e-15, 0.5, 1.

That is where dissipation is missing. Behind the two shocks of a symmetric collision the gas is at rest, the
frontier's own dissipation (`mu_lo = nu^2` at the corner) is zero, and the grid-scale noise that the shocks leave
behind stays where it is. The round-3 networks start at `a = -1` and would have to move the level through half its
range before anything changed there.

### 1.2 What dissipation at rest buys, and over which horizon

**A hand-made rule.** A 9-input network written by hand: `s2` at the corner everywhere, and the level raised from
the frontier to `a_on` where the face is nearly at rest and the density is rough at grid scale,

    z0 = a_off + (a_on - a_off) (1 + tanh(3 tanh(12 x8 - 300 x0 - 9.6)) / tanh(3)) / 2,   z1 = 0,   a_off = -1.3

run under map3 (section 2), where `a_on` = -0.9, -0.6, -0.2, +0.2 adds `mu` = 0.05, 0.2, 0.4, 0.6 at rest. Its
`L1(rho)` relative to S2MAX on the round-4 selection set and on the suite's CollidingStreams (twin, N = 200, round-4
host):

| problem | a_on = -0.9 | -0.6 | -0.2 | +0.2 |
|---|---|---|---|---|
| stagnation (equal streams at Mach 1.27, `u* = 0`) | 0.964 | 0.900 | 0.849 | 0.800 |
| stagnation_strong (Mach 4.0 / 4.4, `u* = -0.14`) | 1.000 | 1.000 | 1.000 | 1.000 |
| CollidingStreams (suite; Mach 5.35, `u* = 0`) | 0.844 | 0.771 | 0.741 | 0.764 |
| the other 13 selection problems | 1.000 | 1.000 | 1.000-1.001 | 1.000-1.002 |
| geometric mean of the 15 selection problems | 0.9975 | 0.9931 | 0.9893 | 0.9855 |

Dissipation at rest alone is worth 15-26 % on symmetric collisions and costs nothing elsewhere. The rule does not
fire where the plateau moves, however slowly (stagnation_strong: `nu` about 0.01 behind the shocks).

**The gain grows with the horizon.** The rule on 24 stagnation problems drawn like those of the training data (streams
at Mach 0.5 to 8.5, cfl 0.12 to 0.94, 9 of them with equal densities), N = 200: the training loss relative to S2MAX,
cumulated over the ends of the 40-step windows up to `n` steps, and the last window end alone:

| steps | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 |
|---|---|---|---|---|---|---|---|---|---|
| a_on = -0.9, cumulative | 1.000 | 0.995 | 0.990 | 0.988 | 0.985 | 0.983 | 0.981 | 0.980 | 0.978 |
| a_on = -0.2, cumulative | 0.992 | 0.974 | 0.962 | 0.957 | 0.954 | 0.950 | 0.948 | 0.946 | 0.944 |
| a_on = -0.2, window end alone | 0.992 | 0.957 | 0.941 | 0.943 | 0.941 | 0.933 | 0.933 | 0.933 | 0.928 |

At 360 steps the last window alone is 0.894 on the symmetric problems and 0.949 on the others.

**In the round-3 objective the reward is below the noise.** The rule's training loss on the Riemann buckets of rounds
2 and 3 (60 and 120 steps), on 24 stagnation problems and 24 others of each pool:

| bucket | stagnation problems in the pool | their loss at a_on = -0.9, -0.6, -0.2, +0.2 | other problems |
|---|---|---|---|
| rp100 (60 steps) | 9.5 % | 0.998, 0.992, 0.989, 0.985 | 1.000-1.002 |
| rp200 (120 steps) | 10.8 % | 0.992, 0.981, 0.975, 0.974 | 1.000-1.002 |

A tenth of the problems gain 1-2.5 %: 0.1-0.25 % of a bucket's loss, against batch-to-batch differences of several
per cent. A network cannot find this dissipation from that objective, whatever the mapping: hence a bucket of
collisions over 360 steps (section 2).

### 1.3 Resolution

No round-3 feature says how many cells a profile spans: `x2` and `x4..x7` compare neighbouring differences, and a
smooth wave over 8 cells looks like one over 200. On the round-4 host the round-3 network loses 2 % on the suite's
smooth cases and 19 % on smooth at N = 400, cfl 0.4 (`ROUND3.md`, section 7.4). r3x, trained on that host, removes
most of that, but only at its selected checkpoint: on the entropy wave at Mach 0.05 with 200 cells per wavelength
(selection problem wave_M0.05) it loses 5 % at iteration 100 and 27-67 % at every later validation.

## 2. Changes

The operator changes are in `SPEC.md` (sections 2, 14, 15, 16), in the C++ and in the twin, and they are off by
default: an 8-input network without the new keys runs as in round 3, bit for bit.

1. **A ninth input, the resolution feature `x8`** (`SPEC.md` section 2). The local wavelength of the density in
   octaves, from third and fourth differences against first and second ones: 1 at two cells per wavelength, 0.9 at
   4, 0.72 at 8, 0.53 at 16, 0.40 at 25, 0.20 at 50, and exactly 0 from 100.5 cells on, on linear ramps and on
   constant states. Grid-scale noise on a plateau gives 0.7-1, a contact smeared over a few cells 0.5-0.7.
2. **The level is a floor on the dissipation, in units of the velocity range nearby**
   (`map4=1 floornu=1 floorw=4 floordu=1`, `SPEC.md` sections 15 and 16):

       mu = min(mu_top, max(mu_lo, nuw MU4(a))),   MU4(a) = expm1(3 (a + 1)) / expm1(6),
       nuw = min(1, lam (max u - min u)) over the cells at the faces within 4 faces

   so `a = -1, -0.6, -0.2, 0, 0.5, 1` ask for at least `0, 0.0058, 0.025, 0.047, 0.22, 1` times `nuw`. A face whose
   frontier dissipation `mu_lo` exceeds the floor keeps the frontier bit for bit. The floor is the viscosity
   `MU4(a) (max u - min u) dx / 2`: an artificial viscosity of von Neumann and Richtmyer's form whose coefficient
   the network sets face by face, with the velocity jump taken over 9 faces. It is the fifth mapping of the round,
   and each of its parts answers a failure:
   - the first mapping (`map3=1`, `SPEC.md` section 14: linear between the frontier and the top of the band) acts
     at rest as well, but everywhere and far too strongly (section 3.1);
   - the floor per step (`map4=1` alone) is a viscosity that grows like `1/dt` (section 3.4);
   - a unit taken over the whole domain makes the floor of one wave depend on a faster wave elsewhere
     (section 3.6);
   - with the largest Courant number nearby as the unit (`floornu=1 floorw=8`) the level acts on a contact in a
     uniform flow as it does behind a shock, and the network cannot tell the two apart at the foot of the front;
     the velocity range is zero where the gas moves as a whole (section 3.7).
3. **A gate on the network's deviation from the corner** (`gate8=0.4`, `SPEC.md` section 15): both outputs are scaled
   by `min(1, x8 / 0.4)`. Where the density profile is resolved (`x8 = 0`) the dose is S2MAX's exactly, whatever the
   network says; from 25 cells per wavelength down, and at jumps, the outputs are the network's.
4. **The training derivative of the floor** (twin `floor_pass`, `SPEC.md` section 15; values unchanged). An inactive
   floor (`nuw MU4(a) < mu_lo`) has no derivative. Round 3's straight-through rule (`clamp_pass`) would pass every
   request for more dissipation to the shared network; here that made a run diverge (section 3.3). `floor_pass` passes
   such a request only while the level is below -0.9 (a floor under `8.7e-4 nuw`): enough to leave the frontier, and
   from there on a floor moves only where it acts. The unit `nuw` has no derivative.
5. **The relaxed FCT bounds are part of the host** (`fctrelax=0.25`, `SPEC.md` section 13), for training, for the
   selection set and for every method of the evaluation: the round-4 host is `FIX2 + fctrelax=0.25`.
6. **A long-horizon bucket** (`long200`: N = 200, 360 steps, 9 windows of 40; half the batch, pool and validation set
   of the other buckets). Its problems (`LONG_MIX`): 30 % stagnation problems, 30 % near-stagnation problems (opposite
   streams whose speeds, densities and pressures differ by up to a factor 2, so the plateau moves at up to about 0.4
   of the faster stream), 20 % general collisions, 10 % general states and 10 % shock tubes. The mix matters: with
   stagnation problems alone the network learned to dissipate behind every collision (section 3.1).
7. **Slow problems** (`--slow 0.25`): a quarter of the problems of every bucket draw their cfl log-uniformly from
   [0.02, 0.3]. The data of rounds 2 and 3 has cfl >= 0.25, and a face has `nu = cfl |u| / max|u|`: a contact never
   moved at a small `nu` there, which is what the gas between the two waves of the blast does (section 3.4).
8. **The selection set** (`--sel-set disjoint4s`, 17 problems): the 13 problems of rounds 2 and 3, two stagnation
   problems (equal streams at Mach 1.27, `u* = 0`; streams at Mach 4.0 and 4.4 with a density ratio 1.2, `u* = -0.14`,
   a slowly moving contact) and two slow problems (a contact at cfl 0.06, a shock tube with pressure ratio 1000 at
   cfl 0.1). `--sel-alt` also scores every checkpoint on the 13 problems of rounds 2 and 3.
9. **Clipping from the first iteration** (`--clip-early`, the round-4 default), against the gradient explosion of
   `ROUND3.md` section 6. The regularisation of the pressure-feature derivative proposed there was not done
   (section 6).

`train.py --round 4` sets all of this; `evaluate.py --round 4` runs every method on the round-4 host and the network
with `map4=1 gate8=0.4 floornu=1 floorw=4 floordu=1` (`--level-map`, `--gate8`, `--floor-nu`, `--floor-w`,
`--floor-du` for networks trained otherwise).

## 3. Runs

Every run: 9 inputs, the round-4 host, `--clip-early`, validation and selection every 50 iterations (N = 200, twin).
"sel" is the geometric mean of `L1(rho)` relative to S2MAX over the selection problems (15 without the slow ones,
`disjoint4`; 17 with them, `disjoint4s`), "alt" over the 13 problems of rounds 2 and 3.

| run (seed) | level mapping and floor | data, selection set | iterations | best sel (iteration), alt there |
|---|---|---|---|---|
| r4_probe12 (0) | map3, no gate | no long bucket; 15 | stopped at 400 | 0.986 (350), 0.980 |
| r4_stagonly (0) | map3, no gate | long bucket of stagnation problems only (pool 512); 15 | stopped at 298 | 1.003 (250), 1.037 |
| r4a_map3 (0) | map3, no gate | `LONG_MIX`; 15 | stopped at 374 | 0.989 (100), 0.986 |
| r4b_pass (0) | map4, gate 0.4, floor per step; `clamp_pass` on the floor | `LONG_MIX`; 15 | diverged, stopped at 77 | 1.675 (50) |
| r4c (0) | map4, gate 0.4, floor per step; `floor_pass` from here on | `LONG_MIX`; 15 | stopped at 426 | 0.909 (350), 0.959 |
| r4d (0) | as r4c | slow problems from here on; 17 | stopped at 175 | 0.971 (150), 0.972 |
| r4e (0) | floor in units of the largest `x0` of all faces | 17 | 600 | 0.908 (450), 0.957 |
| r4f (0) | largest `x0` within 8 faces | 17 | 600 | 0.913 (550), 0.965 |
| **r4g (0), r4gs1 (1), r4gs2 (2)** | **velocity range within 4 faces** | 17 | 600 | **0.898 (450), 0.902 (500), 0.900 (550)**; alt 0.953, 0.958, 0.955 |

Runs stopped early were stopped by me once their outcome was clear. Three further seeds were started and abandoned
when their configuration was superseded (r4c with seed 1 at iteration 78; r4f with seeds 1 and 2 at iteration 100):
they are not used.

### 3.1 Linear level (map3): the right dissipation at rest, and too much everywhere else

Selection ratios (twin, N = 200, relative to S2MAX):

| problem | r4_probe12, it 350 | r4_stagonly, it 250 | r4a_map3, it 100 | r4a_map3, it 350 |
|---|---|---|---|---|
| shock tubes, p ratio 10 / 100 / 1e4 | 0.992 / 0.949 / 0.936 | 0.987 / 0.988 / 0.979 | 0.994 / 0.950 / 0.944 | 0.992 / 0.949 / 0.947 |
| shock collision / strong | 1.019 / 0.974 | 1.076 / 1.109 | 1.024 / 1.022 | 1.060 / 0.980 |
| moving contact / low-Mach contact | 0.912 / 0.918 | 0.976 / 0.993 | 0.926 / 0.934 | 0.946 / 0.960 |
| entropy wave k = 3 / M = 0.05 | 1.034 / 1.056 | 1.048 / 1.406 | 1.044 / 1.031 | 1.076 / 1.630 |
| stagnation / stagnation_strong | 0.999 / 1.049 | 0.774 / 0.846 | 0.980 / 1.049 | 0.869 / 0.870 |
| **sel** | **0.986** | **1.003** | **0.989** | **1.005** |

- **r4_probe12: without a long horizon nothing is learned at rest.** The stagnation problems stay at 1.00-1.06 over
  400 iterations, as section 1.2 predicts. `x8` as a plain input does not hold the corner on resolved waves either:
  the M = 0.05 wave is at 1.06-1.28 at every validation.
- **r4_stagonly: stagnation problems alone teach dissipation behind every collision.** The stagnation problems reach
  0.77 and 0.85, and the asymmetric collisions 1.08 and 1.11, where the plateau moves (`nu > 0` damps the noise) and
  carries a contact that more dissipation smears. The contacts lose most of their gain (0.98-0.99 from 0.92), the
  resolved wave 41 %.
- **r4a_map3: with collisions of every asymmetry in the long bucket the trade-off remains.** Its validation loss on
  the long bucket falls from 1.000 to 0.937 and the stagnation problems reach 0.87, while collide rises to 1.06, the
  contacts from 0.93 to 0.95-0.96, and the M = 0.05 wave is at 1.2-1.7 at six of the seven validations. The selection
  score never beats iteration 100 (0.989), where the network has not yet learned anything at rest.

**Why: under map3 the network cannot hold a small level.** r4a_map3 at iteration 200 on the asymmetric collision
(C++, N = 200; plateau `nu = 0.075`, frontier `mu_lo = 0.0056`): the level fluctuates between -1 and -0.92 over the
plateau, which under map3 adds up to `mu = 0.04`, seven times the frontier's dissipation, and the plateau's error
triples (the whole problem: 1.047). Ablating one output channel at a time (C++, 15 selection problems and the suite's
CollidingStreams; the other channel at the corner):

| | full network | level only | s2 only |
|---|---|---|---|
| stagnation / stagnation_strong / CollidingStreams | 0.924 / 0.985 / 0.744 | 0.909 / 0.961 / 0.706 | 1.024 / 1.054 / 1.072 |
| moving contact / low-Mach contact | 0.932 / 0.945 | 1.029 / 1.030 | 0.888 / 0.893 |
| shock collision / strong | 1.047 / 0.990 | 1.026 / 1.023 | 1.007 / 1.019 |
| shock tubes, p ratio 10 / 100 / 1e4 | 0.994 / 0.953 / 0.949 | 1.001 / 1.008 / 1.019 | 0.994 / 0.952 / 0.945 |
| entropy wave k = 3 / M = 0.05 | 1.028 / 1.293 | 1.000 / 1.218 | 1.028 / 1.239 |
| **geometric mean (15)** | **0.997** | **1.013** | **0.997** |

The level channel does what it should at rest and costs 0.1-1.9 % on the tubes and 2-3 % on the contacts and the
shock collisions; the `s2` channel carries the gains of rounds 2 and 3 on tubes and contacts.

### 3.2 Constant floors: what a mapping must allow

Networks with constant outputs, `s2` at the corner (twin, N = 200), under map4 with a gate at `x8 = 0.2`, and under
map3 for comparison (without the gate the map4 columns are the same to the digits shown):

| problem | map4, floor 0.0058 (`a = -0.6`) | 0.0126 (`-0.4`) | 0.025 (`-0.2`) | 0.047 (`0`) | map3, `a = -0.96` |
|---|---|---|---|---|---|
| shock tubes (3) | 1.000-1.001 | 1.001-1.006 | 1.007-1.020 | 1.038-1.044 | 1.027-1.060 |
| shock collision / strong | 1.000 / 1.001 | 1.001 / 1.025 | 1.004 / 1.167 | 1.082 / 1.368 | 1.106 / 1.196 |
| contacts (2), entropy waves (2) | 1.000 | 1.000 | 1.000 | 1.000-1.003 | 1.256, 1.285; 1.414, 1.000 |
| general, transonic, expansions (2) | 0.999-1.000 | 0.999-1.001 | 0.999-1.004 | 1.000-1.012 | 0.978-1.046 |
| stagnation | 0.967 | 0.948 | 0.885 | 0.785 | 0.905 |
| stagnation_strong | 1.035 | 1.073 | 1.103 | 1.090 | 1.142 |
| CollidingStreams (suite) | 0.940 | 0.859 | 0.715 | 0.588 | 0.821 |
| **geometric mean (15)** | **1.0003** | **1.0035** | **1.0123** | **1.0257** | **1.0914** |

- **A small floor everywhere is nearly free.** At 0.006-0.013 only the stagnation problems move: the frontier
  dissipation exceeds the floor at every face with `nu > 0.08-0.11`, and those faces are untouched.
- **The gains at rest need large floors, the other problems forbid them.** CollidingStreams gains 41 % at a floor of
  0.047, where the strong asymmetric collision loses 37 %: the level has to be selective, which is the network's job.
- **The slowly moving contact of stagnation_strong pays for any uniform floor**, 3.5 % at 0.006.
- **map3 with the same dissipation at rest (0.02) costs 9 % in the mean**: its level is a fraction of the band, so it
  adds dissipation in proportion at every face, 26-41 % on contacts and on the k = 3 wave.

### 3.3 r4b_pass: a straight-through floor diverges

r4b_pass is the configuration of r4c (section 3.4: the floor per step, no slow problems, 15 selection problems) with
round 3's `clamp_pass` as the training derivative of the floor: an inactive floor passes every request for more
dissipation to the network, and none for less.

- The training losses were normal for 38 iterations (per100 0.85-0.90 of S2MAX), rose from iteration 37 in the Riemann
  buckets, and reached 2.5-11 (periodic), 2 (Riemann) and 3-3.9 (long) by iterations 43-48.
- At iteration 50: sel 1.67; collide 2.20, collide_strong 3.45, the contacts 3.3-3.4, the periodic validation losses
  3.97 and 3.98. The two resolved waves stayed at 1.001 and 1.000: the gate held.
- In the C++ at iteration 50 the level is about +0.5 (`mu` 0.25-0.30) on shock, contact and plateau faces alike.

Every face whose error would fall with more dissipation raised the output of the shared network, whatever its `nu`,
and nothing pushed back until the floor reached that face. With `floor_pass` (section 2, item 4) the same
configuration trains (section 3.4).

### 3.4 r4c: a floor per step works at the training time steps and fails at small ones

r4c is map4 with the gate and `floor_pass`, the floor counted per step (`mu >= MU4(a)`), on the data of section 2
without the slow problems, selected on the 15 problems without the slow ones (`disjoint4`). It trained as intended:

| iteration | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---|---|---|---|---|---|---|---|
| sel (15 problems) | 0.984 | 0.931 | 0.924 | 0.927 | 0.918 | 0.920 | 0.909 | 0.911 |
| alt (13 problems) | 0.977 | 0.969 | 0.959 | 0.962 | 0.961 | 0.971 | 0.959 | 0.964 |
| stagnation / stagnation_strong | 0.95 / 1.11 | 0.69 / 0.76 | 0.69 / 0.76 | 0.67 / 0.79 | 0.64 / 0.73 | 0.58 / 0.72 | 0.60 / 0.69 | 0.55 / 0.73 |
| the two resolved waves | 1.018, 1.000 | 1.011, 1.000 | 1.015, 1.000 | 1.006, 1.000 | 1.007, 1.000 | 1.006, 1.000 | 1.002, 1.000 | 1.006, 1.000 |

Its iteration-250 checkpoint in the C++ on the suite (round-4 host): 0.916 of S2MAX (r3 on the same host 0.936, r3x
0.954), CollidingStreams 0.405 of S2MAX, the Riemann problems 0.856. I stopped the run at iteration 426, because the
same checkpoint fails wherever a face has a small Courant number:

- **Blast: 1.088 of S2MAX** (the level channel alone 1.105, the `s2` channel alone 0.957).
- **A contact in uniform flow, crossing 20 cells** (C++, N = 200; `L1(rho)` relative to S2MAX; FRONT is 0.95-0.97 at
  every cfl):

  | cfl | 0.6 | 0.3 | 0.15 | 0.08 | 0.04 | 0.02 |
  |---|---|---|---|---|---|---|
  | density 1 / 0.125 | 0.922 | 0.927 | 1.217 | 1.750 | 2.258 | 2.977 |
  | density 0.575 / 1.75 | 0.941 | 0.930 | 1.248 | 1.788 | 2.319 | 3.040 |
  | density 1 / 0.8 | 0.948 | 0.935 | 1.365 | 1.836 | 2.359 | 3.094 |

- **Selection problems at smaller cfl** (C++, N = 200):

  | cfl | 0.4 | 0.2 | 0.1 | 0.05 |
  |---|---|---|---|---|
  | shock tube, p ratio 100 | 0.934 | 0.935 | 1.122 | 1.313 |
  | strong shock collision | 0.866 | 0.923 | 1.153 | 1.675 |
  | moving contact | 0.901 | 1.115 | 1.776 | 2.233 |
  | stagnation | 0.641 | 0.386 | 0.280 | 0.206 |

**Why.** A dissipation `mu` per step is a viscosity `mu dx^2 / (2 dt)`: the same level is 30 times more viscous at
cfl 0.02 than at cfl 0.6. The network's level on the contact is about -0.78 at every cfl, a floor of 0.0023 per step.
At cfl 0.6 the frontier's own `mu_lo = nu^2 = 0.36` is far above it and the floor does nothing; at cfl 0.02,
`mu_lo = 4e-4` and the floor is six times the frontier's dissipation. The training data has cfl >= 0.25, so nothing
in the objective said so. The gas between the two waves of the blast is in the same position: the time step follows
the fastest gas, `nu = cfl |u| / max|u|`, and every slower face runs at a small Courant number.

### 3.5 Slow problems alone do not help; the floor in units of the Courant number does

**r4d: the same floor with slow problems in the data** (section 2, items 7 and 8). The floor now costs on a quarter
of the problems, and the network does not find its use at rest any more:

| iteration | 50 | 100 | 150 |
|---|---|---|---|
| sel (17 problems) | 0.978 | 0.976 | 0.971 |
| stagnation / stagnation_strong | 1.006 / 1.062 | 1.011 / 1.069 | 1.005 / 1.078 |
| slow contact / slow tube | 0.920 / 0.995 | 0.902 / 0.985 | 0.874 / 0.921 |

r4c had the stagnation problems at 0.69 and 0.76 by iteration 100. I stopped r4d at iteration 175.

**The floor in units of the Courant number** (`floornu=1`): `mu >= nuw MU4(a)`, where `nuw` is a face Courant number
(the largest of the step in this first version). The viscosity of a level is then `MU4(a) max|u| dx / 2`, whatever
the time step. Measured in the C++ with constant levels on a contact in uniform flow (N = 200, 20 cells crossed),
`L1(rho)` relative to S2MAX when the time step is divided by 4 (cfl 0.025 to 0.00625):

| constant level | floor per step | floor in units of the Courant number |
|---|---|---|
| `a = 0` | 4.80 to 9.64 (x 2.01) | 1.076 to 1.140 (x 1.06) |
| `a = 0.5` | 10.44 to 20.86 (x 2.00) | 1.654 to 1.709 (x 1.03) |

**r4c's weights under the new floor, without retraining** (twin, N = 200, relative to S2MAX):

| | floor per step | Courant unit |
|---|---|---|
| 17 selection problems, geometric mean | 0.971 | 0.928 |
| the 15 problems without the slow ones | 0.918 | 0.933 |
| slow contact / slow tube | 1.952 / 1.135 | 0.901 / 0.887 |
| stagnation / stagnation_strong | 0.641 / 0.725 | 0.778 / 0.744 |
| contact at cfl 0.6, 0.3, 0.15, 0.08, 0.04, 0.02 | 0.922, 0.927, 1.217, 1.750, 2.258, 2.977 | 0.921, 0.892, 0.881, 0.883, 0.888, 0.900 |
| at cfl 0.05: tube p ratio 100 / strong collision / moving contact | 1.313 / 1.675 / 2.233 | 0.831 / 0.811 / 0.884 |

The failures at small cfl are gone with the same weights. The stagnation problem at the training cfl loses part of
its gain (0.64 to 0.78): the network had learned its levels for the other unit.

### 3.6 r4e: trained with the Courant unit, and why the unit must be local

r4e is the configuration of section 2 with the unit of the whole domain (`nuw` = the largest `x0` of the step), 600
iterations:

| iteration | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sel (17 problems) | 0.980 | 0.940 | 0.928 | 0.927 | 0.920 | 0.915 | 0.912 | 0.911 | 0.908 | 0.908 | 0.908 | 0.910 |
| alt (13 problems) | 0.974 | 0.970 | 0.966 | 0.966 | 0.962 | 0.959 | 0.958 | 0.959 | 0.957 | 0.956 | 0.956 | 0.958 |
| stagnation | 1.007 | 0.690 | 0.698 | 0.667 | 0.665 | 0.676 | 0.659 | 0.645 | 0.642 | 0.663 | 0.652 | 0.640 |
| stagnation_strong | 1.079 | 0.838 | 0.763 | 0.764 | 0.739 | 0.723 | 0.712 | 0.701 | 0.691 | 0.692 | 0.693 | 0.694 |
| slow contact / slow tube | 0.90 / 1.01 | 0.96 / 0.93 | 0.94 / 0.87 | 1.00 / 0.85 | 0.97 / 0.84 | 0.93 / 0.83 | 0.94 / 0.82 | 0.95 / 0.82 | 0.95 / 0.81 | 0.94 / 0.82 | 0.94 / 0.82 | 0.95 / 0.82 |

Its selected checkpoint (iteration 450) in the C++, N = 200, relative to S2MAX:

| cfl | 0.6 | 0.3 | 0.15 | 0.08 | 0.04 | 0.02 |
|---|---|---|---|---|---|---|
| contact, density 1 / 0.125 | 0.918 | 0.906 | 0.911 | 0.928 | 0.952 | 0.983 |
| contact, density 0.575 / 1.75 | 0.942 | 0.919 | 0.929 | 0.949 | 0.979 | 1.017 |
| contact, density 1 / 0.8 | 0.945 | 0.918 | 0.933 | 0.957 | 0.989 | 1.031 |

| cfl | 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| shock tube, p ratio 100 | 0.934 | 0.889 | 0.865 | 0.797 |
| strong shock collision | 0.796 | 0.744 | 0.723 | 0.710 |
| moving contact | 0.937 | 0.956 | 0.982 | 1.013 |
| stagnation | 0.643 | 0.423 | 0.317 | 0.242 |
| stagnation_strong | 0.691 | 0.602 | 0.545 | 0.498 |

**The blast is still lost: 1.103 of S2MAX** (level channel alone 1.104, `s2` channel alone 0.965; r4c: 1.088).

- The loss is there from the start, before the two waves meet: at T = 0.008 the level channel alone is at 1.021, at
  T = 0.016 at 1.018, at the end (T = 0.038) at 1.095 (iteration-150 checkpoint; the `s2` channel alone: 0.93-1.00
  throughout).
- The left wave (p = 1000) is 3.1 times faster than the right one (p = 100) and sets the time step. In units of the
  step's largest Courant number the right wave gets 3.1 times the floor that it gets when it runs alone.
- The right half of the blast against the same tube alone at the same time step (C++, N = 800, T = 0.008, error over
  0.6 < x < 1 against the exact tube): alone, the network is at 0.905 of S2MAX (level channel alone 0.950); inside the
  blast, at 1.043 (1.044).
- With constant levels the same comparison needs no network (error inside the blast over the error alone):

  | | S2MAX | level 0 | level 0.5 |
  |---|---|---|---|
  | unit of the whole domain | 1.003 | 1.049 | 1.772 |
  | unit within 8 faces | 1.003 | 0.994 | 0.999 |

**A local unit** (`floorw=8`): `nuw` of a face is the largest `x0` within 8 faces of it (`SPEC.md` section 16). The
face's own `x0` would not do: it is zero at rest, where the floor is needed. The same r4e networks under the local
unit, without retraining (C++):

| | unit of the whole domain | within 4 faces | within 8 | within 16 |
|---|---|---|---|---|
| blast, iteration 150 | 1.093 | 1.006 | 1.003 | 1.022 |
| blast, iteration 450 (level alone, `s2` alone) | 1.103 (1.104, 0.965) | | 1.018 (1.037, 0.965) | |
| 17 selection problems, iteration 150 | 0.928 | 0.927 | 0.928 | 0.929 |

The selection problems have one speed scale each, so their mean does not move; single problems do (iteration 450
at cfl 0.4: strong shock collision 0.796 to 0.875, stagnation_strong 0.691 to 0.661). The final runs are trained with
the local unit.

### 3.7 The level on contacts, and the velocity range as the unit

**With the Courant number of the fastest gas nearby as the unit, the level costs 4-8 % on every contact.** r4e's
selected checkpoint under the local unit of section 3.6, and with its level channel switched off (C++, N = 200,
relative to S2MAX):

| | moving contact | low-Mach contact | slow contact |
|---|---|---|---|
| r4e, largest `x0` within 8 faces | 0.937 | 0.942 | 0.951 |
| its `s2` channel alone | 0.904 | 0.909 | 0.881 |

A contact in a uniform flow moves with the gas: the largest `x0` nearby is the contact's own Courant number, and a
level there is a floor of the size it has at a shock. On the moving contact (`nu = 0.168`, frontier `mu_lo = 0.028`)
r4e's level is +0.7 to +0.9 at both feet of the profile and at every second or third face of the tail behind it,
a dissipation of 0.07-0.15, two to five times the frontier's. Those faces look like the grid-scale noise behind a
shock (`x8` = 0.8-1, relative density jumps of 1e-2 and less), where such levels pay.

**Four candidates for the unit**, on r4e's weights without retraining (C++, N = 200, window of 8 faces):

| unit `nuw` of a face | largest `x0` nearby | that minus the face's own `x0` | largest minus smallest `x0` nearby | `lam (max u - min u)` nearby | `s2` channel alone |
|---|---|---|---|---|---|
| moving / low-Mach / slow contact | 0.937 / 0.942 / 0.951 | 0.904 / 0.909 / 0.881 | 0.904 / 0.909 / 0.881 | 0.904 / 0.909 / 0.881 | 0.904 / 0.909 / 0.881 |
| stagnation / stagnation_strong | 0.645 / 0.661 | 0.661 / 0.671 | 0.645 / 0.661 | 0.647 / 0.693 | 1.051 / 1.061 |
| shock collision / strong | 1.019 / 0.875 | 1.040 / 0.966 | 1.042 / 0.949 | 0.953 / 0.823 | 1.023 / 0.964 |
| slow shock tube | 0.810 | 0.993 | 0.805 | 0.809 | 1.001 |
| CollidingStreams (suite) | 0.457 | 0.453 | 0.457 | 0.458 | 1.072 |
| **geometric mean (17)** | **0.912** | **0.925** | **0.910** | **0.900** | **0.975** |

- All three alternatives are zero on a contact in a uniform flow, and the contacts take the values of the `s2`
  channel to the digits shown.
- The deficit is zero at the fastest face of the window: the slow shock tube and the strong collision lose the
  level's gain (0.81 to 0.99, 0.875 to 0.966).
- A range of speeds misses a wave across which the velocity changes sign with little change of speed: the two
  collisions are at 1.042 and 0.949.
- The velocity range is the jump of `u` across whatever wave is in the window, the quantity that the artificial
  viscosity of von Neumann and Richtmyer is built on; it does not change under a Galilean boost, and it is the only
  candidate that improves the collisions (0.953 and 0.823).

**The window**, for the velocity range (same weights, no retraining):

| window (faces) | 2 | 4 | 8 | 16 | all faces |
|---|---|---|---|---|---|
| geometric mean (17) | 0.912 | 0.898 | 0.900 | 0.905 | 0.902 |
| stagnation / stagnation_strong | 0.762 / 0.665 | 0.664 / 0.670 | 0.647 / 0.693 | 0.650 / 0.714 | 0.606 / 0.754 |
| shock collision / strong | 1.004 / 0.846 | 0.951 / 0.809 | 0.953 / 0.823 | 0.968 / 0.860 | 0.993 / 0.806 |
| CollidingStreams (suite) | 0.510 | 0.453 | 0.458 | 0.486 | 0.426 |
| Blast (suite, N = 800) | 0.989 | 0.998 | 1.004 | 1.031 | 1.192 |

The blast with the largest `x0` within 8 faces is at 1.018. I took 4 faces: the best mean, and the blast below S2MAX.
With a local unit the level acts within the window of a wave and nowhere else: far inside a plateau at rest the
velocity range is zero like the speed, and the noise is damped where the shock leaves it.

**The suite with r4e's weights** (C++, 21 cases, geometric means relative to S2MAX; no retraining):

| | all 21 | Riemann | smooth | contacts | other |
|---|---|---|---|---|---|
| r4e as trained (largest `x0` of all faces) | 0.928 | 0.869 | 0.980 | 0.957 | 1.051 |
| r4e's weights, velocity range within 4 faces | 0.910 | 0.856 | 0.980 | 0.906 | 0.999 |

**The properties of sections 3.5 and 3.6 hold** (C++, constant levels, `s2` at the corner):

- Time step: level 0.5 on the Sod tube (N = 200) is at 0.999, 0.988, 0.969, 0.957 of S2MAX at cfl 0.4, 0.1, 0.025,
  0.00625 (the floor per step: 1.02, 1.16, 1.48, 1.92).
- Locality: the slower wave of the blast with level 0.5, inside the blast against alone at the same time step: 0.999
  (the unit over all faces: 2.60).
- A contact in a uniform flow: levels 0, 0.5 and 1 give the states of level -1 bit for bit, at cfl 0.4 and 0.025
  (`verify_prototype.py`, check 13h).

**What this choice is not.** The unit and its window were chosen on r4e's weights, on the 17 selection problems and on
two cases of the suite (Blast, CollidingStreams). None of them is held out for this choice.

**r4f: trained with the largest `x0` within 8 faces**, seed 0, otherwise the final configuration:

| iteration | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sel (17 problems) | 0.978 | 0.943 | 0.928 | 0.931 | 0.922 | 0.916 | 0.921 | 0.917 | 0.914 | 0.913 | 0.913 | 0.914 |
| alt (13 problems) | 0.974 | 0.976 | 0.972 | 0.972 | 0.968 | 0.966 | 0.971 | 0.969 | 0.966 | 0.965 | 0.965 | 0.966 |
| moving / low-Mach contact | 0.901 / 0.906 | 0.894 / 0.898 | 0.895 / 0.897 | 0.902 / 0.907 | 0.901 / 0.907 | 0.904 / 0.908 | 0.935 / 0.943 | 0.937 / 0.944 | 0.921 / 0.928 | 0.922 / 0.929 | 0.922 / 0.928 | 0.930 / 0.935 |
| slow contact / slow tube | 0.901 / 0.995 | 0.980 / 0.974 | 0.949 / 0.853 | 1.024 / 0.880 | 0.985 / 0.847 | 0.948 / 0.831 | 0.992 / 0.834 | 0.984 / 0.827 | 0.965 / 0.822 | 0.964 / 0.817 | 0.961 / 0.817 | 0.972 / 0.822 |
| stagnation / stagnation_strong | 1.021 / 1.048 | 0.699 / 0.761 | 0.697 / 0.720 | 0.669 / 0.717 | 0.659 / 0.702 | 0.661 / 0.685 | 0.642 / 0.683 | 0.634 / 0.666 | 0.646 / 0.668 | 0.644 / 0.666 | 0.645 / 0.665 | 0.637 / 0.665 |

Its contacts are at 0.89-0.91 up to iteration 300, the gain of the `s2` channel alone, and at 0.92-0.94 from
iteration 350 on; the slow contact is at 0.95-1.02 from iteration 100 on (r4e's `s2` channel alone: 0.88). Training
does not keep the level off the contacts under that unit. Its best checkpoint (iteration 550) scores 0.913 (r4e:
0.908 at iteration 450); in the C++ on the suite it is at 0.921 of S2MAX, with the contacts at 0.935 and the blast
at 1.011 (r4e as trained: 0.928, 0.957, 1.103).

### 3.8 The final seeds

r4g, r4gs1 and r4gs2 are the recipe of section 2 with seeds 0, 1 and 2 (network initialisation, pools, batches). The
selection score on the twin (N = 200, 17 problems), every 50 iterations:

| iteration | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sel, r4g | 0.978 | 0.923 | 0.909 | 0.909 | 0.904 | 0.903 | 0.901 | 0.900 | 0.898 | 0.898 | 0.899 | 0.898 |
| sel, r4gs1 | 0.978 | 0.926 | 0.914 | 0.909 | 0.909 | 0.906 | 0.904 | 0.903 | 0.902 | 0.902 | 0.902 | 0.902 |
| sel, r4gs2 | 0.980 | 0.926 | 0.909 | 0.909 | 0.907 | 0.904 | 0.900 | 0.902 | 0.902 | 0.901 | 0.900 | 0.901 |
| alt, mean of the seeds | 0.973 | 0.968 | 0.961 | 0.962 | 0.960 | 0.958 | 0.957 | 0.957 | 0.957 | 0.956 | 0.956 | 0.956 |
| moving contact / slow contact, mean | 0.902 / 0.905 | 0.900 / 0.886 | 0.899 / 0.885 | 0.899 / 0.885 | 0.901 / 0.882 | 0.902 / 0.883 | 0.903 / 0.872 | 0.906 / 0.873 | 0.906 / 0.872 | 0.906 / 0.871 | 0.906 / 0.871 | 0.906 / 0.871 |
| stagnation / stagnation_strong, mean | 1.018 / 1.052 | 0.690 / 0.724 | 0.662 / 0.690 | 0.634 / 0.678 | 0.639 / 0.680 | 0.635 / 0.681 | 0.633 / 0.672 | 0.633 / 0.668 | 0.634 / 0.671 | 0.632 / 0.671 | 0.632 / 0.673 | 0.633 / 0.671 |
| shock collision / strong, mean | 1.010 / 0.996 | 1.009 / 0.945 | 0.989 / 0.876 | 0.977 / 0.891 | 0.976 / 0.873 | 0.971 / 0.861 | 0.964 / 0.858 | 0.969 / 0.857 | 0.964 / 0.848 | 0.958 / 0.847 | 0.959 / 0.844 | 0.957 / 0.847 |

The dissipation at rest is learned between iterations 50 and 100 in every seed; the strong collision and the slow
problems improve until about iteration 450. The selected checkpoints:

| problem | r4g (it 450) | r4gs1 (it 500) | r4gs2 (it 550) | mean |
|---|---|---|---|---|
| tube_p10 | 0.992 | 0.995 | 0.985 | 0.990 |
| tube_p100 | 0.938 | 0.937 | 0.949 | 0.941 |
| tube_p1e4 | 0.932 | 0.932 | 0.924 | 0.929 |
| general | 0.968 | 0.972 | 0.959 | 0.966 |
| transonic | 0.976 | 0.975 | 0.981 | 0.977 |
| collide | 0.952 | 0.956 | 0.960 | 0.956 |
| collide_strong | 0.826 | 0.859 | 0.844 | 0.843 |
| expand | 1.004 | 1.004 | 1.005 | 1.004 |
| expand_vac76 | 1.008 | 1.013 | 1.011 | 1.011 |
| contact_moving | 0.903 | 0.910 | 0.903 | 0.905 |
| contact_lowmach | 0.910 | 0.915 | 0.910 | 0.912 |
| wave_k3 | 1.003 | 1.002 | 1.003 | 1.003 |
| wave_M0.05 | 1.000 | 1.000 | 1.000 | 1.000 |
| stagnation | 0.632 | 0.630 | 0.628 | 0.630 |
| stagnation_strong | 0.669 | 0.673 | 0.668 | 0.670 |
| contact_slow | 0.875 | 0.865 | 0.875 | 0.871 |
| tube_slow | 0.812 | 0.823 | 0.830 | 0.822 |
| **geometric mean (17)** | **0.898** | **0.902** | **0.900** | **0.900** |
| geometric mean of the 13 problems of rounds 2 and 3 | 0.953 | 0.958 | 0.955 | 0.956 |

The seeds agree to 0.4 % on the selection score and to 0.013 on every problem but the strong collision (0.826 to
0.859) and the slow tube (0.812 to 0.830). From iteration 300 on a run's score stays within 0.6 % of its best (r4g:
0.898 to 0.903), so the selection of the checkpoint adds little bias. Against the single-seed runs of the earlier
units (r4e 0.908, r4f 0.913) the velocity range gains 1 % on this set: the two contacts (0.905 and 0.912 against
0.92 to 0.94) and the slow contact (0.871 against 0.95 and 0.96).

The round-3 network r3 (iteration 450), rewritten as a 9-input network of the round-4 mapping (section 5.4), scores
0.978 on the 17 problems: better on the contacts (0.83, the slow one 0.81), worse on everything round 4 adds
(stagnation 1.08, the slow tube 1.15).

## 4. Evaluation in C++

The selected checkpoint of each final seed, on the suite (21 cases) and the N and cfl sweeps of its 10 Riemann
problems (50 runs): `evaluate.py --round 4`, every method on the round-4 host. All run checks passed for every
network (finite state, `viol_joint < 1e-14`, FCT bound violation `< 1e-12`, no face outside the validated stability
domain), and the network clipped no pressure at the floor. The round-3 networks are the three seeds of `ROUND3.md`
section 4.1, run on the round-4 host with their own mapping (`--level-map 2`); r3x is the round-3 recipe trained on
this host (`ROUND3.md` section 7.5, one seed).

### 4.1 The suite

Geometric means of `L1(rho)` relative to S2MAX:

| network | all 21 | without CollidingStreams (20) | Riemann (10) | Riemann without CollidingStreams (9) | smooth (6) | contacts (3) | pulses and blast (2) | better than S2MAX on |
|---|---|---|---|---|---|---|---|---|
| r4g (seed 0, it 450) | 0.908 | 0.950 | 0.851 | 0.933 | 0.979 | 0.910 | 1.000 | 15 |
| r4gs1 (seed 1, it 500) | 0.906 | 0.946 | 0.846 | 0.926 | 0.983 | 0.897 | 1.007 | 13 |
| r4gs2 (seed 2, it 550) | 0.916 | 0.959 | 0.860 | 0.945 | 0.984 | 0.911 | 1.024 | 12 |
| **round 4, three seeds, mean** | **0.910** | **0.951** | **0.853** | **0.934** | **0.982** | **0.906** | **1.010** | 13.3 |
| round 4, three seeds, range | 0.906-0.916 | 0.946-0.959 | 0.846-0.860 | 0.926-0.945 | 0.979-0.984 | 0.897-0.911 | 1.000-1.024 | 12-15 |
| r3 (seed 0, it 450) | 0.936 | 0.930 | 0.925 | 0.912 | 1.024 | 0.794 | 0.968 | 13 |
| r3s1 (seed 1, it 100) | 0.929 | 0.923 | 0.914 | 0.900 | 1.022 | 0.790 | 0.965 | 14 |
| r3s2 (seed 2, it 400) | 0.931 | 0.926 | 0.919 | 0.907 | 1.025 | 0.786 | 0.966 | 13 |
| **round 3 on the round-4 host, three seeds, mean** | **0.932** | **0.927** | **0.919** | **0.906** | **1.023** | **0.790** | **0.966** | 13.3 |
| round 3 on the round-4 host, three seeds, range | 0.929-0.936 | 0.923-0.930 | 0.914-0.925 | 0.900-0.912 | 1.022-1.025 | 0.786-0.794 | 0.965-0.968 | 13-14 |
| r3x (it 100; trained on this host, round-3 recipe) | 0.954 | 0.951 | 0.959 | 0.954 | 0.954 | 0.919 | 0.983 | 14 |
| r4e (it 450; unit: largest `x0` of all faces) | 0.928 | 0.967 | 0.869 | 0.945 | 0.980 | 0.957 | 1.051 | 13 |
| r4f (it 550; unit: largest `x0` within 8 faces) | 0.921 | 0.959 | 0.868 | 0.944 | 0.980 | 0.935 | 1.005 | 13 |
| FRONT (`dose=lw s2f=0.85`) | 0.972 | 0.970 | 0.979 | 0.975 | 0.973 | 0.936 | 0.991 | 14 |
| LW-FCT | 1.374 | 1.396 | 1.135 | 1.152 | 1.980 | 1.475 | 1.069 | 2 |

- **Round 4 is better than round 3 on the suite for every seed** (0.906-0.916 against 0.929-0.936), and better than
  FRONT by 6 % (0.936 of FRONT, 0.931-0.942; round 3: 0.958). Against LW-FCT it is at 0.663 (round 3: 0.679).
- **The gain over round 3 is CollidingStreams alone.** Without it round 4 is behind round 3 for every seed: 0.946-0.959
  against 0.923-0.930 on the other 20 cases, 0.926-0.945 against 0.900-0.912 on the other 9 Riemann problems.
- **By group**: smooth flow 4 % better than round 3 (0.982 against 1.023), the contacts 15 % worse (0.906 against
  0.790), the pulses and the blast 5 % worse (1.010 against 0.966).
- With the three near-identical contacts counted once: 0.910 (0.906-0.917) against 0.948 (0.945-0.952).
- r4e and r4f (one seed each, earlier units of the floor) are at 0.928 and 0.921: the velocity range gains 1-2 % on
  the suite, on the contacts (0.906 against 0.957 and 0.935) and, against r4e, on the blast.

### 4.2 Case by case

Mean and range of the three seeds; bold where all three seeds of one round are better than all three of the other
by more than 0.003:

| case | `L1(rho)` of S2MAX | FRONT | round 4: mean (range) | round 3 on this host: mean (range) | r3x |
|---|---|---|---|---|---|
| Sod | 4.729e-03 | 0.997 | 1.031 (1.028-1.038) | **0.994** (0.992-0.996) | 1.004 |
| Lax | 8.885e-03 | 0.962 | **0.922** (0.921-0.923) | 0.931 (0.926-0.936) | 0.947 |
| Toro3 | 4.484e-02 | 0.955 | 0.910 (0.889-0.935) | **0.851** (0.846-0.859) | 0.936 |
| Toro4 | 4.445e-02 | 0.953 | 0.888 (0.870-0.908) | **0.836** (0.834-0.838) | 0.930 |
| Toro5 | 1.644e-01 | 1.007 | **0.839** (0.830-0.850) | 0.980 (0.963-0.992) | 0.993 |
| MovingSod | 4.007e-03 | 0.967 | 0.937 (0.926-0.957) | 0.924 (0.918-0.928) | 0.923 |
| RP0 | 4.630e+00 | 0.937 | 0.880 (0.850-0.897) | **0.682** (0.633-0.718) | 0.853 |
| CollidingStreams | 2.659e-02 | 1.017 | **0.374** (0.371-0.379) | 1.046 (1.035-1.055) | 1.005 |
| DoubleRare123 | 1.605e-02 | 0.998 | 0.998 (0.996-1.001) | 0.995 (0.993-0.996) | 0.996 |
| TwoRare | 1.498e-02 | 1.004 | 1.022 (1.021-1.024) | **1.017** (1.016-1.018) | 1.013 |
| Smooth_cfl0.95_N100 | 4.074e-03 | 1.020 | 1.016 (1.015-1.017) | 1.008 (1.001-1.022) | 1.004 |
| Smooth_cfl0.95_N200 | 1.024e-03 | 1.057 | **1.001** (1.001-1.001) | 1.026 (1.008-1.059) | 1.017 |
| Smooth_cfl0.95_N400 | 2.564e-04 | 1.126 | **1.000** (1.000-1.000) | 1.056 (1.020-1.125) | 1.038 |
| Smooth_cfl0.4_N100 | 5.560e-03 | 0.778 | **0.853** (0.851-0.855) | 0.907 (0.904-0.911) | 0.850 |
| Smooth_cfl0.4_N200 | 1.367e-03 | 0.862 | 1.013 (0.994-1.024) | 1.010 (0.981-1.025) | 0.896 |
| Smooth_cfl0.4_N400 | 3.397e-04 | 1.042 | **1.020** (1.016-1.022) | 1.149 (1.054-1.208) | 0.932 |
| Contact_p1 | 3.890e-03 | 0.935 | 0.904 (0.895-0.909) | **0.789** (0.785-0.793) | 0.918 |
| Contact_p1000 | 3.879e-03 | 0.937 | 0.906 (0.897-0.911) | **0.790** (0.786-0.794) | 0.919 |
| Contact_p100000 | 3.878e-03 | 0.937 | 0.908 (0.899-0.913) | **0.791** (0.787-0.795) | 0.919 |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 |
| Blast | 7.602e-02 | 0.983 | 1.021 (0.999-1.049) | **0.934** (0.931-0.937) | 0.967 |

- **CollidingStreams: 0.37.** Two streams at Mach 5.35 that leave gas at rest between two shocks: the case the round
  was aimed at. The level channel alone gives 0.40 (section 5.1).
- **Toro5: 0.84** (round 3: 0.98). Toro's test 5, a collision of two streams; both channels contribute (0.92 each
  alone).
- **Contacts and RP0: 0.90-0.91 and 0.88, where round 3 had 0.79 and 0.68.** RP0 is a contact with density ratio 1e5
  in a uniform flow. This is the `s2` channel: the level changes nothing there (section 5.1). How the two rounds'
  `s2` differ at a density jump: section 5.2 and its note.
- **Toro3, Toro4: 0.91, 0.89** (round 3: 0.85, 0.84), with a spread between seeds of 0.04-0.05 (0.889-0.935 and
  0.870-0.908); only the blast and RP0 spread as much.
- **Sod: 1.03, worse than S2MAX for every seed**, and TwoRare 1.02. Both are the `s2` channel (section 5.1).
- **Blast: 1.02** (0.999-1.049; round 3: 0.93). The level channel alone is at 1.05, the `s2` channel alone at 0.97
  (section 4.4).
- **Smooth flow.** At cfl 0.95 and N = 200, 400 the network is within 0.13 % of S2MAX (round 3: 1.03, 1.06). At cfl
  0.4: 0.85, 1.01, 1.02 for N = 100, 200, 400 (round 3: 0.91, 1.01, 1.15). r3x and FRONT are better at cfl 0.4 and
  N = 200 (0.90, 0.86): returning to S2MAX is not the best dose there.

### 4.3 Other resolutions and time steps

The 10 Riemann problems at N = 100, 200, 800 (cfl of the case) and at cfl 0.2, 0.8 (N = 400): round 4, mean of
the three seeds; round 3 on the same host in brackets.

| case | N = 100 | N = 200 | suite (N = 400) | N = 800 | cfl 0.2 | cfl 0.8 |
|---|---|---|---|---|---|---|
| Sod | 1.042 (1.003) | 1.047 (1.005) | 1.031 (0.994) | 1.040 (1.002) | 1.024 (0.985) | 1.021 (1.003) |
| Lax | 0.936 (0.937) | 0.924 (0.927) | 0.922 (0.931) | 0.945 (0.938) | 0.861 (0.873) | 0.973 (0.973) |
| Toro3 | 0.890 (0.853) | 0.902 (0.926) | 0.910 (0.851) | 0.965 (0.868) | 0.900 (0.932) | 0.958 (0.968) |
| Toro4 | 0.908 (0.861) | 0.922 (0.945) | 0.888 (0.836) | 0.970 (0.855) | 0.879 (0.910) | 0.959 (0.970) |
| Toro5 | 0.895 (0.922) | 0.869 (0.947) | 0.839 (0.980) | 0.904 (0.942) | 0.850 (0.931) | 0.923 (0.953) |
| MovingSod | 0.954 (0.975) | 0.951 (0.963) | 0.937 (0.924) | 0.965 (0.918) | 0.967 (0.945) | 0.963 (1.013) |
| RP0 | 0.841 (0.715) | 0.848 (0.689) | 0.880 (0.682) | 0.942 (0.689) | 0.864 (0.667) | 0.920 (0.863) |
| CollidingStreams | 0.482 (1.034) | 0.402 (1.078) | 0.374 (1.046) | 0.503 (1.041) | 0.251 (1.080) | 0.576 (1.102) |
| DoubleRare123 | 0.980 (0.984) | 1.004 (0.994) | 0.998 (0.995) | 0.999 (0.997) | 0.942 (0.950) | 1.002 (1.002) |
| TwoRare | 0.993 (0.996) | 1.011 (1.013) | 1.022 (1.017) | 1.019 (1.015) | 1.023 (1.022) | 1.005 (1.004) |
| **geometric mean (10)** | **0.876 (0.923)** | **0.863 (0.943)** | **0.853 (0.919)** | **0.909 (0.921)** | **0.809 (0.923)** | **0.920 (0.983)** |
| **without CollidingStreams (9)** | **0.936 (0.912)** | **0.940 (0.929)** | **0.934 (0.906)** | **0.971 (0.908)** | **0.921 (0.907)** | **0.969 (0.971)** |
| FRONT, geometric mean (10) | 0.979 | 0.979 | 0.979 | 0.978 | 0.975 | 0.990 |

- **Over the 50 sweep runs** round 4 is at 0.875 (0.871-0.880) and round 3 at 0.938 (0.936-0.941); without the five
  CollidingStreams runs, 0.947 (0.943-0.954) against 0.925 (0.924-0.927). The picture of the suite holds in every
  column in the mean, with two qualifications: at cfl 0.8 the two rounds are level without CollidingStreams (0.969
  against 0.971, the seeds overlapping), and at N = 800 round 4's lead on all ten (0.909 against 0.921) is not
  there for every seed.
- **CollidingStreams: 0.25 to 0.58.** The gain is largest at cfl 0.2 and smallest at cfl 0.8 and at N = 800.
- **The gains shrink at N = 800**: the 9 other Riemann problems are at 0.971 there (0.934 at N = 400), Toro3 and
  Toro4 at 0.97 (round 3: 0.87, 0.86). The training data has N = 100 and 200.
- **Sod is worse than S2MAX in every run** (1.021-1.047; worst single seed 1.053 at N = 200). Besides Sod, the cases
  worse than S2MAX by more than 2 % in the mean of the seeds, over the suite and the sweeps (71 runs): TwoRare
  (1.022, and 1.023 at cfl 0.2) and the blast (1.021).
- **RP0** is at 0.84-0.94 where round 3 is at 0.67-0.72, except at cfl 0.8 (0.92 against 0.86).

### 4.4 Small Courant numbers

The failures of the floor per step (section 3.4) are gone. All in the C++ at N = 200 (the blast: N = 800),
relative to S2MAX, mean of the three seeds.

**A contact in a uniform flow, crossing 20 cells:**

| cfl | 0.6 | 0.3 | 0.15 | 0.08 | 0.04 | 0.02 |
|---|---|---|---|---|---|---|
| density 1 / 0.125 | 0.914 | 0.874 | 0.853 | 0.846 | 0.841 | 0.839 |
| density 0.575 / 1.75 | 0.941 | 0.895 | 0.880 | 0.872 | 0.868 | 0.867 |
| density 1 / 0.8 | 0.943 | 0.895 | 0.882 | 0.875 | 0.872 | 0.871 |
| FRONT (all three) | 0.96-0.97 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |

The worst single value of the 54 (three seeds) is 0.944. With the floor per step the same contacts were at 1.2-3.1
from cfl 0.15 down (r4c, section 3.4).

**Nine selection problems at smaller cfl** (their own cfl is 0.4):

| cfl | 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| shock tubes, p ratio 10 / 100 / 1e4 | 0.991 / 0.941 / 0.929 | 0.952 / 0.888 / 0.888 | 0.963 / 0.879 / 0.863 | 0.913 / 0.843 / 0.860 |
| general | 0.966 | 0.953 | 0.895 | 0.843 |
| shock collision / strong | 0.956 / 0.843 | 0.933 / 0.793 | 0.831 / 0.756 | 0.766 / 0.737 |
| moving contact | 0.906 | 0.880 | 0.865 | 0.859 |
| stagnation / stagnation_strong | 0.630 / 0.670 | 0.424 / 0.586 | 0.315 / 0.509 | 0.240 / 0.464 |

Every problem improves relative to S2MAX as the time step shrinks, with one exception of 1 % (the weakest tube
between cfl 0.2 and 0.1).

**Blast** (two interacting blast waves, N = 800): 1.021 (0.999, 1.015, 1.049 for the three seeds). The level
channel alone is at 1.050 (1.044-1.061), the `s2` channel alone at 0.967 (0.963-0.971): the level costs about 5 %
there and the `s2` channel does not make up for it. The earlier units gave 1.088 (floor per step, r4c), 1.103
(unit of the whole domain, r4e) and 1.011 (largest `x0` within 8 faces, r4f).

### 4.5 Resolved waves, and a feedback through the gate

An entropy wave `rho = 1 + 0.3 cos(2 pi k x)` advected over one period at N = 200, with 200 / k cells per
wavelength (C++; `eps = 1` is a Mach number of 0.85 at the mean density). Round 4, mean of the three seeds; round 3
on the same host in brackets:

| cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `eps = 1`, cfl 0.9 | 1.000 (1.061) | 1.000 (1.056) | 1.001 (1.048) | 1.010 (1.026) | 1.015 (1.021) | 0.973 (0.874) | 0.804 (0.962) | 0.660 (1.029) | 0.856 (1.399) |
| `eps = 1`, cfl 0.5 | 1.000 (1.309) | 1.008 (1.225) | 0.932 (1.171) | 0.858 (1.026) | 0.671 (0.691) | 0.562 (0.788) | 0.414 (0.525) | 0.322 (0.683) | 0.888 (2.824) |
| `eps = 1`, cfl 0.1 | 1.000 (1.552) | **1.506** (1.317) | 1.060 (1.120) | 0.736 (0.991) | 0.303 (0.717) | 0.153 (0.646) | 0.137 (0.415) | 0.127 (0.408) | 0.802 (3.198) |
| Mach 0.05, cfl 0.9 | 1.000 (1.476) | 0.998 (1.439) | 0.948 (1.422) | 0.874 (1.354) | 0.702 (1.189) | 0.614 (1.040) | 0.493 (0.981) | 0.431 (1.065) | 0.755 (1.785) |
| Mach 0.05, cfl 0.5 | 1.000 (1.621) | 1.053 (1.300) | 0.889 (1.141) | 0.696 (0.936) | 0.448 (0.671) | 0.403 (0.798) | 0.318 (0.521) | 0.265 (0.721) | 0.861 (3.042) |

FRONT, for comparison:

| cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `eps = 1`, cfl 0.9 | 1.129 | 1.116 | 1.097 | 1.071 | 1.005 | 0.935 | 0.820 | 0.770 | 0.911 |
| `eps = 1`, cfl 0.5 | 1.338 | 1.119 | 0.947 | 0.834 | 0.716 | 0.669 | 0.658 | 0.699 | 0.960 |
| `eps = 1`, cfl 0.1 | 0.782 | 0.656 | 0.628 | 0.619 | 0.617 | 0.622 | 0.646 | 0.696 | 1.297 |
| Mach 0.05, cfl 0.9 | 1.664 | 1.295 | 1.037 | 0.877 | 0.719 | 0.659 | 0.648 | 0.687 | 0.828 |
| Mach 0.05, cfl 0.5 | 1.303 | 0.828 | 0.700 | 0.651 | 0.619 | 0.617 | 0.640 | 0.695 | 0.952 |

- **At 200 cells per wavelength the gate holds the corner**: 1.000 for every seed in all five rows, where the
  round-3 seeds are at 1.03-1.79.
- **From 50 cells per wavelength down the network gains**, up to a factor 8 at cfl 0.1 (0.13-0.15 at 12.5-25 cells).
  The exception is `eps = 1`, cfl 0.9: every seed is 0.8-1.6 % behind S2MAX at 50 and at 33 cells.
  It is better than round 3 in 43 of the 45 cells of the table (not at 25 cells, `eps = 1`, cfl 0.9, and not in the
  failing cell below).
- **At 8 cells per wavelength** it is at 0.76-0.89, where round 3 is at 1.4-3.2.
- **One cell fails: 100 cells per wavelength at cfl 0.1, 1.49-1.52 for the three seeds.** Next to it, 66.7 cells
  at cfl 0.1 is at 1.05-1.06, and one seed (r4gs2) is at 1.26 at 100 cells, Mach 0.05, cfl 0.5 (the others: 0.94,
  0.98).
- **S2MAX is not the best constant at small cfl or Mach number.** FRONT is at 0.62-0.83 from 50 to 200 cells per
  wavelength at cfl 0.1, and from 50 to 100 cells at Mach 0.05, cfl 0.5. The network, held at or near S2MAX by the
  gate, is behind FRONT in those seven cells (0.70-1.51). From 33 cells down it is ahead of FRONT in 23 of 25 cells
  (not at `eps = 1`, cfl 0.9 with 25 and 33 cells).

**The failure is a feedback through the gate.** The 100-cell wave at cfl 0.1 in the C++ (r4g, 2003 steps):

- On the exact profile `x8` is at most 0.0015: the gate passes 0.4 % of the network's deviation from the corner.
  With S2MAX the largest `x8` stays at 0.0015 for the whole run.
- With the network it grows: 0.0025 after 10 steps, 0.016 after 20, 0.21 after 50, 0.35 after 100, 0.42 after 200,
  0.44 at the end. The dose is then the network's: `s2 / (1 - x0^2)` has a median of 0.80 and reaches 1.01.
- The error at the end is 6.07e-4 against S2MAX's 4.00e-4 (1.518; the twin gives the same ratio). The level is
  raised as well (up to +0.29) but has no effect: the velocity range is zero. The FCT limiter does not act
  (`alpha = 1` at every face).
- At cfl 0.5 the largest `x8` stays at 0.21 and the error at 0.992 of S2MAX.

The gate's input is a ratio of third and fourth differences of the density to first and second ones. A dose that
differs from face to face makes a grid-scale perturbation of the density, the perturbation raises `x8`, and a larger
`x8` passes more of the network's output: the loop feeds itself until the gate is open. The measurements fit a
loop that closes when the corner damps grid-scale perturbations slowly (`mu_lo = nu^2 = 0.01` at cfl 0.1, over 2000
steps) and not otherwise; the damping itself was not measured.

**A gate with a dead zone**, `clip((x8 - LO) / (0.4 - LO), 0, 1)` in place of `min(1, x8 / 0.4)`, on r4g's weights
without retraining (twin, N = 200, the same wave; `x8 = 0.2` is 50 cells per wavelength):

| cells per wavelength, cfl | round-4 gate (`LO = 0`) | `LO = 0.05` | `LO = 0.1` | `LO = 0.2` | `LO = 0.3` |
|---|---|---|---|---|---|
| 100, cfl 0.1 | 1.518 | 1.000 | 1.000 | 1.000 | |
| 100, cfl 0.5 | 0.992 | 1.000 | 1.000 | 1.000 | |
| 66.7, cfl 0.1 | 1.065 | 1.170 | 1.286 | 1.000 | |
| 66.7, cfl 0.5 | 0.932 | | | 1.000 | 1.000 |
| 50, cfl 0.1 | 0.736 | 0.802 | 0.886 | 0.978 | |
| 50, cfl 0.5 | 0.812 | 0.812 | 0.861 | 0.979 | |
| 40, cfl 0.1 | 0.492 | | | 0.755 | 1.000 |
| 40, cfl 0.5 | 0.756 | | | 0.755 | 1.000 |
| 33.3, cfl 0.1 | 0.300 | 0.324 | 0.357 | 0.457 | |
| 33.3, cfl 0.5 | 0.669 | | | 0.655 | 0.652 |
| 25, cfl 0.5 | 0.568 | 0.567 | 0.566 | 0.564 | |
| 16.7, cfl 0.1 | 0.128 | | | 0.128 | 0.128 |

- A dead zone up to `x8 = 0.2` removes the losses at 67 and 100 cells per wavelength and gives up the gains at 50
  (0.74 and 0.81 become 0.98) and part of them at 33 and 40. A smaller dead zone makes 66.7 cells at cfl 0.1 worse
  (1.17, 1.29).
- The 17 selection problems do not move: 0.8983, 0.8981, 0.8982 for `LO` = 0, 0.1, 0.2.
- The validation pools of the periodic buckets lose 1-2 % with `LO = 0.2`: per100 0.873 to 0.893 (Fourier modes with
  k > 3: 0.706 to 0.778), per200 0.917 to 0.928 (k > 3: 0.916 to 0.998). The Riemann and long buckets are unchanged.

The dead zone is a test, not part of the operator: it was run on the twin only, by scaling the network's outputs,
on one seed and without retraining. Whether a network trained with it keeps the gains between 33 and 50 cells is
open (section 7).

### 4.6 How much of this is noise

The three final seeds differ in the network's initial weights, the training pools and the batch order; the
selection set and the recipe are the same.

- **Across seeds.** The suite score varies by 1.1 % (0.906-0.916), the selection score by 0.4 % (0.898-0.902). The
  round-3 seeds vary by 0.7 % on the same host (0.929-0.936).
- **By case.** The seeds agree to 0.015 on 14 of the 21 cases. The spread is larger on the blast (0.999-1.049), RP0
  (0.850-0.897), Toro3 (0.889-0.935), Toro4 (0.870-0.908), MovingSod (0.926-0.957), smooth at N = 200, cfl 0.4
  (0.994-1.024) and Toro5 (0.830-0.850).
- **Between the rounds.** Three seeds against three separate completely on the suite (round 4 better), on the suite
  without CollidingStreams (round 3 better) and on 16 single cases (the marked ones of section 4.2): the strongest
  statement three seeds each allow (p = 0.05, one-sided permutation test). Differences between single runs of less
  than about 1 % on the suite are within the noise: r4e against r4f (0.928 against 0.921) is such a difference.
- **Within a run.** From iteration 300 on a run's selection score stays within 0.6 % of its best (section 3.8): the
  choice of the checkpoint adds little.

## 5. What the network does

### 5.1 Two channels

One output channel at a time, the other at the corner (C++, relative to S2MAX; mean of the three seeds). The 17
selection problems and the suite's CollidingStreams at N = 200:

| problem | full network | level only | s2 only |
|---|---|---|---|
| shock tubes, p ratio 10 / 100 / 1e4 | 0.991 / 0.941 / 0.929 | 1.009 / 1.019 / 1.002 | 0.979 / 0.938 / 0.931 |
| general / transonic | 0.966 / 0.977 | 1.006 / 1.003 | 0.955 / 0.973 |
| shock collision / strong | 0.956 / 0.843 | 0.958 / 0.908 | 1.020 / 0.970 |
| expansion / near vacuum | 1.004 / 1.011 | 1.000 / 1.003 | 1.004 / 1.011 |
| moving contact / low-Mach contact / slow contact | 0.906 / 0.912 / 0.871 | 1.000 / 1.000 / 1.000 | 0.906 / 0.912 / 0.871 |
| entropy wave k = 3 / M = 0.05 | 1.003 / 1.000 | 1.000 / 1.000 | 1.003 / 1.000 |
| stagnation / stagnation_strong | 0.630 / 0.670 | 0.628 / 0.687 | 1.044 / 1.061 |
| slow shock tube | 0.822 | 0.896 | 0.980 |
| CollidingStreams (suite case at N = 200) | 0.402 | 0.417 | 1.076 |
| **geometric mean (17)** | **0.900** | **0.940** | **0.973** |

The suite's Riemann problems at N = 400:

| case | full network | level only | s2 only |
|---|---|---|---|
| Sod | 1.031 | 1.005 | 1.025 |
| Lax | 0.922 | 1.004 | 0.919 |
| Toro3 | 0.910 | 1.004 | 0.926 |
| Toro4 | 0.888 | 0.994 | 0.905 |
| Toro5 | 0.839 | 0.916 | 0.915 |
| MovingSod | 0.937 | 1.001 | 0.932 |
| RP0 | 0.880 | 1.000 | 0.880 |
| CollidingStreams | 0.374 | 0.396 | 1.063 |
| DoubleRare123 | 0.998 | 1.001 | 0.999 |
| TwoRare | 1.022 | 0.999 | 1.022 |
| **geometric mean (10)** | **0.853** | **0.904** | **0.957** |
| without CollidingStreams (9) | 0.934 | 0.991 | 0.946 |

- **The level carries the gains at rest.** With the level alone the stagnation problem (0.63) and the shock
  collision (0.96) are where both channels put them; stagnation_strong (0.687 against 0.670) and CollidingStreams
  (0.417 against 0.402 at N = 200, 0.396 against 0.374 at N = 400) are within 2-6 % of it. With `s2` alone all four are
  worse than S2MAX (1.02-1.08), as they are for the round-3 networks. On the strong collision, the slow tube and
  Toro5 the level alone is worth 8-10 %. Alone it costs up to 2 % on the tubes (1.002-1.019) and 5 % on the blast
  (section 4.4).
- **The `s2` channel carries the gains on tubes and contacts**, as in rounds 2 and 3: the tubes are at 0.93-0.98
  and the contacts at 0.87-0.91 with `s2` alone, RP0 at 0.88. On the suite's nine Riemann problems other than
  CollidingStreams it is at 0.946 alone, where the round-3 networks are at 0.906 (section 4.1).
- **Sod and TwoRare are lost in the `s2` channel**: 1.025 and 1.022 alone (both channels: 1.031 and 1.022).
- **Together the channels gain more than the product of the two alone** (0.900 against 0.915 on the selection
  problems): the strong collision is at 0.843 against 0.881, the slow tube at 0.822 against 0.878.
- On a contact in a uniform flow the level changes nothing (section 3.7): the full network and its `s2` channel
  agree to the digits shown.

### 5.2 Where the level acts

r4g (seed 0) at the last full step of eight problems (twin, N = 200; the last step of a run is cut to end at the
final time, and the floor and the frontier scale differently with the time step). The floor is
`m = nuw MU4(a)`, the frontier's dissipation `mu_lo(x0, s2)`; "beyond the corner" means `s2 > 0.76 (1 - x0^2)`:

| problem | faces with the floor above the frontier | of those, floor > 0.01 | largest floor (frontier there) | added dissipation over the frontier's, summed over the faces | faces with `s2` beyond the corner; median and largest `s2 / (1 - x0^2)` there |
|---|---|---|---|---|---|
| stagnation | 141 | 10 | 0.402 (0.0000) | 0.26 | 173; 0.84, 1.29 |
| stagnation_strong | 17 | 10 | 0.405 (0.0004) | 0.17 | 146; 1.10, 1.33 |
| CollidingStreams (suite) | 147 | 12 | 0.393 (0.0000) | 0.26 | 177; 0.99, 1.31 |
| collide_strong | 15 | 14 | 0.248 (0.0109) | 0.07 | 89; 1.15, 1.32 |
| tube_p100 | 40 | 7 | 0.243 (0.0000) | 0.08 | 131; 1.17, 1.30 |
| tube_slow | 46 | 7 | 0.088 (0.0000) | 0.36 | 138; 1.22, 1.30 |
| contact_moving | 0 | 0 | | 0 | 31; 1.03, 1.05 |
| contact_slow | 0 | 0 | | 0 | 22; 1.07, 1.09 |

- **At a shock, on the side where the gas is at rest.** The floors above 0.01 are at 7 to 14 faces of a problem, all
  within the 4-face window of a shock. The frontier's dissipation is `nu^2` of the face's own gas: next to a shock
  that runs into gas at rest, or leaves gas at rest behind, it vanishes. There the level is +0.7 to +1 and the floor
  0.2 to 0.4, up to the Courant number of the velocity jump (`nuw` = 0.38 to 0.42 at cfl 0.4): first-order upwind
  dissipation for a wave of that speed, at a few faces.
- **On the plateau behind the shocks, in proportion to the noise.** Between and at the two shocks of the stagnation
  problem and of CollidingStreams the floor is above the frontier at 141 and 147 faces, with a median of 7e-5 and
  2e-5 and a 90 % quantile of 5e-4 and 2e-4: the unit is the velocity range within 4 faces, which on the plateau is
  the amplitude of the noise itself. The level there is +0.1 to +1, and its effect dies out with the noise.
- **Nowhere on a contact in a uniform flow.** The level is above -0.999 at 31 and 22 faces of the two contacts
  (mean +0.46 and +0.66), where the unit is 1e-15 and 1e-16: no face has a floor above the frontier.
- **`s2` goes beyond the corner wherever the gate is open**, to 1.0-1.3 `(1 - x0^2)` at shocks and behind them (cap
  1.45), and only to 1.03-1.09 at the two contacts. The round-3 network r3 has 1.40 and 1.31 at the same contacts.
  - *Note added in round 5.* The 1.40 and 1.31 are r3's largest values, at single faces at the foot of the front.
    On the steep faces of a contact its `s2` is lower than round 4's (medians 0.95 and 1.04 `(1 - x0^2)` on the
    contacts of the rp100 validation pool). The round-3 network grades `s2` across the front by the smoothness of
    the density on the two sides; the round-4 networks hold it nearly constant there. The grading, not the size,
    carries the contact gain (`ROUND5.md`).

### 5.3 The loss by family of problems

The training loss relative to S2MAX on the validation pools of seed 0 (twin; 128 problems per bucket, 64 in the long
one; arithmetic means as in the objective; mean and range over three networks). The round-3 networks (r3, r3s1,
r3s2) are run as 9-input networks under the round-4 keys (section 5.4), on the round-4 host:

| bucket | family (problems) | round 3, three seeds | round 4, three seeds |
|---|---|---|---|
| per100 | box (23) | 0.908 (0.903-0.915) | 0.937 (0.937-0.938) |
| | Fourier, k <= 3 (42) | 1.533 (1.499-1.581) | 1.021 (1.018-1.025) |
| | Fourier, k > 3 (21) | 1.176 (1.122-1.267) | 0.707 (0.706-0.707) |
| | Fourier + box (16) | 1.019 (1.012-1.028) | 0.918 (0.918-0.919) |
| | Fourier + pulse (9) | 1.096 (1.053-1.165) | 0.675 (0.674-0.676) |
| | pulse (17) | 1.069 (1.027-1.132) | 0.675 (0.673-0.678) |
| | **all (128)** | **1.206** (1.175-1.252) | **0.871** (0.870-0.873) |
| per200 | box (17) | 0.886 (0.881-0.895) | 0.922 (0.921-0.922) |
| | Fourier, k <= 3 (41) | 1.405 (1.398-1.414) | 1.077 (1.073-1.078) |
| | Fourier, k > 3 (17) | 1.283 (1.254-1.323) | 0.916 (0.915-0.917) |
| | Fourier + box (17) | 1.011 (1.000-1.022) | 0.921 (0.920-0.921) |
| | Fourier + pulse (17) | 1.137 (1.090-1.209) | 0.765 (0.763-0.766) |
| | pulse (19) | 1.049 (1.014-1.105) | 0.696 (0.694-0.698) |
| | **all (128)** | **1.179** (1.159-1.208) | **0.916** (0.915-0.917) |
| rp100 | collisions (32) | 0.994 (0.994-0.995) | 1.023 (1.017-1.029) |
| | contact (15) | 0.899 (0.896-0.905) | 0.932 (0.932-0.933) |
| | general, expansions (26) | 0.974 (0.973-0.975) | 0.983 (0.979-0.989) |
| | stagnation (8) | 1.014 (1.014-1.015) | 0.804 (0.800-0.807) |
| | shock tube (47) | 0.975 (0.974-0.976) | 1.016 (0.978-1.036) |
| | **all (128)** | **0.973** (0.973-0.973) | **0.988** (0.973-0.998) |
| rp200 | collisions (38) | 0.991 (0.987-0.997) | 1.005 (0.997-1.011) |
| | contact (15) | 0.873 (0.868-0.882) | 0.923 (0.920-0.927) |
| | general, expansions (34) | 1.003 (0.999-1.005) | 1.024 (1.019-1.028) |
| | stagnation (12) | 1.017 (1.016-1.018) | 0.861 (0.860-0.862) |
| | shock tube (29) | 1.001 (0.999-1.003) | 1.014 (0.990-1.027) |
| | **all (128)** | **0.985** (0.983-0.989) | **0.989** (0.985-0.992) |
| long200 | collisions (32) | 1.014 (1.012-1.016) | 0.867 (0.858-0.871) |
| | stagnation (26) | 1.039 (1.034-1.042) | 0.637 (0.637-0.638) |
| | general, expansions (3) | 0.975 (0.973-0.976) | 1.017 (1.013-1.019) |
| | shock tube (3) | 1.005 (0.984-1.041) | 0.942 (0.940-0.944) |
| | **all (64)** | **1.022** (1.021-1.023) | **0.784** (0.779-0.787) |

- **Round 4 gains where it aimed**: collisions over a long horizon (0.64 on stagnation problems, 0.87 on the other
  collisions, against 1.01-1.04), and every periodic family with structure below the gate's resolution (pulses 0.67
  and 0.70, Fourier modes with k > 3 0.71 and 0.92). The round-3 networks lose 18-21 % on the periodic pools of this
  round: its host has the relaxed FCT bounds and a quarter of its problems are slow, and neither was in their
  training.
- **It gives back a part of round 3's gain on density jumps in a uniform flow**: boxes 0.94 and 0.92 against 0.91
  and 0.89, contacts 0.93 and 0.92 against 0.90 and 0.87.
- **On the short Riemann buckets it is at S2MAX, behind round 3** (0.988 and 0.989 against 0.973 and 0.985): 1-3 %
  worse on collisions, general states and the tubes of rp200 over 60 to 120 steps, and 4.2 % on the tubes of rp100
  (0.8 % without the one problem of the last bullet).
- **Low Fourier modes still lose** 2 % (N = 100) and 8 % (N = 200), and the loss is at small cfl: 9 % and 15 % on
  the problems with cfl < 0.3 (single problems up to 1.41-1.49), 0 % and 4 % on the others. These are waves of 33
  to 200 cells per wavelength. The feedback through the gate (section 4.5) is a part of it at most: with the dead
  zone of that section (`LO = 0.2`, r4g) the family is at 1.053 instead of 1.078 at N = 200 and unchanged at
  N = 100 (1.03). The rest is not explained.
- **One problem carries the tube rows of rp100.** A shock tube with pressure ratio 1300 and density ratio 1/54 at
  cfl 0.037 has a loss of 3.3 times S2MAX's for two seeds (1.2 for the third); without it the tubes of rp100 are at
  0.986, 0.973 and 0.988. Its 60 steps end before the shocked shell is one cell thick, and the reference is sampled
  at the cell centres: one cell decides. In the C++ the same problem at later times (waves over 5 to 35 cells) is at
  0.99-1.02 of S2MAX for r4g and r4gs1, with the level channel alone at 0.99-1.02 and the `s2` channel alone at
  0.99-1.00.

### 5.4 The round-3 network under the round-4 mapping, and a warm start from it

A round-3 network becomes a 9-input network by one zero row in its first weight matrix (`netio.widen`). Under the
round-4 keys its level stays on the frontier (a floor of zero) and its `s2` is the round-3 one, scaled by the gate.
r3 (iteration 450) run this way, against the round-4 seeds (twin, N = 200, relative to S2MAX):

| | r3 under the round-4 keys | round 4, mean of the seeds |
|---|---|---|
| moving / low-Mach / slow contact | 0.830 / 0.832 / 0.814 | 0.905 / 0.912 / 0.871 |
| stagnation / stagnation_strong | 1.084 / 1.080 | 0.630 / 0.670 |
| slow shock tube | 1.154 | 0.822 |
| shock collision / strong | 1.005 / 0.960 | 0.956 / 0.843 |
| **geometric mean (17)** | **0.978** | **0.900** |

**r4h: the round-4 recipe started from that network** (seed 0; stopped at iteration 74):

| | iteration 0 | iteration 50 |
|---|---|---|
| validation loss: per100 / per200 | 1.175 / 1.159 | 0.887 / 0.925 |
| validation loss: rp100 / rp200 / long200 | 0.973 / 0.983 / 1.021 | 0.986 / 0.988 / 1.003 |
| moving / low-Mach / slow contact | 0.830 / 0.832 / 0.814 | 0.914 / 0.912 / 0.929 |
| **sel (17)** | **0.978** | **0.980** |

Within 50 iterations the periodic validation losses fall by a quarter, and the contacts go from 0.83 to 0.91 with
them. The reading that fits both: a density jump in a uniform flow and the flank of a pulse look alike in a six-cell
stencil (`x2`, `x4`, `x5`, `x8`), so one output serves both, and the periodic buckets move it. Section 5.5 tests
this reading.

### 5.5 What telling the two apart would buy

A test without training (twin): the round-4 network everywhere, except that `s2` comes from the round-3 network of
the same seed at the faces of an isolated density front in a uniform flow,

    |sum of the signed density differences| >= 0.9 sum of their moduli   over the faces within 8 faces,
    and lam (max u - min u) < 1e-3 over the same window.

| | round 3, three seeds | round 4, three seeds | hybrid, three seeds |
|---|---|---|---|
| selection, 17 problems | 0.978 (r3 alone) | 0.900 (0.898-0.902) | 0.889 (0.886-0.895) |
| moving / low-Mach / slow contact | 0.830 / 0.832 / 0.814 (r3) | 0.905 / 0.912 / 0.871 | 0.838 / 0.840 / 0.821 |
| per100: box / pulse / all | 0.908 / 1.069 / 1.206 | 0.937 / 0.675 / 0.871 | 0.915 / 0.668 / 0.872 |
| per200: box / pulse / all | 0.886 / 1.049 / 1.179 | 0.922 / 0.696 / 0.916 | 0.887 / 0.674 / 0.908 |
| rp100: contact / all | 0.899 / 0.973 | 0.932 / 0.988 | 0.899 / 0.984 |
| rp200: contact / all | 0.873 / 0.985 | 0.923 / 0.989 | 0.873 / 0.983 |
| long200: all | 1.022 | 0.784 | 0.784 |

- The hybrid has round 3's contacts and boxes and round 4's pulses and collisions at once: 1.2 % on the selection
  set, 7 % on its three contacts.
- Windows of 4 and 16 faces give the same selection score to 3e-4 (r4g at iteration 200: 0.8948, 0.8949, 0.8951);
  the threshold (0.9 or 0.99) and the velocity tolerance (1e-3 to 0.1) do not matter either. Without the velocity
  condition the score is 0.8966.
- The hybrid is a test of the indicator, not a method: it was not run in the C++ or on the suite, and two networks
  trained apart are not a trained one. Round 5 gives the network the indicator as a tenth input (section 7).

## 6. What was not done, and what the numbers are not

- **The pressure-feature derivative is not regularised** (`ROUND3.md`, sections 6 and 8). Round 4 relies on
  `--clip-early`. No round-4 run froze. In the three final runs the global clip never acted, the per-problem clip
  acted on 7.0 to 7.6 % of the problems (4 to 10 % per bucket), and the largest batch gradient norm was 0.30 to
  0.38. Whether one of the clipped gradients was of the size that froze `r3w_poisoned` is not in the logs (they
  record the clipped norms).
- **The first-layer options of `train.py` are untested in a training run.** `--in-scale`, `--in-spread`,
  `--hidden-bias` and `--feat-grad` (per-input scales of the first layer and of its Adam steps, initial hidden
  biases, no derivative through the inputs) were written when the first map4 runs stalled; the floor's training
  derivative (section 2, item 4) removed the stall, and no run reported here uses them.
- **The suite is not a held-out test of this round's design.** Networks of four intermediate configurations were
  evaluated on it during the round (r4c at iteration 250; r4e at iteration 450; r4e's weights under the
  velocity-range unit with windows of 4 and 8 faces; r4f), and two of its cases drove changes of the operator: the
  blast (the unit of the floor, twice: sections 3.4 to 3.7) and CollidingStreams (the long bucket and the mapping).
  The final seeds differ in initialisation and data order only; their agreement measures training noise, not the
  bias of these choices.
- **The selection problems are not held out for the design either.** The two stagnation problems, the two slow
  problems and the three contacts were used to choose the mapping, the unit and its window (sections 3.2, 3.5, 3.7).
  They are disjoint from the suite, and the checkpoint of every run is selected on them.
- **Single seeds.** r4c, r4d, r4e, r4f and the four early runs are one seed each. Differences between them of the
  size of the seed noise (section 4.6) carry no information.
- **Tests on the twin only.** The hand-made rule (section 1.2), the constant floors (section 3.2), the dead-zone
  gate (section 4.5), the losses by family (section 5.3) and the hybrid (section 5.5) were run on the twin, not in
  the C++. The dead-zone gate and the hybrid are not part of the operator.
- **The references are point values.** The exact Riemann solutions are sampled at the cell centres, not averaged
  over the cells. Where a wave is thinner than a cell, one cell decides the error (section 5.3, the outlier of
  rp100).
- **A dump is of the last step**, which is cut to end at the final time: its Courant numbers are smaller than those
  of a regular step, and the floor and the frontier scale differently with them. Section 5.2 therefore uses the
  last full step, on the twin.
- **Which code ran.** The three final seeds, the resolution study and the probes used the binary of commit 548e12d
  (the operator with the tenth input of round 5, which a 9-input network does not use). The round-3 networks, r3x,
  r4e and r4f were evaluated earlier in the round, with the binaries of their time; S2MAX, FRONT and LW-FCT are
  bit-identical in all nine result files. The selection scores of the three seeds from the 548e12d binary (0.8983,
  0.9020, 0.9004) agree with the twin's of the training runs (0.8983, 0.9020, 0.9003).
- **One dimension, the first-order host.** Nothing here was run in 2D or on the second-order host.

## 7. Assessment and next steps

**What round 4 settled**
1. **Dissipation at rest can be learned, and is worth much on one kind of problem.** With a horizon of 360 steps
   and a level that is a floor, every seed learns it between iterations 50 and 100. CollidingStreams goes from 1.05
   to 0.37 of S2MAX, the stagnation problems to 0.63-0.67. The level acts at a few faces beside each shock, with
   floors up to the Courant number of the velocity jump, and on the noise behind (section 5.2).
2. **The unit of the level decides whether it is usable.** Per step, per Courant number of the fastest gas of the
   domain, per Courant number of the fastest gas nearby: each trained, each scored about 0.91 on its selection set,
   and each failed: on small time steps and on the blast, outside the set, and (the last one) on the set's own
   contacts. The velocity range within 4
   faces makes the level an artificial viscosity with a learned coefficient: independent of the time step, local,
   unchanged by a Galilean boost, zero on a contact in a uniform flow.
3. **The gate holds the corner on resolved waves**: S2MAX to three digits at 200 cells per wavelength, where every
   round-3 network lost 3-79 %. It is not the whole answer:
   - the gate's input reacts to the network's own output, and at 100 cells per wavelength and cfl 0.1 the loop
     closes (1.51);
   - S2MAX is not the best constant at small cfl: returning to it leaves the network 28 % behind FRONT at 200
     cells per wavelength and cfl 0.1.
4. **Round 3's gain on contacts was given back in part** (0.79 to 0.91; RP0 0.68 to 0.88), and with it the lead on
   the suite's other Riemann problems (0.934 against 0.906). The level is not the cause: it has no effect on a
   contact in a uniform flow. The loss is in the `s2` channel. A round-3 `s2` at isolated monotone density fronts,
   tested on the twin without training, recovers the contacts and keeps the pulses (section 5.5). Why training
   gave the round-3 `s2` up is a reading (section 5.4: one output serves density jumps and the flanks of pulses),
   not a measurement: r4h is one run of 74 iterations, in which the slow tube and the stagnation problem moved as
   well, and r3x, round 3's recipe trained on the relaxed host, has the contacts at 0.919 too.
5. **The suite score hides this.** 0.910 against 0.932 is one case; without it the order of the two rounds is
   reversed, for every seed. Neither number alone describes the round.
6. **Clipping from the first iteration was enough**: no run froze, and three seeds agree to 1.1 % on the suite.

**Open after round 4**
- **Sod, 2-5 % worse than S2MAX at every N and cfl**, and TwoRare 2 %: the `s2` channel at weak waves and
  rarefactions. Round 3 is at 0.985-1.005 on Sod.
- **The blast, 2 % worse** (level alone 5 %), with the largest spread between seeds of the suite (0.999-1.049).
- **Low Fourier modes at small cfl**, 9-15 % worse on the validation pools, of which the gate feedback explains a
  part at most (section 5.3).
- **N = 800**: the gains on the Riemann problems other than CollidingStreams shrink from 0.934 to 0.971. The
  training data stops at N = 200.
- **The pressure-feature derivative** is still not regularised.

**Next steps (round 5)**
- **A tenth input `x9`**: whether the density is monotone over the faces within 8 faces (`SPEC.md` section 17;
  `train.py --round 5`). It is the indicator of section 5.5 given to the network instead of a rule. That section's
  test (selection 0.889 against 0.900, the contacts at 0.82-0.84) measures what the indicator can buy, not what
  training will find.
- **The gate**: a dead zone (section 4.5), tested with retraining, since the untrained test costs gains between 33
  and 50 cells per wavelength.
- Every result again as a mean over three seeds, with the suite reported with and without CollidingStreams.

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 4 [--seed 1|2] \
        --out build/train/r4g --iters 600 --val-every 50 --sel-N 200 --sel-alt --save-ckpts      # r4g, r4gs1, r4gs2
    ... --round 4 --floor-du 0 ...                    # r4f: the largest x0 within 8 faces as the unit
    ... --round 4 --floor-du 0 --floor-w 0 ...        # r4e: the largest x0 of all faces
    ... --round 4 --floor-nu 0 ...                    # r4d: the floor per step (r4c: also --slow 0 --sel-set disjoint4)
    ... --round 4 --level-map 3 --gate8 0 --sel-set disjoint4 --slow 0 ...   # r4a_map3
    ... the same with --buckets per100,per200,rp100,rp200 ...                # r4_probe12 (no long bucket)
    XLA_FLAGS=... python learned/train.py ... --resume   # after an interruption: the run's arguments but --overwrite
    python learned/evaluate.py <weights> --round 4 --label R4 --extra-N 100,200,800 --extra-cfl 0.2,0.8 --out ... --md ...
    python learned/evaluate.py <weights> --round 4 --floor-du 0 [--floor-w 0] ...   # r4f [r4e]
    python learned/evaluate.py <weights> --round 4 --level-map 2 ...                # a round-3 network on the round-4 host

The checkpoints, configurations and logs are in `learned/weights/round4/`:
- the selected checkpoints of the final seeds: r4g (it 450), r4gs1 (it 500), r4gs2 (it 550);
- the checkpoints of the earlier runs that this file evaluates: r4e (it 450), r4f (it 550), r4c (it 250), r4a_map3
  (it 200), r4b_pass (it 50);
- `r3_it450_as9.txt`, the round-3 network r3 as a 9-input network (section 5.4);
- the configuration and the log of every run of section 3 and of r4h.
