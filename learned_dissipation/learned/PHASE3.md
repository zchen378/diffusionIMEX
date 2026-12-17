# Phase 3: the learned dose on the second-order host

Rounds 1 to 8 trained the dose of the operator on the first-order IMEX host. Phase 3 moves it to the upstream
second-order scheme (SSP2(3,3,2) with an implicit pressure, `host1d/upstream/1d/imex2.hpp`): the operator `ldo2`
(contract `learned/SPEC2.md`; summary in the README section "The operator on the second-order host"), its JAX twin
`learned/twin2.py`, the training `learned/train2.py` and the evaluation in C++ `learned/evaluate2.py`. This file
reports the training of three networks and their evaluation.

The operator writes the advective flux of each face with three channels, each inside a box in the face Courant
number `nu` that keeps the linearised coupled step stable: `m_h`, a fourth-difference dissipation; `mu_l = nu mu`, a
fraction of the Rusanov diffusion; `s2`, a dispersion coefficient in [1, 2]. The control is **OPT2**,
`(m_h, mu_l, s2) = (m_lo(nu), 0, 1 + nu^2)`: the lower edge of the box in `m_h` and `mu_l`, with `s2` inside the box.
`s2 = 1 + nu^2` cancels the leading dispersive error of linear advection (SPEC2 section 2); `m_h = nu^3/3` would
cancel the leading dissipative one, but `m_lo` is at or above `nu^3/3` (SPEC2 section 3), so OPT2 keeps a little of
it (mean `m_h` 0.310 against `nu^3/3` = 0.286 on the smooth test at cfl 0.95, 0.026 against 0.021 at cfl 0.4).
Without a network OPT2 is already far more accurate than the upstream scheme (`host2`) on resolved smooth flow and on
contacts, and less so on the Riemann problems (section 2.1).

The network (12 inputs, the face features of SPEC.md section 2 as in rounds 6 to 8; 32 and 32 hidden units; 3
outputs) starts as OPT2 and moves the channels inside the box: `m_h` and `mu_l` can only add dissipation, `s2` moves
both ways. Its outputs pass the resolution gate of SPEC2 section 10 (`gate8=0.75 gate8win=8 gate8lo=0.45`): where the
density is resolved the dose is OPT2's bit for bit. OPT2 and the networks run in the base configuration
(`experiments/verify_ldo2.BASE`): FCT on the density against the first-order Rusanov flux with relaxed bounds, the
positivity fail-safe `pfs=2` (SPEC2 section 11) and the pressure update `ce=1 warm=1 picard=3 pos=1 prelax=1`.

- **Weights, configurations and logs:** `learned/weights/phase3/` (`p3s0_it160.txt`, `p3s1_it160.txt`,
  `p3s2_it200.txt`, with `p3s<k>_config.json` and `p3s<k>_log.jsonl`); the evaluation of section 2 is `eval_p3.json`
  and `eval_p3.md` there.
- **Keys of the networks:** `verify_ldo2.BASE` without `dose=opt`, then
  `dose=net weights=<file> gate8=0.75 gate8win=8 gate8lo=0.45` (section 7).

## Summary

- **Training (section 1).** Three seeds of one recipe, 200 iterations each (about 30 min on 4 CPUs), starting from
  OPT2's dose. The checkpoint with the lowest geometric mean of L1(rho) relative to OPT2 on the 17 problems of the
  selection set was kept: iterations 160, 160 and 200, at 0.903, 0.914 and 0.906 of OPT2's error. At those
  checkpoints all five validation buckets are below OPT2's window error for every seed (0.907 to 0.991 over the
  seeds).
- **The suite (section 2.1).** On its 21 cases, in C++, the networks' L1(rho) is 0.873, 0.863 and 0.875 of OPT2's in
  the geometric mean (per seed; 0.870 over the seeds), and 0.130, 0.129 and 0.130 of `host2`'s (OPT2: 0.149). By
  group, relative to OPT2: contacts 0.696 to 0.708, Riemann problems 0.866 to 0.871, the two other cases 0.778 to
  0.789, smooth advection 0.981 to 1.028.
- **Case by case (section 2.2).** Each seed is more accurate than OPT2 on 14 of the 21 cases, the same 14 for the
  three seeds; the largest gains, the same six cases for every seed, are RP0 (-34 to -35 %), the three contacts (-29
  to -31 %), Sod (-29 to -30 %) and MovingSod (-25 to -27 %). Each is less accurate on the other 7: the smooth test at
  N = 100 and 200 (+0.9 to +27.3 %), DoubleRare123 (+3.0 to +5.7 %), Toro 3 (+1.8 to +2.9 %) and TwoRare (+0.1 to
  +0.2 %).
- **Other resolutions and time steps (section 2.3).** On the ten Riemann problems at N = 100, 200 and 800 and at
  cfl 0.2 and 0.8 (N = 400), 0.880, 0.880 and 0.881 of OPT2's error over the 50 runs, more accurate than OPT2 in 38,
  39 and 40 of them. The gain is larger at larger N (0.922 to 0.929 at N = 100, 0.797 to 0.807 at N = 800; not
  monotone in between for every seed); on RP0 from -16 % at N = 100 to -46 % at N = 800 (geometric means over the
  seeds). The largest loss is Toro 3 at N = 100 (+11.0 to +13.0 %).
- **Against the upstream scheme and MEC (sections 2.2, 2.3).** Over the 71 runs the networks are less accurate than
  `host2` only on Sod at N = 100 and 200 and at cfl 0.2 and 0.8 (by 3.7 to 19.8 %; OPT2 there is 1.08 to 1.65 times
  `host2`), and less accurate than the MEC correction (`MEC2`) only on Sod, in five of its six runs (all but
  N = 800; by 4.5 to 22.2 %).
- **What the networks do (section 2.4).** More `m_h`: its mean over the faces, stages and steps of a run is 0.105 to
  0.395 on the eight suite problems with shocks (the six shock tubes Sod, Lax, Toro 3, 4 and 5 and MovingSod, the
  colliding streams and the blast) against OPT2's 0.003 to 0.017. Almost no `mu_l` (means at most 0.001 in the
  suite, 0.002 over all runs), and `s2` within 0.03 of OPT2's in the suite (0.04 over all runs), mostly lower. The
  gate is closed on 56 to 74 % of the faces of the shock tubes and on 96 % of those of RP0 and the contacts.
- **Robustness (section 2.5).** No run failed a check (finite; FCT bounds kept to 1e-12; no density raised to the
  floor). But the networks bring more pressures to the positivity floor than OPT2 (5675 to 6240 floored final
  pressures over the suite, summed over the steps, against 602; most in the blast) and put more cells under the
  fail-safe (7124 to 7455 against 1065).
- **What is held out (section 3).** The suite and the 50 runs were used neither to train the networks nor to choose
  their checkpoints. They were used in the design: the base configuration was settled with suite problems among
  others; the fail-safe was designed on six expansions, among them DoubleRare123 at N = 400 (a suite case) and at
  N = 200, 800 and cfl 0.8 (three of the 50 runs), and its cost measured on the 21 cases; and checkpoints of the two
  pilot runs, one per gate, were evaluated on the 21 cases before the gate of the final runs was fixed.
- **After the evaluation (section 5).** On the smooth test the gate opens at the flat minima of the profile, where
  `x8` reads a zero of order four as an under-resolved wave. A floor on the denominator of `R4` (the ratio behind
  `x8`) relative to the local density range, tried in a copy of the operator with the trained networks unchanged,
  removes every smooth-test loss and most of the extra floored pressures in the suite, at the cost of part of the
  gain on contacts and Sod (suite 0.885 to 0.887 of OPT2's error). It was designed and measured on the suite, so it
  is not a held-out result.

## 1. Training

### 1.1 Recipe

`learned/train2.py` runs the data, the window loss, the optimiser and the loop of `train.py` (round 4 on) on the twin
of the second-order operator, with these settings (`learned/weights/phase3/p3s<k>_config.json`):

- **Data:** the five buckets of `train.BUCKETS4`: periodic problems at N = 100 (rollouts of 80 steps, windows of 40)
  and N = 200 (120, 40), Riemann problems at N = 100 (60, 30) and N = 200 (120, 40), and the long bucket of
  collisions (N = 200, 360 steps, windows of 40). The generators of round 3 with slow problems (probability 0.25, cfl
  log-uniform in [0.02, 0.3]). Pools of 1024 problems per bucket (512 for the long one) and validation sets of 64
  (32), drawn from the seed.
- **Loss:** per problem, the sum of its window errors (truncated backpropagation; the error of each window's end
  against the exact solution) over that of OPT2 on the same problem. Per iteration 16 problems of each bucket (8 of
  the long one); per-problem and global gradient clipping as in round 4; Adam, learning rate 1e-3 with a warm-up of
  30 iterations from 0.1 of it and a cosine decay to 0.05 of it.
- **Network:** 12 inputs, hidden layers of 32 and 32 units, 3 outputs. Hidden layers Glorot with gain 0.5, the last
  layer zero, so that the initial dose is OPT2's at every face. The gate of SPEC2 section 10 with `gate8=0.75`,
  `gate8win=8`, `gate8lo=0.45` (where it is closed the face contributes no gradient) and the fail-safe `pfs=2` (also
  for OPT2, the baseline of the loss).
- **Selection:** every 20 iterations, the geometric mean over the 17 problems of the set `disjoint4s` (run to their
  final time with `twin2.run` at N = 200) of L1(rho) over OPT2's. The checkpoint with the lowest value is kept. The
  second set (`--sel-alt`, the 13 problems of `disjoint`) is a subset of the first, so it is not an independent check.

### 1.2 Runs

Seeds 0, 1 and 2, 200 iterations each, 1765 to 1910 s on 4 CPUs (6.0 to 6.6 s per iteration after the first 20, 6.3 on
average, validation included), peak resident memory 4.06e6 to 4.12e6 KiB (about 4.2 GB). The `out` directories in the
stored configurations were rewritten to the repository paths. Validation (mean of the window-error ratio to OPT2 over
a bucket's validation problems; `val` is the mean of the five) and selection (geometric mean of the L1(rho) ratios) at
the kept checkpoints:

| seed | kept | selection | per100 | per200 | rp100 | rp200 | long200 | val |
|---|---|---|---|---|---|---|---|---|
| 0 | it 160 | 0.903 | 0.913 | 0.971 | 0.978 | 0.950 | 0.967 | 0.956 |
| 1 | it 160 | 0.914 | 0.940 | 0.959 | 0.969 | 0.991 | 0.949 | 0.962 |
| 2 | it 200 | 0.906 | 0.926 | 0.955 | 0.979 | 0.937 | 0.907 | 0.941 |

The selection score by iteration:

| seed | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.988 | 0.969 | 0.965 | 0.947 | 0.919 | 0.913 | 0.912 | **0.903** | 0.910 | 0.909 |
| 1 | 0.993 | 0.976 | 0.962 | 0.939 | 0.920 | 0.916 | 0.917 | **0.914** | 0.915 | 0.915 |
| 2 | 0.998 | 0.969 | 0.953 | 0.924 | 0.924 | 0.912 | 0.909 | 0.908 | 0.907 | **0.906** |

The scores level off after about 120 iterations; the last 80 iterations change them by at most 0.011. No validation
problem was invalid (non-finite) at any checkpoint.

The selection problems at the kept checkpoints (L1(rho) ratio to OPT2, seeds 0, 1, 2):

| problem | ratio | problem | ratio |
|---|---|---|---|
| tube_p10 | 0.859, 0.858, 0.863 | contact_moving | 0.822, 0.843, 0.829 |
| tube_p100 | 0.828, 0.867, 0.830 | contact_lowmach | 0.793, 0.810, 0.800 |
| tube_p1e4 | 0.861, 0.889, 0.898 | contact_slow | 1.000, 1.008, 1.006 |
| tube_slow | 0.873, 0.880, 0.856 | stagnation | 0.823, 0.795, 0.816 |
| general | 0.960, 0.956, 0.961 | stagnation_strong | 0.929, 0.914, 0.940 |
| transonic | 0.818, 0.838, 0.831 | expand | 1.006, 1.006, 1.000 |
| collide | 0.981, 0.976, 0.969 | expand_vac76 | 0.929, 1.014, 0.955 |
| collide_strong | 0.913, 0.933, 0.897 | wave_k3, wave_M0.05 | 1.000 (gate closed) |

The shock tubes, the transonic problem, the moving contacts and the stagnation problems gain 6 to 21 %, the
collisions 2 to 10 % and `general` 4 %. The two resolved waves are at OPT2's level (1.000 at every checkpoint): along
OPT2's runs of them (twin, N = 200) the window mean of `x8` is at most 0.118 (`wave_k3`) and 0 (`wave_M0.05`), below
`gate8lo = 0.45`, so the gate stays closed on all their faces and the networks' runs are OPT2's. The slow contact and
`expand` stay at OPT2's level or slightly above (1.000 to 1.008); `expand_vac76` varies between the seeds (0.929 to
1.014).

## 2. Evaluation in C++

`learned/evaluate2.py` runs the driver `main_ldo1d` on the 21 cases of the 1D suite (`experiments/run_suite.py`: ten
Riemann problems at N = 400 and cfl 0.4, the smooth test at cfl 0.95 and 0.4 with N = 100, 200 and 400, three
contacts, the colliding pulses and the Woodward-Colella blast) and on the ten Riemann problems at N = 100, 200 and
800 and at cfl 0.2 and 0.8 with N = 400 (the 50 "extra" runs). The methods are `host2`, `MEC2` (with the correction
of the MEC paper), `host2+P` (`host2` with the pressure update), OPT2 and the three networks S0, S1 and S2. The
pressure systems are solved by GMRES with a restart length of N + 8 (`grestart=N+8`, SPEC2 section 5), more than the
size of the system, so without restart; on the blast, whose system has 2N cells, the runs of OPT2 and the three
networks are bit for bit the same with `grestart=2N+8` (checked after the evaluation). The error is L1(rho) against
the exact or reference solution; ratios are combined by geometric means. Full output:
`learned/weights/phase3/eval_p3.md`.

### 2.1 The suite

Geometric means of the L1(rho) ratios (contacts once: the three contacts counted as one case; the groups: 6 smooth,
3 contacts, 10 Riemann, 2 other: the colliding pulses and the blast):

| ratio | all 21 | contacts once | smooth | contacts | Riemann | other | 50 extra runs |
|---|---|---|---|---|---|---|---|
| S0 / OPT2 | 0.873 | 0.894 | 1.028 | 0.696 | 0.866 | 0.783 | 0.880 |
| S1 / OPT2 | 0.863 | 0.881 | 0.981 | 0.708 | 0.866 | 0.778 | 0.880 |
| S2 / OPT2 | 0.875 | 0.896 | 1.022 | 0.697 | 0.871 | 0.789 | 0.881 |
| OPT2 / host2 | 0.149 | 0.133 | 0.0038 | 0.450 | 0.679 | 0.859 | 0.697 |
| S0 / host2 | 0.130 | 0.119 | 0.0039 | 0.313 | 0.588 | 0.673 | 0.613 |
| S1 / host2 | 0.129 | 0.117 | 0.0038 | 0.319 | 0.588 | 0.668 | 0.613 |
| S2 / host2 | 0.130 | 0.119 | 0.0039 | 0.314 | 0.591 | 0.678 | 0.614 |
| MEC2 / host2 | 0.833 | 0.839 | 0.647 | 0.779 | 0.902 | 1.322 | 0.908 |
| host2+P / host2 | 0.981 | 0.979 | 1.000 | 1.000 | 0.957 | 1.019 | 0.955 |

Most of the distance to `host2` is OPT2's: the networks take OPT2's 0.149 to 0.129 to 0.130. Their own gain is on the
contacts, the Riemann problems and the two other cases; on the smooth group one seed is 1.9 % better than OPT2 and two
are 2.2 and 2.8 % worse.

### 2.2 Case by case

| case | OPT2 L1(rho) | S0 | S1 | S2 | host2 | MEC2 |
|---|---|---|---|---|---|---|
| Sod | 3.452e-03 | -28.6 % | -30.1 % | -28.9 % | -28.6 % | -33.1 % |
| Lax | 5.671e-03 | -11.9 % | -11.3 % | -10.1 % | +63.6 % | +42.4 % |
| Toro3 | 3.062e-02 | +1.8 % | +2.4 % | +2.9 % | +78.6 % | +46.3 % |
| Toro4 | 3.002e-02 | -15.3 % | -14.4 % | -13.9 % | +81.5 % | +49.2 % |
| Toro5 | 1.529e-01 | -6.8 % | -6.1 % | -4.8 % | +46.0 % | +34.4 % |
| MovingSod | 2.773e-03 | -26.8 % | -26.4 % | -25.2 % | +28.1 % | +13.2 % |
| RP0 | 4.540e+00 | -34.6 % | -33.7 % | -34.3 % | +122.0 % | +71.0 % |
| CollidingStreams | 6.128e-02 | -7.2 % | -8.0 % | -8.2 % | +48.7 % | +70.7 % |
| DoubleRare123 | 4.432e-03 | +5.7 % | +3.0 % | +3.6 % | +44.4 % | +31.0 % |
| TwoRare | 4.899e-03 | +0.1 % | +0.2 % | +0.2 % | +42.3 % | +42.1 % |
| Smooth_cfl0.95_N100 | 5.408e-04 | +4.6 % | +0.9 % | +4.8 % | +5839.8 % | +4543.2 % |
| Smooth_cfl0.95_N200 | 4.609e-05 | +12.3 % | +7.9 % | +14.8 % | +24856.0 % | +16913.8 % |
| Smooth_cfl0.95_N400 | 4.321e-06 | -8.0 % | -12.3 % | -5.6 % | +76989.9 % | +50430.1 % |
| Smooth_cfl0.4_N100 | 3.763e-04 | +10.2 % | +4.0 % | +8.1 % | +7807.1 % | +4762.8 % |
| Smooth_cfl0.4_N200 | 3.049e-05 | +27.3 % | +23.4 % | +23.5 % | +35667.0 % | +19570.6 % |
| Smooth_cfl0.4_N400 | 3.199e-06 | -22.0 % | -27.5 % | -24.9 % | +98518.6 % | +61319.6 % |
| Contact_p1 | 3.782e-03 | -30.0 % | -28.7 % | -29.8 % | +122.1 % | +78.1 % |
| Contact_p1000 | 3.780e-03 | -30.8 % | -29.6 % | -30.8 % | +122.2 % | +70.4 % |
| Contact_p100000 | 3.771e-03 | -30.5 % | -29.1 % | -30.2 % | +122.7 % | +71.4 % |
| CollidingPulses | 1.121e-05 | -24.2 % | -23.1 % | -23.9 % | -23.0 % | +70.4 % |
| Blast | 5.348e-02 | -19.0 % | -21.3 % | -18.2 % | +76.1 % | +39.2 % |

(Each column: the change of L1(rho) relative to OPT2.) The 7 cases where every seed loses to OPT2 are the smooth test
at N = 100 and 200, where OPT2 is very accurate and the gate is not fully closed (sections 2.4 and 5), and three Riemann
problems with strong rarefactions: DoubleRare123 (near vacuum) and Toro 3 (pressure ratio 1e5), where the networks
also floor more pressures (section 2.5), and TwoRare. `host2` is more accurate than OPT2 on two suite cases, Sod
and the colliding pulses (OPT2 1.40 and 1.30 times `host2`); the networks bring both to 0.98 to 1.00 times `host2`.

### 2.3 Other resolutions and time steps

Per extra group (ten Riemann problems each; geometric means of the ratios):

| runs | S0 / OPT2 | S1 / OPT2 | S2 / OPT2 | OPT2 / host2 | largest loss to OPT2 |
|---|---|---|---|---|---|
| N = 100 | 0.927 | 0.929 | 0.922 | 0.758 | Toro3: +11.0, +13.0, +11.9 % |
| N = 200 | 0.878 | 0.874 | 0.867 | 0.745 | S0 DoubleRare123 +4.1 %; S1, S2 Toro3 +3.6, +1.7 % |
| N = 800 | 0.799 | 0.797 | 0.807 | 0.641 | DoubleRare123: +4.5, +3.5, +3.4 % |
| cfl 0.2 | 0.896 | 0.894 | 0.895 | 0.725 | S0, S1 DoubleRare123 +3.0, +3.3 %; S2 Toro3 +1.1 % |
| cfl 0.8 | 0.905 | 0.915 | 0.920 | 0.625 | S0, S2 Toro3 +3.1, +6.4 %; S1 DoubleRare123 +3.1 % |

Per problem, the geometric mean over the seeds of the change relative to OPT2 (in parentheses `host2` / OPT2; the
column N = 400 is the suite):

| problem | N = 100 | N = 200 | N = 400 | N = 800 | cfl 0.2 | cfl 0.8 |
|---|---|---|---|---|---|---|
| Sod | -28.9 % (0.60) | -29.6 % (0.65) | -29.2 % (0.71) | -32.1 % (0.78) | -27.9 % (0.69) | -2.4 % (0.93) |
| Lax | -4.5 % (1.37) | -5.8 % (1.54) | -11.1 % (1.64) | -19.4 % (1.79) | -4.7 % (1.53) | -10.2 % (1.53) |
| Toro3 | +11.9 % (1.54) | +2.9 % (1.46) | +2.4 % (1.79) | -5.6 % (1.93) | +0.1 % (1.67) | +3.8 % (1.58) |
| Toro4 | -5.3 % (1.56) | -14.5 % (1.44) | -14.5 % (1.81) | -22.1 % (1.95) | -6.9 % (1.71) | -5.0 % (1.71) |
| Toro5 | +0.1 % (1.30) | -5.2 % (1.27) | -5.9 % (1.46) | -13.9 % (1.71) | -4.0 % (1.36) | -4.9 % (1.81) |
| MovingSod | -23.3 % (1.08) | -26.0 % (1.14) | -26.1 % (1.28) | -25.4 % (1.40) | -24.4 % (1.17) | -12.3 % (1.61) |
| RP0 | -16.0 % (2.12) | -23.9 % (2.21) | -34.2 % (2.22) | -45.9 % (2.14) | -25.6 % (2.24) | -30.2 % (2.23) |
| CollidingStreams | -2.7 % (1.27) | -19.7 % (1.19) | -7.8 % (1.49) | -23.4 % (1.61) | -6.5 % (1.14) | -17.4 % (2.09) |
| DoubleRare123 | +0.3 % (1.41) | +1.9 % (1.67) | +4.1 % (1.44) | +3.8 % (1.48) | +1.7 % (1.45) | +0.5 % (1.47) |
| TwoRare | +2.1 % (1.50) | +1.0 % (1.43) | +0.1 % (1.42) | -2.1 % (1.34) | +0.4 % (1.41) | -3.5 % (1.43) |

On six of the ten problems the gain increases from N = 100 to N = 800 (RP0, Lax, Toro 3, 4 and 5, TwoRare; Toro 4
is level between N = 200 and 400); Sod and MovingSod stay level, the colliding streams vary, and DoubleRare123 stays
0 to 4 % behind OPT2 at every N and cfl (geometric means over the seeds; per seed -2.0 to +5.7 %). Sod is the one
Riemann problem where `host2` is more accurate than OPT2, at every N and cfl (0.60 to 0.93 of its error). The
networks recover 70 to 92 % of that gap at N = 100 and 200 and at cfl 0.2, only 19 to 41 % at cfl 0.8, and all of it
at N = 400 and 800: per seed they are 1.04 to 1.20 times `host2` at N = 100 and 200 and at cfl 0.2 and 0.8, 0.98 to
1.00 times at N = 400 and 0.86 to 0.88 times at N = 800 (the per-seed runs in `eval_p3.json`). The MEC correction is
more accurate than every network on Sod in five of its six runs (all but N = 800), by 4.5 to 22.2 %, and less
accurate than every network on the other 66 runs.

### 2.4 What the networks do

Means over the faces, stages and steps of a run (the driver's diagnostics; with the gate, `g8` is its scale, 0 where
it is closed):

| case | OPT2 `m_h` | networks `m_h` | OPT2 `s2` | networks `s2` | networks: mean `g8`, closed |
|---|---|---|---|---|---|
| Sod | 0.0046 | 0.145 to 0.164 | 1.032 | 1.023 to 1.028 | 0.30 to 0.34, 56 to 58 % |
| Lax | 0.0079 | 0.129 to 0.146 | 1.055 | 1.037 to 1.041 | 0.29 to 0.31, 61 to 63 % |
| Toro5 | 0.0140 | 0.115 to 0.132 | 1.091 | 1.088 to 1.091 | 0.22, 74 % |
| CollidingStreams | 0.0168 | 0.347 to 0.395 | 1.101 | 1.107 to 1.109 | 0.40, 58 % |
| Blast | 0.0030 | 0.151 to 0.172 | 1.025 | 1.019 to 1.023 | 0.38 to 0.43, 38 to 43 % |
| RP0 | 0.0264 | 0.040 | 1.158 | 1.156 to 1.157 | 0.02 to 0.03, 96 % |
| Contact_p1 | 0.0263 | 0.039 to 0.042 | 1.158 | 1.155 to 1.157 | 0.02 to 0.03, 96 % |
| DoubleRare123 | 0.0177 | 0.052 to 0.059 | 1.111 | 1.110 to 1.112 | 0.10 to 0.11, 83 to 84 % |
| Smooth_cfl0.95_N100 | 0.310 | 0.339 to 0.349 | 1.867 | 1.841 to 1.845 | 0.11, 69 % |
| Smooth_cfl0.4_N200 | 0.0264 | 0.050 to 0.060 | 1.159 | 1.149 to 1.151 | 0.07 to 0.08, 83 % |
| Smooth_cfl0.4_N400 | 0.0265 | 0.037 to 0.040 | 1.159 | 1.155 to 1.156 | 0.03, 91 % |

The networks act through `m_h`: where the gate is closed the dose is OPT2's, so the higher means come from the open
faces. The mean `mu_l` is at most 0.001 in the suite and 0.0019 over all 71 runs (OPT2: 0), and the mean `s2` moves by
at most 0.026 from OPT2's in the suite and 0.041 over all runs, down in 172 of the 213 network runs. On RP0 and the
contacts the gate is open on about 4 % of the faces (3.5 to 4.3 %; presumably the contact and its neighbours, not
measured face by face), and that is enough for the 29 to 35 % gain. On the smooth test the gate is open on 31 to
32 % of the faces at N = 100, 17 % at N = 200 and 9 % at N = 400 (means over the run); the networks lose at the first
two resolutions and gain at the third. Section 5 shows where the gate opens there.

### 2.5 Robustness

- **Checks.** Every run of the operator (OPT2, the networks and `host2+P`) is finite, keeps the FCT bounds to 1e-12
  and raises no stage density to the floor; the runs of `host2` and `MEC2` are finite.
- **Pressure floor.** Floored final pressures (summed over the steps; SPEC.md section 11): over the suite OPT2 602,
  the networks 5791, 6240 and 5675; over the 50 runs 3792 against 10701, 12318 and 9851. In the suite they are in
  the blast (OPT2 18, networks 3483 to 3793), DoubleRare123 (451; 1071 to 1174), the colliding streams (124; 596 to
  872), Toro 3 (9; 387 to 462) and Toro 4 (0; 18 to 42).
- **Fail-safe.** Cells at its threshold (summed over the stages): suite OPT2 1065, networks 7321, 7455 and 7124;
  50 runs 6183 against 14906, 16024 and 13593. In the suite: the blast (10; 4256 to 4357), the colliding streams (590;
  1244 to 1548), DoubleRare123 (460; 1105 to 1205), Toro 3 (5; 410 to 437) and Toro 4 (0; 9 to 12).
- **Pressure solves.** One solve in all runs reached the iteration cap of GMRES: S1 on RP0 at cfl 0.8 (the worst
  relative residual of that run is 1e-10). The largest face Courant number is 1.106, the same for OPT2 and the
  networks (Sod at cfl 0.8; 0.95 in the suite). The time step follows the solution (`dt = cfl dx / max |u|`), so the
  step counts differ: the networks take 256 to 258 steps on Sod against OPT2's 283.

The networks floor about ten times more pressures than OPT2 in the suite and still finish every run within the
checks, with lower L1(rho) on the blast and the colliding streams. The floor (`pos=1`) is part of OPT2, the networks
and `host2+P`, the fail-safe of OPT2 and the networks (SPEC2 sections 5 and 11); `host2` and `MEC2` have neither. The
counts say that the learned dose leans on them more, mostly in strong waves next to low pressures.

## 3. What is held out

The 21 suite cases and the 50 extra runs were used neither to train the networks (the training problems are drawn
from the round-3 generators) nor to choose their checkpoints (the 17 selection problems, in the twin at N = 200). They
were used in the design of phase 3:

- the base configuration (FCT relaxation, the pressure update) was settled with runs of suite problems among others;
- the fail-safe was designed on six expansions, among them DoubleRare123 at N = 400 (a suite case) and at N = 200,
  800 and cfl 0.8 (three of the 50 runs; SPEC2 section 11), and its cost measured on the 21 cases;
- before the final runs, checkpoints of both pilot runs under the gate were evaluated on the 21 cases (section 4),
  and the gate of the final runs is that of the pilot that was ahead both on the training's validation and selection
  sets and on the suite;
- after the evaluation, the diagnosis of the smooth test and the floor on the gate of section 5 were made on the
  suite and on the 50 runs.

So the suite is held out from the weights, not from the design. The numbers of section 2 are not a blind test of the
gate and the fail-safe; they are an independent test of the training given them.

## 4. How the recipe was reached

- **No gate.** Two runs without the gate (from OPT2's dose, output biases `(0, 0, 0)` and `(-0.05, -0.05, 0)`; set for
  60 iterations, stopped after 24) made the periodic problems worse within 20 iterations: the mean error ratio to OPT2
  on the validation problems of `per200` was 2.58 after 10 iterations and 17.8 after 20 (157.5 with the biases -0.05),
  while the Riemann problems stayed near OPT2 (SPEC2 section 10). OPT2 is accurate on resolved smooth flow, so small
  changes of the dose there cost a lot; the gate of the first-order operator was carried over.
- **Two gates.** Two pilot runs of 60 iterations, seed 0, with `gate8=0.4 gate8lo=0.15` and with `gate8=0.75
  gate8lo=0.45` (`gate8win=8` both), without the fail-safe. At iteration 60 the second was ahead on validation (0.975
  against 0.991; the first ended above OPT2 on `per200`, 1.033) and selection (0.962 against 0.978).
- **Fail-safe.** Checkpoints of both pilots left the FCT bounds or ended non-finite on DoubleRare123 although their
  dose stays inside the box; the least dissipative corner of the box fails in the same way without a network. The
  fail-safe `pfs=2` (SPEC2 section 11) was designed on six expansions with OPT2 and six pilot checkpoints.
- **Suite runs of the pilots** (C++, 21 cases, GMRES restarted every 30 iterations, the driver's default; `evaluate2.py`
  now passes `grestart=N+8`; geometric mean of L1(rho) over OPT2's): with `pfs=2` for both, the first pilot at
  iteration 60 0.922, the second at iterations 40 and 60 0.920 and 0.907. Without the fail-safe (against OPT2 without
  it) the first pilot at iteration 40 0.946 over the 21 cases, although it left the FCT bounds on DoubleRare123 by
  1.2e-5, and the second at iteration 60 0.902 over 20 cases, without DoubleRare123, where it ended non-finite.
- **Final recipe.** The second gate, the fail-safe, 200 iterations, three seeds. The kept checkpoints of the final
  runs reach 0.863 to 0.875 on the suite (with GMRES without restart), against 0.907 for the best pilot checkpoint
  with the fail-safe (60 iterations).

## 5. After the evaluation: the gate on the smooth test

The networks lose 0.9 to 27.3 % to OPT2 on the smooth test at N = 100 and 200, where OPT2's error is small (3.0e-5
to 5.4e-4), so small changes of the dose cost a lot: the failure the gate was introduced against. Where the gate
opens there was measured after the evaluation, on the last stage of S0's runs (`dump=` and `dumpstate=`; cfl 0.4 and
0.95, N = 100, 200 and 400): only around the two minima of the profile `2 + sin^4(pi x)`, at x = 0 and x = +-1, on
15 to 19 faces around each (the width of the window, 17 faces), 30 to 38 faces in all. There the density is within
6.8e-2 (N = 100), 7.6e-3 (N = 200) and 5.1e-4 (N = 400) of its minimum, for a range of 1, and every face of those
stages where FCT limits the flux (2 to 8) is in that set. The minima are zeros of order four of `rho - min rho`:
within a few cells of them the first to fourth differences of the density that `x8` compares (SPEC.md section 2) are
all of the order of `dx^4`, so `R4` is of order one at every resolution and `x8` reads the flat minimum as an
under-resolved wave. The training data contain resolved smooth profiles (the low modes of `per100` and `per200`, 33
to 200 cells per wavelength) but no such flat extrema.

A floor on the gate was then tried in a copy of the operator (scratch, not in the repository): the denominator of
`R4` gets `(kappa r)^2` added, `r` the range (maximum minus minimum) of the density over the 32 cells around the face,
so that a face counts as under-resolved only where its third and fourth differences are comparable with `kappa` times
the local density range; the window mean and the gate are unchanged. With the three networks as trained (without the
floor), geometric means of L1(rho) over OPT2's (per seed, or the range `a-b` over the seeds):

| `kappa` | suite (21) | smooth | contacts | Riemann | other | 50 runs | largest loss |
|---|---|---|---|---|---|---|---|
| 0 (section 2) | 0.873, 0.863, 0.875 | 0.981-1.028 | 0.696-0.708 | 0.866-0.871 | 0.778-0.789 | 0.880-0.881 | +27.3 % |
| 0.01 | 0.884, 0.881, 0.884 | 1.000 | 0.751-0.754 | 0.877-0.884 | 0.782-0.797 | not run | +2.5 % |
| 0.03 | 0.885, 0.886, 0.887 | 1.000 | 0.790-0.795 | 0.873-0.880 | 0.761-0.777 | 0.887-0.889 | +3.5 % |

(The largest loss to OPT2 of a single run: over the 71 runs, at `kappa = 0.01` over the 21 cases.) With
`kappa = 0.03` the gate is closed on every face of the smooth test (L1(rho) equal to OPT2's), the networks are more
accurate than OPT2 in 47, 45 and 43 of the 50 runs (38, 39 and 40 without the floor), and they lean less on the floor
and the fail-safe: floored final pressures over the suite 1328, 2071 and 2003 (without the floor 5791, 6240 and 5675;
OPT2 602), over the 50 runs 6966, 8952 and 7304 (10701, 12318 and 9851; OPT2 3792); fail-safe cells over the suite
1746, 2333 and 2431 (7321, 7455 and 7124; OPT2 1065). Toro 3 turns from a loss into a gain (S0 in the suite: +1.8 %
becomes -15.9 %; every extra run of Toro 3 gains). The price is on the problems where the gain was largest: for S0 in
the suite, Sod -28.6 % becomes -14.2 %, RP0 -34.6 % becomes -23.0 % and the contacts -30.0 to -30.8 % become -20.4 to
-20.6 %. `kappa` was chosen on the suite, and the networks were trained without the floor; training under it is the
obvious next round.

## 6. What was not done, and what the numbers are not

- **The smooth test at N = 100 and 200.** Section 5 locates the loss; more weight on resolved smooth periodic
  problems, a gate on `nu` as well, and training under the floor of section 5 were not tried.
- **Expansions.** DoubleRare123 is 0 to 4 % behind OPT2 at every resolution (geometric means over the seeds; per
  seed -2.0 to +5.7 %), Toro 3 up to 13 % at N = 100, and the networks floor more pressures in near-vacuum and
  strong-shock problems (section 2.5). The training data contain expansions (`expand` in train.py), and the
  selection set has two (`expand` 1.000 to 1.006, `expand_vac76` 0.929 to 1.014); no term of the loss or input of
  the network addresses the floor.
- **Sod.** The networks are 4 to 20 % behind `host2` at N = 100 and 200 and at cfl 0.2 and 0.8, and behind MEC2 in
  five of six runs.
- **One recipe.** Three seeds of one recipe (200 iterations, 12 inputs, the round-4 data: the round-3 generators with
  slow problems); no longer runs, no warm start from the first-order networks, no other input sets, no other
  selection set. The seeds differ by up to 1.4 % on the suite (0.863 to 0.875).
- **Diagnostics are mostly whole-run means.** Apart from the last stages of the smooth test above, the dose was not
  examined face by face (what the dose is at a contact, where the gate opens on RP0); the claims of section 2.4
  about open faces follow from the closed gate returning OPT2's dose.
- **Independent check.** An independent reader checked this file against the stored data and logs (as for
  ROUND7.md and ROUND8.md); it found two wrong statements (the share of the gap to `host2` recovered on Sod, and
  "training problems at these resolutions were not tried") and rounding and wording slips, corrected here. The
  diagnosis of the smooth test, the floor on the gate and the check of the blast's GMRES were added afterwards and
  were not checked by that reader.
- **Not done:** the second-order operator in two dimensions and in the multiphase solver.

## 7. Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train2.py \
        --out learned_dissipation/build/train/p3s0 --iters 200 --val-every 20 --save-ckpts --sel-alt \
        --gate8 0.75 --gate8win 8 --gate8lo 0.45 --seed 0       # seeds 0, 1, 2: about 30 min each, 4.2 GB

    W=learned_dissipation/learned/weights/phase3
    python learned_dissipation/learned/evaluate2.py $W/p3s0_it160.txt $W/p3s1_it160.txt $W/p3s2_it200.txt \
        --label S0,S1,S2 --keys gate8=0.75,gate8win=8,gate8lo=0.45 --extra-N 100,200,800 --extra-cfl 0.2,0.8 \
        --jobs 4 --timeout 3600 --out learned_dissipation/build/eval/p3.json \
        --md learned_dissipation/build/eval/p3.md                 # about 20 min on 4 cores
    python learned_dissipation/learned/evaluate2.py --from-json $W/eval_p3.json   # the tables of section 2.1

    # one network on one case (from learned_dissipation/, after evaluate2.py or run_suite.py has built the driver)
    build/main_ldo1d sod 400 ldo2 slope=flux fct=1 fctrelax=0.25 fctratio=0.5 relfloor=0.5 pfs=2 ce=1 warm=1 \
        picard=3 pos=1 prelax=1 dose=net weights=learned/weights/phase3/p3s0_it160.txt gate8=0.75 gate8win=8 \
        gate8lo=0.45 grestart=408 out=build/runs/sod_p3s0.bin
