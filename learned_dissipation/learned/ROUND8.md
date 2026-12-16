# Round 8 of the learned dose

Round 7 left one result that it put down to the training. At cfl 0.9 its networks were 1 to 3 % above S2MAX on
resolved waves of 29 to 67 cells per wavelength, where the networks of round 6 under the same gate were at most 0.8
% above (`ROUND7.md`, sections 7.5 and 9). Round 8 started from those cells. It found two things, and neither is
about the networks.

- **The first five steps.** Since round 1 every method of this operator takes the host's dose (upwind) in its first
  five steps. On a resolved wave at cfl 0.9 those five steps are 40 to 91 % of S2MAX's error at T = 1, and on the
  smooth test at cfl 0.95 83 to 86 %. The rule was this project's: the upstream host changes only its time step in
  those steps, and the correction of the MEC paper acts from the first one.
- **The corner.** Where the density is resolved the gate returns the network to the corner, `s2 = 0.75 (1 - nu^2)`
  (S2MAX). The corner is not the best control on the frontier of the exact set. The best one for a step on a mode
  has a closed form in the face Courant number and the resolution of the density.

Round 8 changes the operator in both points and trains under it.

- **Operator.** New keys, all off by default (`SPEC.md`, section 20): `sdose=1`, the operator's dose from the first
  step; `gateopt=1 optwin=8`, under the closed gate the network returns to the one-step control in place of the
  corner; and for the doses without a network `s2opt=1`. **S2OPT** is `dose=lw s2opt=1 optwin=8`: the frontier with
  the one-step control at every face, a control without a network and without a fitted constant.
- **Training.** `train.py --round 8`; evaluation `evaluate.py --round 8`. The data, the loss and the recipe are
  round 7's. Every method, the baseline of the loss included, takes its dose from the first step.
- **Weights, configurations and logs** of every run reported here: `learned/weights/round8/`.

## Summary

- **The first five steps (section 1).** Since round 1 every method of this operator took the host's dose (upwind)
  in its first five steps. The rule is this project's: the upstream host changes only its time step there, and the
  correction of the MEC paper acts from the first step.
  - Five upwind steps at the acoustic time step take a share of a mode's amplitude that the symbol gives in closed
    form. Added in quadrature to the error of the run without them, that estimate is S2MAX's measured error within
    0.4 % from 50 cells per wavelength up. At cfl 0.9 and T = 1 the five steps are 91, 83, 66 and 40 % of S2MAX's
    error at 200, 100, 50 and 25 cells per wavelength.
  - On the smooth test at cfl 0.95 S2MAX keeps 14 to 17 % of its error when its dose acts from the first step. The
    gap to MEC on that test in rounds 1 to 7 (7.1 to 8.0 times MEC's error) was the five steps: without them S2MAX
    has 1.33, 1.18 and 0.99 times MEC's error at N = 100, 200 and 400.
  - The five steps also explain two results of round 7: the three cells of its wave table above S2MAX at cfl 0.9,
    and the scan in which no constant above the corner beat the corner on long waves at large time steps.
  - New key `sdose=1`: the operator's dose from the first step, for every method. The five steps at the acoustic
    time step stay.
- **The one-step control (section 2).** Above the corner the frontier of the exact set trades dispersion for
  dissipation, and the dissipation is second order in the distance from the corner where the dispersion is first
  order: the corner is never the best point. The best point for one step on one mode is the real root of a cubic,
  `v1(nu, R)`, in the Courant number and the resolution of the mode. No constant is fitted.
  - **S2OPT** (`dose=lw s2opt=1 optwin=8`) is the frontier with that control at every face, the resolution read
    from the density over a window of 8 faces. On 25 cells of the wave table (five resolutions, five Courant
    numbers) it is at 0.508 of S2MAX's error in the geometric mean; the best constant of each cell, chosen with the
    wavelength known, is at 0.491.
  - On the suite S2OPT is at 0.854 of S2MAX's error and over the 71 runs of the suite and the sweeps at 0.932;
    FRONT, the constant control of rounds 2 to 7, at 0.891 and 0.952. It is worse than S2MAX in 16 runs of three
    problems: the colliding streams, Sod and TwoRare.
- **Under the gate (section 3).** `gateopt=1 optwin=8`: where the gate closes the network returns to the one-step
  control in place of the corner; where it is open the dose is the network's, bit for bit. The networks of round 7,
  not retrained, relative to S2MAX with the same startup rule:
  - suite 0.849 as run in round 7, 0.792 with `sdose=1`, **0.758 (0.755-0.761) with `sdose=1` and the control**;
    the 71 runs 0.846, 0.829 and 0.818.
  - Both steps act on smooth flow: the smooth test at cfl 0.95 goes from 1.006 to 0.786 and 0.677, at cfl 0.4 from
    0.891 to 0.701 and 0.598. The contacts (0.683), the Riemann problems (0.824) and the sweeps (0.845) are the
    same under the three operators.
  - In their own errors, without a baseline: under the operator of round 8 the networks have 0.667 of the error
    they had in round 7 on the suite (geometric mean), a tenth on the smooth test at cfl 0.95 (0.102) and 0.584 at
    cfl 0.4; on the contacts and the Riemann problems the error is the same (1.000 and 0.997).
- **Training under the new operator (section 4).** Six runs with round 7's recipe, two per seed: from the distilled
  networks of round 6, as round 7 started (`r8d`, `r8ds1`, `r8ds2`), and from the networks of round 7 (`r8e`,
  `r8es1`, `r8es2`). The rule for the network of a seed, the lowest selection score over both runs, was fixed
  before the second set had a result, when the wave tables at T = 1 of `r8d` and of the networks of round 7 were
  already on disk (section 4.1).
  - On the selection set the runs from the distilled networks come down from 0.832-0.833 to 0.8305 / 0.8310 /
    0.8305. The networks of round 7 under the new operator start at 0.8274 / 0.8279 / 0.8268, and every later
    checkpoint of those runs is at 0.8293 or above. **By the rule the networks of round 8 are the networks of round
    7**: the same weights, run with the keys of round 8.
  - From either start training arrives at the same place: at iteration 300 the two moving contacts of the selection
    set are at 0.71-0.73 (the distilled networks start at 0.73-0.75, the networks of round 7 at 0.69-0.71), the
    periodic validation pools are better than at the start, and the selection score of the six runs is 0.830-0.832.
- **Result (section 5; C++, round-4 host, three seeds, relative to S2MAX with `sdose=1`).**
  - Suite **0.758** (0.755-0.761), the 71 runs 0.818; S2OPT 0.854 and 0.932. Against S2OPT the networks are at
    0.888 and 0.879. Better than S2MAX on 18 of the 21 cases for every network, better than S2OPT on 13 or 14
    (counts of cases and runs are by any amount).
  - The networks trained under the operator from the distilled ones (the trained set) are level: suite 0.760
    (0.757-0.762), 71 runs 0.821. Every network against every network by more than 0.003: round 8 is better on the
    contacts (0.683 against 0.706) and on Toro3 (0.873 against 0.893), the trained set on the smooth test at cfl
    0.4 (0.581 against 0.598).
  - **Resolved waves, 45 cells at T = 1**: S2OPT 0.495, round 8 0.468, the trained set 0.442. Round 8 is above
    S2OPT in 17 cells (every network, by more than 0.003 of S2MAX's error, as for every count of cells): in 11 of
    the 15 between the closed and the open gate, by up to 20 %, and in 6 of the 20 under the open gate, by up to 61
    %. The trained set is above S2OPT in 12 cells, 10 of them between the gates, by at most 4.3 %. In 30 cells at T
    = 4 and 16 the trained set is better than round 8 in 12 and worse in 5, and round 8 has one cell with a network
    above S2MAX (12.5 cells per wavelength, where no method keeps the wave).
  - Sod (1.022) and TwoRare (1.027) are still worse than S2MAX, in 11 or 12 of their 12 runs for every network.
    S2OPT is worse than S2MAX on both too (1.009 and 1.013).
  - All run checks pass, and no pressure is clipped at the floor.
- **Against the correction of the MEC paper (section 5.5).** On the 21 cases round 8 has **0.384** (0.383-0.386) of
  MEC's error and is better than MEC in each case, for every network. S2OPT, without a network, has 0.433 and is
  better in each case as well. In round 7 the networks were at 7.1 to 8.1 times MEC's error on the smooth test at
  cfl 0.95: the five steps.
- **Where the network adds to the control, and where it does not (sections 3.2, 4.3 and 5.2).** On smooth flow the
  gain is the control's: against S2OPT the networks are at 0.966 and 0.990 on the smooth test, and on Fourier data
  with k <= 3 of the validation pools they are level with it or behind (0.555 against 0.550 at N = 100, 0.674
  against 0.658 at N = 200). What the network adds is at jumps: the contacts (0.753 of S2OPT's error), the
  colliding streams, RP0 and the strong shocks of the suite; boxes, pulses and stagnation in the validation pools.
  It is behind S2OPT on tubes, collisions and expansions of the Riemann pool at N = 100, where one slow tube is at
  2.19 times S2MAX's loss (a second one is at 0.83 for this network and at 2.6 for the other three networks of
  section 4.3).
- **Limits (section 6).** The second set of runs was added after a result, with the rule fixed before its own
  results and after the wave tables of `r8d` were on disk. The rule decides on the selection set, which has one
  resolved wave where the gate is partly open and none where it is open, and it does not see what the trained set
  gains on waves. The control is the optimum of one step on one mode to leading order. The smooth test and the wave
  table are not held out from the design: the startup rule was found and the control derived on such flow.
- **Next (section 7).** The control as the base of the `s2` channel, so that a zero output of the network is S2OPT
  at every face; a term against harm; the control beyond leading order. The larger step is the host: second order,
  two dimensions.

## 1. The startup steps

### 1.1 The rule

`ldo1d::run` takes the time step of the upstream host: the acoustic one, `cfl dx / max(|u| + c)`, in the first 5
steps and the convective one, `cfl dx / max|u|`, after them. Since round 1 this operator also set the dose of every
method to the host's in those steps (`a = 0`, `s2 = 0`: upwind; `SPEC.md`, section 4).

The second part is not the upstream host's. In `host1d/upstream/1d/imex1.hpp` only the time step depends on the
step number, and the learned correction of the MEC paper acts from the first step. In rounds 1 to 7 every method of
this operator was therefore upwind in its first five steps, and the baseline `MEC` was not.

### 1.2 Five upwind steps on a resolved wave

The entropy wave of the resolution study: `rho = 1 + 0.3 cos(2 pi k x)`, `u = 1`, `p = 1`, N = 200, `eps = 1`, the
round-4 host, the L1 density error at T = 1. The largest sound speed is `sqrt(1.4 / 0.7)`, so the acoustic step is
at the Courant number `cfl / (1 + sqrt(2))`: the measured `dt / dx` is 0.3728 at cfl 0.9, 0.2071 at cfl 0.5 and
0.0414 at cfl 0.1.

One upwind step multiplies the amplitude of a mode by `|G| = sqrt(1 - 4 nu (1 - nu) S)` with `S = sin^2(phi / 2)`;
a Lax-Wendroff step by `sqrt(1 - 4 nu^2 (1 - nu^2) S^2)`. To leading order five upwind steps take `10 nu (1 - nu)
S` of the amplitude and five Lax-Wendroff steps nothing. A cosine of amplitude 0.3 that has lost the fraction `d`
of its amplitude has the L1 error `0.3 d (2 / pi)`.

| cfl | Courant number of the five steps | cells per wavelength | five upwind steps, estimate | S2MAX with `sdose=1`, measured | the two in quadrature | S2MAX, measured | difference |
|---|---|---|---|---|---|---|---|
| 0.9 | 0.373 | 200 | 1.102e-04 | 9.719e-06 | 1.106e-04 | 1.106e-04 | +0.0 % |
| 0.9 | 0.373 | 100 | 4.406e-04 | 7.794e-05 | 4.474e-04 | 4.470e-04 | +0.1 % |
| 0.9 | 0.373 | 50 | 1.761e-03 | 6.296e-04 | 1.870e-03 | 1.864e-03 | +0.3 % |
| 0.9 | 0.373 | 25 | 7.015e-03 | 5.210e-03 | 8.738e-03 | 8.631e-03 | +1.2 % |
| 0.5 | 0.207 | 200 | 7.738e-05 | 3.709e-05 | 8.581e-05 | 8.590e-05 | -0.1 % |
| 0.5 | 0.207 | 100 | 3.094e-04 | 2.973e-04 | 4.291e-04 | 4.302e-04 | -0.2 % |
| 0.5 | 0.207 | 50 | 1.237e-03 | 2.397e-03 | 2.697e-03 | 2.703e-03 | -0.2 % |
| 0.5 | 0.207 | 25 | 4.927e-03 | 1.972e-02 | 2.032e-02 | 2.020e-02 | +0.6 % |
| 0.1 | 0.041 | 200 | 1.871e-05 | 4.888e-05 | 5.234e-05 | 5.246e-05 | -0.2 % |
| 0.1 | 0.041 | 100 | 7.482e-05 | 3.918e-04 | 3.988e-04 | 3.998e-04 | -0.2 % |
| 0.1 | 0.041 | 50 | 2.990e-04 | 3.156e-03 | 3.170e-03 | 3.175e-03 | -0.2 % |
| 0.1 | 0.041 | 25 | 1.191e-03 | 2.588e-02 | 2.590e-02 | 2.585e-02 | +0.2 % |

- **The estimate is S2MAX's error.** Added in quadrature to the error of the run with the corner in the five steps
  (`sdose=1`, section 1.5), it gives S2MAX's measured error within 0.4 % from 50 cells per wavelength up, in all
  nine cases, and within 1.3 % at 25. On 200 cells per wavelength at cfl 0.9 the estimate of the five steps is
  1.10e-4 and the measured error 1.11e-4; with the corner in all 226 steps of the run the error is 9.7e-6.
- **In quadrature, because the two errors are of different kinds.** The five steps take amplitude. The corner's own
  error is a phase error to leading order (section 2.1), and on a cosine a loss of amplitude and a shift of phase
  are orthogonal.

The share of the five steps in S2MAX's error, `1 - E(sdose=1) / E`, in % (cells per wavelength in the header):

| | cfl 0.9: 200 | 100 | 50 | 25 | cfl 0.5: 200 | 100 | 50 | 25 | cfl 0.1: 200 | 100 | 50 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T = 1 | 91 | 83 | 66 | 40 | 57 | 31 | 11 | 2 | 7 | 2 | 1 | 0 |
| T = 4 | 67 | 43 | 18 | 4 | 11 | 3 | 1 | -1 | 1 | 0 | 0 | 0 |
| T = 16 | 19 | 6 | 1 | -1 | 1 | 0 | 0 | -1 | 0 | 0 | 0 | 0 |

- **At cfl 0.9 and T = 1 the five steps are 91, 83, 66 and 40 % of the error** at 200, 100, 50 and 25 cells per
  wavelength; at cfl 0.5 57 to 2 %; at cfl 0.1 7 % and less.
- **The share falls as the run gets longer**, because the error of the five steps is fixed and the rest grows: at T
  = 16 it is 19 % on 200 cells per wavelength at cfl 0.9 and 6 % or less elsewhere. Where the entry is negative the
  run with the host's dose in the five steps has the smaller error, by 1.4 % at most (25 cells per wavelength).
- **The five steps at the acoustic time step are kept.** With `sdose=1` S2MAX's error is 3.1 to 3.2 % above that of
  a run without startup steps (`startup=0`) at cfl 0.9 and T = 1, 0.15 % at cfl 0.5, and the same at cfl 0.1; at T
  = 16, 0.2 % at cfl 0.9.

### 1.3 Why the corner looked like the best control

A scan of constants `s2 = v (1 - nu^2)` on the frontier, with the host's dose in the five steps, finds that a `v`
above the corner (`v = 3/4`) loses to it on the longest wave at cfl 0.3 and above (`ROUND7.md`, section 9). The
five steps explain that result. A control above the corner trades dispersion for dissipation (section 2.1): part of
its own error is a loss of amplitude. That part adds to the loss of the five steps linearly, where the corner's
phase error adds in quadrature.

For the one-step control of section 2 the damping share of its own error is `r = q / sqrt(1 + q^2)` with `q =
sqrt(w / (2 (1/4 - w)))` and `w = v1 - 3/4`. With `D` the estimate of section 1.2 and `e` the measured error of
S2OPT with `sdose=1`, the error of S2OPT with the host's dose in the five steps should be `sqrt((D + r e)^2 + (1 -
r^2) e^2)`:

| T | cfl | cells per wavelength | `w` | damping share `r` | S2OPT, predicted | measured | difference | S2OPT / S2MAX, predicted | measured |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.9 | 200 | 0.040 | 0.30 | 1.130e-04 | 1.128e-04 | +0.1 % | 1.021 | 1.020 |
| 1 | 0.9 | 100 | 0.062 | 0.37 | 4.670e-04 | 4.653e-04 | +0.4 % | 1.044 | 1.041 |
| 1 | 0.9 | 50 | 0.092 | 0.48 | 1.992e-03 | 1.968e-03 | +1.3 % | 1.066 | 1.056 |
| 1 | 0.9 | 25 | 0.132 | 0.60 | 8.768e-03 | 8.320e-03 | +5.4 % | 1.003 | 0.964 |
| 1 | 0.5 | 200 | 0.053 | 0.34 | 9.258e-05 | 9.224e-05 | +0.4 % | 1.079 | 1.074 |
| 1 | 0.5 | 100 | 0.079 | 0.43 | 4.499e-04 | 4.459e-04 | +0.9 % | 1.049 | 1.037 |
| 1 | 0.5 | 50 | 0.116 | 0.55 | 2.347e-03 | 2.302e-03 | +2.0 % | 0.870 | 0.852 |
| 1 | 0.5 | 25 | 0.161 | 0.69 | 1.206e-02 | 1.141e-02 | +5.7 % | 0.594 | 0.565 |
| 1 | 0.1 | 200 | 0.125 | 0.58 | 4.226e-05 | 4.170e-05 | +1.3 % | 0.807 | 0.795 |
| 1 | 0.1 | 100 | 0.171 | 0.72 | 2.232e-04 | 2.199e-04 | +1.5 % | 0.560 | 0.550 |
| 1 | 0.1 | 50 | 0.212 | 0.86 | 1.055e-03 | 1.038e-03 | +1.6 % | 0.333 | 0.327 |
| 1 | 0.1 | 25 | 0.237 | 0.95 | 4.681e-03 | 4.494e-03 | +4.2 % | 0.181 | 0.174 |
| 4 | 0.9 | 200 | 0.040 | 0.30 | 1.240e-04 | 1.237e-04 | +0.2 % | 1.064 | 1.063 |
| 4 | 0.9 | 100 | 0.062 | 0.37 | 5.755e-04 | 5.719e-04 | +0.6 % | 1.075 | 1.070 |
| 4 | 0.9 | 50 | 0.092 | 0.48 | 2.915e-03 | 2.861e-03 | +1.9 % | 0.965 | 0.952 |
| 4 | 0.9 | 25 | 0.132 | 0.60 | 1.515e-02 | 1.417e-02 | +6.9 % | 0.705 | 0.671 |
| 4 | 0.5 | 200 | 0.053 | 0.34 | 1.665e-04 | 1.658e-04 | +0.4 % | 0.996 | 0.991 |
| 4 | 0.5 | 100 | 0.079 | 0.43 | 1.047e-03 | 1.040e-03 | +0.6 % | 0.853 | 0.847 |
| 4 | 0.5 | 50 | 0.116 | 0.55 | 6.444e-03 | 6.357e-03 | +1.4 % | 0.668 | 0.660 |
| 4 | 0.5 | 25 | 0.161 | 0.69 | 3.503e-02 | 3.385e-02 | +3.5 % | 0.447 | 0.437 |
| 4 | 0.1 | 200 | 0.125 | 0.58 | 1.253e-04 | 1.257e-04 | -0.3 % | 0.638 | 0.640 |
| 4 | 0.1 | 100 | 0.171 | 0.72 | 7.083e-04 | 7.038e-04 | +0.6 % | 0.451 | 0.448 |
| 4 | 0.1 | 50 | 0.212 | 0.86 | 3.395e-03 | 3.367e-03 | +0.8 % | 0.269 | 0.267 |
| 4 | 0.1 | 25 | 0.237 | 0.95 | 1.501e-02 | 1.471e-02 | +2.0 % | 0.147 | 0.144 |

- **The prediction holds within 2 % from 50 cells per wavelength up** in the 18 cases (T = 1 and 4), and
  overestimates by 2 to 7 % at 25.
- **It reproduces the ratios that made the corner look best.** With the host's dose in the five steps S2OPT is
  above S2MAX at T = 1 in five cells, by 2 to 7 %: at cfl 0.9 on 200, 100 and 50 cells per wavelength and at cfl
  0.5 on 200 and 100 (predicted 1.021 to 1.079, measured 1.020 to 1.074). At T = 4 and cfl 0.9 it is still above
  (1.06 and 1.07 on 200 and 100). With the dose from the first step it is 13 to 34 % below S2MAX in the same five
  cells (section 2.3).
- A scan with the dose from the first step finds a constant above the corner best in every cell (section 2.2).

### 1.4 The suite and the sweeps

The baselines of `evaluate.py` with `sdose=1` against the same baselines with the host's dose in the five steps:
geometric means of the ratio of the L1 density errors, C++.

| runs | LW-FCT | S2MAX | FRONT | S2MAX: range over the runs |
|---|---|---|---|---|
| the 21 cases | 0.909 | 0.747 | 0.685 | 0.140-1.017 |
| smooth test, cfl 0.95 (3) | 0.516 | 0.151 | 0.110 | 0.140-0.168 |
| smooth test, cfl 0.4 (3) | 0.992 | 0.870 | 0.653 | 0.867-0.875 |
| contacts (3) | 1.000 | 0.999 | 1.000 | 0.998-1.000 |
| Riemann problems (10) | 1.002 | 0.997 | 0.996 | 0.977-1.017 |
| pulses and blast (2) | 0.998 | 1.001 | 1.001 | 1.000-1.003 |
| Riemann problems, other N and cfl (50) | 1.006 | 1.000 | 0.998 | 0.970-1.045 |

- **The smooth test at cfl 0.95.** S2MAX keeps 14 to 17 % of its error: 83 to 86 % of the error that rounds 1 to 7
  report for it on this test were the five steps. LW-FCT keeps half, FRONT a tenth to a seventh.
- **The smooth test at cfl 0.4.** S2MAX keeps 87 %, FRONT 62 to 70 %, LW-FCT 99 %.
- **The contacts, the pulses and the blast** do not change (0.3 % at most).
- **The Riemann problems change in both directions.** Over the 60 runs (the suite and the sweeps) S2MAX's geometric
  mean is 1.000, with a range of 0.970 to 1.045: seven runs are more than 1 % worse with `sdose=1` and six more
  than 1 % better. Worse by more than 2 %: Toro3 at N = 100 and 200 (4.5 and 2.3 %) and Sod at cfl 0.2 (3.1 %).
  Better by more than 2 %: the moving Sod tube at all four N (2.1 to 3.0 %). FRONT's range over the 60 runs is
  0.972 to 1.034, LW-FCT's 0.951 to 1.094 (seven runs of DoubleRare123, MovingSod and TwoRare above 1.045). Whether
  the five upwind steps damp a start-up error of the initial jump in the first group was not examined.

The smooth test against the correction of the MEC paper (`MEC`: the upstream host with its learned correction,
which `sdose` does not touch), L1 density error:

| smooth test | MEC | S2MAX, the host's dose in the first five steps | S2MAX, `sdose=1` | S2OPT, `sdose=1` | S2MAX / MEC before | S2MAX / MEC | S2OPT / MEC |
|---|---|---|---|---|---|---|---|
| cfl 0.95, N = 100 | 5.143e-04 | 4.074e-03 | 6.833e-04 | 3.865e-04 | 7.92 | 1.33 | 0.75 |
| cfl 0.95, N = 200 | 1.287e-04 | 1.024e-03 | 1.513e-04 | 1.099e-04 | 7.96 | 1.18 | 0.85 |
| cfl 0.95, N = 400 | 3.615e-05 | 2.564e-04 | 3.585e-05 | 3.008e-05 | 7.09 | 0.99 | 0.83 |
| cfl 0.4, N = 100 | 3.363e-02 | 5.560e-03 | 4.868e-03 | 2.217e-03 | 0.17 | 0.14 | 0.07 |
| cfl 0.4, N = 200 | 1.763e-02 | 1.367e-03 | 1.187e-03 | 7.460e-04 | 0.08 | 0.07 | 0.04 |
| cfl 0.4, N = 400 | 8.999e-03 | 3.397e-04 | 2.944e-04 | 2.267e-04 | 0.04 | 0.03 | 0.03 |

- **At cfl 0.95 the gap to MEC was the five steps.** With the host's dose in the five steps S2MAX has 7.1 to 8.0
  times MEC's error on this test. With the dose from the first step it has 1.33, 1.18 and 0.99 times MEC's error at
  N = 100, 200 and 400, and S2OPT 0.75, 0.85 and 0.83 times.
- At cfl 0.4 the methods of this operator were ahead before (0.17 to 0.04 of MEC's error) and are further ahead
  now.

### 1.5 The key `sdose=1`, and the data of the training

`sdose=1` (`SPEC.md`, section 20): the dose of every step is the operator's; the first `startup` steps keep the
acoustic time step. Default 0: the rule of rounds 1 to 7, the same code path. The operator is the same in the first
steps as after them, at the smaller Courant numbers of the acoustic step, so the guarantees of the exact set carry
over.

The problems of the training are 60 to 360 steps long and start with the same five steps. The baseline of the loss,
S2MAX, on the pools of round 7 and on the same problems with `sdose=1`:

| pool | problems | sum of S2MAX's errors, with `sdose=1` / without | median of the ratio per problem | problems with less than half the error | with less than a tenth | with more than 1.05 times the error |
|---|---|---|---|---|---|---|
| periodic, N = 100 | 2048 | 0.922 | 0.950 | 428 (21 %) | 53 (3 %) | 1 (0.0 %) |
| periodic, N = 200 | 2048 | 0.942 | 0.935 | 529 (26 %) | 102 (5 %) | 0 (0.0 %) |
| Riemann, N = 100 | 2048 | 0.991 | 1.000 | 2 (0 %) | 0 (0 %) | 81 (4.0 %) |
| Riemann, N = 200 | 2048 | 0.993 | 1.000 | 0 (0 %) | 0 (0 %) | 61 (3.0 %) |
| long, N = 200 | 1024 | 1.000 | 1.000 | 0 (0 %) | 0 (0 %) | 26 (2.5 %) |

- **On a fifth to a quarter of the periodic problems the five steps made more than half of the baseline's error**
  (21 % of the pool at N = 100, 26 % at N = 200), on 3 and 5 % more than nine tenths. Among the problems with a cfl
  number of 0.6 and above the share with more than half is 25 and 33 %, and below 0.3 still 17 and 19 %: the runs
  are short.
- In those problems the network of rounds 1 to 7 had the host's dose in the same five steps as its baseline. What
  the loss could measure there was the rest.
- **The Riemann and the long problems** change by under 1 % in the sum. 3 to 4 % of the Riemann problems and 2.5 %
  of the long ones have a baseline error more than 1.05 times larger with `sdose=1` (largest ratio 1.83).

## 2. The one-step control

### 2.1 The frontier above the corner

On the exact set of round 2 (`SPEC.md`, section 12) the dispersion coefficient `s2` has a band of admissible
dissipation `[mu_min(nu, s2), mu_top]`. S2MAX is the corner: the largest `s2` at which the Lax-Wendroff dissipation
`mu = nu^2` is admissible, `s2 = (3/4)(1 - nu^2)`. Above it, with `s2 = (3/4 + w)(1 - nu^2)`, the frontier `mu =
mu_min` asks for more dissipation,

    mu_min - nu^2 = kappa w^2 + O(w^3),        kappa = 16 nu^2 (1 - nu^2) / (9 (3 + nu^2))

and leaves less dispersion. To leading order in the phase angle `phi` of a mode the error of one step against the
exact transport is

    damping:      kappa w^2 phi^2 / 2
    dispersion:   beta phi^3 (1/4 - w),        beta = nu (1 - nu^2) / 6

At the corner (`w = 0`) the error is the dispersion `beta phi^3 / 4` alone. At `w = 1/4` (`s2 = 1 - nu^2`) the
leading dispersion is gone and the damping is `kappa phi^2 / 32`. Because the damping is second order in `w` and
the dispersion first order, the corner is never the best point: the modulus of the error is smallest at the real
root of

    w^3 + A w - A / 4 = 0,        A = 9 R (3 + nu^2)^2 / (128 nu^2),        R = sin^2(phi / 2)

which has the closed form of `SPEC.md`, section 20. `v1(nu, R) = 3/4 + w` is the **one-step control**:

| cells per wavelength | 200 | 100 | 50 | 33.3 | 25 | 10 |
|---|---|---|---|---|---|---|
| `nu = 0.1` | 0.875 | 0.921 | 0.962 | 0.979 | 0.987 | 0.998 |
| `nu = 0.3` | 0.819 | 0.853 | 0.895 | 0.922 | 0.941 | 0.982 |
| `nu = 0.5` | 0.803 | 0.829 | 0.866 | 0.892 | 0.911 | 0.965 |
| `nu = 0.7` | 0.795 | 0.818 | 0.851 | 0.875 | 0.893 | 0.951 |
| `nu = 0.9` | 0.790 | 0.812 | 0.842 | 0.865 | 0.882 | 0.942 |

- **It rises as the profile gets shorter and as the Courant number falls.** `kappa` vanishes like `nu^2`, so at a
  small Courant number the frontier costs little dissipation and the control goes towards `s2 = 1 - nu^2`.
- **`R = 0` gives the corner exactly.** On a profile that is flat over the window of section 2.4 nothing changes.
- **No constant is fitted.** The control follows from the frontier of the exact set and the symbol of the scheme.
- At the optimum the damping is the fraction `r` of section 1.3 of the error: 0.30 on 200 cells per wavelength at
  `nu = 0.9`, 0.95 on 25 at `nu = 0.1`.

### 2.2 Against a scan of constants

The control on a run: **S2OPT** is `dose=lw s2opt=1 optwin=8`, the frontier with `s2 = v1(x0, Rw) (1 - x0^2)` at
every face, `x0` the face Courant number and `Rw` the resolution of the density (section 2.4). Against it, a scan
of constants `s2f=<v>` from 0.75 to 1.05 in steps of 0.01 on the wave of section 1.2 at T = 1, every run with
`sdose=1` (cells per wavelength in the header):

| cfl | | 200 | 100 | 50 | 33.3 | 25 |
|---|---|---|---|---|---|---|
| 0.9 | best constant `v` | 0.79 | 0.82 | 0.85 | 0.88 | 0.91 |
| | `v1` | 0.790 | 0.812 | 0.842 | 0.865 | 0.882 |
| | the best constant / S2MAX | 0.868 | 0.788 | 0.658 | 0.549 | 0.453 |
| | S2OPT / S2MAX | 0.866 | 0.787 | 0.661 | 0.563 | 0.485 |
| | S2OPT / the best constant | 0.997 | 0.998 | 1.004 | 1.026 | 1.070 |
| | FRONT (`v` = 0.85) / S2MAX | 1.629 | 0.932 | 0.658 | 0.607 | 0.602 |
| 0.7 | best constant `v` | 0.80 | 0.82 | 0.86 | 0.89 | 0.92 |
| | `v1` | 0.795 | 0.818 | 0.851 | 0.875 | 0.893 |
| | the best constant / S2MAX | 0.857 | 0.770 | 0.634 | 0.525 | 0.429 |
| | S2OPT / S2MAX | 0.855 | 0.771 | 0.641 | 0.541 | 0.462 |
| | S2OPT / the best constant | 0.998 | 1.001 | 1.011 | 1.031 | 1.076 |
| | FRONT (`v` = 0.85) / S2MAX | 1.401 | 0.848 | 0.644 | 0.609 | 0.607 |
| 0.5 | best constant `v` | 0.81 | 0.84 | 0.88 | 0.91 | 0.94 |
| | `v1` | 0.803 | 0.829 | 0.866 | 0.892 | 0.911 |
| | the best constant / S2MAX | 0.833 | 0.735 | 0.586 | 0.473 | 0.379 |
| | S2OPT / S2MAX | 0.831 | 0.736 | 0.596 | 0.491 | 0.412 |
| | S2OPT / the best constant | 0.997 | 1.001 | 1.015 | 1.039 | 1.088 |
| | FRONT (`v` = 0.85) / S2MAX | 1.122 | 0.750 | 0.628 | 0.610 | 0.611 |
| 0.3 | best constant `v` | 0.82 | 0.86 | 0.91 | 0.95 | 0.97 |
| | `v1` | 0.819 | 0.853 | 0.895 | 0.922 | 0.941 |
| | the best constant / S2MAX | 0.777 | 0.655 | 0.487 | 0.371 | 0.285 |
| | S2OPT / S2MAX | 0.777 | 0.659 | 0.498 | 0.390 | 0.316 |
| | S2OPT / the best constant | 1.000 | 1.006 | 1.023 | 1.052 | 1.108 |
| | FRONT (`v` = 0.85) / S2MAX | 0.839 | 0.662 | 0.614 | 0.610 | 0.615 |
| 0.1 | best constant `v` | 0.89 | 0.94 | 0.98 | 0.99 | 1.01 |
| | `v1` | 0.875 | 0.921 | 0.962 | 0.979 | 0.987 |
| | the best constant / S2MAX | 0.580 | 0.407 | 0.239 | 0.162 | 0.117 |
| | S2OPT / S2MAX | 0.585 | 0.417 | 0.249 | 0.173 | 0.137 |
| | S2OPT / the best constant | 1.009 | 1.023 | 1.043 | 1.070 | 1.169 |
| | FRONT (`v` = 0.85) / S2MAX | 0.632 | 0.608 | 0.605 | 0.611 | 0.619 |

- **The best constant is above the corner in every cell**, from 0.79 (200 cells per wavelength, cfl 0.9) to 1.01
  (25, cfl 0.1), and no constant serves all cells: the best single one over the 25 cells, `v = 0.86`, has a
  geometric mean of 0.711 of S2MAX's error and 1.92 times S2MAX's error in its worst cell. FRONT (`v = 0.85`), the
  control of rounds 2 to 7, has 0.715 and 1.63 times (200 cells per wavelength at cfl 0.9).
- **S2OPT is at 0.508 in the geometric mean; the best constant of each cell is at 0.491.** From 50 cells per
  wavelength up S2OPT is between 0.3 % below and 4.3 % above the best constant of the cell (15 cells), at 33.3
  cells 2.6 to 7.0 % above, at 25 cells 7.0 to 16.9 % above.
- **Where it falls short the control is too low**: `v1` is below the best constant by 0.02 to 0.03 at 25 cells per
  wavelength. The expansion is to leading order in `phi`, and at 25 cells `phi` is 0.25.

### 2.3 Over longer runs

S2OPT against S2MAX at T = 1, 4 and 16 (cells per wavelength in the header):

| | cfl 0.9: 200 | 100 | 50 | 25 | cfl 0.5: 200 | 100 | 50 | 25 | cfl 0.1: 200 | 100 | 50 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T = 1, `sdose=1` | 0.866 | 0.787 | 0.661 | 0.485 | 0.831 | 0.736 | 0.596 | 0.412 | 0.585 | 0.417 | 0.249 | 0.137 |
| T = 4, `sdose=1` | 0.869 | 0.790 | 0.665 | 0.485 | 0.832 | 0.736 | 0.593 | 0.402 | 0.581 | 0.416 | 0.248 | 0.136 |
| T = 16, `sdose=1` | 0.869 | 0.791 | 0.663 | 0.474 | 0.832 | 0.734 | 0.581 | 0.391 | 0.586 | 0.415 | 0.244 | 0.152 |
| T = 1, the host's dose in the first five steps | 1.020 | 1.041 | 1.056 | 0.964 | 1.074 | 1.037 | 0.852 | 0.565 | 0.795 | 0.550 | 0.327 | 0.174 |
| T = 4, the host's dose in the first five steps | 1.063 | 1.070 | 0.952 | 0.671 | 0.991 | 0.847 | 0.660 | 0.437 | 0.640 | 0.448 | 0.267 | 0.144 |
| T = 16, the host's dose in the first five steps | 1.040 | 0.924 | 0.747 | 0.516 | 0.877 | 0.762 | 0.597 | 0.400 | 0.602 | 0.423 | 0.249 | 0.154 |

- **With the dose from the first step the ratio does not depend on the length of the run**: within 0.006 between T
  = 1 and T = 16 from 50 cells per wavelength up, except one cell (50 cells per wavelength at cfl 0.5: 0.596 and
  0.581), and within 0.022 at 25.
- With the host's dose in the five steps the same method is above S2MAX in five cells at T = 1 and comes down to
  the ratio of the first rows as the run gets longer (section 1.3).

### 2.4 Away from a single mode

The control reads the resolution from the density before the step: `Rw = (1/4) sqrt(sum num / sum den)`, the two
parts of the resolution input `x8` (`R4`) summed over the faces within `W = 8` faces (`optwin=8`; `SPEC.md`,
section 20).

- **On a single mode `Rw` is `sin^2(phi / 2)` for any window**: the dumped `s2 / (1 - x0^2)` of S2OPT is `v1` of
  the mode within 1.2e-8 on 200 cells per wavelength.
- **Where the density is constant over the window the control is the corner**, exactly.
- **At a front `Rw` has no upper bound**, and the control goes to its upper end, `s2 = (1 - 1.6e-6)(1 - x0^2)` with
  the dissipation of the frontier there.
- **The window keeps the control from changing face by face.** With the face's own `R4` the control ranges over
  [0.780, 0.991] on the last step of the smooth test (N = 200, cfl 0.95) and over [0.822, 0.907] with `W = 8`; a
  perturbation at round-off level moves the final state by 3e-6 without the window and by 4e-13 with it (cfl 0.4).
  `W = 8` is the window of the gate (round 7) and of `x9`; it was not scanned.

S2OPT on the suite and on the sweeps of its Riemann problems (C++, every method with `sdose=1`; geometric means of
the ratios of the L1 density errors):

| runs | S2OPT / S2MAX | FRONT / S2MAX | S2OPT / FRONT | LW-FCT / S2MAX | S2OPT better than S2MAX on | than FRONT on |
|---|---|---|---|---|---|---|
| the 21 cases | 0.854 | 0.891 | 0.958 | 1.671 | 18 of 21 | 16 of 21 |
| smooth test, cfl 0.95 (3) | 0.701 | 0.778 | 0.901 | 3.917 | 3 of 3 | 2 of 3 |
| smooth test, cfl 0.4 (3) | 0.604 | 0.665 | 0.908 | 3.890 | 3 of 3 | 2 of 3 |
| contacts (3) | 0.907 | 0.937 | 0.968 | 1.476 | 3 of 3 | 3 of 3 |
| Riemann problems (10) | 0.959 | 0.978 | 0.981 | 1.141 | 7 of 10 | 7 of 10 |
| pulses and blast (2) | 0.983 | 0.991 | 0.992 | 1.066 | 2 of 2 | 2 of 2 |
| Riemann problems, other N and cfl (50) | 0.966 | 0.978 | 0.988 | 1.143 | 37 of 50 | 35 of 50 |
| all 71 runs | 0.932 | 0.952 | 0.979 | 1.278 | 55 of 71 | 51 of 71 |

| case | S2MAX, `L1(rho)` | S2OPT / S2MAX | FRONT / S2MAX | LW-FCT / S2MAX |
|---|---|---|---|---|
| Sod | 4.671e-03 | 1.009 | 1.001 | 1.020 |
| Lax | 8.890e-03 | 0.933 | 0.963 | 1.163 |
| Toro3 | 4.559e-02 | 0.920 | 0.939 | 1.146 |
| Toro4 | 4.444e-02 | 0.929 | 0.954 | 1.166 |
| Toro5 | 1.633e-01 | 0.927 | 1.004 | 1.250 |
| MovingSod | 3.916e-03 | 0.923 | 0.969 | 1.262 |
| RP0 | 4.630e+00 | 0.914 | 0.937 | 1.482 |
| CollidingStreams | 2.657e-02 | 1.042 | 1.017 | 0.991 |
| DoubleRare123 | 1.595e-02 | 0.994 | 0.997 | 1.092 |
| TwoRare | 1.499e-02 | 1.013 | 1.005 | 0.929 |
| Smooth_cfl0.95_N100 | 6.833e-04 | 0.566 | 0.608 | 3.818 |
| Smooth_cfl0.95_N200 | 1.513e-04 | 0.726 | 0.706 | 3.948 |
| Smooth_cfl0.95_N400 | 3.585e-05 | 0.839 | 1.096 | 3.986 |
| Smooth_cfl0.4_N100 | 4.868e-03 | 0.455 | 0.621 | 3.742 |
| Smooth_cfl0.4_N200 | 1.187e-03 | 0.628 | 0.634 | 3.946 |
| Smooth_cfl0.4_N400 | 2.944e-04 | 0.770 | 0.749 | 3.987 |
| Contact_p1 | 3.880e-03 | 0.906 | 0.936 | 1.476 |
| Contact_p1000 | 3.879e-03 | 0.907 | 0.937 | 1.475 |
| Contact_p100000 | 3.878e-03 | 0.907 | 0.937 | 1.476 |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 | 1.000 |
| Blast | 7.622e-02 | 0.966 | 0.982 | 1.136 |

- **S2OPT is at 0.854 of S2MAX's error on the suite and at 0.932 over the 71 runs**; FRONT, the best constant of
  round 2, at 0.891 and 0.952. S2OPT is better than S2MAX on 18 of the 21 cases and on 55 of the 71 runs.
- **Smooth flow carries the gain**: the smooth test at 0.701 (cfl 0.95) and 0.604 (cfl 0.4) of S2MAX's error. Its
  profile is not a single mode, and at two of the six cases FRONT is ahead of S2OPT by 3 % (cfl 0.95 at N = 200,
  cfl 0.4 at N = 400).
- **The contacts are at 0.907, the Riemann problems at 0.959** (ten cases; 0.966 over the 50 runs of the sweeps),
  the blast at 0.966. At a jump the control is near `s2 = 1 - x0^2`.
- **Worse than S2MAX in 16 of the 71 runs, all of three problems**: the colliding streams in all six runs (4.1 to
  5.3 %), Sod in five of six (0.8 to 2.3 %) and TwoRare in five of six (0.4 to 1.3 %).
- All run checks pass for S2OPT in the 71 runs (finite state, `viol_joint` at most 1.1e-16, no face outside the
  validated stability domain, no pressure clipped at the floor).

### 2.5 What the control is not

- **It is the optimum of one step on one mode, to leading order.** It is 7 to 17 % behind the best constant at 25
  cells per wavelength (section 2.2), and on a profile of two modes a constant can be ahead (section 2.4).
- **It knows nothing about fronts.** At a jump it takes the upper end of its range because the resolution it reads
  is large there; that this helps on the contacts and on most Riemann problems and hurts on the colliding streams
  is a measurement, and follows from nothing in its derivation.
- **It is a control, and the baseline of what the network adds.** Under the gate the network returns to it where
  the density is resolved (section 3); what the network does at fronts is measured against it in section 5.

## 3. Under the gate

### 3.1 The key `gateopt=1`

The gate of rounds 4 to 7 scales the two outputs of the network by `g8`: 1 where the density has 25 cells per
wavelength or fewer over the window, 0 above 100 (`SPEC.md`, sections 15 and 19). Closed, it leaves the corner.
With `gateopt=1` it leaves the one-step control (`SPEC.md`, section 20):

    s2 / (1 - x0^2) = (1 - g8) v1(x0, Rw) + g8 (3/4 + z1)        (z1 >= 0, before the clamp of s2)

with `z1` the second output of the network, `x0` the face Courant number and `Rw` the resolution of section 2.4
(`optwin=8`). The level is unchanged: `a = g8 (clamp(z0, -1, 1) + 1) - 1`.

- **Closed gate**: the dose of S2OPT. A run with the gate closed at every face is S2OPT to round-off per step.
- **Open gate**: the dose of the network; the C++ writes the output file of the run without the key, bit for bit.
- **Flat window**: `v1 = 3/4`, the dose of the run without the key.
- **Guarantees.** `s2` stays inside its clamp and `mu` on the exact band of that `s2`, so the pairs `(mu, s2)` stay
  in the exact set; `sdose=1` applies the same operator in the first steps at smaller Courant numbers.
- **Twin.** The control enters the dose as a number: its arguments are under `stop_gradient`, like the gate.

### 3.2 The networks of round 7 under it, without retraining

The three networks of round 7 (`r7d`, `r7ds1`, `r7ds2`) were trained with the host's dose in the first five steps
and with the corner under the gate. Evaluated in C++ under three operators, every baseline with the same startup
rule as the network: round 7 as run; with `sdose=1`; with `sdose=1 gateopt=1 optwin=8`. Geometric means of the L1
density error relative to S2MAX over the runs of a row; mean of the three networks (range):

| runs | round 7 as run | `sdose=1` | `sdose=1` and the control | S2OPT | against S2OPT: `sdose=1` | `sdose=1` and the control |
|---|---|---|---|---|---|---|
| the 21 cases | 0.849 (0.846-0.853) | 0.792 (0.789-0.794) | 0.758 (0.755-0.761) | 0.854 | 0.927 (0.924-0.930) | 0.888 (0.885-0.891) |
| without CollidingStreams (20) | 0.879 (0.875-0.882) | 0.817 (0.814-0.819) | 0.780 (0.777-0.782) | 0.845 | 0.966 (0.963-0.969) | 0.923 (0.919-0.926) |
| smooth test, cfl 0.95 (3) | 1.006 (1.006-1.007) | 0.786 (0.785-0.787) | 0.677 (0.676-0.679) | 0.701 | 1.121 (1.120-1.122) | 0.966 (0.964-0.968) |
| smooth test, cfl 0.4 (3) | 0.891 (0.890-0.892) | 0.701 (0.700-0.702) | 0.598 (0.596-0.600) | 0.604 | 1.160 (1.159-1.163) | 0.990 (0.987-0.993) |
| contacts (3) | 0.683 (0.680-0.684) | 0.683 (0.680-0.684) | 0.683 (0.680-0.684) | 0.907 | 0.753 (0.750-0.755) | 0.753 (0.750-0.755) |
| Riemann problems (10) | 0.824 (0.817-0.831) | 0.824 (0.818-0.829) | 0.824 (0.818-0.829) | 0.959 | 0.859 (0.852-0.864) | 0.859 (0.852-0.864) |
| Riemann problems without CollidingStreams (9) | 0.887 (0.878-0.893) | 0.886 (0.878-0.891) | 0.887 (0.879-0.892) | 0.951 | 0.932 (0.924-0.938) | 0.933 (0.924-0.938) |
| pulses and blast (2) | 0.989 (0.985-0.991) | 0.985 (0.982-0.989) | 0.986 (0.983-0.989) | 0.983 | 1.003 (0.999-1.006) | 1.003 (1.000-1.006) |
| Riemann problems, other N and cfl (50) | 0.845 (0.842-0.847) | 0.845 (0.843-0.847) | 0.845 (0.843-0.847) | 0.966 | 0.875 (0.872-0.877) | 0.875 (0.872-0.877) |
| all 71 runs | 0.846 (0.844-0.849) | 0.829 (0.827-0.831) | 0.818 (0.816-0.821) | 0.932 | 0.890 (0.887-0.892) | 0.879 (0.876-0.881) |

| case | S2MAX, `L1(rho)`, `sdose=1` | S2OPT | round 7 as run | `sdose=1` | `sdose=1` and the control |
|---|---|---|---|---|---|
| Sod | 4.671e-03 | 1.009 | 1.010 (1.008-1.012) | 1.021 (1.019-1.023) | 1.022 (1.020-1.023) |
| Lax | 8.890e-03 | 0.933 | 0.896 (0.894-0.897) | 0.898 (0.896-0.899) | 0.898 (0.896-0.899) |
| Toro3 | 4.559e-02 | 0.920 | 0.888 (0.866-0.901) | 0.873 (0.853-0.886) | 0.873 (0.853-0.886) |
| Toro4 | 4.444e-02 | 0.929 | 0.878 (0.869-0.892) | 0.879 (0.878-0.880) | 0.879 (0.878-0.880) |
| Toro5 | 1.633e-01 | 0.927 | 0.759 (0.746-0.767) | 0.753 (0.740-0.762) | 0.753 (0.740-0.762) |
| MovingSod | 3.916e-03 | 0.923 | 0.891 (0.889-0.892) | 0.897 (0.896-0.900) | 0.899 (0.897-0.901) |
| RP0 | 4.630e+00 | 0.914 | 0.696 (0.673-0.713) | 0.696 (0.673-0.713) | 0.696 (0.673-0.713) |
| CollidingStreams | 2.657e-02 | 1.042 | 0.428 (0.422-0.433) | 0.426 (0.418-0.432) | 0.426 (0.418-0.432) |
| DoubleRare123 | 1.595e-02 | 0.994 | 0.998 (0.996-0.999) | 0.995 (0.993-0.996) | 0.996 (0.994-0.997) |
| TwoRare | 1.499e-02 | 1.013 | 1.022 (1.020-1.023) | 1.026 (1.024-1.028) | 1.027 (1.025-1.028) |
| Smooth_cfl0.95_N100 | 6.833e-04 | 0.566 | 1.017 (1.015-1.018) | 0.553 (0.551-0.556) | **0.520** (0.519-0.521) |
| Smooth_cfl0.95_N200 | 1.513e-04 | 0.726 | 1.002 (1.002-1.002) | 0.875 (0.869-0.881) | **0.711** (0.707-0.715) |
| Smooth_cfl0.95_N400 | 3.585e-05 | 0.839 | 1.000 (1.000-1.000) | 1.003 (1.002-1.004) | **0.841** (0.839-0.842) |
| Smooth_cfl0.4_N100 | 4.868e-03 | 0.455 | 0.772 (0.771-0.774) | **0.413** (0.413-0.413) | 0.433 (0.431-0.437) |
| Smooth_cfl0.4_N200 | 1.187e-03 | 0.628 | 0.907 (0.906-0.908) | 0.822 (0.819-0.828) | **0.630** (0.628-0.633) |
| Smooth_cfl0.4_N400 | 2.944e-04 | 0.770 | 1.011 (1.009-1.012) | 1.013 (1.012-1.014) | **0.784** (0.782-0.785) |
| Contact_p1 | 3.880e-03 | 0.906 | 0.680 (0.677-0.682) | 0.681 (0.678-0.682) | 0.681 (0.678-0.682) |
| Contact_p1000 | 3.879e-03 | 0.907 | 0.682 (0.679-0.684) | 0.682 (0.679-0.684) | 0.682 (0.679-0.684) |
| Contact_p100000 | 3.878e-03 | 0.907 | 0.685 (0.682-0.687) | 0.685 (0.682-0.687) | 0.685 (0.682-0.687) |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Blast | 7.622e-02 | 0.966 | 0.977 (0.970-0.983) | 0.971 (0.965-0.978) | 0.972 (0.967-0.978) |

In the second table bold marks the operator of the last two columns under which every network is better than every
network under the other by more than 0.003.

- **`sdose=1` takes the suite from 0.849 to 0.792, and the control to 0.758** (0.755-0.761). Over the 71 runs:
  0.846, 0.829 and 0.818. Network by network the suite is 0.853, 0.846 and 0.849 as run, 0.794, 0.789 and 0.792
  with `sdose=1`, and 0.761, 0.755 and 0.758 with the control.
- **Both steps act on smooth flow.** The smooth test at cfl 0.95 goes from 1.006 to 0.786 and to 0.677, at cfl 0.4
  from 0.891 to 0.701 and to 0.598. The contacts (0.683), the Riemann problems (0.824) and the sweeps (0.845) are
  the same under the three operators to three decimals in the mean. Single cases move with `sdose=1` (Toro3 from
  0.888 to 0.873, Sod from 1.010 to 1.021, MovingSod from 0.891 to 0.897, the blast from 0.977 to 0.971); the
  control moves no run outside the smooth test by more than 0.2 %.
- **What `sdose=1` changes in the networks' own errors.** On the smooth test at cfl 0.95 they keep 9, 13 and 14 %
  of their error at N = 100, 200 and 400, and at cfl 0.4 47, 78 to 79 and 87 %. On the other runs the error changes
  by between -7 % (Toro4 at N = 100, one network; the other two -0.4 and +1.7 %) and +8 % (Sod at cfl 0.2, 7.4 to
  8.0 %), more than S2MAX's on the same runs (-3.0 to +4.5 %; on these two 0.0 and +3.1 %, section 1.4).
- **What the control changes.** Five of the six smooth cases get better for every network, by 6 % (cfl 0.95, N =
  100) and by 16 to 24 % (the other four); the smooth test at cfl 0.4 with N = 100 gets worse by 4 to 6 %. In the
  other 65 runs the error of a network changes by at most 0.2 %.
- **Against S2OPT the networks are at 0.888 on the suite** (0.885-0.891) and at 0.879 over the 71 runs. With
  `sdose=1` alone they are 12 and 16 % behind S2OPT on the smooth test (1.121 and 1.160); with the control they are
  3 and 1 % ahead (0.966 and 0.990). What they add to S2OPT is at fronts: the contacts 0.753, the Riemann problems
  0.859 (0.933 without the colliding streams), the sweeps 0.875.
- **Better than S2MAX on 18 of the 21 cases for every network** (15 as run, 16 with `sdose=1`), and on 56 to 58 of
  the 71 runs. These counts, as every count of cases and runs in this document, are by any amount; by more than
  0.003 of S2MAX's error they are 18 of 21 and 55 or 56 of 71. Above S2MAX with the control: Sod in all six runs
  (1.7 to 4.8 %), TwoRare in five or six (up to 2.9 %), DoubleRare123 in one or two (0.1 to 0.3 %) and the
  colliding pulses (0.003 %).
- **Better than S2OPT on 13 or 14 of the 21 cases** and on 50 or 51 of the 71 runs.
- All run checks pass for the three networks under both new operators in the 71 runs (finite state, `viol_joint` at
  most 1.1e-16, no face outside the validated stability domain), and no pressure is clipped at the floor.

The ratios above are relative to a baseline that moved with the startup rule. The networks' own errors under the
three operators, without a baseline: the ratio of a network's L1 density error under one operator to its error
under another, geometric means over the runs of a row, mean of the three networks (with the range where they differ
in the third decimal); in the last column the same ratio for S2MAX.

| runs | `sdose=1` / as run | `sdose=1` and the control / as run | the control / `sdose=1` | S2MAX: `sdose=1` / as run |
|---|---|---|---|---|
| the 21 cases | 0.697 (0.696-0.697) | 0.667 | 0.957 (0.957-0.958) | 0.747 |
| without CollidingStreams (20) | 0.684 (0.684-0.685) | 0.654 (0.653-0.654) | 0.955 (0.955-0.956) | 0.737 |
| smooth test, cfl 0.95 (3) | 0.118 | 0.102 | 0.862 (0.861-0.863) | 0.151 |
| smooth test, cfl 0.4 (3) | 0.684 (0.683-0.685) | 0.584 (0.583-0.585) | 0.854 (0.852-0.856) | 0.870 |
| contacts (3) | 1.000 (0.999-1.000) | 1.000 (0.999-1.000) | 1.000 | 0.999 |
| Riemann problems (10) | 0.996 (0.995-0.997) | 0.997 (0.995-0.998) | 1.000 | 0.997 |
| Riemann problems without CollidingStreams (9) | 0.996 (0.994-0.998) | 0.997 (0.995-0.998) | 1.000 | 0.997 |
| pulses and blast (2) | 0.998 (0.995-1.001) | 0.998 (0.995-1.001) | 1.000 (1.000-1.001) | 1.001 |
| Riemann problems, other N and cfl (50) | 1.000 (1.000-1.001) | 1.000 (1.000-1.001) | 1.000 | 1.000 |
| all 71 runs | 0.899 (0.898-0.899) | 0.887 (0.887-0.888) | 0.987 | 0.918 |

- **Under the operator of round 8 the networks have 0.667 of the error they had in round 7 on the suite**, and
  0.887 over the 71 runs. All of it is on the smooth test: a tenth of the error at cfl 0.95 (0.102) and 0.584 at
  cfl 0.4. On the contacts, the Riemann problems, the pulses and the sweeps the mean error of a network moves by
  less than 0.6 %.
- **`sdose=1` took more from the networks' error than from S2MAX's**: 0.697 against 0.747 on the suite, which is
  the step from 0.849 to 0.792 relative to S2MAX. The difference is on the smooth test, at cfl 0.95 (the networks
  keep 0.118 of their error, S2MAX 0.151) and at cfl 0.4 (0.684 and 0.870).

### 3.3 On resolved waves

The table of section 5.4 has the three networks on the wave of section 1.2 at T = 1 with `sdose=1`, without and
with the control (45 cells: nine resolutions at cfl 0.9, 0.5 and 0.1 with `eps = 1` and at cfl 0.9 and 0.5 with M =
0.05).

- **Closed gate: the networks are S2OPT.** On 200 and 100 cells per wavelength they are at 1.000 and 0.985 to 0.998
  of S2MAX's error without the control and at S2OPT's value with it (0.866 and 0.786 at cfl 0.9, 0.585 and 0.415 at
  cfl 0.1): within 0.0001 of S2MAX's error of S2OPT on 200 cells and within 0.002 on 100.
- **Open gate: nothing changes.** At 16.7 cells per wavelength and below the two columns are identical, and on 25
  cells they differ by less than 0.001 of S2MAX's error (at cfl 0.1, and at cfl 0.5 by 1e-5 for one network).
- **Between, the two are blended, and the networks were trained for a blend with the corner.** The control is
  better for every network at 66.7 cells per wavelength in all five rows and at 50 cells at cfl 0.1, 16 cells of
  the table with the closed gate's. It is worse for every network in 7 cells: at 33.3 cells per wavelength in all
  five rows and at 50 cells at cfl 0.5, where the networks go from 0.588-0.600 to 0.642-0.649 and S2OPT is at
  0.596.
- **Against S2OPT with the control**: every network above it by more than 0.003 in 17 of the 45 cells and below it
  in 14. The largest ratio is 1.61, at cfl 0.1 on 25 cells per wavelength (0.191-0.220 against 0.137): there the
  gate is open and the network of round 7 is behind the one-step control.

By the rule of section 4.1 these networks, not retrained, are the networks of round 8 (section 5): they have the
operator's gain and none of training under it.

## 4. Training under the operator of round 8

### 4.1 Runs

`train.py --round 8`: the data, the loss, the clipping, the selection set and the schedule of round 7 (300
iterations, peak rate 1e-3, a validation every 50 iterations), a network with 12 inputs, and in the twin `sdose=1
gateopt=1 optwin=8`. Every method takes its dose from the first step: the network, the baseline of the loss
(S2MAX), and the baselines of the selection set. The pools of a seed are those of round 7's run of that seed with
the new startup rule in the baseline's errors (section 1.5).

Two runs per seed:

| run | seed | start | lowest selection score at |
|---|---|---|---|
| r8d | 0 | the distilled network of round 6, seed 0 (`r6dist_s0`), as r7d | iteration 200 (0.8305) |
| r8ds1 | 1 | `r6dist_s1`, as r7ds1 | iteration 200 (0.8310) |
| r8ds2 | 2 | `r6dist_s2`, as r7ds2 | iteration 250 (0.8305) |
| r8e | 0 | the network of round 7, `r7d_it250` | **iteration 0 (0.8274)** |
| r8es1 | 1 | `r7ds1_it300` | **iteration 0 (0.8279)** |
| r8es2 | 2 | `r7ds2_it250` | **iteration 0 (0.8268)** |

- **The first three repeat round 7 under the new operator.** They were the plan of the round.
- **The second three were added when the first network was in.** In C++ `r8d` at its selected checkpoint was level
  with the round-7 network of its seed under the new operator and not retrained (suite 0.7625 against 0.7606,
  section 5.1). Iteration 0 of `r8e`, `r8es1`, `r8es2` is that network: the runs measure it on the selection set
  and continue from it.
- **The rule for the network of a seed** was written down when `r8e` started, before any of its results: the
  checkpoint with the lowest selection score over both runs of the seed. The note that fixes the rule lists the C++
  results known then: the suite and the 71 runs of `r8d` at iteration 200 (0.7625 and 0.8232), of the round-7
  network of seed 0 (0.7606 and 0.8206) and of `r7ds1` (0.7554 and 0.8161), the last two under the new operator.
  Not in the note, but on disk by then by the times of the files, were the wave tables at T = 1 (section 5.4) of
  the three networks of round 7 under the new operator and of `r8d` at iterations 0, 200 and 300; in them `r8d` at
  iteration 200 is ahead of the round-7 network of its seed (0.446 against 0.472). The files do not show whether
  those tables had been read. No other variant of the recipe was run.
- **By that rule the networks of round 8 are the networks of round 7**: for every seed the lowest score of its two
  runs is at iteration 0 of the second. `learned/weights/round8/` has them under the names `r8e_it000.txt`,
  `r8es1_it000.txt`, `r8es2_it000.txt`; the files are those of `learned/weights/round7/`, byte for byte.

### 4.2 The selection set

Twin, 17 problems at N = 200, relative to S2MAX with `sdose=1`; in bold the checkpoint with the lowest score of
each run:

| iteration | `r8d` (seed 0) | `r8ds1` (seed 1) | `r8ds2` (seed 2) | `r8e` (seed 0) | `r8es1` (seed 1) | `r8es2` (seed 2) |
|---|---|---|---|---|---|---|
| 0 | 0.8326 | 0.8318 | 0.8329 | **0.8274** | **0.8279** | **0.8268** |
| 50 | 0.8325 | 0.8350 | 0.8336 | 0.8305 | 0.8293 | 0.8317 |
| 100 | 0.8315 | 0.8324 | 0.8308 | 0.8312 | 0.8315 | 0.8317 |
| 150 | 0.8307 | 0.8313 | 0.8314 | 0.8304 | 0.8307 | 0.8318 |
| 200 | **0.8305** | **0.8310** | 0.8312 | 0.8301 | 0.8314 | 0.8312 |
| 250 | 0.8315 | 0.8321 | **0.8305** | 0.8301 | 0.8307 | 0.8306 |
| 300 | 0.8317 | 0.8324 | 0.8311 | 0.8304 | 0.8306 | 0.8314 |

On this set S2OPT is at 0.9463 and FRONT at 0.9763. By problem, at the checkpoints of the table above and, for the
second runs, at the lowest score after the start:

| problem | S2OPT | `r8d`, it 200 | `r8ds1`, it 200 | `r8ds2`, it 250 | `r8e`, it 0 | `r8e`, it 200 | `r8es1`, it 0 | `r8es1`, it 50 | `r8es2`, it 0 | `r8es2`, it 250 |
|---|---|---|---|---|---|---|---|---|---|---|
| tube_p10 | 0.9919 | 0.9851 | 0.9843 | 0.9808 | 0.9872 | 0.9892 | 0.9892 | 0.9873 | 0.9817 | 0.9842 |
| tube_p100 | 0.9400 | 0.9271 | 0.9360 | 0.9307 | 0.9461 | 0.9346 | 0.9321 | 0.9276 | 0.9391 | 0.9228 |
| tube_p1e4 | 0.9348 | 0.9408 | 0.9206 | 0.9296 | 0.9254 | 0.9282 | 0.9349 | 0.9188 | 0.9215 | 0.9421 |
| general | 0.9660 | 0.9564 | 0.9532 | 0.9527 | 0.9559 | 0.9558 | 0.9559 | 0.9547 | 0.9536 | 0.9529 |
| transonic | 0.9725 | 0.9760 | 0.9757 | 0.9754 | 0.9763 | 0.9731 | 0.9742 | 0.9748 | 0.9769 | 0.9763 |
| collide | 1.0014 | 0.9345 | 0.9327 | 0.9328 | 0.9367 | 0.9358 | 0.9343 | 0.9392 | 0.9347 | 0.9327 |
| collide_strong | 0.9925 | 0.8024 | 0.7850 | 0.7872 | 0.7985 | 0.8037 | 0.7984 | 0.7931 | 0.7851 | 0.7937 |
| expand | 1.0021 | 1.0078 | 1.0075 | 1.0077 | 1.0075 | 1.0068 | 1.0068 | 1.0075 | 1.0077 | 1.0071 |
| expand_vac76 | 0.9990 | 1.0100 | 1.0133 | 1.0120 | 1.0084 | 1.0106 | 1.0098 | 1.0149 | 1.0114 | 1.0130 |
| contact_moving | 0.8968 | 0.7180 | 0.7277 | 0.7177 | 0.6997 | 0.7152 | 0.7065 | 0.7116 | 0.6974 | 0.7131 |
| contact_lowmach | 0.8972 | 0.7122 | 0.7208 | 0.7116 | 0.6896 | 0.7091 | 0.7001 | 0.7050 | 0.6873 | 0.7062 |
| wave_k3 | 0.7178 | 0.7258 | 0.7288 | 0.7244 | 0.7268 | 0.7285 | 0.7277 | 0.7386 | 0.7254 | 0.7261 |
| wave_M0.05 | 0.8313 | 0.8313 | 0.8313 | 0.8313 | 0.8313 | 0.8313 | 0.8313 | 0.8313 | 0.8313 | 0.8313 |
| stagnation | 1.0268 | 0.5730 | 0.5957 | 0.5918 | 0.5662 | 0.5711 | 0.5727 | 0.5876 | 0.5845 | 0.5877 |
| stagnation_strong | 1.0518 | 0.6608 | 0.6505 | 0.6643 | 0.6694 | 0.6672 | 0.6590 | 0.6548 | 0.6667 | 0.6671 |
| contact_slow | 0.9055 | 0.7473 | 0.7454 | 0.7488 | 0.7451 | 0.7480 | 0.7429 | 0.7440 | 0.7459 | 0.7491 |
| tube_slow | 1.0225 | 0.7963 | 0.7945 | 0.7964 | 0.7915 | 0.7883 | 0.7899 | 0.7890 | 0.7923 | 0.7937 |
| **geometric mean (17)** | 0.9463 | **0.8305** | **0.8310** | **0.8305** | **0.8274** | 0.8301 | **0.8279** | 0.8293 | **0.8268** | 0.8306 |
| geometric mean of the first 13 | 0.9304 | 0.8797 | 0.8791 | 0.8770 | 0.8759 | 0.8792 | 0.8772 | 0.8778 | 0.8730 | 0.8774 |

- **From the distilled networks the score falls by 0.001 to 0.002** (0.8326 to 0.8305, 0.8318 to 0.8310, 0.8329 to
  0.8305). For `r8ds1` and `r8ds2` that is less than the range of the score over the checkpoints of the run (0.8310
  to 0.8350, 0.8305 to 0.8336); for `r8d` it is the whole range (0.8305 to 0.8326).
- **From the networks of round 7 it rises**, by 0.001 to 0.005 at the first validation (0.8274 to 0.8305, 0.8279 to
  0.8293, 0.8268 to 0.8317), and does not come back: every later checkpoint of the three runs is between 0.8293 and
  0.8318.
- **Both sets of runs end at the same level**: at iteration 300 the runs from the distilled networks are at 0.8311
  to 0.8324 and the runs from the networks of round 7 at 0.8304 to 0.8314.
- **The two moving contacts carry the difference between the starts.** At iteration 0 the two starts of a seed
  differ by 0.004 to 0.006, and that is `contact_moving` and `contact_lowmach`: their geometric mean is 0.734,
  0.735 and 0.741 for the distilled networks and 0.695, 0.703 and 0.692 for the networks of round 7, and the
  geometric mean of the other 15 problems is 0.846 to 0.847 for all six. Training brings the two contacts to the
  same place from both sides: at iteration 300 their mean is 0.715 to 0.724 in the first runs and 0.711 to 0.717 in
  the second. Of the rise of the second runs to iteration 300 (0.0029, 0.0027 and 0.0047) the two contacts make
  0.0025, 0.0018 and 0.0027.
- **The other 15 problems rise in all six runs**, by 0.0004 to 0.0020 of the score at iteration 300. In the first
  runs `wave_k3` goes from 0.710-0.716, below S2OPT's 0.718, to 0.724-0.729 at the selected checkpoints, where the
  networks of round 7 are (0.725-0.728).
- **The comparison favours iteration 0 of the second runs.** That network was selected on this set in round 7, as
  the lowest of the seven checkpoints of its run (with the host's dose in the five steps and the corner under the
  gate), and the differences that decide, from it to the next lowest checkpoint of the two runs of its seed, are
  0.003, 0.001 and 0.004 (seeds 0, 1, 2), of the size of the scatter between the checkpoints of a run. The suite in
  C++, which shares no problem with the set, puts the two sets level (section 5.1).
- **The set has one resolved wave where the gate is partly open, and none where it is open** (`wave_k3`, 66.7 cells
  per wavelength, between the closed and the open gate; `wave_M0.05` is under the closed gate and is S2OPT for
  every network, 0.8313). What training gains on resolved waves (section 5.4) the rule does not see.
- No problem of the selection set failed its run checks at any validation of the six runs.

### 4.3 The validation pools

The loss relative to S2MAX at the start and at the checkpoints of section 4.2 (twin; arithmetic means as in the
objective; 128 problems per pool, 64 in the long one; "mean of the five" is the validation loss):

| run | iteration | mean of the five | periodic, N = 100 | periodic, N = 200 | Riemann, N = 100 | Riemann, N = 200 | long, N = 200 | selection set (17) | set of rounds 2 to 5 (13) |
|---|---|---|---|---|---|---|---|---|---|
| `r8d` | 0 | 0.7977 | 0.6053 | 0.6392 | 1.0046 | 0.9690 | 0.7706 | 0.8326 | 0.8825 |
| `r8d` | **200** | **0.7861** | 0.5820 | 0.6216 | 0.9988 | 0.9603 | 0.7678 | **0.8305** | 0.8797 |
| `r8ds1` | 0 | 0.8116 | 0.6113 | 0.6765 | 1.0122 | 0.9674 | 0.7907 | 0.8318 | 0.8806 |
| `r8ds1` | **200** | **0.8007** | 0.5860 | 0.6611 | 1.0035 | 0.9600 | 0.7927 | **0.8310** | 0.8791 |
| `r8ds2` | 0 | 0.8084 | 0.6130 | 0.6679 | 0.9721 | 0.9845 | 0.8042 | 0.8329 | 0.8798 |
| `r8ds2` | **250** | **0.8011** | 0.5985 | 0.6564 | 0.9715 | 0.9782 | 0.8006 | **0.8305** | 0.8770 |
| `r8e` | **0** | **0.7852** | 0.5896 | 0.6256 | 0.9834 | 0.9599 | 0.7675 | **0.8274** | 0.8759 |
| `r8e` | 200 (lowest score after the start) | 0.7848 | 0.5816 | 0.6214 | 0.9977 | 0.9580 | 0.7654 | 0.8301 | 0.8792 |
| `r8es1` | **0** | **0.8027** | 0.5903 | 0.6660 | 1.0107 | 0.9589 | 0.7877 | **0.8279** | 0.8772 |
| `r8es1` | 50 (lowest score after the start) | 0.8010 | 0.5866 | 0.6634 | 1.0071 | 0.9592 | 0.7887 | 0.8293 | 0.8778 |
| `r8es2` | **0** | **0.8042** | 0.6043 | 0.6620 | 0.9708 | 0.9793 | 0.8045 | **0.8268** | 0.8730 |
| `r8es2` | 250 (lowest score after the start) | 0.8003 | 0.5984 | 0.6568 | 0.9713 | 0.9760 | 0.7991 | 0.8306 | 0.8774 |

- **From the distilled networks the validation loss falls by 0.9 to 1.5 %**, in the periodic pools (2.4 to 4.1 % at
  N = 100, 1.7 to 2.8 % at N = 200); the Riemann pools gain 0.1 to 0.9 % and the long pool is within 0.5 %.
- **From the networks of round 7 it falls by 0.1 to 0.5 % over the run** (0.7852 to 0.7844, 0.8027 to 0.7989,
  0.8042 to 0.8000 at iteration 300; the table has the checkpoint with the lowest selection score after the start).
  At the checkpoints of the table the periodic pools gain 0.6 to 1.4 % at N = 100 and 0.4 to 0.8 % at N = 200; the
  Riemann pools and the long pool move by 0.7 % or less, except the Riemann pool at N = 100 of `r8e`, which rises
  by 1.5 %: one problem, the second slow tube of the list below.
- **Seed by seed the two starts end close to each other**: at the checkpoints of the table 0.7861 and 0.7848 for
  seed 0, 0.8007 and 0.8010 for seed 1, 0.8011 and 0.8003 for seed 2.
- **The validation loss and the selection score move in opposite directions in the second runs.** The networks of
  round 8 (iteration 0) are at 0.7852, 0.8027 and 0.8042 in the validation loss: training lowers it, and it raises
  the selection score. Two of the five validation pools are periodic, where training gains; the selection set has
  two moving contacts, where it loses, and one resolved wave where the gate is partly open (section 4.2).

The pools of seed 0 by family (the validation pools of `r8d`; the mean of the loss relative to S2MAX over the
problems of a family). The columns: S2OPT; the network of round 7 with `sdose=1` and the corner under the gate; the
same network under the round-8 operator, which is the network of round 8; `r8d` and `r8e` at iteration 200; the
distilled network that `r8d` starts from.

| pool | family | problems | S2OPT | `r7d`, `sdose=1` | `r7d`, round-8 operator (round 8) | `r8d`, it 200 | `r8e`, it 200 | start of `r8d` |
|---|---|---|---|---|---|---|---|---|
| periodic, N = 100 | Fourier, k <= 3 | 42 | 0.550 | 0.770 | 0.555 | 0.549 | 0.549 | 0.559 |
| periodic, N = 100 | Fourier, k > 3 | 21 | 0.368 | 0.347 | 0.328 | 0.316 | 0.315 | 0.358 |
| periodic, N = 100 | Fourier and box | 16 | 0.876 | 0.887 | 0.887 | 0.886 | 0.885 | 0.891 |
| periodic, N = 100 | Fourier and pulse | 9 | 0.439 | 0.428 | 0.414 | 0.401 | 0.399 | 0.432 |
| periodic, N = 100 | box | 23 | 0.939 | 0.890 | 0.890 | 0.893 | 0.891 | 0.904 |
| periodic, N = 100 | pulse | 17 | 0.440 | 0.407 | 0.406 | 0.381 | 0.384 | 0.443 |
| periodic, N = 100 | **all** | 128 | **0.609** | **0.665** | **0.590** | **0.582** | **0.582** | **0.605** |
| periodic, N = 200 | Fourier, k <= 3 | 41 | 0.658 | 0.975 | 0.674 | 0.668 | 0.669 | 0.662 |
| periodic, N = 200 | Fourier, k > 3 | 17 | 0.500 | 0.597 | 0.501 | 0.495 | 0.495 | 0.521 |
| periodic, N = 200 | Fourier and box | 17 | 0.907 | 0.909 | 0.908 | 0.908 | 0.907 | 0.906 |
| periodic, N = 200 | Fourier and pulse | 17 | 0.449 | 0.461 | 0.426 | 0.425 | 0.425 | 0.449 |
| periodic, N = 200 | box | 17 | 0.925 | 0.838 | 0.838 | 0.842 | 0.840 | 0.855 |
| periodic, N = 200 | pulse | 19 | 0.405 | 0.370 | 0.368 | 0.357 | 0.356 | 0.434 |
| periodic, N = 200 | **all** | 128 | **0.640** | **0.740** | **0.626** | **0.622** | **0.621** | **0.639** |
| Riemann, N = 100 | contact | 15 | 0.932 | 0.854 | 0.853 | 0.857 | 0.855 | 0.869 |
| Riemann, N = 100 | stagnation | 8 | 1.007 | 0.789 | 0.789 | 0.790 | 0.790 | 0.788 |
| Riemann, N = 100 | tube | 47 | 0.996 | 1.010 | 1.009 | 1.042 | 1.045 | 1.053 |
| Riemann, N = 100 | collision, near stagnation | 32 | 0.992 | 1.034 | 1.034 | 1.034 | 1.030 | 1.036 |
| Riemann, N = 100 | general, expansion | 26 | 0.977 | 1.009 | 1.009 | 1.023 | 1.018 | 1.023 |
| Riemann, N = 100 | **all** | 128 | **0.985** | **0.983** | **0.983** | **0.999** | **0.998** | **1.005** |
| Riemann, N = 200 | contact | 15 | 0.920 | 0.817 | 0.817 | 0.825 | 0.823 | 0.844 |
| Riemann, N = 200 | stagnation | 12 | 1.008 | 0.860 | 0.860 | 0.861 | 0.861 | 0.862 |
| Riemann, N = 200 | tube | 29 | 0.986 | 0.966 | 0.967 | 0.964 | 0.961 | 0.975 |
| Riemann, N = 200 | collision, near stagnation | 38 | 0.993 | 1.004 | 1.004 | 1.004 | 1.002 | 1.007 |
| Riemann, N = 200 | general, expansion | 34 | 0.987 | 1.003 | 1.003 | 1.002 | 1.000 | 1.014 |
| Riemann, N = 200 | **all** | 128 | **0.983** | **0.960** | **0.960** | **0.960** | **0.958** | **0.969** |
| long, N = 200 | stagnation | 26 | 1.023 | 0.623 | 0.623 | 0.626 | 0.624 | 0.625 |
| long, N = 200 | tube | 3 | 0.963 | 0.985 | 0.985 | 0.958 | 0.942 | 1.008 |
| long, N = 200 | collision, near stagnation | 32 | 1.004 | 0.840 | 0.840 | 0.841 | 0.839 | 0.842 |
| long, N = 200 | general, expansion | 3 | 0.984 | 1.030 | 1.030 | 1.030 | 1.027 | 1.033 |
| long, N = 200 | **all** | 64 | **1.009** | **0.767** | **0.768** | **0.768** | **0.765** | **0.771** |

- **On periodic data the gain of round 8 is the control's.** With `sdose=1` alone the network is at 0.665 and 0.740
  on the two periodic pools and S2OPT at 0.609 and 0.640; with the control the network is at 0.590 and 0.626. On
  Fourier data with k <= 3 it was at 0.770 and 0.975 and is now level with S2OPT or behind it (0.555 against 0.550
  at N = 100, 0.674 against 0.658 at N = 200).
- **What the network adds to the control is at jumps**: boxes (0.890 against 0.939 and 0.838 against 0.925), pulses
  (0.406 against 0.440 and 0.368 against 0.405), contacts (0.853 against 0.932 and 0.817 against 0.920), stagnation
  (0.789 against 1.007 and 0.860 against 1.008) and the long pool (0.768 against 1.009). Short Fourier modes at N =
  100 as well (k > 3: 0.328 against 0.368).
- **Where the network is behind the control**: tubes, collisions and expansions of the Riemann pool at N = 100
  (1.009, 1.034 and 1.009 against 0.996, 0.992 and 0.977), and collisions and expansions at N = 200 (1.004 and
  1.003 against 0.993 and 0.987). At N = 100 the network has 49 of the 128 problems above S2MAX by more than 0.3 %
  and S2OPT 35 (N = 200: 39 and 39; the long pool: 4 and 46).
- **Single slow problems are far above S2MAX.** In the Riemann pool at N = 100 the network of round 8 has 4
  problems above 1.3 and 18 above 1.1, and some network of the table has 5 above 1.3 and 20 above 1.1; S2OPT's
  largest is 1.063. The five problems above 1.3 are all at a cfl of 0.063 or less. At N = 200 two problems are
  above 1.3 for each network of the table: a collision near stagnation at cfl 0.126 (1.55 to 1.58; S2OPT 0.99) and
  an expansion at cfl 0.148 (1.31 to 1.46; S2OPT 1.24). Two slow tubes stand out. One (cfl 0.037, pressure ratio
  1300) is at 2.12 to 2.19 for the four networks; it is the problem that `ROUND4.md` reports at 3.3 times S2MAX's
  loss for two seeds (the validation problems of the pool are the same). The other (cfl 0.026, pressure ratio 2400)
  is at 0.83 for the network of round 8 and at 2.59 to 2.61 for the other three. Without these two the pool is at
  0.975 for the network of round 8, 0.977 for `r8d`, 0.976 for `r8e` and 0.983 for the distilled network (S2OPT:
  0.984).
- **Training on seed 0**: `r8d` and `r8e` at iteration 200 are level with each other in every family, within 0.006
  except the three tubes of the long pool; against the network of round 8 they gain on short Fourier modes and
  pulses (3 to 6 % at N = 100) and lose on the contacts of the Riemann pools (0.2 to 1.0 %). The rise of the
  Riemann pool at N = 100 in both (0.983 to 0.999 and 0.998) is the second slow tube.

## 5. Evaluation in C++

`evaluate.py --round 8`: the suite (21 cases) and the N and cfl sweeps of its 10 Riemann problems (50 runs), every
method on the round-4 host with `sdose=1`; the network's keys are round 7's with `gateopt=1 optwin=8`. Geometric
means over the runs of the L1 density error relative to S2MAX; for a set of three networks the mean of the three
(range). Bold: every network of that set better than every network of the other set by more than 0.003. Counts of
cases and runs are by any amount; a cell of the wave tables is counted for a set when every network of the set is
above (below) S2OPT, or better (worse) than every network of the other set, by more than 0.003. The baselines are
the same in every evaluation, value by value. Two sets:

- **round 8**: the network of each seed by the rule of section 4.1. They are the networks of round 7, so the first
  column of every table repeats the column "`sdose=1` and the control" of section 3.2; what the two steps of the
  operator are worth is there.
- **the trained set**: the networks trained under the round-8 operator from the distilled networks, `r8d`, `r8ds1`,
  `r8ds2` at their selected checkpoints (iterations 200, 200 and 250).

### 5.1 The suite

| runs | round 8 | the trained set | S2OPT | FRONT | against S2OPT: round 8 | the trained set |
|---|---|---|---|---|---|---|
| the 21 cases | 0.758 (0.755-0.761) | 0.760 (0.757-0.762) | 0.854 | 0.891 | 0.888 (0.885-0.891) | 0.890 (0.887-0.893) |
| without CollidingStreams (20) | 0.780 (0.777-0.782) | 0.783 (0.781-0.784) | 0.845 | 0.886 | 0.923 (0.919-0.926) | 0.926 (0.923-0.928) |
| smooth test, cfl 0.95 (3) | 0.677 (0.676-0.679) | 0.681 (0.679-0.683) | 0.701 | 0.778 | 0.966 (0.964-0.968) | 0.971 (0.968-0.974) |
| smooth test, cfl 0.4 (3) | 0.598 (0.596-0.600) | **0.581** (0.580-0.581) | 0.604 | 0.665 | 0.990 (0.987-0.993) | **0.962** (0.961-0.963) |
| contacts (3) | **0.683** (0.680-0.684) | 0.706 (0.705-0.706) | 0.907 | 0.937 | **0.753** (0.750-0.755) | 0.778 (0.777-0.779) |
| Riemann problems (10) | 0.824 (0.818-0.829) | 0.827 (0.819-0.832) | 0.959 | 0.978 | 0.859 (0.852-0.864) | 0.862 (0.854-0.867) |
| Riemann problems without CollidingStreams (9) | 0.887 (0.879-0.892) | 0.891 (0.885-0.894) | 0.951 | 0.974 | 0.933 (0.924-0.938) | 0.937 (0.931-0.941) |
| pulses and blast (2) | 0.986 (0.983-0.989) | 0.988 (0.985-0.991) | 0.983 | 0.991 | 1.003 (1.000-1.006) | 1.006 (1.003-1.008) |
| Riemann problems, other N and cfl (50) | 0.845 (0.843-0.847) | 0.848 (0.844-0.851) | 0.966 | 0.978 | 0.875 (0.872-0.877) | 0.878 (0.873-0.881) |
| all 71 runs | 0.818 (0.816-0.821) | 0.821 (0.817-0.823) | 0.932 | 0.952 | 0.879 (0.876-0.881) | 0.882 (0.877-0.884) |

| network | the 21 cases | all 71 runs | against S2OPT: the 21 cases | all 71 runs | better than S2MAX on (of 21; of 71) | better than S2OPT on (of 21; of 71) |
|---|---|---|---|---|---|---|
| `r8e`, iteration 0: round 8 | 0.7606 | 0.8206 | 0.8909 | 0.8809 | 18; 57 | 13; 50 |
| `r8es1`, iteration 0: round 8 | 0.7554 | 0.8161 | 0.8847 | 0.8761 | 18; 58 | 14; 51 |
| `r8es2`, iteration 0: round 8 | 0.7580 | 0.8185 | 0.8878 | 0.8787 | 18; 56 | 13; 50 |
| `r8d`, iteration 200: the trained set | 0.7625 | 0.8232 | 0.8931 | 0.8837 | 18; 56 | 14; 50 |
| `r8ds1`, iteration 200: the trained set | 0.7571 | 0.8171 | 0.8868 | 0.8771 | 18; 56 | 14; 51 |
| `r8ds2`, iteration 250: the trained set | 0.7611 | 0.8233 | 0.8915 | 0.8838 | 18; 56 | 14; 49 |

- **Round 8: 0.758 (0.755-0.761) of S2MAX's error on the suite and 0.818 (0.816-0.821) over the 71 runs**; against
  S2OPT 0.888 and 0.879.
- **The trained set is level: 0.760 (0.757-0.762) and 0.821 (0.817-0.823).** Seed by seed each trained network is
  behind the round-8 network of its seed, by 0.002 to 0.003 on the suite (0.7625 against 0.7606, 0.7571 against
  0.7554, 0.7611 against 0.7580) and by 0.001 to 0.005 over the 71 runs.
- **Two groups separate the sets, in opposite directions**: the contacts, 0.683 in round 8 against 0.706, and the
  smooth test at cfl 0.4, 0.598 against 0.581. The smooth test at cfl 0.95 (0.677 and 0.681), the Riemann problems
  (0.824 and 0.827) and the sweeps (0.845 and 0.848) do not separate them.
- **Each of the six networks is better than S2MAX on 18 of the 21 cases** and on 56 to 58 of the 71 runs, and
  better than S2OPT on 13 or 14 of the 21 and on 49 to 51 of the 71.

The fine-tune of seed 0 from the network of round 7, `r8e`, at the checkpoint with its lowest score after the start
(iteration 200), evaluated after the rule had given its result; next to it its start and the run of the same seed
from the distilled network:

| runs | `r8e`, iteration 0 (round 8, seed 0) | `r8e`, iteration 200 | `r8d`, iteration 200 |
|---|---|---|---|
| the 21 cases | 0.7606 | 0.7610 | 0.7625 |
| without CollidingStreams (20) | 0.7825 | 0.7826 | 0.7842 |
| smooth test, cfl 0.95 (3) | 0.6786 | 0.6825 | 0.6826 |
| smooth test, cfl 0.4 (3) | 0.5989 | 0.5791 | 0.5804 |
| contacts (3) | 0.6842 | 0.7029 | 0.7047 |
| Riemann problems (10) | 0.8293 | 0.8300 | 0.8321 |
| Riemann problems without CollidingStreams (9) | 0.8916 | 0.8919 | 0.8942 |
| pulses and blast (2) | 0.9831 | 0.9852 | 0.9855 |
| Riemann problems, other N and cfl (50) | 0.8472 | 0.8468 | 0.8501 |
| all 71 runs | 0.8206 | 0.8205 | 0.8232 |

- **In 200 iterations the fine-tune arrives where the run from the distilled network is.** The smooth test at cfl
  0.4 goes from 0.599 to 0.579 (`r8d`: 0.580) and the contacts from 0.684 to 0.703 (0.705). The suite stays (0.7606
  and 0.7610), and so do the 71 runs (0.8206 and 0.8205).
- In single runs the error changes by between -6.4 % (the smooth test at cfl 0.4, N = 100) and +5.2 % (the
  colliding streams at cfl 0.2); 20 of the 71 runs are better by more than 0.3 % and 23 worse.
- **From either start, training under the new operator with this recipe trades the contacts for smooth flow**, and
  the suite does not move.

### 5.2 Case by case

| case | S2MAX, `L1(rho)` | S2OPT | FRONT | round 8 | the trained set |
|---|---|---|---|---|---|
| Sod | 4.671e-03 | 1.009 | 1.001 | 1.022 (1.020-1.023) | 1.026 (1.023-1.027) |
| Lax | 8.890e-03 | 0.933 | 0.963 | 0.898 (0.896-0.899) | 0.898 (0.896-0.900) |
| Toro3 | 4.559e-02 | 0.920 | 0.939 | **0.873** (0.853-0.886) | 0.893 (0.890-0.898) |
| Toro4 | 4.444e-02 | 0.929 | 0.954 | 0.879 (0.878-0.880) | 0.884 (0.859-0.899) |
| Toro5 | 1.633e-01 | 0.927 | 1.004 | 0.753 (0.740-0.762) | 0.764 (0.757-0.773) |
| MovingSod | 3.916e-03 | 0.923 | 0.969 | 0.899 (0.897-0.901) | 0.898 (0.897-0.900) |
| RP0 | 4.630e+00 | 0.914 | 0.937 | 0.696 (0.673-0.713) | 0.692 (0.676-0.703) |
| CollidingStreams | 2.657e-02 | 1.042 | 1.017 | 0.426 (0.418-0.432) | 0.421 (0.411-0.435) |
| DoubleRare123 | 1.595e-02 | 0.994 | 0.997 | 0.996 (0.994-0.997) | 0.997 (0.997-0.997) |
| TwoRare | 1.499e-02 | 1.013 | 1.005 | 1.027 (1.025-1.028) | 1.028 (1.028-1.028) |
| Smooth_cfl0.95_N100 | 6.833e-04 | 0.566 | 0.608 | 0.520 (0.519-0.521) | 0.522 (0.520-0.523) |
| Smooth_cfl0.95_N200 | 1.513e-04 | 0.726 | 0.706 | 0.711 (0.707-0.715) | 0.717 (0.712-0.720) |
| Smooth_cfl0.95_N400 | 3.585e-05 | 0.839 | 1.096 | 0.841 (0.839-0.842) | 0.844 (0.842-0.845) |
| Smooth_cfl0.4_N100 | 4.868e-03 | 0.455 | 0.621 | 0.433 (0.431-0.437) | **0.407** (0.407-0.407) |
| Smooth_cfl0.4_N200 | 1.187e-03 | 0.628 | 0.634 | 0.630 (0.628-0.633) | **0.618** (0.617-0.619) |
| Smooth_cfl0.4_N400 | 2.944e-04 | 0.770 | 0.749 | 0.784 (0.782-0.785) | 0.779 (0.778-0.779) |
| Contact_p1 | 3.880e-03 | 0.906 | 0.936 | **0.681** (0.678-0.682) | 0.704 (0.703-0.704) |
| Contact_p1000 | 3.879e-03 | 0.907 | 0.937 | **0.682** (0.679-0.684) | 0.705 (0.704-0.705) |
| Contact_p100000 | 3.878e-03 | 0.907 | 0.937 | **0.685** (0.682-0.687) | 0.708 (0.707-0.708) |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Blast | 7.622e-02 | 0.966 | 0.982 | 0.972 (0.967-0.978) | 0.977 (0.971-0.982) |

- **Where the two sets differ**: round 8 is better on Toro3 (0.873 against 0.893) and on the three contacts (0.681
  to 0.685 against 0.704 to 0.708); the trained set on the smooth test at cfl 0.4 with N = 100 (0.407 against
  0.433) and with N = 200 (0.618 against 0.630).
- **What the networks add to S2OPT**: the colliding streams (0.426, where S2OPT is at 1.042), RP0 (0.696 against
  0.914), the contacts (0.68 against 0.91), Toro5 (0.753 against 0.927), Toro3 and Toro4 (0.873 and 0.879 against
  0.920 and 0.929), Lax (0.898 against 0.933).
- **Sod and TwoRare are above S2MAX for each of the six networks**: Sod at 1.022 (1.020-1.023) in round 8 and at
  1.026 in the trained set, TwoRare at 1.027 and 1.028. S2OPT is above S2MAX on both (1.009 and 1.013), and the
  networks of round 8 are above S2OPT by 1.1 to 1.4 % and by 1.2 to 1.5 %.
- **The other cases where a network of round 8 is above S2OPT**: the smooth test at cfl 0.4 with N = 400 (1.6 to
  1.9 %) and, for two networks, with N = 200 (0.3 and 0.7 %); at cfl 0.95 with N = 400 (up to 0.4 %); the blast
  (0.1 to 1.2 %); DoubleRare123 (up to 0.3 %); the colliding pulses (0.005 %, every network).
- The colliding pulses are at 1.000 for every method: an acoustic problem, which the dose does not reach.

### 5.3 Other resolutions and time steps

The 10 Riemann problems at N = 100, 200, 800 (cfl 0.4, as in the suite) and at cfl 0.2, 0.8 (N = 400): round 8,
mean of the three networks; the trained set in brackets; bold as in the other tables of this section.

| case | N = 100 | N = 200 | suite (N = 400) | N = 800 | cfl 0.2 | cfl 0.8 |
|---|---|---|---|---|---|---|
| Sod | 1.046 (1.046) | 1.045 (1.048) | 1.022 (1.026) | 1.034 (1.036) | 1.029 (1.020) | 1.020 (1.024) |
| Lax | 0.931 (0.931) | 0.916 (0.915) | 0.898 (0.898) | **0.874** (0.879) | **0.751** (0.768) | 0.970 (0.971) |
| Toro3 | 0.823 (0.833) | 0.883 (0.888) | **0.873** (0.893) | **0.896** (0.920) | 0.812 (0.819) | 0.962 (0.962) |
| Toro4 | **0.880** (0.895) | 0.933 (0.929) | 0.879 (0.884) | 0.919 (0.926) | 0.794 (0.802) | 0.964 (0.962) |
| Toro5 | 0.884 (0.891) | 0.820 (0.822) | 0.753 (0.764) | 0.833 (0.834) | 0.694 (0.709) | **0.883** (0.894) |
| MovingSod | 0.963 (0.963) | 0.959 (0.959) | 0.899 (0.898) | 0.893 (0.909) | 0.907 (0.910) | 0.958 (0.952) |
| RP0 | 0.714 (0.714) | 0.695 (0.693) | 0.696 (0.692) | 0.713 (0.708) | 0.726 (0.730) | 0.859 (0.869) |
| CollidingStreams | 0.486 (0.486) | 0.391 (0.395) | 0.426 (0.421) | 0.572 (0.559) | 0.304 (0.308) | 0.605 (0.604) |
| DoubleRare123 | 0.989 (0.992) | 0.999 (1.001) | 0.996 (0.997) | 0.996 (0.997) | 0.943 (0.941) | 1.003 (1.004) |
| TwoRare | 1.001 (1.001) | 1.021 (1.022) | 1.027 (1.028) | 1.021 (1.022) | 1.028 (1.029) | 1.008 (1.010) |

By problem, the geometric mean over its six runs:

| problem (6 runs) | S2OPT | round 8 | the trained set | round 8 against S2OPT |
|---|---|---|---|---|
| Sod | 1.013 | 1.033 (1.031-1.034) | 1.033 (1.033-1.033) | 1.020 (1.018-1.021) |
| Lax | 0.939 | 0.887 (0.886-0.888) | 0.892 (0.890-0.893) | 0.945 (0.945-0.946) |
| Toro3 | 0.923 | **0.873** (0.872-0.876) | 0.884 (0.882-0.889) | 0.946 (0.944-0.949) |
| Toro4 | 0.937 | 0.893 (0.891-0.894) | 0.898 (0.884-0.906) | 0.953 (0.951-0.954) |
| Toro5 | 0.941 | 0.808 (0.804-0.816) | 0.816 (0.811-0.822) | 0.859 (0.855-0.867) |
| MovingSod | 0.949 | 0.929 (0.929-0.930) | 0.931 (0.931-0.932) | 0.980 (0.979-0.981) |
| RP0 | 0.914 | 0.732 (0.718-0.743) | 0.732 (0.720-0.740) | 0.801 (0.785-0.813) |
| CollidingStreams | 1.047 | 0.452 (0.447-0.458) | 0.451 (0.440-0.462) | 0.432 (0.426-0.438) |
| DoubleRare123 | 0.990 | 0.987 (0.986-0.989) | 0.988 (0.988-0.989) | 0.997 (0.995-0.998) |
| TwoRare | 1.009 | 1.018 (1.016-1.019) | 1.019 (1.018-1.019) | 1.009 (1.007-1.010) |

- **Over the 50 runs round 8 is at 0.845 (0.843-0.847)**, the trained set at 0.848 (0.844-0.851) and S2OPT at
  0.966. By problem the two sets agree within 0.011; round 8 is better on Toro3 (0.873 against 0.884). Run by run
  round 8 is better in six runs (bold in the first table: Toro3 in the suite and at N = 800, Toro4 at N = 100, Lax
  at N = 800 and at cfl 0.2, Toro5 at cfl 0.8), the trained set in none.
- **The gain is largest at the small time step.** At cfl 0.2 Lax and Toro3 to Toro5 are at 0.69 to 0.81 of S2MAX's
  error, at cfl 0.4 (the suite) at 0.75 to 0.90, at cfl 0.8 at 0.88 to 0.97.
- **Sod is above S2MAX in all six runs for each of the six networks** (1.4 to 4.9 %), TwoRare in five or six (up to
  2.9 %), DoubleRare123 in one or two (up to 0.5 %). With the colliding pulses (0.003 %) that is 14, 13 and 15 of
  the 71 runs in round 8 and 15 for each network of the trained set.

### 5.4 Resolved waves

The wave of section 1.2 at T = 1, `eps = 1` (N = 200; the range over the three networks of a set). The two columns
of section 3.3, then the distilled networks of round 6 under the round-8 operator (the start of `r8d`, `r8ds1`,
`r8ds2`) and the trained set:

| cfl | cells per wavelength | S2MAX, `L1(rho)` | FRONT | S2OPT | the networks of round 7 with `sdose=1` (the corner under the gate) | round 8 (the same networks with the control) | the distilled networks under the round-8 operator | the trained set |
|---|---|---|---|---|---|---|---|---|
| 0.9 | 200 | 9.719e-06 | 1.629 | 0.866 | 1.000 | 0.866 | 0.866 | 0.866 |
| 0.9 | 100 | 7.794e-05 | 0.932 | 0.787 | 0.998 | 0.786 | 0.786 | 0.786 |
| 0.9 | 66.67 | 2.640e-04 | 0.737 | 0.720 | 0.802-0.812 | 0.729-0.732 | 0.710-0.720 | 0.726-0.731 |
| 0.9 | 50 | 6.296e-04 | 0.658 | 0.661 | 0.674-0.678 | 0.677-0.682 | 0.650-0.669 | 0.676-0.685 |
| 0.9 | 33.33 | 2.155e-03 | 0.607 | 0.563 | 0.530-0.531 | 0.549-0.552 | 0.579-0.588 | 0.559-0.572 |
| 0.9 | 25 | 5.210e-03 | 0.602 | 0.485 | 0.415-0.424 | 0.415-0.424 | 0.502-0.554 | 0.443-0.451 |
| 0.9 | 16.67 | 1.850e-02 | 0.632 | 0.391 | 0.339-0.370 | 0.339-0.370 | 0.388-0.439 | 0.274-0.321 |
| 0.9 | 12.5 | 4.647e-02 | 0.682 | 0.377 | 0.407-0.421 | 0.407-0.421 | 0.365-0.402 | 0.318-0.355 |
| 0.9 | 8 | 1.080e-01 | 0.821 | 0.709 | 0.698-0.730 | 0.698-0.730 | 0.754-0.757 | 0.698-0.713 |
| 0.5 | 200 | 3.709e-05 | 1.122 | 0.831 | 1.000 | 0.831 | 0.831 | 0.831 |
| 0.5 | 100 | 2.973e-04 | 0.750 | 0.736 | 0.997 | 0.736 | 0.736 | 0.736 |
| 0.5 | 66.67 | 1.006e-03 | 0.660 | 0.660 | 0.723-0.747 | 0.686-0.690 | 0.649-0.653 | 0.670-0.672 |
| 0.5 | 50 | 2.397e-03 | 0.628 | 0.596 | 0.588-0.600 | 0.642-0.649 | 0.579-0.588 | 0.616-0.621 |
| 0.5 | 33.33 | 8.181e-03 | 0.610 | 0.491 | 0.472-0.479 | 0.531-0.539 | 0.468-0.471 | 0.501-0.508 |
| 0.5 | 25 | 1.972e-02 | 0.611 | 0.412 | 0.405-0.420 | 0.405-0.420 | 0.392-0.406 | 0.395-0.405 |
| 0.5 | 16.67 | 6.893e-02 | 0.640 | 0.322 | 0.202-0.211 | 0.202-0.211 | 0.272-0.305 | 0.220-0.232 |
| 0.5 | 12.5 | 1.660e-01 | 0.694 | 0.316 | 0.168-0.199 | 0.168-0.199 | 0.219-0.270 | 0.168-0.208 |
| 0.5 | 8 | 2.111e-01 | 0.949 | 0.846 | 0.856-0.862 | 0.856-0.862 | 0.846-0.862 | 0.856-0.865 |
| 0.1 | 200 | 4.888e-05 | 0.632 | 0.585 | 1.000 | 0.585 | 0.585 | 0.585 |
| 0.1 | 100 | 3.918e-04 | 0.608 | 0.417 | 0.985-0.991 | 0.415 | 0.417 | 0.416 |
| 0.1 | 66.67 | 1.326e-03 | 0.605 | 0.315 | 0.607-0.646 | 0.305-0.307 | 0.317-0.320 | 0.304-0.307 |
| 0.1 | 50 | 3.156e-03 | 0.605 | 0.249 | 0.367-0.402 | 0.247-0.254 | 0.249-0.251 | 0.242-0.243 |
| 0.1 | 33.33 | 1.075e-02 | 0.611 | 0.173 | 0.173-0.180 | 0.191-0.208 | 0.164-0.177 | 0.169-0.172 |
| 0.1 | 25 | 2.588e-02 | 0.619 | 0.137 | 0.191-0.219 | 0.191-0.220 | 0.124-0.152 | 0.136-0.140 |
| 0.1 | 16.67 | 9.007e-02 | 0.644 | 0.134 | 0.152-0.169 | 0.152-0.169 | 0.086-0.132 | 0.088-0.105 |
| 0.1 | 12.5 | 2.132e-01 | 0.694 | 0.194 | 0.066-0.085 | 0.066-0.085 | 0.056-0.124 | 0.027-0.032 |
| 0.1 | 8 | 2.021e-01 | 1.299 | 0.942 | 0.596-0.617 | 0.596-0.617 | 0.690-0.787 | 0.644-0.694 |

At M = 0.05:

| cfl | cells per wavelength | S2MAX, `L1(rho)` | FRONT | S2OPT | the networks of round 7 with `sdose=1` (the corner under the gate) | round 8 (the same networks with the control) | the distilled networks under the round-8 operator | the trained set |
|---|---|---|---|---|---|---|---|---|
| 0.9 | 200 | 9.424e-06 | 1.658 | 0.867 | 1.000 | 0.867 | 0.867 | 0.867 |
| 0.9 | 100 | 7.558e-05 | 0.944 | 0.788 | 0.998 | 0.788 | 0.788 | 0.788 |
| 0.9 | 66.67 | 2.560e-04 | 0.742 | 0.723 | 0.806-0.817 | 0.732-0.735 | 0.719-0.727 | 0.729-0.734 |
| 0.9 | 50 | 6.105e-04 | 0.660 | 0.664 | 0.679-0.684 | 0.681-0.686 | 0.667-0.681 | 0.681-0.689 |
| 0.9 | 33.33 | 2.090e-03 | 0.607 | 0.567 | 0.534-0.536 | 0.552-0.556 | 0.582-0.609 | 0.563-0.576 |
| 0.9 | 25 | 5.054e-03 | 0.602 | 0.489 | 0.419-0.427 | 0.419-0.427 | 0.506-0.560 | 0.446-0.455 |
| 0.9 | 16.67 | 1.796e-02 | 0.632 | 0.395 | 0.351-0.382 | 0.351-0.382 | 0.395-0.446 | 0.279-0.327 |
| 0.9 | 12.5 | 4.512e-02 | 0.682 | 0.381 | 0.419-0.432 | 0.419-0.432 | 0.373-0.410 | 0.325-0.363 |
| 0.9 | 8 | 1.056e-01 | 0.830 | 0.725 | 0.690-0.718 | 0.690-0.718 | 0.735-0.764 | 0.703-0.716 |
| 0.5 | 200 | 3.705e-05 | 1.124 | 0.831 | 1.000 | 0.831 | 0.831 | 0.831 |
| 0.5 | 100 | 2.970e-04 | 0.751 | 0.736 | 0.997 | 0.736 | 0.736 | 0.736 |
| 0.5 | 66.67 | 1.005e-03 | 0.661 | 0.661 | 0.723-0.747 | 0.686-0.691 | 0.649-0.653 | 0.671-0.673 |
| 0.5 | 50 | 2.394e-03 | 0.628 | 0.596 | 0.589-0.598 | 0.644-0.650 | 0.579-0.589 | 0.617-0.622 |
| 0.5 | 33.33 | 8.172e-03 | 0.610 | 0.492 | 0.473-0.480 | 0.532-0.540 | 0.469-0.472 | 0.502-0.509 |
| 0.5 | 25 | 1.969e-02 | 0.611 | 0.413 | 0.406-0.421 | 0.406-0.421 | 0.393-0.407 | 0.396-0.406 |
| 0.5 | 16.67 | 6.886e-02 | 0.640 | 0.322 | 0.202-0.212 | 0.202-0.212 | 0.272-0.305 | 0.221-0.232 |
| 0.5 | 12.5 | 1.658e-01 | 0.694 | 0.317 | 0.169-0.199 | 0.169-0.199 | 0.220-0.271 | 0.169-0.208 |
| 0.5 | 8 | 2.118e-01 | 0.950 | 0.842 | 0.850-0.857 | 0.850-0.857 | 0.842-0.857 | 0.850-0.859 |

- **Geometric means over the 45 cells**: S2OPT 0.495, FRONT 0.734; the networks of round 7 with the corner under
  the gate 0.512 (0.508-0.515); round 8 0.468 (0.464-0.472); the distilled networks under the round-8 operator
  0.477 (0.462-0.487); the trained set 0.442 (0.438-0.446). No network of any column is above S2MAX in any cell.
- **On resolved waves the trained set is ahead of round 8**: better for every network in 15 cells and worse in 7.
  Better at cfl 0.1 from 50 to 12.5 cells per wavelength, at cfl 0.5 from 66.7 to 33.3 cells and at cfl 0.9 at 16.7
  and 12.5 cells; worse at cfl 0.9 at 33.3 and 25 cells, at cfl 0.5 at 16.7 cells and at cfl 0.1 at 8 cells.
- **Training under the operator closes most of the gap to S2OPT that section 3.3 found.** Round 8 is above S2OPT in
  17 cells, by up to 61 %; the trained set in 12, by up to 4.3 %. At cfl 0.1 on 25 cells per wavelength, round 8's
  worst cell, the trained set is at 0.136-0.140 against round 8's 0.191-0.220 and S2OPT's 0.137. The 12 cells are
  at 66.7 and 50 cells per wavelength at cfl 0.9 and 0.5, at 33.3 cells at cfl 0.5, and at 8 cells at cfl 0.5.
- **By the range of the gate.** Between the closed and the open gate (66.7 to 33.3 cells per wavelength, 15 cells)
  both sets are above S2OPT in most cells: round 8 in 11, by up to 20 %, and the trained set in 10, by up to 4.3 %.
  Under the open gate (25 cells and fewer, 20 cells) round 8 is above S2OPT in 6 cells, by up to 61 %, and below it
  in 11; the trained set is above in 2, by up to 2.2 %, and below in 16.
- **The trained set is below S2OPT in 18 cells** (round 8: 14), most at the short waves: at 12.5 cells per
  wavelength 0.027-0.032 against 0.194 at cfl 0.1 and 0.168-0.208 against 0.316 at cfl 0.5.
- Against the distilled networks that they start from, the trained networks are better in 17 cells and worse in 8.
- The fine-tune `r8e` at iteration 200 is at 0.445 over the 45 cells (its start, the round-8 network of seed 0:
  0.472; `r8d`: 0.446).

Longer runs, `eps = 1`: T = 4 at cfl 0.9, 0.5 and 0.1 and T = 16 at cfl 0.9 and 0.5, six resolutions each.

| T | cfl | cells per wavelength | S2MAX, `L1(rho)` | FRONT | S2OPT | round 8 | the trained set |
|---|---|---|---|---|---|---|---|
| 4 | 0.9 | 100 | 3.039e-04 | 0.943 | 0.790 | 0.790 | 0.790 |
| 4 | 0.9 | 66.67 | 1.029e-03 | 0.741 | 0.724 | 0.735-0.742 | 0.733-0.739 |
| 4 | 0.9 | 50 | 2.455e-03 | 0.659 | 0.665 | 0.680-0.687 | 0.683-0.695 |
| 4 | 0.9 | 33.33 | 8.401e-03 | 0.605 | 0.566 | 0.528-0.537 | 0.555-0.567 |
| 4 | 0.9 | 25 | 2.032e-02 | 0.599 | 0.485 | 0.367-0.402 | 0.413-0.429 |
| 4 | 0.9 | 12.5 | 1.709e-01 | 0.712 | 0.395 | 0.441-0.454 | 0.339-0.377 |
| 4 | 0.5 | 100 | 1.188e-03 | 0.750 | 0.736 | 0.736 | 0.736 |
| 4 | 0.5 | 66.67 | 4.021e-03 | 0.659 | 0.659 | 0.687-0.689 | 0.671-0.674 |
| 4 | 0.5 | 50 | 9.574e-03 | 0.626 | 0.593 | 0.641-0.650 | 0.616-0.621 |
| 4 | 0.5 | 33.33 | 3.264e-02 | 0.606 | 0.485 | 0.511-0.528 | 0.488-0.497 |
| 4 | 0.5 | 25 | 7.818e-02 | 0.607 | 0.402 | 0.340-0.358 | 0.351-0.360 |
| 4 | 0.5 | 12.5 | 3.496e-01 | 1.025 | 0.527 | 0.296-0.343 | 0.290-0.351 |
| 4 | 0.1 | 100 | 1.567e-03 | 0.608 | 0.416 | 0.409-0.410 | 0.414-0.415 |
| 4 | 0.1 | 66.67 | 5.302e-03 | 0.605 | 0.315 | 0.306-0.308 | 0.304-0.309 |
| 4 | 0.1 | 50 | 1.261e-02 | 0.605 | 0.248 | 0.251-0.256 | 0.243-0.249 |
| 4 | 0.1 | 33.33 | 4.295e-02 | 0.610 | 0.171 | 0.201-0.209 | 0.167-0.176 |
| 4 | 0.1 | 25 | 1.022e-01 | 0.622 | 0.136 | 0.212-0.228 | 0.145-0.156 |
| 4 | 0.1 | 12.5 | 2.602e-01 | 1.467 | 0.594 | 0.208-0.269 | 0.085-0.100 |
| 16 | 0.9 | 100 | 1.207e-03 | 0.944 | 0.791 | 0.790 | 0.790 |
| 16 | 0.9 | 66.67 | 4.089e-03 | 0.740 | 0.723 | 0.730-0.734 | 0.730-0.736 |
| 16 | 0.9 | 50 | 9.746e-03 | 0.655 | 0.663 | 0.660-0.665 | 0.671-0.681 |
| 16 | 0.9 | 33.33 | 3.332e-02 | 0.598 | 0.558 | 0.466-0.502 | 0.507-0.530 |
| 16 | 0.9 | 25 | 8.000e-02 | 0.593 | 0.474 | 0.368-0.402 | 0.378-0.404 |
| 16 | 0.9 | 12.5 | 3.220e-01 | 1.139 | 0.716 | 0.864-0.876 | 0.644-0.703 |
| 16 | 0.5 | 100 | 4.750e-03 | 0.747 | 0.734 | 0.731-0.743 | 0.735-0.740 |
| 16 | 0.5 | 66.67 | 1.607e-02 | 0.653 | 0.653 | 0.686-0.758 | 0.653-0.660 |
| 16 | 0.5 | 50 | 3.822e-02 | 0.616 | 0.581 | 0.607-0.640 | 0.584-0.590 |
| 16 | 0.5 | 33.33 | 1.281e-01 | 0.594 | 0.462 | 0.439-0.446 | 0.424-0.431 |
| 16 | 0.5 | 25 | 2.796e-01 | 0.625 | 0.391 | 0.315-0.326 | 0.317-0.323 |
| 16 | 0.5 | 12.5 | 2.660e-01 | 1.398 | 0.844 | 0.971-1.037 | 0.904-0.949 |

- **Round 8** (cells counted as at T = 1): above S2OPT in 13 of the 30 cells (9 of the 15 between the gates, by up
  to 22 %, and 4 of the 10 under the open gate) and below in 11. The largest ratio is 1.68, in the same cell as at
  T = 1 (cfl 0.1, 25 cells per wavelength, T = 4: 0.212-0.228 against 0.136). One cell has a network above S2MAX:
  12.5 cells per wavelength at cfl 0.5 and T = 16 (0.971-1.037).
- **The trained set**: above S2OPT in 8 cells (6 between the gates, by up to 4.6 %) and below in 11, the largest
  ratio 1.15 (the same cell: 0.145-0.156), and no network above S2MAX. Against round 8 it is better in 12 cells and
  worse in 5.
- **At 12.5 cells per wavelength and T = 16 no method keeps the wave**: S2MAX's error is 0.27 to 0.32, and a wave
  damped to nothing has 0.191. FRONT is above S2MAX in four of the five cells at 12.5 cells per wavelength (1.02 to
  1.47); S2OPT is not above S2MAX in any cell (0.844 at most).

### 5.5 Against the correction of the MEC paper

`MEC` is the upstream host with its learned correction, as published; `sdose` does not touch it. The methods of
this operator include the fix of the host (round 2). The 21 cases of the suite, geometric means of the L1 density
error relative to MEC (MEC is not run in the sweeps):

| cases | upstream host | LW-FCT | S2MAX | S2OPT | round 8 | better than MEC on | the trained set | better than MEC on | rounds 1 to 7: LW-FCT | S2MAX | round 7 | better than MEC on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| the 21 cases | 3.26 | 0.847 | 0.507 | 0.433 | 0.384 (0.383-0.386) | 21 of 21 | 0.385 (0.384-0.387) | 21 of 21 | 0.932 | 0.678 | 0.576 (0.574-0.578) | 18 of 21 |
| without CollidingStreams (20) | 3.47 | 0.916 | 0.534 | 0.451 | 0.417 (0.415-0.418) | 20 of 20 | 0.418 (0.417-0.419) | 20 of 20 | 1.012 | 0.725 | 0.637 (0.634-0.639) | 17 of 20 |
| smooth test, cfl 0.95 (3) | 68.34 | 4.532 | 1.157 | 0.811 | 0.784 (0.782-0.785) | 3 of 3 | 0.788 (0.786-0.790) | 3 of 3 | 8.783 | 7.648 | 7.696 (7.691-7.699) | 0 of 3 |
| smooth test, cfl 0.4 (3) | 4.46 | 0.266 | 0.068 | 0.041 | 0.041 (0.041-0.041) | 3 of 3 | 0.040 (0.040-0.040) | 3 of 3 | 0.268 | 0.079 | 0.070 (0.070-0.070) | 3 of 3 |
| contacts (3) | 2.96 | 0.963 | 0.652 | 0.591 | 0.445 (0.443-0.446) | 3 of 3 | 0.460 (0.460-0.460) | 3 of 3 | 0.963 | 0.653 | 0.446 (0.444-0.447) | 3 of 3 |
| Riemann problems (10) | 1.49 | 0.706 | 0.619 | 0.594 | 0.510 (0.506-0.513) | 10 of 10 | 0.512 (0.507-0.515) | 10 of 10 | 0.705 | 0.621 | 0.512 (0.507-0.516) | 10 of 10 |
| Riemann problems without CollidingStreams (9) | 1.57 | 0.823 | 0.711 | 0.676 | 0.630 (0.624-0.634) | 9 of 9 | 0.633 (0.629-0.636) | 9 of 9 | 0.822 | 0.713 | 0.632 (0.626-0.637) | 9 of 9 |
| pulses and blast (2) | 1.26 | 0.799 | 0.749 | 0.736 | 0.739 (0.737-0.741) | 2 of 2 | 0.740 (0.738-0.743) | 2 of 2 | 0.800 | 0.748 | 0.740 (0.737-0.742) | 2 of 2 |

The smooth test, case by case:

| smooth test | MEC, `L1(rho)` | S2MAX / MEC | S2OPT / MEC | round 8 / MEC | the trained set / MEC | round 7 as run / MEC |
|---|---|---|---|---|---|---|
| cfl 0.95, N = 100 | 5.143e-04 | 1.33 | 0.75 | 0.69 (0.69-0.69) | 0.69 (0.69-0.70) | 8.06 (8.04-8.07) |
| cfl 0.95, N = 200 | 1.287e-04 | 1.18 | 0.85 | 0.84 (0.83-0.84) | 0.84 (0.84-0.85) | 7.98 (7.98-7.98) |
| cfl 0.95, N = 400 | 3.615e-05 | 0.99 | 0.83 | 0.83 (0.83-0.84) | 0.84 (0.83-0.84) | 7.09 (7.09-7.09) |
| cfl 0.4, N = 100 | 3.363e-02 | 0.145 | 0.066 | 0.063 (0.062-0.063) | 0.059 (0.059-0.059) | 0.128 (0.128-0.128) |
| cfl 0.4, N = 200 | 1.763e-02 | 0.067 | 0.042 | 0.042 (0.042-0.043) | 0.042 (0.042-0.042) | 0.070 (0.070-0.070) |
| cfl 0.4, N = 400 | 8.999e-03 | 0.033 | 0.025 | 0.026 (0.026-0.026) | 0.025 (0.025-0.026) | 0.038 (0.038-0.038) |

- **Round 8 has 0.384 (0.383-0.386) of MEC's error on the suite and is better than MEC in each of the 21 cases, for
  each network.** The largest ratios are the colliding pulses (0.997), TwoRare (0.86) and the smooth test at cfl
  0.95 with N = 200 and 400 (0.83 to 0.84). The trained set: 0.385 (0.384-0.387), also 21 of 21.
- **S2OPT, without a network, has 0.433 and is better than MEC in each of the 21 cases as well.** S2MAX has 0.507
  and is behind MEC on the smooth test at cfl 0.95 with N = 100 and 200 (1.33 and 1.18).
- **Before this round the networks were behind MEC on the smooth test at cfl 0.95**: the networks of round 7 as run
  have 7.1 to 8.1 times MEC's error there, are better than MEC on 18 of the 21 cases and have 0.576 of its error on
  the suite. On that test the networks keep 0.118 of their error with `sdose=1` and 0.102 with the control as well
  (section 3.2).
- **By group**: the smooth test at cfl 0.95 0.784 (S2OPT 0.811, S2MAX 1.157); at cfl 0.4 0.041 (0.041, 0.068); the
  contacts 0.445 (0.591, 0.652); the Riemann problems 0.510 (0.594, 0.619); the pulses and the blast 0.739 (0.736,
  0.749).
- **LW-FCT** has 5.07, 4.64 and 3.95 times MEC's error on the smooth test at cfl 0.95 (N = 100, 200, 400); with the
  host's dose in the five steps it had 9.29, 9.11 and 8.01 times (`README.md`, first results).

### 5.6 Run checks

Every run of this section passes its checks: the state is finite, `viol_joint` is at most 1.1e-16, no face is
outside the validated stability domain, and no pressure is clipped at the floor. That covers the 71 runs of each of
the six networks and of `r8e` at iteration 200, and every method and network in the 45 cells of the wave table at T
= 1 and in the 30 cells at T = 4 and 16.

## 6. What was not done, and what the numbers are not

- **Training under the new operator did not give a better network, by the rule.** Six runs with round 7's recipe,
  three seeds, two starts: the lowest selection score of every seed is the network of round 7, not retrained, and
  the suite puts the two sets level (sections 4 and 5). What the round gains is the operator's. Whether another
  recipe would do better was not tried: the rule of section 4.1 allowed the six runs and no other.
- **The rule decides on the selection set, and that set has one resolved wave where the gate is partly open and
  none where it is open.** The networks trained under the operator are ahead of the networks of the round on the
  wave tables (0.442 against 0.468 at T = 1; at T = 4 and 16 every trained network is better than every network of
  the round by more than 0.003 in 12 of the 30 cells and worse in 5) and on the smooth test at cfl 0.4, and behind
  on the contacts and on Toro3 (sections 5.1 to 5.4). The rule does not weigh these, and it was not changed after
  the results.
- **The second set of runs was added after a result.** The plan was the first three runs. The second three were
  started when the suite of `r8d` was in, and the rule was fixed before any of their results (section 4.1). The
  wave tables at T = 1 of `r8d` and of the networks of round 7, in which `r8d` is ahead, were on disk when the rule
  was fixed; the note that fixes it does not list them. The comparison on the selection set favours their iteration
  0 (section 4.2).
- **The evaluations of `r8e` at iteration 200 were added after the rule had given its result** (sections 5.1 and
  5.4): one network, one seed.
- **The control is the optimum of one step on one mode, to leading order.** It is 7 to 17 % behind the best
  constant at 25 cells per wavelength, and on a profile of two modes a constant can be ahead (sections 2.2 and
  2.4). The exact optimum of a step, and anything beyond one step, were not derived.
- **The window `W = 8` of the control was not scanned.** It is the window of the gate and of `x9`.
- **At fronts the control was measured, not derived.** S2OPT helps on the contacts and on most Riemann problems and
  is worse than S2MAX on the colliding streams, Sod and TwoRare (section 2.4). Why was not examined.
- **Where `sdose=1` makes a baseline worse was not examined**: Toro3 at N = 100 and 200 and Sod at cfl 0.2 for
  S2MAX, by 2 to 5 % (section 1.4).
- **Between the closed and the open gate the networks of the round were not trained for the control.** They were
  trained for a blend with the corner; with the control they are worse than with the corner at 33 cells per
  wavelength, and above S2OPT in 11 of the 15 cells of the wave table in that range (every network, by more than
  0.003), by up to 20 % (sections 3.3 and 5.4). The networks trained under the operator are above S2OPT in 10 of
  the 15, by 4.3 % at most: in that range the blend of the control with either network is behind the control in
  most cells.
- **Under the open gate the dose is the network's alone.** There the networks of the round are above S2OPT in 6 of
  the 20 cells of the wave table (every network, by more than 0.003), by up to 61 %, and below it in 11; the
  networks trained under the operator are above in 2 and below in 16 (section 5.4).
- **Sod and TwoRare are still worse than S2MAX**, for each of the six networks: Sod by 1.4 to 4.9 % in all six of
  its runs, TwoRare by up to 2.9 % in five or six (section 5.3). S2OPT is worse than S2MAX on both as well. The
  objective has no term against harm, as before.
- **Single problems of the Riemann validation pools are far above S2MAX**: two slow tubes at N = 100 at 2.1 to 2.6
  times S2MAX's loss, five problems above 1.3 at N = 100 and two at N = 200 for some network of section 4.3, all at
  a cfl of 0.15 or less (seed 0). The suite and the sweeps have no run below cfl 0.2; at cfl 0.2 their ten Riemann
  problems are between 0.30 and 1.03 of S2MAX's error.
- **The smooth test and the wave table are not tests of round 8's design.** The startup rule was found on the wave
  table and the control was derived for its waves; the smooth test is the same kind of flow. The Riemann problems,
  the contacts and the sweeps were run after both keys were fixed.
- **The suite is not a held-out test of the design of rounds 4 to 8** (`ROUND4.md`, section 6); the checkpoints
  were chosen on the selection set (twin).
- **MEC is the published correction on the upstream host**, with that host's energy update and pressure solve; the
  methods of this operator include the host fix of round 2. Section 5.5 compares the two as they are and does not
  separate the fix from the dose. MEC is not run in the sweeps.
- **The ratios of rounds 1 to 7 are not comparable with round 8's on smooth flow.** Their baselines took the host's
  dose in the five steps. On the contacts, the pulses and the blast the baselines moved by 0.3 % at most; on the 60
  runs of the Riemann problems S2MAX's error by -3.0 to +4.5 %, FRONT's by -2.8 to +3.4 % and LW-FCT's by -4.9 to
  +9.4 % (section 1.4). The earlier files are left as they were measured; `ROUND7.md` has a note.
- **Nothing longer than T = 16 was run**, and the waves at T = 4 and 16 for one Mach number (`eps = 1`).
- **The three seeds are not three independent trainings**, as in rounds 6 and 7: each starts from the distilled
  network of its seed and uses the pools of that seed.
- **The cost of the control was not timed.** It is a closed form per face and two window sums.
- **The pressure-feature derivative is still not regularised.**
- **Which code ran.** The six runs were trained with the code of commit 01d573e (each run stores the fingerprint of
  its training code with its state, and it is that commit's) and every evaluation used the binary of the operator
  of commit aa3c8bd; the comment changed in `host1d/ldo1d.hpp` since then leaves the binary byte for byte the same.
- **One dimension, the first-order host.**

## 7. Assessment and next steps

**What round 8 settled**
1. **The five startup steps were this project's rule, and on smooth flow at large time steps they were most of the
   error.** 40 to 91 % of S2MAX's error on resolved waves at cfl 0.9 and T = 1 and 83 to 86 % on the smooth test at
   cfl 0.95, against an estimate from the symbol that reproduces the measured error (section 1). Every comparison
   with MEC on smooth flow in rounds 1 to 7 carried them, and so did the training: on a fifth to a quarter of the
   periodic problems they made more than half of the baseline's error.
2. **The corner is not the best control on the frontier, and the best one for a step has a closed form.** S2OPT has
   no network and no fitted constant: 0.508 of S2MAX's error over 25 cells of resolved waves, where the best
   constant of each cell gives 0.491, and 0.854 on the suite, where FRONT, the constant of rounds 2 to 7, gives
   0.891 (section 2).
3. **Both changes reach the networks without retraining.** The networks of round 7 go from 0.849 to 0.758 of
   S2MAX's error on the suite, with a baseline that itself gained, and to 0.667 of their own error (section 3).
4. **Training under the new operator with round 7's recipe did not improve on them.** Six runs, from the distilled
   networks and from the networks of round 7 themselves. By the rule fixed beforehand the network of every seed is
   the network of round 7 before any step: 0.827 to 0.828 on the selection set, and every other checkpoint of the
   six runs is at 0.829 or above. In C++ the trained set is level on the suite (0.760 against 0.758). Training
   trades: 3 % worse on the contacts (0.706 against 0.683), better on resolved waves (0.442 against 0.468 over the
   45 cells at T = 1) and on the smooth test at cfl 0.4 (0.581 against 0.598) (sections 4 and 5).
5. **On smooth flow the gain is the operator's; what the network adds to the control is at jumps.** Against S2OPT
   the networks are at 0.966 and 0.990 on the smooth test and at 0.753 on the contacts, 0.859 on the Riemann
   problems and 0.875 on the sweeps (section 3.2). On the validation pools of seed 0 the network is level with
   S2OPT or behind it on Fourier data with k <= 3 (0.555 against 0.550 at N = 100, 0.674 against 0.658 at N = 200)
   and ahead of it on boxes and pulses, contacts, stagnation and the long pool (section 4.3).
6. **Against the correction of the MEC paper** the networks have 0.384 of its error on the suite and are better in
   each of the 21 cases; S2OPT, without a network, 0.433 and also better in each (section 5.5).

**Open after round 8**
- **Sod and TwoRare.** The networks are worse than S2MAX on both in the suite (1.022 and 1.027) and in 11 or 12 of
  their 12 runs with the sweeps, by 1.7 to 4.8 % on Sod (1.4 to 4.9 % over the six networks of section 5.3) and by
  up to 2.9 % on TwoRare. S2OPT is worse than S2MAX there as well (section 2.4), so the control does not help. The
  objective has no term against harm. A bound from the validation pools of seed 0 (twin): with the better of S2OPT
  and the network on each problem the validation loss would be 0.767 against the network's 0.785, and with the
  network's loss capped at S2MAX's on each problem 0.771; most of that is in the Riemann pools (0.983 to 0.942 at N
  = 100, 0.960 to 0.938 at N = 200).
- **Resolved waves, between the gates and under the open gate.** The networks of round 8 are above S2OPT (every
  network, by more than 0.003) in 17 of the 45 cells of the wave table at T = 1 and in 13 of the 30 cells at T = 4
  and 16: between the closed and the open gate in 11 and 9 of 15 cells, by up to 20 and 22 %, and under the open
  gate in 6 of 20 and 4 of 10, by up to 61 and 68 %. They were trained under the operator of round 7, with the
  corner under the gate and the host's dose in the first five steps. The trained set is above S2OPT in 12 and 8
  cells, by at most 4.3 and 15 % (section 5.4): training under the operator repairs most of it, and by the rule of
  this round those networks are not the networks of the round. Between the gates the trained set is still above
  S2OPT in 10 and 6 of the 15 cells, by up to 4.3 and 4.6 %.
- **Single slow tubes.** Two problems of the Riemann validation pool at N = 100 (cfl 0.026 and 0.037) are at 2.1 to
  2.6 times S2MAX's loss, one of them for three of the four networks compared; five problems of that pool are above
  1.3 for some network and twenty above 1.1 (section 4.3). The selection set and the suite have no such case.
- **Why training under the new operator leaves the moving contacts 3 % above where round 7's training left them**
  (0.706 against 0.683 in C++; 0.71 to 0.73 against 0.69 to 0.71 on the selection set, from either start) was not
  examined. One reading, not tested: with the dose from the first step the periodic problems whose baseline error
  was the five steps now carry a gradient, and the trade between smooth flow and fronts in the objective moved.
- **The one-step control is to leading order.** At 25 cells per wavelength it is 7 to 17 % behind the best constant
  (section 2.2), and at 12.5 cells per wavelength and T = 16 no method keeps the wave.
- **From rounds 6 and 7**: more seeds from random weights; the pressure-feature derivative.
- **One dimension, the first-order host.** The second-order host and two dimensions (`README.md`) were not part of
  this round.

**Next steps**
- **The control as the base of the `s2` channel.** With the gate open the dose is `3/4 + z1`: the network's zero is
  the corner, and it has to learn the control's part before it adds its own. The trained set shows that training
  can do that (at 12.5 cells per wavelength it is far below S2OPT, 0.027-0.032 against 0.194 at cfl 0.1), at the
  price on the contacts above. Proposed: `s2 / (1 - x0^2) = v1 + g8 d`, with a signed, bounded `d` from the
  network, so that a zero output is S2OPT at every face and the gate scales only the network's departure from it.
  The test is whether the cells of the wave table above S2OPT go away without giving back the gain on the contacts.
- **A term against harm, in the objective and in the selection** (`ROUND7.md`, section 9), with S2OPT next to S2MAX
  as the reference: the bound above is what it can give on the validation pools.
- **The control beyond leading order**, for 33 cells per wavelength and below: the exact optimum of a step from the
  symbol, tabulated or fitted.
- **The larger step is the host.** On this host the operator is ahead of MEC in every case of the suite, and what
  is left is a few per cent on single problems. The second-order host and two dimensions are where the published
  correction is used.
- **Which networks to use.** The weights of `learned/weights/round8/` with the keys of round 8. The networks of the
  round (`r8e_it000.txt`, `r8es1_it000.txt`, `r8es2_it000.txt`) where fronts and contacts matter; the trained set
  (`r8d_it200.txt`, `r8ds1_it200.txt`, `r8ds2_it250.txt`) where resolved waves matter: in the wave tables it is
  never above S2MAX and at most 4.3 % (T = 1) and 15 % (T = 4 and 16) above S2OPT. Without a network: S2OPT.

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 8 [--seed 1|2] \
        --init-from learned/weights/round6/r6dist_s0.txt --lr 1e-3 --out build/train/r8d --iters 300 \
        --val-every 50 --sel-N 200 --sel-alt --save-ckpts          # r8d; r8ds1 and r8ds2 from r6dist_s1, r6dist_s2
    ... --round 8 --init-from learned/weights/round7/r7d_it250.txt --out build/train/r8e ...
                                                # r8e; r8es1 and r8es2 from r7ds1_it300.txt, r7ds2_it250.txt
    python learned/evaluate.py <weights> --round 8 --extra-N 100,200,800 --extra-cfl 0.2,0.8 --out ... --md ...
    python learned/evaluate.py <weights> --round 8 --gate-opt 0 ...     # `sdose=1` with the corner under the gate
    build/main_ldo1d wave 200 ldo dose=lw s2opt=1 optwin=8 sdose=1 ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1 \
        fctrelax=0.25 fctratio=0.5 var=rho k=2 amp=0.3 u0=1.0 T=1 cfl=0.9 out=<file>
                                # S2OPT on the wave of section 1.2 (S2MAX: s2=0.75 in place of s2opt=1 optwin=8;
                                #  a constant on the frontier: s2f=<v>; the rule of rounds 1 to 7: without sdose=1)
    build/main_ldo1d wave 200 ldo dose=net weights=<weights> map4=1 gate8=0.4 gate8win=8 floornu=1 floorw=4 \
        floordu=1 gateopt=1 optwin=8 sdose=1 ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1 fctrelax=0.25 \
        fctratio=0.5 var=rho k=2 amp=0.3 u0=1.0 T=1 cfl=0.9 out=<file>          # a network of round 8

`evaluate.py --round 8` runs a network with the keys of round 7 and `gateopt=1 optwin=8`, every method of this
operator with `sdose=1`, and adds S2OPT to the baselines; `--round 7` runs it as round 7 did. `train.py --round 8`
sets the same keys in the twin, for the network and for the baselines of the loss and of the selection set.
