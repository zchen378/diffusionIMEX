# Round 6 of the learned dose

Round 5 (`ROUND5.md`, sections 5 and 7) found that the gain on contacts which round 3 had and rounds 4 and 5 lost
is a grading of `s2` across an isolated density front, that a rule of two terms gives more of it than round 3
had, and it left one item for this round: the two terms of the rule as inputs of the network.

Round 6 does that.

- **Operator.** Two more network inputs, `x10` and `x11` (`SPEC.md`, sections 2 and 18). The operator keys are
  round 4's, and a network with 8, 9 or 10 inputs runs as before, bit for bit.
- **Training.** `train.py --round 6`; evaluation `evaluate.py --round 6`.
- **Weights, configurations and logs** of every run reported here: `learned/weights/round6/`.

## Summary

- **The inputs (section 1).** `x10` and `x11` are the two terms of round 5's rule as the operator computes them:
  how far the density is from smooth on the downwind and on the upwind side of a face, masked to isolated density
  fronts in a gas that moves at one speed. At steep faces they are above 0.1 on 84-94 % of the faces of a contact
  and 68-83 % of those of a box, and on 0-0.6 % of those of a Fourier mode.
- **The rule and its distillation (section 2).** The rule `0.6 x10 - 0.35 x11`, added to the `s2 / (1 - x0^2)`
  of a round-5 network, takes the selection set (twin, 17 problems) from 0.889 to 0.859 and the three contacts
  from 0.90 / 0.91 / 0.88 to 0.75 / 0.73 / 0.76, with no other problem worse by more than 0.03 %. A 12-input
  network fitted to it by regression does the same, for each seed (0.859-0.860).
- **Runs (section 3).**
  - *From the round-5 networks with two rows of zeros*: training grows both terms with the rule's signs, slowly:
    a third of the rule after 300 iterations (selection set 0.879).
  - *From the distilled networks* (r6d, r6ds1, r6ds2, **the networks of the round**): 300 iterations; selection
    set 0.8545 / 0.8547 / 0.8542, where round 5 has 0.8889 / 0.8893 / 0.8884; the contacts at 0.70-0.72 /
    0.69-0.71 / 0.74.
  - *From random weights* (r6c, one seed, round 5's recipe): 0.8547, the contacts at 0.71 / 0.70 / 0.75. **With
    the two inputs training reaches the contact gain by itself**; round 5, without them, did not.
- **Result, three seeds (section 4; C++, 21 cases, round-4 host, relative to S2MAX).**
  - Suite **0.857** (0.854-0.862); round 5: 0.912 (0.907-0.914); the rule alone (the distilled networks): 0.865;
    FRONT 0.972. **6.0 % better than round 5**, 5.6-6.5 % seed by seed.
  - The contacts are at 0.680 (round 5: 0.913; round 3: 0.790), RP0 at 0.663 (0.903), MovingSod at 0.892
    (0.942). Ten cases are better than in round 5 with every seed ahead of every seed of round 5 by more than
    0.003, and one is worse in the same sense (Toro4, 0.893 against 0.854).
  - Over the suite and the sweeps (71 runs): 0.847 against 0.885, 4.1-4.5 % seed by seed; every column of the
    sweeps is better for every seed, most at N = 800 (0.851 against 0.914) and at cfl 0.2 (0.762 against 0.805).
  - Better than S2MAX on 15 of the 21 cases for every seed, better than FRONT on 16. Sod (1.008) and TwoRare
    (1.021) are still worse than S2MAX.
  - The run from random weights (r6c): suite 0.860, the contacts 0.685; 71 runs 0.856, behind every seed of the
    round and ahead of every seed of round 5 (0.882-0.888).
  - **Single modes are behind round 5**: 0.674 against 0.647 over the 45 cells of the resolution table, three
    quarters of the loss at 12.5 cells per wavelength and below. The failing cell (100 cells per wavelength,
    cfl 0.1) is still there: 1.47-1.51.
- **What the networks do with the inputs (section 5).** With both set to zero they are round-5 networks (selection
  problems 0.892, the contacts 0.90-0.91). With either one alone the moving and the low-Mach contact are at
  0.88-0.93; with `x10` alone the slow contact has 60 % of its gain, and RP0 is at 1.26. The gain is in the `s2`
  channel. On the validation pools it is
  at the contacts and the boxes; a box or a pulse on a Fourier background is worse than in round 5.
- **Limits (section 6).** The rule and the inputs were designed on the selection set's own contacts. The three
  seeds start from networks fitted to the same rule. From random weights there is one run. What training costs
  on Toro4 and on short single modes was not examined, nor whether the two inputs have a part in it.
- **Next (section 7).** The gate on a window: round 7 (`ROUND7.md`).

## 1. The inputs `x10` and `x11`

Round 5 found that the gain on contacts is a grading of `s2` across an isolated density front, and that a rule of
two terms gives it: add `0.6 (1 - x5) - 0.35 (1 - x4)` to the network's `s2 / (1 - x0^2)` where the density is
monotone over the faces within 8 faces and the gas there moves as a whole (`ROUND5.md`, sections 5.6 and 5.7).
`x4` and `x5` are the smoothness of the density on the upwind and on the downwind side of the face: `1 - x5` is 1
at the downwind foot of a front, where the density flattens out ahead of it, and `1 - x4` is 1 at its upwind foot.

Round 6 makes the two terms inputs of the network (`SPEC.md`, sections 2 and 18):

    ramp = clamp(10 (x9 - 0.8), 0, 1)                      the density monotone over the 17 faces
    cu   = clamp(1 - 100 lam (max u - min u), 0, 1)        the 18 cells of that window move at one speed
    m    = ramp cu
    x10  = m (1 - x5)                                      downwind foot
    x11  = m (1 - x4)                                      upwind foot

Both are 0 inside a smeared front and on a resolved flank (`x4 = x5 = 1`), 0 within 8 faces of a shock or in a
rarefaction (`cu = 0`), 0 next to an extremum (`ramp = 0`), and between 0 and 2 otherwise. The mask has no
derivative in the twin. The rule of round 5 is then `0.6 x10 - 0.35 x11`: linear in two inputs that vanish away
from isolated fronts.

Nothing else changes. The operator keys, the mapping, the gate, the floor, the host, the data, the loss and the
selection set are round 5's, that is round 4's. A network with 12 inputs gets `x8` to `x11`; a 10-input network
with two rows of zeros appended to its first layer is a 12-input network with the same outputs bit for bit.

**Where the inputs are not zero.** The validation pools of seed 0 after the bucket's steps, along rollouts of the
rule on a round-5 network (r5a). A steep face has `x2` at least 0.3 of the problem's largest:

| bucket | family (problems) | faces with `max(x10, x11) > 0.1` | of the steep faces | largest `x10` / `x11` | mean added `s2 / n` by the rule at those faces |
|---|---|---|---|---|---|
| per100 | box (23) | 0.542 | 0.679 | 2.00 / 2.00 | +0.219 |
|  | Fourier, k <= 3 (42) | 0.005 | 0.000 | 1.19 / 1.49 | +0.103 |
|  | Fourier, k > 3 (21) | 0.062 | 0.006 | 2.00 / 2.00 | +0.091 |
|  | Fourier + box (16) | 0.077 | 0.054 | 2.00 / 2.00 | +0.092 |
|  | Fourier + pulse (9) | 0.063 | 0.005 | 1.83 / 1.83 | +0.089 |
|  | pulse (17) | 0.366 | 0.024 | 1.98 / 1.98 | +0.151 |
|  | **all** (128) | 0.172 | 0.036 | 2.00 / 2.00 | +0.181 |
| per200 | box (17) | 0.442 | 0.826 | 1.99 / 1.99 | +0.216 |
|  | Fourier, k <= 3 (41) | 0.001 | 0.000 | 1.50 / 1.66 | +0.128 |
|  | Fourier, k > 3 (17) | 0.014 | 0.000 | 1.79 / 1.84 | +0.093 |
|  | Fourier + box (17) | 0.081 | 0.072 | 2.00 / 2.00 | +0.099 |
|  | Fourier + pulse (17) | 0.017 | 0.004 | 2.00 / 2.00 | +0.102 |
|  | pulse (19) | 0.275 | 0.027 | 1.98 / 1.98 | +0.155 |
|  | **all** (128) | 0.115 | 0.024 | 2.00 / 2.00 | +0.179 |
| rp100 | collision, near stagnation (32) | 0.143 | 0.069 | 1.97 / 1.96 | +0.172 |
|  | contact (15) | 0.277 | 0.939 | 2.00 / 2.00 | +0.220 |
|  | general, expansion (26) | 0.163 | 0.017 | 1.67 / 1.67 | +0.178 |
|  | stagnation (8) | 0.116 | 0.000 | 1.15 / 1.15 | +0.148 |
|  | shock tube (47) | 0.157 | 0.044 | 1.68 / 1.72 | +0.145 |
|  | **all** (128) | 0.166 | 0.099 | 2.00 / 2.00 | +0.172 |
| rp200 | collision, near stagnation (38) | 0.120 | 0.157 | 2.00 / 2.00 | +0.139 |
|  | contact (15) | 0.157 | 0.843 | 2.00 / 2.00 | +0.223 |
|  | general, expansion (34) | 0.156 | 0.054 | 1.99 / 1.99 | +0.152 |
|  | stagnation (12) | 0.092 | 0.010 | 1.93 / 1.88 | +0.144 |
|  | shock tube (29) | 0.155 | 0.085 | 1.99 / 1.99 | +0.138 |
|  | **all** (128) | 0.139 | 0.121 | 2.00 / 2.00 | +0.154 |
| long200 | collision, near stagnation (32) | 0.170 | 0.090 | 1.98 / 1.98 | +0.147 |
|  | general, expansion (3) | 0.154 | 0.158 | 1.85 / 1.73 | +0.130 |
|  | stagnation (26) | 0.100 | 0.000 | 1.99 / 1.99 | +0.153 |
|  | shock tube (3) | 0.250 | 0.091 | 1.98 / 1.96 | +0.113 |
|  | **all** (64) | 0.144 | 0.069 | 1.99 / 1.99 | +0.145 |

- **At steep faces the inputs single out contacts and the edges of boxes**: 84-94 % of the steep faces of the
  contacts and 68-83 % of those of the boxes have an input above 0.1, against 0-0.6 % on Fourier modes, 2-3 % on
  pulses and 0-16 % on the other Riemann problems.
- **Counting every face, 12-17 % of a bucket has an input above 0.1.** Most of these are not steep faces: the
  plateaus within 8 faces of a front, where both inputs are 1 and the density has no difference for the dose to
  act on, and the feet of profiles. The largest values are 2: a ripple at the foot of a front (`x4` or `x5` at -1).

## 2. The rule on the real inputs, and its distillation into a network

### 2.1 The rule

The rule of `ROUND5.md`, section 5.7, on the inputs as the operator computes them, added to the second output of a
round-5 network widened to 12 inputs. In the units of `s2 / (1 - x0^2)` at an open gate:

    base = z1                         (z1 >= 0)   |   z1 k   (z1 < 0),      k = 0.75 + 3 / (1 - x0^2)
    d    = clip(base + 0.6 x10 - 0.35 x11, -0.55, 0.70)
    z1'  = d                          (d >= 0)    |   d / k  (d < 0)

so that the mapped `s2 / (1 - x0^2)` is the network's own plus `0.6 x10 - 0.35 x11`, between 0.2 and the cap 1.45.
Selection set (twin, N = 200, relative to S2MAX), the round-5 network of seed 0 (r5a, selected checkpoint):

| problem | r5a | r5a with the rule | change |
|---|---|---|---|
| tube_p10 | 0.9917 | 0.9919 | +0.02 % |
| tube_p100 | 0.9468 | 0.9470 | +0.02 % |
| tube_p1e4 | 0.9398 | 0.9401 | +0.03 % |
| general | 0.9652 | 0.9587 | -0.67 % |
| transonic | 0.9762 | 0.9744 | -0.18 % |
| collide | 0.9353 | 0.9348 | -0.05 % |
| collide_strong | 0.8094 | 0.7960 | -1.66 % |
| expand | 1.0040 | 1.0040 | +0.00 % |
| expand_vac76 | 1.0077 | 1.0077 | +0.00 % |
| contact_moving | 0.8999 | 0.7468 | -17.01 % |
| contact_lowmach | 0.9074 | 0.7303 | -19.52 % |
| wave_k3 | 1.0025 | 1.0026 | +0.01 % |
| wave_M0.05 | 1.0000 | 1.0000 | +0.00 % |
| stagnation | 0.5677 | 0.5677 | +0.00 % |
| stagnation_strong | 0.6474 | 0.6469 | -0.08 % |
| contact_slow | 0.8752 | 0.7564 | -13.57 % |
| tube_slow | 0.8057 | 0.8057 | +0.00 % |
| **geometric mean (17)** | **0.8889** | **0.8593** | -3.33 % |

- **The three contacts go from 0.90 / 0.91 / 0.88 to 0.75 / 0.73 / 0.76, and the selection set from 0.889 to
  0.859.** It is the result of the emulation in round 5 (0.862 with an earlier checkpoint).
- **No other problem is worse by more than 0.03 %**; the general problem, the strong collision and transonic gain
  0.2-1.7 %.

### 2.2 Distillation

One 12-input network fitted to the rule by regression, for each seed:

- **Data.** Rollouts of the training pools of the seed's round-5 run under the round-5 network with the rule (384
  problems per bucket; the faces after 10, 25, 50, 75 and 100 % of the bucket's steps): 1.55 million faces. The
  same from the validation pools (128 per bucket, 64 in the long one) for the check.
- **Target.** The level output of the round-5 network, and its `s2` output with the rule.
- **Loss.** The squared differences of the mapped level and of the mapped `s2 / (1 - x0^2)` (gate included), with
  weight `clip((x2 + x3 + |x1|) / 1e-3, 0.02, 1)`, plus 0.01 of the squared difference of the raw outputs.
- **Fit.** All weights free, from the round-5 network with two rows of zeros; Adam, 6000 steps of 16384 faces,
  rate 2e-3 with a cosine decay.

Differences from the target on the validation faces (those with `x2 + x3 + |x1| >= 5e-4`; "a front input" means
`x10` or `x11` not zero, which holds for 56-58 % of them), and the selection set:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| rms difference of `s2 / (1 - x0^2)` from the target, faces with a front input: before the fit | 0.074 | 0.071 | 0.074 |
| the same after the fit | 0.0072 | 0.0062 | 0.0072 |
| after the fit, faces without a front input | 0.0027 | 0.0025 | 0.0032 |
| largest difference at one face after the fit | 0.30 | 0.26 | 0.36 |
| rms difference of the mapped level after the fit | 0.0013 | 0.0013 | 0.0018 |
| selection set (twin): the round-5 network | 0.8889 | 0.8893 | 0.8884 |
| selection set (twin): the distilled network | 0.8590 | 0.8586 | 0.8596 |
| moving / low-Mach / slow contact | 0.741 / 0.725 / 0.759 | 0.742 / 0.728 / 0.753 | 0.748 / 0.732 / 0.759 |

Where both inputs are zero the target is the round-5 network itself, except where the rule's bounds bind: its own
`s2 / (1 - x0^2)` is below 0.2 at 30 of 290 000 such training faces of seed 2, at 1 of seed 0, at none of seed 1
and at no validation face.

The fitted networks do what the rule does: 0.859-0.860 on the selection set, the contacts at 0.73-0.76. They are
networks of the round-6 form and nothing more than the rule: no training on the loss has touched them.
Section 3.2 trains from them.

## 3. Runs

Every run is `train.py --round 6`: the data, the loss, the clipping and the selection set of round 5, a network
with 12 inputs. The runs that start from a network have 300 iterations with a validation every 50; their rate
rises to 1e-3 over 30 iterations (round 5: 2e-3) and falls as a cosine to 5e-5. The run from random weights has
round 5's schedule: 600 iterations, peak rate 2e-3.

| run | seed | start | iterations | selected |
|---|---|---|---|---|
| r6a | 0 | r5a (it 350) with two rows of zeros | 300 | it 300 |
| r6as1 | 1 | r5as1 (it 600) with two rows of zeros | 150 (stopped) | - |
| r6as2 | 2 | r5as2 (it 350) with two rows of zeros | 150 (stopped) | - |
| **r6d** | 0 | the network distilled from r5a and the rule (section 2.2) | 300 | **it 150** |
| **r6ds1** | 1 | the same from r5as1 | 300 | **it 250** |
| **r6ds2** | 2 | the same from r5as2 | 300 | **it 250** |
| r6c | 0 | random weights (the corner network), as in round 5 | 600 | it 550 |

r6as1 and r6as2 were stopped by hand at iteration 150 to free the machine for the runs of section 3.2; up to
there they follow r6a. **The networks of round 6 are r6d, r6ds1 and r6ds2**; section 4 evaluates them, and r6c
beside them.

### 3.1 From the round-5 networks with rows of zeros: training grows the rule's two terms

The start is the round-5 network exactly: the two new inputs enter with weight zero, and the first step sees the
derivative of the loss with respect to those weights. Selection set (twin, N = 200) and the three contacts:

| iteration | r6a: selection | moving / low-Mach / slow contact | r6as1 | contacts | r6as2 | contacts |
|---|---|---|---|---|---|---|
| 0 | 0.8889 | 0.900 / 0.907 / 0.875 | 0.8893 | 0.906 / 0.912 / 0.869 | 0.8884 | 0.900 / 0.907 / 0.869 |
| 50 | 0.8881 | 0.897 / 0.902 / 0.861 | 0.8889 | 0.899 / 0.904 / 0.863 | 0.8882 | 0.893 / 0.900 / 0.873 |
| 100 | 0.8857 | 0.881 / 0.887 / 0.857 | 0.8840 | 0.889 / 0.893 / 0.842 | 0.8859 | 0.879 / 0.885 / 0.853 |
| 150 | 0.8825 | 0.871 / 0.874 / 0.842 | 0.8835 | 0.876 / 0.879 / 0.834 | 0.8819 | 0.867 / 0.869 / 0.838 |
| 200 | 0.8816 | 0.863 / 0.865 / 0.838 | | | | |
| 250 | 0.8799 | 0.858 / 0.858 / 0.833 | | | | |
| 300 | **0.8786** | 0.854 / 0.854 / 0.827 | | | | |

What a network does with the two inputs, as a linear fit: the difference of the mapped `s2 / (1 - x0^2)` with the
inputs as computed and with both set to zero, regressed on `x10` and `x11` without a constant. The faces are the
validation faces of seed 0 of section 2.2 with a front input, an open gate (`x8 >= 0.4`) and the dose off the cap,
17 000 to 19 000 per network:

| network | fitted response | rms of the response | rms left by the fit |
|---|---|---|---|
| the rule | `+0.600 x10 - 0.350 x11` | | |
| distilled, seeds 0 / 1 / 2 | `+0.57 x10 - 0.32 x11`, `+0.59 x10 - 0.33 x11`, `+0.57 x10 - 0.33 x11` | 0.15-0.16 | 0.017-0.018 |
| r6a, it 100 | `+0.10 x10 - 0.04 x11` | 0.040 | 0.007 |
| r6a, it 200 | `+0.19 x10 - 0.08 x11` | 0.074 | 0.015 |
| r6a, it 300 | `+0.21 x10 - 0.10 x11` | 0.081 | 0.014 |
| r6as1, it 150 | `+0.15 x10 - 0.07 x11` | 0.059 | 0.006 |
| r6as2, it 150 | `+0.15 x10 - 0.08 x11` | 0.058 | 0.012 |
| r6d (it 150), r6ds1 (it 250), r6ds2 (it 250) | `+0.58 x10 - 0.34 x11`, `+0.55 x10 - 0.32 x11`, `+0.61 x10 - 0.37 x11` | 0.15-0.16 | 0.032-0.034 |
| r6c, it 300 | `+0.82 x10 - 0.59 x11` | 0.42 | 0.34 |
| r6c, it 550 (selected) | `+1.08 x10 - 0.77 x11` | 0.50 | 0.40 |

- **Training on the loss grows both terms of the rule, with the rule's signs**, for every seed: a positive weight
  on the downwind foot and a negative one, about half as large, on the upwind foot (the rule: 0.60 and -0.35).
  Nothing told the training which way to go; with these two inputs the grading is a direction the gradient has.
- **It is slow.** After 300 iterations, with the rate at 5 % of its peak, the response is a third of the
  rule's, and the contacts have gone from 0.90 / 0.91 / 0.88 to 0.85 / 0.85 / 0.83, a third of the way to the
  rule's 0.75 / 0.73 / 0.76. The selection set gains 1.2 % (0.8889 to 0.8786). The run from random weights
  (section 3.3) gets further; it also has twice the peak rate and twice the iterations, so the start is not the
  only difference between the two.
- **Other problems at iteration 300 of r6a**: the tubes, the general problem, the strong collision and the slow
  tube gain 0.3-1.8 %; `stagnation_strong` loses 2.3 %, `collide` 0.7 %, `transonic` 0.6 %, `expand_vac76` 0.5 %.

### 3.2 From the distilled networks

The distilled network of each seed (section 2.2) as the start. Selection set and the three contacts (moving /
low-Mach / slow); in bold the selected checkpoint:

| iteration | r6d (seed 0) | contacts | r6ds1 (seed 1) | contacts | r6ds2 (seed 2) | contacts |
|---|---|---|---|---|---|---|
| 0 | 0.8590 | 0.741 / 0.725 / 0.759 | 0.8586 | 0.742 / 0.728 / 0.753 | 0.8596 | 0.748 / 0.732 / 0.759 |
| 50 | 0.8573 | 0.720 / 0.707 / 0.752 | 0.8590 | 0.734 / 0.723 / 0.749 | 0.8589 | 0.726 / 0.722 / 0.754 |
| 100 | 0.8577 | 0.714 / 0.707 / 0.746 | 0.8563 | 0.719 / 0.711 / 0.744 | 0.8555 | 0.706 / 0.698 / 0.745 |
| 150 | **0.8545** | 0.709 / 0.702 / 0.741 | 0.8575 | 0.724 / 0.715 / 0.742 | 0.8546 | 0.708 / 0.701 / 0.744 |
| 200 | 0.8556 | 0.714 / 0.704 / 0.741 | 0.8562 | 0.719 / 0.710 / 0.740 | 0.8552 | 0.706 / 0.699 / 0.742 |
| 250 | 0.8556 | 0.708 / 0.701 / 0.741 | **0.8547** | 0.715 / 0.708 / 0.739 | **0.8542** | 0.701 / 0.693 / 0.742 |
| 300 | 0.8550 | 0.705 / 0.697 / 0.741 | 0.8551 | 0.716 / 0.708 / 0.739 | 0.8552 | 0.702 / 0.694 / 0.741 |

- **Training gains 0.5-0.6 % on the selection set from the rule** (0.8590 / 0.8586 / 0.8596 to 0.8545 / 0.8547 /
  0.8542), and the three seeds end within 0.0005 of each other. Against round 5 (0.8889 / 0.8893 / 0.8884) that
  is 3.8-3.9 % for every seed.
- **The contacts go below the rule's**: from 0.74 / 0.73 / 0.76 to 0.70-0.72 / 0.69-0.71 / 0.74.
- **The second selection set** (13 problems; not used for the selection) moves the same way: 0.9193 / 0.9178 /
  0.9170 at the start, 0.9150 / 0.9148 / 0.9114 at the selected checkpoints.
- **The validation loss of the five buckets** (mean) goes from 0.9037 / 0.9124 / 0.9129 to 0.8996 / 0.9089 /
  0.9073.
- **The response to the two inputs stays the rule's** (table of section 3.1): `+0.55..0.61 x10 - 0.32..0.37 x11`.
  The part that a linear function of the two inputs does not give doubles (rms 0.017-0.018 to 0.032-0.034).

### 3.3 From random weights

r6c is round 5's recipe with 12 inputs: the corner network as the start (selection 1.0000), 600 iterations, peak
rate 2e-3. Beside it r5a, the same recipe and seed with 10 inputs (`ROUND5.md`, section 2):

| iteration | r6c: selection | moving / low-Mach / slow contact | r5a: selection | contacts |
|---|---|---|---|---|
| 0 | 1.0000 | 1.000 / 1.000 / 1.000 | 1.0000 | 1.000 / 1.000 / 1.000 |
| 50 | 0.9771 | 0.900 / 0.906 / 0.887 | 0.9792 | 0.897 / 0.905 / 0.897 |
| 100 | 0.9061 | 0.880 / 0.887 / 0.861 | 0.9073 | 0.895 / 0.903 / 0.887 |
| 150 | 0.8920 | 0.838 / 0.842 / 0.832 | 0.9042 | 0.898 / 0.906 / 0.885 |
| 200 | 0.8827 | 0.812 / 0.808 / 0.820 | 0.9006 | 0.899 / 0.904 / 0.892 |
| 250 | 0.8700 | 0.779 / 0.786 / 0.778 | 0.8971 | 0.898 / 0.906 / 0.881 |
| 300 | 0.8635 | 0.744 / 0.742 / 0.774 | 0.8941 | 0.902 / 0.906 / 0.888 |
| 350 | 0.8606 | 0.741 / 0.746 / 0.762 | **0.8889** | 0.900 / 0.907 / 0.875 |
| 400 | 0.8567 | 0.718 / 0.706 / 0.757 | 0.8918 | 0.903 / 0.910 / 0.880 |
| 450 | 0.8556 | 0.716 / 0.702 / 0.755 | 0.8895 | 0.901 / 0.908 / 0.878 |
| 500 | 0.8554 | 0.717 / 0.702 / 0.756 | 0.8897 | 0.901 / 0.908 / 0.876 |
| 550 | **0.8547** | 0.713 / 0.699 / 0.755 | 0.8900 | 0.902 / 0.909 / 0.877 |
| 600 | 0.8562 | 0.717 / 0.702 / 0.756 | 0.8899 | 0.901 / 0.908 / 0.875 |

In bold the selected checkpoints (r6c: it 550; r5a: it 350).

- **With the two inputs, training from the corner network reaches the contact gain by itself.** The two runs
  agree to 0.002 over the first 100 iterations (0.9061 against 0.9073). From there the contacts of r6c fall, 0.88 /
  0.89 / 0.86 at iteration 100 to 0.74 / 0.74 / 0.77 at iteration 300 and 0.71 / 0.70 / 0.75 at the selected
  checkpoint, while those of r5a stay at 0.90 / 0.91 / 0.88 to the end. What is measured is the error at the
  contacts and the response to the two inputs (third item); the profile of `s2` across a front was not looked at
  for any network of this round.
- **It ends where the runs from the distilled networks end**: 0.8547 on the selection set (r6d, r6ds1, r6ds2:
  0.8545 / 0.8547 / 0.8542), the contacts at 0.713 / 0.699 / 0.755 (0.70-0.72 / 0.69-0.71 / 0.74), the second
  selection set at 0.9117 (0.9150 / 0.9148 / 0.9114), the validation loss of the five buckets at 0.8979 (r6d, on
  the same pools: 0.8996).
- **The response it learns is not the rule.** Its linear part has the rule's signs and is larger
  (`+1.08 x10 - 0.77 x11` at the selected checkpoint; the rule: `+0.60 x10 - 0.35 x11`), and a linear function of
  the two inputs leaves most of it unexplained (rms 0.40 of 0.50; the distilled networks: 0.018 of 0.15).
- One seed.

## 4. Evaluation in C++

The selected checkpoint of each seed on the suite (21 cases) and on the N and cfl sweeps of its 10 Riemann problems
(50 runs): `evaluate.py --round 6`, every method on the round-4 host (`ROUND4.md`, section 2; the operator keys
are round 4's). All run checks passed for every network (finite state, `viol_joint < 1e-14`, FCT bound violation
`< 1e-12`, no face outside the validated stability domain), and the network clipped no pressure at the floor.
Round 5 is the evaluation of `ROUND5.md`, section 3, made with the same binary; the distilled networks of section
2.2 and the run from random weights (r6c, one seed) were evaluated in the same way.

### 4.1 The suite

Geometric means of `L1(rho)` relative to S2MAX:

| network | all 21 | without CollidingStreams (20) | Riemann (10) | Riemann without CollidingStreams (9) | smooth (6) | contacts (3) | pulses and blast (2) | better than S2MAX on |
|---|---|---|---|---|---|---|---|---|
| r6d (seed 0, it 150) | 0.862 | 0.891 | 0.832 | 0.892 | 0.980 | 0.687 | 0.984 | 15 |
| r6ds1 (seed 1, it 250) | 0.854 | 0.884 | 0.823 | 0.885 | 0.971 | 0.678 | 0.985 | 15 |
| r6ds2 (seed 2, it 250) | 0.855 | 0.886 | 0.823 | 0.889 | 0.974 | 0.676 | 0.987 | 15 |
| **round 6, three seeds, mean** | **0.857** | **0.887** | **0.826** | **0.889** | **0.975** | **0.680** | **0.985** | 15.0 |
| round 6, three seeds, range | 0.854-0.862 | 0.884-0.891 | 0.823-0.832 | 0.885-0.892 | 0.971-0.980 | 0.676-0.687 | 0.984-0.987 | 15-15 |
| r6c (seed 0, it 550; from random weights) | 0.860 | 0.893 | 0.830 | 0.899 | 0.976 | 0.685 | 0.987 | 15 |
| **distilled (the rule), three seeds, mean** | **0.865** | **0.897** | **0.826** | **0.890** | **0.987** | **0.710** | **0.991** | 14.3 |
| distilled, three seeds, range | 0.864-0.867 | 0.895-0.901 | 0.824-0.827 | 0.884-0.894 | 0.983-0.990 | 0.703-0.716 | 0.990-0.992 | 14-15 |
| **round 5, three seeds, mean** | **0.912** | **0.948** | **0.856** | **0.927** | **0.983** | **0.913** | **0.994** | 14.3 |
| round 5, three seeds, range | 0.907-0.914 | 0.944-0.952 | 0.855-0.858 | 0.922-0.933 | 0.977-0.987 | 0.901-0.921 | 0.994-0.994 | 14-15 |
| **round 4, three seeds, mean** | **0.910** | **0.951** | **0.853** | **0.934** | **0.982** | **0.906** | **1.010** | 13.3 |
| **round 3 on the round-4 host, three seeds, mean** | **0.932** | **0.927** | **0.919** | **0.906** | **1.023** | **0.790** | **0.966** | 13.3 |
| FRONT (`dose=lw s2f=0.85`) | 0.972 | 0.970 | 0.979 | 0.975 | 0.973 | 0.936 | 0.991 | 14 |
| LW-FCT | 1.374 | 1.396 | 1.135 | 1.152 | 1.980 | 1.475 | 1.069 | 2 |

- **The suite is at 0.857** (0.854-0.862), where round 5 has 0.912 (0.907-0.914) and round 4 0.910: 6.0 % better
  than round 5 in the mean, 5.6-6.5 % seed by seed. Against FRONT it is at 0.881 (0.878-0.886; round 5: 0.938),
  against LW-FCT at 0.624 (0.664).
- **The contacts are at 0.680** (0.676-0.687): round 5 0.913, round 3 0.790, the rule 0.710.
- **Every group is better than in round 5 for the mean of the seeds**: the Riemann problems 0.826 against 0.856,
  smooth flow 0.975 against 0.983, the pulses and the blast 0.985 against 0.994. In smooth flow the seeds of the
  two rounds overlap.
- **Training added 1.0 % to the rule on the suite** (0.857 against 0.865; 0.4-1.4 % seed by seed): on the
  contacts (0.680 against 0.710), in smooth flow (0.975 against 0.987) and on the blast, not on the Riemann
  problems as a group (0.826 against 0.826).
- With the three near-identical contacts counted once: 0.878 (0.875-0.883) against 0.911 (0.908-0.913).
- **The run from random weights (r6c) is at 0.860**, inside the range of the three seeds, with the contacts at
  0.685. It is worse than every seed of the round on Sod (1.021), Toro4 (0.916), MovingSod (0.906) and RP0 (0.697),
  and better on CollidingStreams (0.405).
- **Better than S2MAX on 15 of 21 cases for every seed**, better than FRONT on 16.

### 4.2 Case by case

Mean of the three seeds (range). Bold: every seed of that round better than every seed of the other one of rounds
6 and 5 by more than 0.003.

| case | `L1(rho)` of S2MAX | FRONT | round 6: mean (range) | round 5: mean (range) | distilled: mean (range) |
|---|---|---|---|---|---|
| Sod | 4.729e-03 | 0.997 | **1.008** (1.007-1.010) | 1.033 (1.032-1.033) | 1.022 (1.020-1.024) |
| Lax | 8.885e-03 | 0.962 | **0.899** (0.899-0.900) | 0.920 (0.918-0.921) | 0.897 (0.896-0.898) |
| Toro3 | 4.484e-02 | 0.955 | 0.911 (0.907-0.916) | 0.889 (0.862-0.906) | 0.890 (0.866-0.906) |
| Toro4 | 4.445e-02 | 0.953 | 0.893 (0.881-0.907) | **0.854** (0.835-0.873) | 0.860 (0.838-0.874) |
| Toro5 | 1.644e-01 | 1.007 | **0.779** (0.765-0.792) | 0.808 (0.803-0.813) | 0.762 (0.761-0.765) |
| MovingSod | 4.007e-03 | 0.967 | **0.892** (0.889-0.894) | 0.942 (0.939-0.943) | 0.906 (0.903-0.909) |
| RP0 | 4.630e+00 | 0.937 | **0.663** (0.656-0.668) | 0.903 (0.868-0.924) | 0.711 (0.709-0.713) |
| CollidingStreams | 2.659e-02 | 1.017 | 0.428 (0.414-0.443) | 0.419 (0.403-0.440) | 0.418 (0.402-0.438) |
| DoubleRare123 | 1.605e-02 | 0.998 | 0.995 (0.994-0.997) | 0.998 (0.997-1.000) | 0.998 (0.997-1.000) |
| TwoRare | 1.498e-02 | 1.004 | 1.021 (1.021-1.022) | 1.022 (1.022-1.023) | 1.022 (1.022-1.023) |
| Smooth_cfl0.95_N100 | 4.074e-03 | 1.020 | 1.010 (1.007-1.013) | 1.016 (1.014-1.017) | 1.016 (1.015-1.018) |
| Smooth_cfl0.95_N200 | 1.024e-03 | 1.057 | 1.001 (1.000-1.002) | 1.001 (1.000-1.001) | 1.001 (1.001-1.001) |
| Smooth_cfl0.95_N400 | 2.564e-04 | 1.126 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Smooth_cfl0.4_N100 | 5.560e-03 | 0.778 | 0.857 (0.848-0.873) | 0.861 (0.856-0.866) | 0.884 (0.880-0.888) |
| Smooth_cfl0.4_N200 | 1.367e-03 | 0.862 | 0.985 (0.968-1.004) | 1.004 (0.984-1.022) | 1.000 (0.990-1.008) |
| Smooth_cfl0.4_N400 | 3.397e-04 | 1.042 | **1.008** (1.004-1.011) | 1.026 (1.016-1.031) | 1.029 (1.018-1.035) |
| Contact_p1 | 3.890e-03 | 0.935 | **0.678** (0.674-0.685) | 0.911 (0.899-0.919) | 0.707 (0.700-0.713) |
| Contact_p1000 | 3.879e-03 | 0.937 | **0.680** (0.676-0.686) | 0.914 (0.901-0.922) | 0.713 (0.703-0.723) |
| Contact_p100000 | 3.878e-03 | 0.937 | **0.683** (0.679-0.689) | 0.915 (0.902-0.922) | 0.710 (0.706-0.713) |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Blast | 7.602e-02 | 0.983 | **0.971** (0.969-0.973) | 0.988 (0.987-0.988) | 0.983 (0.980-0.984) |

- **Ten cases are better than in round 5 for every seed** (every seed ahead of every seed of round 5 by more
  than 0.003, the rule of the bold marks; without the margin the smooth wave at cfl 0.95 and N = 100 is an
  eleventh, 1.007-1.013 against 1.014-1.017): the three contacts (0.68 against 0.91), RP0 (0.66
  against 0.90), MovingSod (0.89 against 0.94), Toro5 (0.78 against 0.81), Lax (0.90 against 0.92), Sod (1.008
  against 1.033), the smooth wave at cfl 0.4 and N = 400 (1.008 against 1.026) and the blast (0.971 against
  0.988).
- **One case is worse for every seed: Toro4**, 0.893 (0.881-0.907) against 0.854 (0.835-0.873). The distilled
  networks are at round 5's value (0.860) and the run from random weights is at 0.916: the loss comes with
  training on the loss, not with the rule. That the two inputs have a part in it is not shown: round 4, trained
  without `x9`, `x10` and `x11`, is at 0.888 (0.870-0.908) on this case, and no run continued a round-5 network
  without the two inputs. Toro3 goes the same way (0.911 against 0.889; distilled 0.890; r6c 0.917; round 4:
  0.910): every seed is worse than every seed of round 5, the closest pair by 0.0009 (0.907-0.916 against
  0.862-0.906).
- **Against the distilled networks** every seed is better than every distilled network by more than 0.003 on
  Sod, MovingSod, RP0, the three contacts, the blast and the smooth wave at cfl 0.4 with N = 100 and 400, and
  worse on Toro4. Against the distilled network it started from, each seed is also worse on Toro3 (by 0.046 /
  0.001 / 0.016), Toro5 (0.031 / 0.004 / 0.015), CollidingStreams (0.005 / 0.013 / 0.012) and Lax (0.004 / 0.001 /
  0.003).
- **CollidingStreams is 2 % behind round 5**, 0.428 (0.414-0.443) against 0.419 (0.403-0.440): each seed is
  behind the same seed of round 5, and the ranges overlap. Round 4 had 0.37.
- **Sod is at 1.008** (round 5: 1.033, round 4: 1.031), **TwoRare at 1.021** as before.

### 4.3 Other resolutions and time steps

The 10 Riemann problems at N = 100, 200, 800 (cfl of the case) and at cfl 0.2, 0.8 (N = 400): round 6, mean of the
three seeds; round 5 in brackets.

| case | N = 100 | N = 200 | suite (N = 400) | N = 800 | cfl 0.2 | cfl 0.8 |
|---|---|---|---|---|---|---|
| Sod | 1.031 (1.044) | 1.031 (1.048) | 1.008 (1.033) | 1.020 (1.043) | 0.981 (1.027) | 1.013 (1.022) |
| Lax | 0.937 (0.933) | 0.918 (0.922) | 0.899 (0.920) | 0.875 (0.942) | 0.770 (0.844) | 0.973 (0.972) |
| Toro3 | 0.873 (0.863) | 0.910 (0.901) | 0.911 (0.889) | 0.926 (0.940) | 0.831 (0.830) | 0.963 (0.957) |
| Toro4 | 0.885 (0.893) | 0.929 (0.931) | 0.893 (0.854) | 0.931 (0.920) | 0.824 (0.812) | 0.965 (0.957) |
| Toro5 | 0.889 (0.889) | 0.846 (0.850) | 0.779 (0.808) | 0.763 (0.909) | 0.705 (0.786) | 0.896 (0.906) |
| MovingSod | 0.962 (0.950) | 0.953 (0.948) | 0.892 (0.942) | 0.877 (0.969) | 0.890 (0.976) | 0.973 (0.962) |
| RP0 | 0.701 (0.856) | 0.674 (0.866) | 0.663 (0.903) | 0.670 (0.969) | 0.685 (0.879) | 0.861 (0.925) |
| CollidingStreams | 0.485 (0.485) | 0.397 (0.395) | 0.428 (0.419) | 0.572 (0.553) | 0.308 (0.301) | 0.602 (0.597) |
| DoubleRare123 | 0.981 (0.980) | 1.001 (1.004) | 0.995 (0.998) | 0.997 (0.999) | 0.940 (0.944) | 1.000 (1.001) |
| TwoRare | 0.993 (0.993) | 1.011 (1.011) | 1.021 (1.022) | 1.018 (1.019) | 1.023 (1.022) | 1.004 (1.005) |
| **geometric mean (10)** | **0.856 (0.873)** | **0.840 (0.862)** | **0.826 (0.856)** | **0.851 (0.914)** | **0.762 (0.805)** | **0.916 (0.921)** |
| **without CollidingStreams (9)** | **0.912 (0.932)** | **0.913 (0.940)** | **0.889 (0.927)** | **0.890 (0.967)** | **0.842 (0.898)** | **0.960 (0.967)** |
| FRONT, geometric mean (10) | 0.979 | 0.979 | 0.979 | 0.978 | 0.975 | 0.990 |

- **Over the 50 sweep runs** round 6 is at 0.844 (0.842-0.846) and round 5 at 0.874 (0.871-0.877); over all 71
  runs, 0.847 (0.846-0.850) against 0.885 (0.882-0.888): 4.1-4.5 % seed by seed. The run from random weights is
  at 0.855 and 0.856: behind every seed of the round, most at N = 800 (0.882 against 0.851), and ahead of every
  seed of round 5.
- **Every column is better than in round 5 for every seed** (the ranges of the geometric means of the 10 problems
  do not overlap), most at N = 800 (0.851 against 0.914) and at cfl 0.2 (0.762 against 0.805), least at cfl 0.8
  (0.916 against 0.921).
- **On RP0, MovingSod, Toro5 and Lax the gain grows with the resolution**: RP0 0.70 / 0.67 / 0.66 / 0.67 from
  N = 100 to 800 against 0.86 / 0.87 / 0.90 / 0.97; MovingSod at N = 800 0.877 against 0.969, Toro5 0.763 against
  0.909, Lax 0.875 against 0.942. Not on the other problems that hold a contact: Sod gains 1.2 to 2.4 % at every
  N, and Toro3 and Toro4 lose 2.5 % and 4.6 % at N = 400. At N = 100 and 200 MovingSod is 1.3 % and 0.5 % worse
  than in round 5 in the mean of the seeds, Toro3 1.1 % and 1.0 %. CollidingStreams is 2.2 % behind at N = 400 and
  3.5 % at N = 800 (0.572 against 0.553), each seed behind the same seed of round 5.
- **Sod is still worse than S2MAX** at every resolution (1.008-1.031; round 5: 1.033-1.048), and better than
  S2MAX at cfl 0.2 (0.981). The runs worse than S2MAX by more than 2 % in the mean of the seeds, over the 71: Sod
  at N = 100 and 200 (1.031), TwoRare (1.021) and TwoRare at cfl 0.2 (1.023). The worst single run is Sod at
  N = 100, seed 1: 1.033.

### 4.4 Small Courant numbers

All in the C++ at N = 200, relative to S2MAX, mean of the three seeds; round 5 in brackets (`ROUND5.md`, section
3.4).

**A contact in a uniform flow, crossing 20 cells:**

| cfl | 0.6 | 0.3 | 0.15 | 0.08 | 0.04 | 0.02 |
|---|---|---|---|---|---|---|
| density 1 / 0.125 | 0.851 (0.915) | 0.731 (0.877) | 0.710 (0.856) | 0.708 (0.849) | 0.711 (0.845) | 0.713 (0.843) |
| density 0.575 / 1.75 | 0.891 (0.940) | 0.744 (0.892) | 0.710 (0.876) | 0.710 (0.868) | 0.714 (0.864) | 0.716 (0.863) |
| density 1 / 0.8 | 0.899 (0.942) | 0.747 (0.892) | 0.709 (0.878) | 0.711 (0.870) | 0.714 (0.867) | 0.716 (0.865) |
| FRONT (all three) | 0.96-0.97 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |

The contact gain holds at every time step: 0.71-0.75 from cfl 0.3 down, 0.85-0.90 at cfl 0.6. The worst single
value of the 54 is 0.901.

**Nine selection problems at smaller cfl** (their own cfl is 0.4):

| cfl | 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| shock tube, p ratio 10 | 0.993 (0.989) | 0.952 (0.952) | 0.944 (0.940) | 0.868 (0.866) |
| shock tube, p ratio 100 | 0.949 (0.945) | 0.909 (0.910) | 0.866 (0.871) | 0.800 (0.796) |
| shock tube, p ratio 1e4 | 0.937 (0.931) | 0.883 (0.888) | 0.858 (0.864) | 0.819 (0.824) |
| general | 0.957 (0.963) | 0.933 (0.944) | 0.891 (0.899) | 0.827 (0.834) |
| shock collision | 0.928 (0.935) | 0.892 (0.904) | 0.798 (0.803) | 0.732 (0.739) |
| shock collision, strong | 0.799 (0.801) | 0.768 (0.770) | 0.724 (0.727) | 0.696 (0.699) |
| moving contact | 0.708 (0.902) | 0.649 (0.876) | 0.697 (0.861) | 0.727 (0.856) |
| stagnation | 0.571 (0.583) | 0.384 (0.388) | 0.290 (0.294) | 0.221 (0.226) |
| stagnation, strong | 0.661 (0.646) | 0.570 (0.565) | 0.507 (0.502) | 0.469 (0.467) |

The moving contact is at 0.65-0.73 where round 5 has 0.86-0.90. The other eight problems are round 5's to 0.015:
the strong stagnation problem 0.4-2.3 % worse in every column, the tubes at their own cfl 0.4-0.6 % worse, the
general problem, the collisions and the stagnation problem better in every column.

**The blast** (N = 800): 0.971 (0.969-0.973); the level alone 1.037 (1.036-1.037), the `s2` channel alone 0.948
(0.946-0.951). Round 5: 0.988, 1.036 and 0.963.

### 4.5 Resolved waves

The entropy wave of `ROUND4.md`, section 4.5 (`rho = 1 + 0.3 cos(2 pi k x)` over one period at N = 200): round 6,
mean of the three seeds; round 5 in brackets.

| cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `eps = 1`, cfl 0.9 | 1.000 (1.000) | 1.000 (1.000) | 1.000 (1.001) | 1.004 (1.009) | 0.990 (1.012) | 0.953 (0.971) | 0.797 (0.803) | 0.677 (0.660) | 0.879 (0.864) |
| `eps = 1`, cfl 0.5 | 1.000 (1.000) | 1.006 (0.997) | 0.919 (0.928) | 0.841 (0.830) | 0.648 (0.676) | 0.548 (0.569) | 0.410 (0.411) | 0.376 (0.312) | 0.884 (0.893) |
| `eps = 1`, cfl 0.1 | 1.000 (1.000) | 1.495 (1.394) | 1.070 (1.068) | 0.760 (0.713) | 0.325 (0.302) | 0.159 (0.149) | 0.143 (0.119) | 0.165 (0.099) | 0.868 (0.765) |
| Mach 0.05, cfl 0.9 | 1.000 (1.000) | 0.997 (1.000) | 0.953 (0.950) | 0.893 (0.900) | 0.763 (0.709) | 0.639 (0.614) | 0.507 (0.498) | 0.510 (0.431) | 0.781 (0.759) |
| Mach 0.05, cfl 0.5 | 1.000 (1.000) | 1.011 (1.001) | 0.827 (0.881) | 0.713 (0.703) | 0.471 (0.453) | 0.416 (0.404) | 0.323 (0.316) | 0.339 (0.251) | 0.853 (0.864) |

- **On single modes round 6 is behind round 5**: the geometric mean of the 45 cells is 0.674 (0.666-0.689) against
  0.647 (0.636-0.656); FRONT 0.831. The mean of the seeds is better than round 5's in 15 cells, worse in 25 and
  equal in 5.
- **Three quarters of the loss is at 12.5 and 8 cells per wavelength, and that part comes with the training,
  not with the rule.** Over those 10 cells round 6 is at 0.564 and round 5 at 0.493: 73 % of the logarithm of the
  ratio summed over the 45 cells. At 12.5 cells per wavelength round 6 is worse than round 5 for every seed in
  four of the five rows (0.38 against 0.31, 0.17 against 0.10, 0.51 against 0.43, 0.34 against 0.25), and at 8
  cells in two (0.87 against 0.77 at cfl 0.1). The distilled networks are at round 5's values there (0.32, 0.10,
  0.42, 0.26 at 12.5 cells; 0.496 over the 10 cells; 0.653 over the 45). The run from random weights has the same
  loss (0.37, 0.17, 0.52, 0.33 at 12.5 cells; 0.566 over the 10 cells; 0.665 over the 45). By their definition
  the two inputs are zero on a single mode of 25 cells per wavelength or fewer (a window of 17 faces holds an
  extremum), so what changed is the network's response away from fronts.
- **The rest is there before the training.** Over the other 35 cells round 6 is at 0.709 (0.723 / 0.703 / 0.702)
  and round 5 at 0.699 (0.700 / 0.703 / 0.696), and the distilled networks are at 0.707 already. At Mach 0.05 and
  cfl 0.9 the distilled networks are worse than every seed of round 5 at 50, 33 and 25 cells per wavelength
  (0.945 against 0.900, 0.794 against 0.709, 0.653 against 0.614), and at Mach 0.05, cfl 0.5 at 50 cells (0.766
  against 0.703). Training takes part of that back (0.893, 0.763, 0.639; 0.713); at 33 cells and cfl 0.9 round 6
  is still worse than every seed of round 5. On the exact mode the mask of the two inputs is open at 128 of the
  200 faces at 50 cells per wavelength and at 76 at 33 cells, with the inputs at most 0.012 and 0.006 there.
  Whether this part of the loss is the rule or its fit by a network was not measured: the rule itself was not
  run on this table.
- **Better than round 5 for every seed** at 33 and 25 cells per wavelength at `eps = 1`, cfl 0.9 and 0.5 (0.99
  against 1.01, 0.95 against 0.97; 0.65 against 0.68, 0.55 against 0.57).
- **The failing cell is still there: 100 cells per wavelength at cfl 0.1, 1.51 / 1.50 / 1.47** for the three
  seeds (round 5: 1.16 / 1.49 / 1.56; r6c: 1.51), and 1.04-1.12 at 66.7 cells. The gate is round 4's. Round 7
  measures the loop behind it and changes the gate (`ROUND7.md`).

## 5. What the networks do with `x10` and `x11`

The three networks of the round (r6d, r6ds1, r6ds2) in the C++ at their selected checkpoints, relative to S2MAX,
mean of the seeds.

### 5.1 The two inputs set to zero

The same network run with both front inputs, or one of them, replaced by zero at every face:

| selection problem (N = 200) | full network | `x10 = x11 = 0` | `x10 = 0` | `x11 = 0` |
|---|---|---|---|---|
| tube_p10 | 0.993 | 0.993 | 0.992 | 0.993 |
| tube_p100 | 0.949 | 0.948 | 0.949 | 0.948 |
| tube_p1e4 | 0.937 | 0.937 | 0.937 | 0.936 |
| general | 0.957 | 0.965 | 0.972 | 0.955 |
| transonic | 0.982 | 0.983 | 0.983 | 0.979 |
| collide | 0.928 | 0.930 | 0.922 | 0.940 |
| collide_strong | 0.799 | 0.811 | 0.818 | 0.799 |
| expand | 1.004 | 1.004 | 1.004 | 1.004 |
| expand_vac76 | 1.009 | 1.009 | 1.009 | 1.009 |
| contact_moving | 0.708 | 0.906 | 0.912 | 0.881 |
| contact_lowmach | 0.701 | 0.909 | 0.905 | 0.929 |
| wave_k3 | 1.002 | 1.002 | 1.002 | 1.002 |
| wave_M0.05 | 1.000 | 1.000 | 1.000 | 1.000 |
| stagnation | 0.571 | 0.571 | 0.571 | 0.571 |
| stagnation_strong | 0.661 | 0.661 | 0.661 | 0.661 |
| contact_slow | 0.741 | 0.896 | 0.914 | 0.803 |
| tube_slow | 0.799 | 0.799 | 0.801 | 0.799 |
| **geometric mean (17)** | **0.854** (0.854-0.855) | **0.892** (0.890-0.892) | **0.893** (0.892-0.894) | **0.884** (0.884-0.885) |

| suite case (N = 400) | full network | `x10 = x11 = 0` | `x10 = 0` | `x11 = 0` |
|---|---|---|---|---|
| Sod | 1.008 | 1.022 | 1.010 | 1.047 |
| Lax | 0.899 | 0.921 | 0.928 | 0.893 |
| Toro3 | 0.912 | 0.914 | 0.913 | 0.919 |
| Toro4 | 0.893 | 0.894 | 0.896 | 0.893 |
| Toro5 | 0.779 | 0.812 | 0.805 | 0.785 |
| MovingSod | 0.892 | 0.922 | 0.939 | 0.946 |
| RP0 | 0.663 | 0.893 | 0.865 | 1.259 |
| CollidingStreams | 0.428 | 0.428 | 0.428 | 0.428 |
| DoubleRare123 | 0.995 | 0.996 | 0.995 | 0.996 |
| TwoRare | 1.021 | 1.021 | 1.021 | 1.021 |
| **geometric mean (10)** | **0.826** (0.823-0.832) | **0.861** (0.857-0.867) | **0.859** (0.855-0.866) | **0.890** (0.888-0.895) |

- **Without the two inputs the networks are round-5 networks**: 0.892 on the selection set (round 5: 0.889), the
  contacts at 0.91 / 0.91 / 0.90, the suite's Riemann problems at 0.861 (round 5: 0.856), RP0 at 0.89.
- **The moving and the low-Mach contact, RP0 and MovingSod need both inputs; other gains come with one.** With
  either input removed the moving and the low-Mach contact are at 0.88-0.93 (0.91 without both) and MovingSod at
  0.94-0.95 (0.92 without both). On RP0 the downwind term without the upwind one is harmful: 1.26 with
  `x11 = 0`, where the full network has 0.66 and the network without both 0.89. The slow contact has 60 % of its
  gain with `x10` alone (0.803; 0.896 without both, 0.741 with both); Lax and Toro5 have theirs with `x10` alone
  (0.893 and 0.785; with both 0.899 and 0.779), Sod with `x11` alone (1.010; with both 1.008). The selection set
  is at 0.884-0.893 with one input removed.
- **Where the inputs act besides the contacts of the selection set**: RP0 (0.66 against 0.89), which is itself
  a density jump in a uniform flow, the kind of problem the rule was designed on; MovingSod (0.89 against 0.92),
  Toro5 (0.78 against 0.81), Lax (0.90 against 0.92), Sod (1.008 against 1.022), the strong collision (0.80
  against 0.81) and the general problem (0.957 against 0.965). The five suite cases among them hold a contact.
- **Where they do nothing** (to 0.002): the tubes of the selection set, the rarefactions, the waves, the
  stagnation problems, the slow tube, Toro3, Toro4, CollidingStreams. Toro4's loss against round 5 (section 4.2)
  is there with the inputs set to zero as well (0.894): it is not the inputs' doing.

### 5.2 Two channels

One output channel at a time, the other at the corner; round 5 in brackets (`ROUND5.md`, section 4.1). The 17
selection problems at N = 200:

| problem | full network | level only | `s2` only |
|---|---|---|---|
| shock tubes, p ratio 10 / 100 / 1e4 | 0.993 / 0.949 / 0.937 | 1.008 / 1.021 / 1.003 | 0.984 / 0.943 / 0.931 |
| general / transonic | 0.957 / 0.982 | 1.004 / 1.003 | 0.949 / 0.975 |
| shock collision / strong | 0.928 / 0.799 | 0.927 / 0.889 | 1.011 / 0.956 |
| expansion / near vacuum | 1.004 / 1.009 | 1.000 / 1.002 | 1.003 / 1.009 |
| moving contact / low-Mach contact / slow contact | 0.708 / 0.701 / 0.741 (0.902 / 0.909 / 0.871) | 1.000 / 1.000 / 1.000 | 0.708 / 0.701 / 0.741 |
| entropy wave k = 3 / M = 0.05 | 1.002 / 1.000 | 1.000 / 1.000 | 1.002 / 1.000 |
| stagnation / stagnation_strong | 0.571 / 0.661 | 0.580 / 0.663 | 1.038 / 1.057 |
| slow shock tube | 0.799 | 0.881 | 0.973 |
| **geometric mean (17)** | **0.854 (0.889)** | **0.930 (0.931)** | **0.933 (0.973)** |

The suite's Riemann problems at N = 400:

| case | full network | level only | `s2` only |
|---|---|---|---|
| Sod | 1.008 (1.033) | 1.005 (1.006) | 1.003 (1.026) |
| Lax | 0.899 (0.920) | 1.003 (1.004) | 0.898 (0.916) |
| Toro3 | 0.912 (0.889) | 1.009 (1.009) | 0.910 (0.907) |
| Toro4 | 0.893 (0.854) | 0.988 (0.993) | 0.900 (0.887) |
| Toro5 | 0.779 (0.808) | 0.899 (0.898) | 0.825 (0.916) |
| MovingSod | 0.892 (0.942) | 1.001 (1.001) | 0.890 (0.938) |
| RP0 | 0.663 (0.903) | 1.000 (1.000) | 0.663 (0.903) |
| CollidingStreams | 0.428 (0.419) | 0.439 (0.435) | 1.060 (1.046) |
| DoubleRare123 | 0.995 (0.998) | 1.000 (1.000) | 0.996 (0.999) |
| TwoRare | 1.021 (1.022) | 0.999 (1.000) | 1.021 (1.022) |
| **geometric mean (10)** | **0.826 (0.856)** | **0.912 (0.911)** | **0.910 (0.954)** |
| without CollidingStreams (9) | 0.889 (0.927) | 0.989 (0.990) | 0.894 (0.944) |

- **The gain of the round is in the `s2` channel**: alone it is at 0.933 on the selection problems and at 0.910 on
  the suite's Riemann problems, where round 5 has 0.973 and 0.954. The level alone is round 5's (0.930 against
  0.931; 0.912 against 0.911).
- **The division of work is round 5's**: the contacts and RP0 are `s2` alone (the level does nothing there:
  1.000), stagnation and the weak collision are the level alone, the strong collision, the slow tube and Toro5
  need both.
- **Toro4** (worse than in round 5 for every seed, section 4.2): the `s2` channel alone is at 0.900 against 0.887
  and the level alone at 0.988 against 0.993; the two together gave 0.854 in round 5 and give 0.893 here. Not
  examined further.

### 5.3 The loss by family of problems

The training loss relative to S2MAX on the validation pools of seed 0 (twin; 128 problems per bucket, 64 in the
long one; arithmetic means as in the objective; mean and range over the three seeds), as in `ROUND5.md`, section
4.3. Bold: every seed of one round better than every seed of the other by more than 0.003. The rows "cfl below
0.1" are the problems of the whole bucket with a cfl below 0.1, whatever their family.

| bucket | family (problems) | round 5, three seeds | round 6, three seeds |
|---|---|---|---|
| per100 | box (23) | 0.936 (0.935-0.937) | **0.895** (0.894-0.896) |
|  | Fourier, k <= 3 (42) | 1.025 (1.018-1.029) | **1.013** (1.010-1.015) |
|  | Fourier, k > 3 (21) | 0.707 (0.707-0.708) | 0.709 (0.704-0.718) |
|  | Fourier + box (16) | **0.917** (0.915-0.918) | 0.936 (0.935-0.938) |
|  | Fourier + pulse (9) | 0.673 (0.669-0.676) | 0.677 (0.671-0.687) |
|  | pulse (17) | 0.676 (0.672-0.681) | 0.685 (0.680-0.693) |
|  | **all** (128) | 0.872 (0.871-0.874) | 0.865 (0.863-0.869) |
| per200 | box (17) | 0.920 (0.918-0.922) | **0.844** (0.843-0.845) |
|  | Fourier, k <= 3 (41) | 1.080 (1.072-1.085) | 1.073 (1.072-1.074) |
|  | Fourier, k > 3 (17) | 0.921 (0.918-0.925) | **0.911** (0.908-0.913) |
|  | Fourier + box (17) | **0.919** (0.917-0.921) | 0.932 (0.931-0.934) |
|  | Fourier + pulse (17) | **0.763** (0.760-0.767) | 0.781 (0.779-0.785) |
|  | pulse (19) | 0.697 (0.694-0.701) | 0.700 (0.698-0.704) |
|  | **all** (128) | 0.917 (0.915-0.918) | **0.908** (0.907-0.910) |
| rp100 | collision, near stagnation (32) | 1.037 (1.036-1.040) | 1.035 (1.034-1.035) |
|  | contact (15) | 0.931 (0.930-0.932) | **0.870** (0.868-0.872) |
|  | general, expansion (26) | 1.009 (1.006-1.011) | 1.003 (0.998-1.007) |
|  | stagnation (8) | 0.792 (0.788-0.798) | 0.789 (0.786-0.795) |
|  | shock tube (47) | 1.008 (0.995-1.022) | 1.013 (1.009-1.017) |
|  | every family, cfl below 0.1 (23) | 1.048 (1.024-1.080) | 1.054 (1.031-1.069) |
|  | **all** (128) | 0.993 (0.988-0.999) | 0.986 (0.983-0.988) |
| rp200 | collision, near stagnation (38) | 1.006 (1.006-1.007) | 1.006 (1.005-1.007) |
|  | contact (15) | 0.920 (0.918-0.924) | **0.822** (0.818-0.826) |
|  | general, expansion (34) | 1.027 (1.022-1.034) | 1.023 (1.019-1.030) |
|  | stagnation (12) | 0.865 (0.863-0.867) | 0.862 (0.860-0.865) |
|  | shock tube (29) | 0.981 (0.971-0.997) | 0.969 (0.967-0.973) |
|  | every family, cfl below 0.1 (17) | 0.983 (0.971-1.006) | 0.968 (0.963-0.976) |
|  | **all** (128) | 0.983 (0.982-0.985) | **0.967** (0.966-0.970) |
| long200 | collision, near stagnation (32) | 0.847 (0.842-0.850) | 0.844 (0.841-0.849) |
|  | general, expansion (3) | 1.029 (1.027-1.031) | 1.029 (1.028-1.030) |
|  | stagnation (26) | 0.627 (0.625-0.631) | 0.624 (0.623-0.628) |
|  | shock tube (3) | 0.944 (0.940-0.949) | 0.941 (0.939-0.944) |
|  | every family, cfl below 0.1 (10) | 0.876 (0.875-0.878) | 0.871 (0.868-0.875) |
|  | **all** (64) | 0.771 (0.768-0.774) | 0.768 (0.766-0.771) |

- **The gain is where the inputs fire** (section 1): the contacts (0.87 against 0.93 at N = 100, 0.82 against 0.92
  at N = 200) and the boxes (0.895 against 0.936, 0.84 against 0.92).
- **Two families are worse than in round 5 for every network: a box or a pulse on a Fourier background**
  (0.936 against 0.917 and 0.932 against 0.919 for Fourier + box; 0.781 against 0.763 for Fourier + pulse at
  N = 200). The distilled networks have part of that loss already: 0.931 and 0.924 for Fourier + box (three
  quarters of the loss at N = 100, two fifths at N = 200), 0.779 for Fourier + pulse at N = 200 (nearly all).
- Every bucket is better as a whole in the mean of the seeds; the periodic and the Riemann bucket at N = 200 for
  every seed (0.908 against 0.917, 0.967 against 0.983).

## 6. What was not done, and what the numbers are not

- **The gate was not changed.** The failing cell at 100 cells per wavelength and cfl 0.1 is still there (1.47-1.51,
  section 4.5). Round 7 takes it up (`ROUND7.md`).
- **The rule and the two inputs were designed on the selection set's own contacts** (`ROUND5.md`, sections 5.6, 5.7
  and 6): the coefficients 0.6 and -0.35, the two terms and the mask. The three contacts of the selection set are
  therefore not a test of the inputs, and the suite's three contacts and RP0 are of the same kind (a density
  jump in a uniform flow). Of another kind, and not used for the design: the suite's other cases with a contact
  (MovingSod, Toro5, Lax, Sod; sections 4.2 and 5.1). The validation pools (their contacts and boxes, section
  5.3) were not used for the rule of section 2.1; a predecessor, the rule that replaces the network's value, was
  scored on them by family before the additive form and the mask were fixed (`ROUND5.md`, section 5.6).
- **The three seeds are not three independent trainings.** Each starts from a network fitted to the same rule
  on that seed's round-5 network; the seeds differ in the round-5 network, in the data and in 300 iterations.
  That they end within 0.0005 of each other on the selection set says little about the spread of the recipe.
- **From random weights there is one run, one seed** (r6c). That training reaches the contact gain by itself
  (section 3.3) rests on it and on the first 150 to 300 iterations of the three runs of section 3.1. What is
  measured for it is the error at the contacts and a response to the two inputs that has the rule's signs and is
  mostly not linear; the profile of `s2` across a front was not measured for any network of the round. On the 71
  runs it is behind every seed of the round (0.856 against 0.846-0.850).
- **r6as1 and r6as2 were stopped at iteration 150.** Section 3.1 has seed 0 to iteration 300 and seeds 1 and 2
  to iteration 150.
- **What training costs was not examined**: Toro4 (worse than in round 5 for every seed, section 4.2) and
  single modes at 12.5 and 8 cells per wavelength (section 4.5). The distilled networks do not have these losses
  (Toro4 0.860, the modes at round 5's values) and the run from random weights has both (Toro4 0.916, the modes
  as the three seeds): they come with training on the loss, from either start. Whether the two inputs have a
  part in them is not known: no run trained without them from the same start, and round 4, without `x9`, `x10`
  and `x11`, has Toro4 at 0.888. Which output moved, and where, was not looked at.
- **Nor the loss on single modes of 33 to 50 cells per wavelength at Mach 0.05**, which the distilled networks
  have before any training (section 4.5). The rule itself was not run on the resolution table.
- **Nor what the rule costs**: a box or a pulse on a Fourier background is worse than in round 5 (section 5.3),
  and the distilled networks have part of that loss before any training (for the pulse at N = 200 nearly all of
  it).
- **The response fit of section 3.1** uses the validation faces of seed 0 for every network, and only the faces
  with an open gate and the dose off the cap. It measures the part of the response that is linear in the two
  inputs; for r6c most of the response is not.
- **Sod and TwoRare are still worse than S2MAX** (1.008-1.031 and 1.021); CollidingStreams is at 0.43 (round 5:
  0.42; round 4: 0.37).
- **The pressure-feature derivative is still not regularised**; the round clips from the first iteration, as
  rounds 4 and 5.
- **The suite is not a held-out test of the design of rounds 4 to 6** (`ROUND4.md`, section 6). Round 6 made its
  choices on the selection set (twin): the start from the distilled networks and the checkpoints. The networks
  were run on the suite after training.
- **Which code ran.** Every run of the round was trained with the code of commit ccbfbb0 (the fingerprint of the
  training code that each run records is that commit's), and evaluated with the binary of the same source.
- **One dimension, the first-order host.**

## 7. Assessment and next steps

**What round 6 settled**
1. **The two inputs carry the contact gain into the network.** The suite goes from 0.912 to 0.857 and the 71
   runs from 0.885 to 0.847, every seed, with the contacts at 0.68 (round 3: 0.79) and no group of cases worse in
   the mean of the seeds. Without the two inputs the same networks are round-5 networks (0.892 on the selection
   set, section 5.1).
2. **With these inputs training reaches the contact gain.** From the round-5 networks with rows of zeros it
   grows both terms with the rule's signs, slowly (a third of the rule in 300 iterations). From random weights it
   reaches the level of the distilled runs (r6c, one seed: 0.8547 on the selection set, the contacts at 0.71 /
   0.70 / 0.75; 0.860 on the suite).
   Round 5 asked why training does not find the grading from `x4`, `x5` and `x9`; what is measured now is that it
   reaches the rule's errors at the contacts once the two products are inputs, with a response to them that has
   the rule's signs. The profile of `s2` across a front was not measured for the networks of this round.
3. **The distillation was a shortcut, not a need**, as far as one run shows. It gave three networks in 300
   iterations each from the round-5 networks that existed; the run from random weights reaches the same
   selection score in 550, and is behind every seed on the 71 runs (0.856 against 0.846-0.850).
4. **Training adds little to the rule, and takes something away.** 0.5-0.6 % on the selection set and 1.0 % on
   the suite, on the contacts and in smooth flow; Toro4 and the shortest single modes are worse than before it,
   and they are worse in the run from random weights as well. Each seed is also behind the distilled network it
   started from on Toro3, Toro5, CollidingStreams and Lax (section 4.2).
5. **The moving and the low-Mach contact, RP0 and MovingSod need both inputs** (section 5.1); the slow contact,
   Lax, Toro5 and Sod have most of their gain with one. The gain is in the `s2` channel (section 5.2).

**Open after round 6**
- **The gate feedback** at 100 cells per wavelength and cfl 0.1 (1.47-1.51). Next.
- **What training loses**: Toro4 and Toro3, single modes at 12.5 cells per wavelength and below. And what the
  distilled networks lose before it: single modes of 33 to 50 cells per wavelength at Mach 0.05.
- **A box or a pulse on a Fourier background** is worse than in round 5, in part with the rule alone.
- Everything open after round 4 (`ROUND4.md`, section 7): Sod and TwoRare 1-3 % worse than S2MAX, low Fourier
  modes at small cfl, the pressure-feature derivative. CollidingStreams at N = 400 and above is 2 to 4 % behind
  round 5.
- **More seeds from random weights**, to know the spread of the recipe without the rule.

**Next step (round 7)**
- **The gate on a window.** Round 7 measures the loop behind the failing cell and replaces the gate's argument
  by the mean of `x8` over the faces within 8 faces (`SPEC.md`, section 19; `train.py --round 7`).

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 6 [--seed 1|2] \
        --init-from <network> --lr 1e-3 --out build/train/r6d --iters 300 --val-every 50 --sel-N 200 --sel-alt \
        --save-ckpts                                                     # r6d, r6ds1, r6ds2; r6a, r6as1, r6as2
    ... --round 6 --out build/train/r6c --iters 600 --val-every 50 --sel-N 200 --sel-alt --save-ckpts     # r6c
    python learned/distil_front.py select <round-5 run> <its best.txt> --rule                 # section 2.1
    python learned/distil_front.py collect <round-5 run> <its best.txt> tr.npz 384 train      # section 2.2
    python learned/distil_front.py collect <round-5 run> <its best.txt> val.npz 128 val
    python learned/distil_front.py fit tr.npz val.npz <its best.txt> <distilled network>
    python learned/distil_front.py select <round-5 run> <distilled network>
    python learned/evaluate.py <weights> --round 6 --label R6 --extra-N 100,200,800 --extra-cfl 0.2,0.8 --out ... --md ...

`<round-5 run>` is the directory of a round-5 training run (`train.py --round 5`, `ROUND5.md`): `distil_front.py`
reads its configuration and its pools, which `train.py` writes at the start of a run and which are not in the
repository. The start of r6a, r6as1 and r6as2 is the round-5 checkpoint as a 12-input network,
`netio.save(path, netio.widen(netio.load(<best.txt>), 12))`.

The checkpoints, configurations and logs are in `learned/weights/round6/`:
- the selected checkpoints of the three seeds: r6d (it 150), r6ds1 (it 250), r6ds2 (it 250);
- the distilled networks they start from: `r6dist_s0.txt`, `r6dist_s1.txt`, `r6dist_s2.txt`;
- r6c at its selected checkpoint (it 550);
- r6a at iteration 300, and the configurations and logs of r6as1 and r6as2.

The tables of sections 1, 3.1 (the response fit), 4.4, 4.5 and 5 were made with scripts that are not in the
repository; they use `learned/twin.py`, `learned/train.py`, `learned/netio.py`, `learned/distil_front.py` and the
binary only.
