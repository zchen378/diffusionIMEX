# Round 5 of the learned dose

Round 4 (`ROUND4.md`, section 7) left two items for this round:
1. a tenth network input `x9`, whether the density is monotone over the faces within 8 faces, so that the network
   can tell an isolated density front from the flank of a pulse and keep round 3's `s2` there;
2. the gate with a dead zone, tested with retraining.

Round 5 does item 1. Item 2 was not done (section 6).

- **Operator.** A tenth network input (`SPEC.md`, sections 2 and 17). The operator keys are round 4's, and a
  network with 8 or 9 inputs runs as before.
- **Training.** `train.py --round 5`; evaluation `evaluate.py --round 5`.
- **Weights, configurations and logs** of every run reported here: `learned/weights/round5/`.

## Summary

- **The input (section 1).** `x9` is 1 where the density is monotone over 17 faces. Every steep face of a contact
  has `x9 > 0.9`; so have a third or more of the steep faces of the pulses of the training data.
- **Runs (section 2).** Three seeds from a cold start, 600 iterations, round 4's recipe otherwise. On the
  selection set (twin, 17 problems) every seed is at 0.888-0.889, where round 4 has 0.898-0.902: 1.3 % better in
  the mean (1.0-1.4 % seed by seed), at collisions, at stagnation and on the slow tube. **The three contacts did not move** (0.90 / 0.91 / 0.87).
- **Result, three seeds (section 3; C++, 21 cases, round-4 host, relative to S2MAX).**
  - Suite **0.912** (0.907-0.914); round 4: 0.910 (0.906-0.916); round 3 on the same host: 0.932; FRONT 0.972.
    **On the suite round 5 is round 4.**
  - Better than round 4 for every seed on Toro5 (0.808 against 0.839) and on the blast (0.988 against 1.021);
    worse for every seed on CollidingStreams (0.419 against 0.374), at N = 400 and above.
  - The contacts are at 0.913 (round 4: 0.906; round 3: 0.790), RP0 at 0.903 (0.880; 0.682).
  - Over the suite and the sweeps (71 runs): 0.885 against 0.885.
  - Resolved waves are as in round 4, the failing cell included (100 cells per wavelength at cfl 0.1: 1.16-1.56).
    At small time steps the contacts are as in round 4; the tubes, the collisions and the stagnation problem are
    better than in round 4 at cfl 0.05 (section 3.4).
- **What the network does with `x9` (section 4).** It feeds the level, not `s2`: with `x9` held constant the
  selection score is 0.902-0.906 for every seed, and in the seed where the two outputs were separated (seed 0) the
  whole difference is in the level output. On the validation pools the long bucket gained 1.7 % and the four short
  ones moved by 0.6 % at most, in either direction.
- **Why the contacts did not move (section 5).** The round-3 gain on contacts is not a larger `s2` at the front. It
  is a **grading of `s2` across the front**: `s2 / (1 - x0^2)` about 1.2 at the downwind foot of the front, falling
  to 0.9 at its upwind foot (the corner is 0.75, the cap 1.45), read off the two one-sided smoothness inputs `x4`
  and `x5`. The round-4 and round-5 networks examined (seed 0 of each) hold one value across the front (1.04-1.08),
  and that value is the best constant.
  - No constant `s2` at the front does better than 0.89 on the three contacts; the round-3 network is at 0.83.
  - A rule by hand that adds `0.6 (1 - x5) - 0.35 (1 - x4)` to the network's own `s2 / n` at isolated fronts puts
    the contacts at **0.73 / 0.72 / 0.75** and the selection set at 0.862 (from 0.894), with none of the other 14
    selection problems worse by more than 0.1 %. Each term alone does much less (0.86 and 0.89 on the contacts,
    section 5.6).
  - A warm start from the round-3 network loses the round-3 contacts within 50 iterations (0.83 to 0.91), with
    `x9` among the inputs as without it (r5h, as r4h in round 4).
  - Why training does not find the grading is not measured. On the validation pools a rule of this kind (the one
    of section 5.6 that replaces the network's `s2`; the additive one was not run there) is worth 0.3-0.9 % of the
    loss of four buckets and nothing in the long one.
- **Not done, and limits (section 6).** The dead-zone gate; the pressure-feature regularisation. Section 5 is the
  twin with one seed, and its rules were fitted on the selection set's own contacts.
- **Next (section 7).** The two terms of the rule as inputs of the network: round 6 (`ROUND6.md`, in preparation).

## 1. The input `x9`

`x9` is the net change of the density over the 17 faces within 8 faces of a face, as a fraction of its total
variation there (`SPEC.md`, section 2): 1 where the density is monotone over that window, less where the window
holds an extremum, 0 on a constant state. It depends on the density alone and has no derivative in the twin.

It is the first condition of the indicator of `ROUND4.md`, section 5.5, as a number. The second condition (the gas
moves as a whole) is not in it; the network has the compression `x1` of the face for that, and the unit of the
floor.

**Where it is 1 on the training problems.** `x9` at the steep faces of the validation problems (the faces with `x2`
at least 0.3 of the problem's largest, gate at least 0.5; after the bucket's steps; rollouts of r4g):

| family (pool) | 10 % / median / 90 % of `x9` | share of faces with `x9 > 0.9` |
|---|---|---|
| contact (rp100) | 0.994 / 0.996 / 1.000 | 1.00 |
| general, expansion (rp100) | 0.60 / 1.00 / 1.00 | 0.78 |
| stagnation (rp100) | 0.65 / 0.97 / 1.00 | 0.75 |
| collision, near stagnation (rp100) | 0.06 / 0.67 / 1.00 | 0.45 |
| shock tube (rp100) | 0.02 / 0.21 / 0.99 | 0.29 |
| box (per100) | 0.09 / 1.00 / 1.00 | 0.76 |
| Fourier, k <= 3 (per100) | 0.62 / 0.98 / 1.00 | 0.65 |
| Fourier, k > 3 (per100) | 0.18 / 0.79 / 1.00 | 0.41 |
| pulse (per100) | 0.05 / 0.58 / 1.00 | 0.34 |
| box (per200) | 0.995 / 0.997 / 1.000 | 0.97 |
| pulse (per200) | 0.12 / 0.80 / 1.00 | 0.42 |

- Every steep face of a contact has `x9 > 0.9`, and nine in ten have more than 0.994.
- `x9` does not single the contacts out. The edge of a box is a contact as well, and at N = 200 it is alone in
  its window (97 %). A third of the steep faces of the pulses and two fifths of those of the short waves have
  `x9 > 0.9` too: a flank that is monotone over 17 faces.
- In a shock tube after 60 steps at N = 100, 29 % of the steep faces have `x9 > 0.9`; at the others the density
  has an extremum within the window.

## 2. Runs

`train.py --round 5`: round 4's recipe (`ROUND4.md`, section 2) with the 10-32-32-2 network (352 + 1056 + 66 = 1474
parameters). The first nine rows of the first layer start as round 4's of the same seed, the tenth from a stream
of its own (`netio.init_lw10`). Three seeds from a cold start, 600 iterations each, about 6940 s per run with the
three in parallel on 4 cores.

| iteration | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sel, r5a | 0.979 | 0.907 | 0.904 | 0.901 | 0.897 | 0.894 | 0.889 | 0.892 | 0.890 | 0.890 | 0.890 | 0.890 |
| sel, r5as1 | 0.979 | 0.911 | 0.903 | 0.898 | 0.899 | 0.896 | 0.897 | 0.891 | 0.890 | 0.890 | 0.890 | 0.889 |
| sel, r5as2 | 0.980 | 0.918 | 0.903 | 0.897 | 0.896 | 0.893 | 0.888 | 0.892 | 0.889 | 0.889 | 0.889 | 0.889 |
| alt, mean of the seeds | 0.974 | 0.964 | 0.959 | 0.957 | 0.956 | 0.953 | 0.951 | 0.951 | 0.950 | 0.949 | 0.950 | 0.949 |
| moving contact / slow contact, mean | 0.900 / 0.904 | 0.898 / 0.890 | 0.898 / 0.883 | 0.898 / 0.885 | 0.900 / 0.881 | 0.902 / 0.884 | 0.901 / 0.874 | 0.903 / 0.876 | 0.903 / 0.874 | 0.902 / 0.873 | 0.903 / 0.873 | 0.902 / 0.872 |
| stagnation / stagnation_strong, mean | 1.022 / 1.048 | 0.623 / 0.660 | 0.611 / 0.656 | 0.587 / 0.650 | 0.599 / 0.643 | 0.600 / 0.641 | 0.593 / 0.642 | 0.584 / 0.653 | 0.578 / 0.657 | 0.584 / 0.653 | 0.585 / 0.657 | 0.581 / 0.657 |
| shock collision / strong, mean | 1.011 / 0.992 | 0.963 / 0.914 | 0.960 / 0.864 | 0.951 / 0.852 | 0.952 / 0.838 | 0.943 / 0.822 | 0.940 / 0.811 | 0.942 / 0.810 | 0.935 / 0.802 | 0.934 / 0.798 | 0.935 / 0.800 | 0.934 / 0.799 |

`sel`: the geometric mean over the 17 selection problems of the error relative to S2MAX (twin, N = 200); `alt`:
the 13 problems of round 3's set.

**The selected checkpoints**, against round 4's (`ROUND4.md`, section 3.8):

| problem | r5a (it 350) | r5as1 (it 600) | r5as2 (it 350) | round 5, mean | round 4, mean |
|---|---|---|---|---|---|
| tube_p10 | 0.992 | 0.990 | 0.986 | 0.989 | 0.990 |
| tube_p100 | 0.947 | 0.944 | 0.944 | 0.945 | 0.941 |
| tube_p1e4 | 0.940 | 0.927 | 0.925 | 0.931 | 0.929 |
| general | 0.965 | 0.965 | 0.959 | 0.963 | 0.966 |
| transonic | 0.976 | 0.976 | 0.980 | 0.977 | 0.977 |
| collide | 0.935 | 0.938 | 0.932 | **0.935** | 0.956 |
| collide_strong | 0.809 | 0.802 | 0.793 | **0.801** | 0.843 |
| expand | 1.004 | 1.004 | 1.004 | 1.004 | 1.004 |
| expand_vac76 | 1.008 | 1.012 | 1.008 | 1.009 | 1.011 |
| contact_moving | 0.900 | 0.906 | 0.900 | 0.902 | 0.905 |
| contact_lowmach | 0.907 | 0.912 | 0.907 | 0.909 | 0.912 |
| wave_k3 | 1.002 | 1.002 | 1.003 | 1.002 | 1.003 |
| wave_M0.05 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| stagnation | 0.568 | 0.579 | 0.603 | **0.583** | 0.630 |
| stagnation_strong | 0.647 | 0.649 | 0.641 | **0.646** | 0.670 |
| contact_slow | 0.875 | 0.869 | 0.869 | 0.871 | 0.871 |
| tube_slow | 0.806 | 0.807 | 0.805 | **0.806** | 0.822 |
| **geometric mean (17)** | **0.889** | **0.889** | **0.888** | **0.889** | **0.900** |
| alt (13) | 0.951 | 0.950 | 0.947 | 0.950 | 0.956 |

Bold: every round-5 seed better than every round-4 seed by more than 0.003.

- **1.3 % on the selection set in the mean, 1.0-1.4 % seed by seed** (0.888-0.889 against 0.898-0.902), and the
  seeds agree to 0.001 (round 4: 0.004).
- **The gain is at collisions, at stagnation and on the slow tube**: 0.801 against 0.843, 0.583 against 0.630, 0.806
  against 0.822. These are the problems of round 4's level (`ROUND4.md`, section 5.1).
- **The three contacts did not move**: 0.902 / 0.909 / 0.871 against 0.905 / 0.912 / 0.871. The hybrid test that
  motivated `x9` had them at 0.838 / 0.840 / 0.821, and the selection score at 0.889: training reached the same
  score by another route.

## 3. Evaluation in C++

The selected checkpoint of each seed on the suite (21 cases) and on the N and cfl sweeps of its 10 Riemann problems
(50 runs): `evaluate.py --round 5`, every method on the round-4 host (`ROUND4.md`, section 2; the operator keys
are round 4's). All run checks passed for every network (finite state, `viol_joint < 1e-14`, FCT bound violation
`< 1e-12`, no face outside the validated stability domain), and the network clipped no pressure at the floor.
Rounds 4 and 3 are the evaluations of `ROUND4.md`, section 4 (an earlier build); the three baselines of every run
agree with this build's to the last digit.

### 3.1 The suite

Geometric means of `L1(rho)` relative to S2MAX:

| network | all 21 | without CollidingStreams (20) | Riemann (10) | Riemann without CollidingStreams (9) | smooth (6) | contacts (3) | pulses and blast (2) | better than S2MAX on |
|---|---|---|---|---|---|---|---|---|
| r5a (seed 0, it 350) | 0.914 | 0.947 | 0.856 | 0.922 | 0.987 | 0.918 | 0.994 | 14 |
| r5as1 (seed 1, it 600) | 0.907 | 0.944 | 0.855 | 0.926 | 0.977 | 0.901 | 0.994 | 15 |
| r5as2 (seed 2, it 350) | 0.914 | 0.952 | 0.858 | 0.933 | 0.985 | 0.921 | 0.994 | 14 |
| **round 5, three seeds, mean** | **0.912** | **0.948** | **0.856** | **0.927** | **0.983** | **0.913** | **0.994** | 14.3 |
| round 5, three seeds, range | 0.907-0.914 | 0.944-0.952 | 0.855-0.858 | 0.922-0.933 | 0.977-0.987 | 0.901-0.921 | 0.994-0.994 | 14-15 |
| **round 4, three seeds, mean** | **0.910** | **0.951** | **0.853** | **0.934** | **0.982** | **0.906** | **1.010** | 13.3 |
| round 4, three seeds, range | 0.906-0.916 | 0.946-0.959 | 0.846-0.860 | 0.926-0.945 | 0.979-0.984 | 0.897-0.911 | 1.000-1.024 | 12-15 |
| **round 3 on the round-4 host, three seeds, mean** | **0.932** | **0.927** | **0.919** | **0.906** | **1.023** | **0.790** | **0.966** | 13.3 |
| round 3 on the round-4 host, three seeds, range | 0.929-0.936 | 0.923-0.930 | 0.914-0.925 | 0.900-0.912 | 1.022-1.025 | 0.786-0.794 | 0.965-0.968 | 13-14 |
| FRONT (`dose=lw s2f=0.85`) | 0.972 | 0.970 | 0.979 | 0.975 | 0.973 | 0.936 | 0.991 | 14 |
| LW-FCT | 1.374 | 1.396 | 1.135 | 1.152 | 1.980 | 1.475 | 1.069 | 2 |

- **On the suite round 5 is round 4**: 0.912 (0.907-0.914) against 0.910 (0.906-0.916). Against FRONT it is at
  0.938 (0.933-0.940; round 4: 0.936), against LW-FCT at 0.664 (0.663).
- **By group** the two rounds differ by less than their seeds do, with one exception: the pulses and the blast,
  0.994 for every round-5 seed and 1.000-1.024 in round 4. That is the blast (section 3.2).
- **The contacts are where round 4 left them**: 0.913 (0.901-0.921) against 0.906 (0.897-0.911); round 3: 0.790.
- With the three near-identical contacts counted once: 0.911 (0.908-0.913) against 0.910 (0.906-0.917).
- **The 1.3 % of the selection set (section 2) is not on the suite.** The selection problems that gained are
  collisions, stagnation and the slow tube at N = 200; the suite's case of that kind is CollidingStreams, and there
  round 5 is worse than round 4 (next section).

### 3.2 Case by case

Mean of the three seeds (range). Bold: every seed of that round better than every seed of the other one of rounds
5 and 4 by more than 0.003.

| case | `L1(rho)` of S2MAX | FRONT | round 5: mean (range) | round 4: mean (range) | round 3 on the round-4 host: mean (range) |
|---|---|---|---|---|---|
| Sod | 4.729e-03 | 0.997 | 1.033 (1.032-1.033) | 1.031 (1.028-1.038) | 0.994 (0.992-0.996) |
| Lax | 8.885e-03 | 0.962 | 0.920 (0.918-0.921) | 0.922 (0.921-0.923) | 0.931 (0.926-0.936) |
| Toro3 | 4.484e-02 | 0.955 | 0.889 (0.862-0.906) | 0.910 (0.889-0.935) | 0.851 (0.846-0.859) |
| Toro4 | 4.445e-02 | 0.953 | 0.854 (0.835-0.873) | 0.888 (0.870-0.908) | 0.836 (0.834-0.838) |
| Toro5 | 1.644e-01 | 1.007 | **0.808** (0.803-0.813) | 0.839 (0.830-0.850) | 0.980 (0.963-0.992) |
| MovingSod | 4.007e-03 | 0.967 | 0.942 (0.939-0.943) | 0.937 (0.926-0.957) | 0.924 (0.918-0.928) |
| RP0 | 4.630e+00 | 0.937 | 0.903 (0.868-0.924) | 0.880 (0.850-0.897) | 0.682 (0.633-0.718) |
| CollidingStreams | 2.659e-02 | 1.017 | 0.419 (0.403-0.440) | **0.374** (0.371-0.379) | 1.046 (1.035-1.055) |
| DoubleRare123 | 1.605e-02 | 0.998 | 0.998 (0.997-1.000) | 0.998 (0.996-1.001) | 0.995 (0.993-0.996) |
| TwoRare | 1.498e-02 | 1.004 | 1.022 (1.022-1.023) | 1.022 (1.021-1.024) | 1.017 (1.016-1.018) |
| Smooth_cfl0.95_N100 | 4.074e-03 | 1.020 | 1.016 (1.014-1.017) | 1.016 (1.015-1.017) | 1.008 (1.001-1.022) |
| Smooth_cfl0.95_N200 | 1.024e-03 | 1.057 | 1.001 (1.000-1.001) | 1.001 (1.001-1.001) | 1.026 (1.008-1.059) |
| Smooth_cfl0.95_N400 | 2.564e-04 | 1.126 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.056 (1.020-1.125) |
| Smooth_cfl0.4_N100 | 5.560e-03 | 0.778 | 0.861 (0.856-0.866) | 0.853 (0.851-0.855) | 0.907 (0.904-0.911) |
| Smooth_cfl0.4_N200 | 1.367e-03 | 0.862 | 1.004 (0.984-1.022) | 1.013 (0.994-1.024) | 1.010 (0.981-1.025) |
| Smooth_cfl0.4_N400 | 3.397e-04 | 1.042 | 1.026 (1.016-1.031) | 1.020 (1.016-1.022) | 1.149 (1.054-1.208) |
| Contact_p1 | 3.890e-03 | 0.935 | 0.911 (0.899-0.919) | 0.904 (0.895-0.909) | 0.789 (0.785-0.793) |
| Contact_p1000 | 3.879e-03 | 0.937 | 0.914 (0.901-0.922) | 0.906 (0.897-0.911) | 0.790 (0.786-0.794) |
| Contact_p100000 | 3.878e-03 | 0.937 | 0.915 (0.902-0.922) | 0.908 (0.899-0.913) | 0.791 (0.787-0.795) |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Blast | 7.602e-02 | 0.983 | **0.988** (0.987-0.988) | 1.021 (0.999-1.049) | 0.934 (0.931-0.937) |

- **Toro5: 0.81** (round 4: 0.84), for every seed. Toro4 and Toro3 are lower in the mean as well (0.85 and 0.89
  against 0.89 and 0.91), with the seeds of the two rounds overlapping.
- **Blast: 0.988** for every seed (0.987-0.988), where round 4 has 0.999-1.049. The level alone is at 1.036
  (1.032-1.039; round 4: 1.050), the `s2` channel alone at 0.963 (0.956-0.970; round 4: 0.967).
- **CollidingStreams: 0.42** (0.403-0.440), where round 4 has 0.37 (0.371-0.379): worse for every seed, 12 % in
  the mean (9-18 % seed by seed), on the case round 4 was aimed at. It is so at N = 400 and above, and at N = 400
  for cfl 0.2 and 0.8; at N = 100 and 200 the two rounds agree (section 3.3). The training data has N = 100 and
  200. I have not examined why.
- **Contacts and RP0: 0.91 and 0.90**, as in round 4 (0.90-0.91 and 0.88) and unlike round 3 (0.79 and 0.68).
- **Sod: 1.03, TwoRare: 1.02**, as in round 4.
- **Smooth flow**: as in round 4 to 0.01 in every case.

### 3.3 Other resolutions and time steps

The 10 Riemann problems at N = 100, 200, 800 (cfl of the case) and at cfl 0.2, 0.8 (N = 400): round 5, mean of the
three seeds; round 4 in brackets.

| case | N = 100 | N = 200 | suite (N = 400) | N = 800 | cfl 0.2 | cfl 0.8 |
|---|---|---|---|---|---|---|
| Sod | 1.044 (1.042) | 1.048 (1.047) | 1.033 (1.031) | 1.043 (1.040) | 1.027 (1.024) | 1.022 (1.021) |
| Lax | 0.933 (0.936) | 0.922 (0.924) | 0.920 (0.922) | 0.942 (0.945) | 0.844 (0.861) | 0.972 (0.973) |
| Toro3 | 0.863 (0.890) | 0.901 (0.902) | 0.889 (0.910) | 0.940 (0.965) | 0.830 (0.900) | 0.957 (0.958) |
| Toro4 | 0.893 (0.908) | 0.931 (0.922) | 0.854 (0.888) | 0.920 (0.970) | 0.812 (0.879) | 0.957 (0.959) |
| Toro5 | 0.889 (0.895) | 0.850 (0.869) | 0.808 (0.839) | 0.909 (0.904) | 0.786 (0.850) | 0.906 (0.923) |
| MovingSod | 0.950 (0.954) | 0.948 (0.951) | 0.942 (0.937) | 0.969 (0.965) | 0.976 (0.967) | 0.962 (0.963) |
| RP0 | 0.856 (0.841) | 0.866 (0.848) | 0.903 (0.880) | 0.969 (0.942) | 0.879 (0.864) | 0.925 (0.920) |
| CollidingStreams | 0.485 (0.482) | 0.395 (0.402) | 0.419 (0.374) | 0.553 (0.503) | 0.301 (0.251) | 0.597 (0.576) |
| DoubleRare123 | 0.980 (0.980) | 1.004 (1.004) | 0.998 (0.998) | 0.999 (0.999) | 0.944 (0.942) | 1.001 (1.002) |
| TwoRare | 0.993 (0.993) | 1.011 (1.011) | 1.022 (1.022) | 1.019 (1.019) | 1.022 (1.023) | 1.005 (1.005) |
| **geometric mean (10)** | **0.873 (0.876)** | **0.862 (0.863)** | **0.856 (0.853)** | **0.914 (0.909)** | **0.805 (0.809)** | **0.921 (0.920)** |
| **without CollidingStreams (9)** | **0.932 (0.936)** | **0.940 (0.940)** | **0.927 (0.934)** | **0.967 (0.971)** | **0.898 (0.921)** | **0.967 (0.969)** |
| FRONT, geometric mean (10) | 0.979 | 0.979 | 0.979 | 0.978 | 0.975 | 0.990 |

- **Over the 50 sweep runs** round 5 is at 0.874 (0.871-0.877) and round 4 at 0.875 (0.871-0.880); over all 71
  runs, 0.885 (0.882-0.888) against 0.885 (0.881-0.891).
- **Without the CollidingStreams runs round 5 is ahead**: 0.940 (0.938-0.943) against 0.947 (0.943-0.954) on the
  other 45 sweep runs. The difference is at cfl 0.2: 0.898 (0.894-0.901) against 0.921 (0.916-0.927) on the 9
  problems, with Toro3, Toro4 and Toro5 at 0.83, 0.81, 0.79 against 0.90, 0.88, 0.85.
- **CollidingStreams is worse than in round 4 at N = 400 and above, whatever the time step**: 0.42 against 0.37 in
  the suite (N = 400), 0.55 against 0.50 at N = 800, and at N = 400 0.30 against 0.25 at cfl 0.2 and 0.60 against
  0.58 at cfl 0.8, for every seed in each. At N = 100 and 200, the resolutions of the training data, the rounds
  agree (0.48 against 0.48, 0.39 against 0.40). Both cfl numbers are inside the training range.
- **Toro4 at N = 200 is worse than in round 4 for every seed** (0.930-0.934 against 0.921-0.923); at N = 800 and at
  cfl 0.2 it is better for every seed (0.90-0.94 against 0.95-1.00; 0.81 against 0.86-0.90).
- **Sod is worse than S2MAX in every run** (1.022-1.048; worst single seed 1.049 at N = 200). Besides Sod, the
  runs worse than S2MAX by more than 2 % in the mean of the seeds, over the 71: TwoRare (1.022, and 1.022 at cfl
  0.2) and the smooth wave at cfl 0.4, N = 400 (1.026; round 4: 1.020). The blast is no longer one of them.
- **RP0** is at 0.86-0.97 (round 4: 0.84-0.94), higher in every column, the seeds overlapping.

### 3.4 Small Courant numbers

All in the C++ at N = 200, relative to S2MAX, mean of the three seeds.

**A contact in a uniform flow, crossing 20 cells** (round 4: `ROUND4.md`, section 4.4):

| cfl | 0.6 | 0.3 | 0.15 | 0.08 | 0.04 | 0.02 |
|---|---|---|---|---|---|---|
| density 1 / 0.125 | 0.915 | 0.877 | 0.856 | 0.849 | 0.845 | 0.843 |
| density 0.575 / 1.75 | 0.940 | 0.892 | 0.876 | 0.868 | 0.864 | 0.863 |
| density 1 / 0.8 | 0.942 | 0.892 | 0.878 | 0.870 | 0.867 | 0.865 |
| FRONT (all three) | 0.96-0.97 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |

Round 4's values to 0.006; the worst single value of the 54 is 0.943.

**Nine selection problems at smaller cfl** (their own cfl is 0.4); round 4 in brackets:

| cfl | 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| shock tube, p ratio 10 | 0.989 (0.991) | 0.952 (0.952) | 0.940 (0.963) | 0.866 (0.913) |
| shock tube, p ratio 100 | 0.945 (0.941) | 0.910 (0.888) | 0.871 (0.879) | 0.796 (0.843) |
| shock tube, p ratio 1e4 | 0.931 (0.929) | 0.888 (0.888) | 0.864 (0.863) | 0.824 (0.860) |
| general | 0.963 (0.966) | 0.944 (0.953) | 0.899 (0.895) | 0.834 (0.843) |
| shock collision | 0.935 (0.956) | 0.904 (0.933) | 0.803 (0.831) | 0.739 (0.766) |
| shock collision, strong | 0.801 (0.843) | 0.770 (0.793) | 0.727 (0.756) | 0.699 (0.737) |
| moving contact | 0.902 (0.906) | 0.876 (0.880) | 0.861 (0.865) | 0.856 (0.859) |
| stagnation | 0.583 (0.630) | 0.388 (0.424) | 0.294 (0.315) | 0.226 (0.240) |
| stagnation, strong | 0.646 (0.670) | 0.565 (0.586) | 0.502 (0.509) | 0.467 (0.464) |

Every problem improves relative to S2MAX as the time step shrinks. The gain over round 4 at collisions and at
stagnation holds down to cfl 0.05 (one cell of eight is 0.003 the other way), and the three tubes are 4-6 % better
than in round 4 at cfl 0.05. One cell is worse than in round 4 for every seed: the tube with pressure ratio 100 at
cfl 0.2 (0.906-0.913 against 0.879-0.893).

### 3.5 Resolved waves

The entropy wave of `ROUND4.md`, section 4.5 (`rho = 1 + 0.3 cos(2 pi k x)` over one period at N = 200): round 5,
mean of the three seeds; round 4 in brackets.

| cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `eps = 1`, cfl 0.9 | 1.000 (1.000) | 1.000 (1.000) | 1.001 (1.001) | 1.009 (1.010) | 1.012 (1.015) | 0.971 (0.973) | 0.803 (0.804) | 0.660 (0.660) | 0.864 (0.856) |
| `eps = 1`, cfl 0.5 | 1.000 (1.000) | 0.997 (1.008) | 0.928 (0.932) | 0.830 (0.858) | 0.676 (0.671) | 0.569 (0.562) | 0.411 (0.414) | 0.312 (0.322) | 0.893 (0.888) |
| `eps = 1`, cfl 0.1 | 1.000 (1.000) | 1.394 (1.506) | 1.068 (1.060) | 0.713 (0.736) | 0.302 (0.303) | 0.149 (0.153) | 0.119 (0.137) | 0.099 (0.127) | 0.765 (0.802) |
| Mach 0.05, cfl 0.9 | 1.000 (1.000) | 1.000 (0.998) | 0.950 (0.948) | 0.900 (0.874) | 0.709 (0.702) | 0.614 (0.614) | 0.498 (0.493) | 0.431 (0.431) | 0.759 (0.755) |
| Mach 0.05, cfl 0.5 | 1.000 (1.000) | 1.001 (1.053) | 0.881 (0.889) | 0.703 (0.696) | 0.453 (0.448) | 0.404 (0.403) | 0.316 (0.318) | 0.251 (0.265) | 0.864 (0.861) |

- Round 4's picture in every cell: S2MAX to three digits at 200 cells per wavelength, gains from 50 cells down
  (up to a factor 10 at cfl 0.1; not at `eps = 1`, cfl 0.9, where 50 and 33 cells are at 1.009 and 1.012, as in
  round 4), 0.76-0.89 at 8 cells.
- **The failing cell is still there: 100 cells per wavelength at cfl 0.1, 1.16 / 1.49 / 1.56** for the three seeds
  (round 4: 1.49-1.52), and 1.05-1.09 at 66.7 cells. It is the cell where round 4 found a feedback through the
  gate (`ROUND4.md`, section 4.5, measured there on one network); here only the error was measured. The gate is
  round 4's, and the dead zone proposed there was not built in this round.
- Geometric mean of the 45 cells: 0.647 (0.636-0.656) against 0.657 (0.654-0.658); FRONT 0.831.

## 4. What the network does with `x9`

### 4.1 Two channels

One output channel at a time, the other at the corner (C++, relative to S2MAX; mean of the three seeds; round 4 in
brackets: `ROUND4.md`, section 5.1). The 17 selection problems and the suite's CollidingStreams at N = 200:

| problem | full network | level only | s2 only |
|---|---|---|---|
| shock tubes, p ratio 10 / 100 / 1e4 | 0.989 / 0.945 / 0.931 | 1.009 / 1.021 / 1.003 | 0.977 / 0.940 / 0.927 |
| general / transonic | 0.963 / 0.977 | 1.005 / 1.004 | 0.953 / 0.970 |
| shock collision / strong | 0.935 / 0.801 (0.956 / 0.843) | 0.935 / 0.893 (0.958 / 0.908) | 1.018 / 0.970 (1.020 / 0.970) |
| expansion / near vacuum | 1.004 / 1.009 | 1.000 / 1.001 | 1.004 / 1.009 |
| moving contact / low-Mach contact / slow contact | 0.902 / 0.909 / 0.871 (0.906 / 0.912 / 0.871) | 1.000 / 1.000 / 1.000 | 0.902 / 0.909 / 0.871 |
| entropy wave k = 3 / M = 0.05 | 1.003 / 1.000 | 1.000 / 1.000 | 1.003 / 1.000 |
| stagnation / stagnation_strong | 0.583 / 0.646 (0.630 / 0.670) | 0.585 / 0.655 (0.628 / 0.687) | 1.046 / 1.062 (1.044 / 1.061) |
| slow shock tube | 0.806 (0.822) | 0.880 (0.896) | 1.001 (0.980) |
| CollidingStreams (suite case at N = 200) | 0.395 (0.402) | 0.407 (0.417) | 1.065 (1.076) |
| **geometric mean (17)** | **0.889 (0.900)** | **0.931 (0.940)** | **0.973 (0.973)** |

The suite's Riemann problems at N = 400:

| case | full network | level only | s2 only |
|---|---|---|---|
| Sod | 1.033 | 1.006 | 1.026 |
| Lax | 0.920 | 1.004 | 0.916 |
| Toro3 | 0.889 | 1.009 | 0.907 |
| Toro4 | 0.854 | 0.993 | 0.887 |
| Toro5 | 0.808 | 0.898 | 0.916 |
| MovingSod | 0.942 | 1.001 | 0.938 |
| RP0 | 0.903 | 1.000 | 0.903 |
| CollidingStreams | 0.419 | 0.435 | 1.046 |
| DoubleRare123 | 0.998 | 1.000 | 0.999 |
| TwoRare | 1.022 | 1.000 | 1.022 |
| **geometric mean (10)** | **0.856 (0.853)** | **0.911 (0.904)** | **0.954 (0.957)** |
| without CollidingStreams (9) | 0.927 (0.934) | 0.990 (0.991) | 0.944 (0.946) |

- **The gain of the round is in the level.** On the selection problems the `s2` channel alone is at 0.973 in both
  rounds, the level alone at 0.931 against 0.940: the collisions, the stagnation problems and the slow tube.
- **On CollidingStreams at N = 400 the level does less than round 4's**: 0.435 alone (0.411-0.459) against 0.396;
  at N = 200 it is at 0.407 against 0.417. That is the loss of section 3.2.
- **The `s2` channel is round 4's in the mean** (0.973 in both rounds on the selection problems, 0.954 against
  0.957 on the suite's Riemann problems): the contacts are at 0.87-0.91 and RP0 at 0.90 with `s2` alone, Sod and
  TwoRare at 1.026 and 1.022. Case by case it is not the same: with `s2` alone Toro3 and Toro4 are lower than in
  round 4 for every seed (0.907 and 0.887 against 0.926 and 0.905), and on these two cases that is the difference
  between the rounds (the level alone: 1.009 and 0.993 against 1.004 and 0.994); the slow tube is higher (1.001
  against 0.980).

### 4.2 `x9` replaced by a constant

The selected checkpoints with `x9` held at 0 or at 1 on every face (twin, N = 200, relative to S2MAX; mean of the
three seeds):

| problem | `x9` as computed | `x9 = 0` | `x9 = 1` |
|---|---|---|---|
| shock tubes, p ratio 10 / 100 / 1e4 | 0.989 / 0.945 / 0.931 | 0.983 / 0.950 / 0.927 | 0.990 / 0.927 / 0.922 |
| general / transonic | 0.963 / 0.977 | 0.956 / 0.978 | 0.965 / 0.979 |
| shock collision / strong | 0.935 / 0.801 | 1.013 / 0.846 | 0.953 / 0.845 |
| expansion / near vacuum | 1.004 / 1.009 | 1.004 / 1.010 | 1.004 / 1.010 |
| moving contact / low-Mach contact / slow contact | 0.902 / 0.909 / 0.871 | 0.903 / 0.910 / 0.871 | 0.902 / 0.909 / 0.871 |
| entropy wave k = 3 / M = 0.05 | 1.002 / 1.000 | 1.001 / 1.000 | 1.002 / 1.000 |
| stagnation / stagnation_strong | 0.583 / 0.646 | 0.666 / 0.682 | 0.608 / 0.685 |
| slow shock tube | 0.806 | 0.806 | 0.918 |
| **geometric mean (17)** | **0.889** | **0.905** | **0.904** |

- **Without `x9` the network is at 0.902-0.906 for every seed**: round 4's score (0.900) and a little behind it.
  What the round gained is what the network reads from `x9`.
- **It reads both ends.** The collisions and the stagnation problem need the large values (`x9 = 0`: 1.013 and
  0.666 against 0.935 and 0.583); the slow tube needs the small ones (`x9 = 1`: 0.918 against 0.806); the strong
  collision and stagnation_strong lose 5-6 % either way.
- **The contacts do not depend on it**: 0.902 / 0.909 / 0.871 with either constant, to 0.002. At a contact `x9`
  is 1 anyway (section 1), and with 0 in its place the network's `s2` there is the same.
- **`x9` goes into the level only.** With the constant fed to the level output alone, the scores of the first seed
  are those of the table (0.9055 and 0.9047 against 0.9056 and 0.9046); fed to the `s2` output alone they are the
  unablated ones (0.8890 and 0.8890 against 0.8889).

So training used the tenth input for round 4's own mechanism, the floor on the dissipation, and, in the seed where
the two outputs were separated, not for `s2`.
`x9` tells a face in a monotone stretch from a face among extrema, and the network sets the level by it. For the
contacts it had the input since iteration 0 and did not use it: section 5.

### 4.3 The loss by family of problems

The training loss relative to S2MAX on the validation pools of seed 0 (twin; 128 problems per bucket, 64 in the
long one; arithmetic means as in the objective; mean and range over the three seeds). The pools are those of
`ROUND4.md`, section 5.3. Bold: every seed of one round better than every seed of the other by more than 0.003.
The rows "cfl below 0.1" are the problems of the whole bucket with a cfl below 0.1, whatever their family.

| bucket | family (problems) | round 4, three seeds | round 5, three seeds |
|---|---|---|---|
| per100 | box (23) | 0.937 (0.937-0.938) | 0.936 (0.935-0.937) |
|  | Fourier, k <= 3 (42) | 1.021 (1.018-1.025) | 1.025 (1.018-1.029) |
|  | Fourier, k > 3 (21) | 0.707 (0.706-0.707) | 0.707 (0.707-0.708) |
|  | Fourier + box (16) | 0.918 (0.918-0.919) | 0.917 (0.915-0.918) |
|  | Fourier + pulse (9) | 0.675 (0.674-0.676) | 0.673 (0.669-0.676) |
|  | pulse (17) | 0.675 (0.673-0.678) | 0.676 (0.672-0.681) |
|  | **all** (128) | 0.871 (0.870-0.873) | 0.872 (0.871-0.874) |
| per200 | box (17) | 0.922 (0.921-0.922) | 0.920 (0.918-0.922) |
|  | Fourier, k <= 3 (41) | 1.077 (1.073-1.078) | 1.080 (1.072-1.085) |
|  | Fourier, k > 3 (17) | 0.916 (0.915-0.917) | 0.921 (0.918-0.925) |
|  | Fourier + box (17) | 0.921 (0.920-0.921) | 0.919 (0.917-0.921) |
|  | Fourier + pulse (17) | 0.765 (0.763-0.766) | 0.763 (0.760-0.767) |
|  | pulse (19) | 0.696 (0.694-0.698) | 0.697 (0.694-0.701) |
|  | **all** (128) | 0.916 (0.915-0.917) | 0.917 (0.915-0.918) |
| rp100 | collision, near stagnation (32) | **1.023** (1.017-1.029) | 1.037 (1.036-1.040) |
|  | contact (15) | 0.932 (0.932-0.933) | 0.931 (0.930-0.932) |
|  | general, expansion (26) | **0.983** (0.979-0.989) | 1.009 (1.006-1.011) |
|  | stagnation (8) | 0.804 (0.800-0.807) | 0.792 (0.788-0.798) |
|  | shock tube (47) | 1.016 (0.978-1.036) | 1.008 (0.995-1.022) |
|  | every family, cfl below 0.1 (23) | 1.014 (0.945-1.056) | 1.048 (1.024-1.080) |
|  | **all** (128) | 0.988 (0.973-0.998) | 0.993 (0.988-0.999) |
| rp200 | collision, near stagnation (38) | 1.005 (0.997-1.011) | 1.006 (1.006-1.007) |
|  | contact (15) | 0.923 (0.920-0.927) | 0.920 (0.918-0.924) |
|  | general, expansion (34) | 1.024 (1.019-1.028) | 1.027 (1.022-1.034) |
|  | stagnation (12) | 0.861 (0.860-0.862) | 0.865 (0.863-0.867) |
|  | shock tube (29) | 1.014 (0.990-1.027) | 0.981 (0.971-0.997) |
|  | every family, cfl below 0.1 (17) | 1.025 (0.979-1.050) | 0.983 (0.971-1.006) |
|  | **all** (128) | 0.989 (0.985-0.992) | 0.983 (0.982-0.985) |
| long200 | collision, near stagnation (32) | 0.867 (0.858-0.871) | **0.847** (0.842-0.850) |
|  | general, expansion (3) | **1.017** (1.013-1.019) | 1.029 (1.027-1.031) |
|  | stagnation (26) | 0.637 (0.637-0.638) | **0.627** (0.625-0.631) |
|  | shock tube (3) | 0.942 (0.940-0.944) | 0.944 (0.940-0.949) |
|  | every family, cfl below 0.1 (10) | **0.865** (0.862-0.868) | 0.876 (0.875-0.878) |
|  | **all** (64) | 0.784 (0.779-0.787) | **0.771** (0.768-0.774) |

- **On the four short buckets round 5 is round 4 to 0.6 %**: 0.872 / 0.917 / 0.993 / 0.983 against 0.871 / 0.916 /
  0.988 / 0.989. The seeds overlap in three of them; in rp200 every round-5 seed is below every round-4 seed, by
  0.0005 at the closest (0.982-0.985 against 0.985-0.992). The periodic families agree to 0.005.
- **The long bucket gained, for every seed**: 0.771 (0.768-0.774) against 0.784 (0.779-0.787), at the collisions
  (0.847 against 0.867) and at stagnation (0.627 against 0.637). These are 360 steps at N = 200, the horizon of the
  selection set, and the same problems as its gain.
- **Two families of the shortest Riemann bucket lost, for every seed**: collisions 1.037 against 1.023 and general
  problems 1.009 against 0.983 (N = 100, 60 steps); the long bucket's problems below cfl 0.1 lost 1 % as well.
  The gain of the level grows with the horizon (`ROUND4.md`, section 1.2). Which output carries the loss over 60
  steps was not measured: there is no channel ablation on the pools.

## 5. Why the contacts did not move: the round-3 gain is a grading of `s2`

Section 5.1 is a training run and section 5.5 fits a network; the rest of sections 5.2 to 5.7 are tests on the
twin without training (N = 200 for the selection problems), and one dump of the C++ (section 5.3). The general network G is r5a at iteration 300 unless another is named; the front network F
is the round-3 network r3 (iteration 450) as a 10-input network (`netio.widen`). The **flagged faces** are those of
`ROUND4.md`, section 5.5: the density monotone to 90 % over the faces within 8 faces (`x9 >= 0.9`, up to the
regularisation of `x9`) and `lam (max u - min u) < 1e-3` over the same window. `n = 1 - x0^2`; the corner (S2MAX)
is `s2 / n = 0.75`, the cap of the mapping `1.45`.

### 5.1 r5h: with `x9` among the inputs, a warm start still gives the round-3 contacts up

The round-5 recipe (seed 0) started from the round-3 network r3 as a 10-input network; stopped at iteration 68.

| | iteration 0 | iteration 50 |
|---|---|---|
| validation loss: per100 / per200 | 1.175 / 1.159 | 0.887 / 0.925 |
| validation loss: rp100 / rp200 / long200 | 0.973 / 0.983 / 1.021 | 0.985 / 0.988 / 1.003 |
| moving / low-Mach / slow contact | 0.830 / 0.832 / 0.814 | 0.913 / 0.911 / 0.928 |
| stagnation / stagnation_strong / slow tube | 1.084 / 1.080 / 1.154 | 1.013 / 1.035 / 1.033 |
| **sel (17)** | **0.978** | **0.981** |

On the contacts and the validation losses it is r4h again (`ROUND4.md`, section 5.4: the contacts at 0.914 /
0.912 / 0.929 at iteration 50, the same validation losses to 0.001; the slow tube is at 1.033 here and at 1.007
there). The tenth input did not let the training keep the contacts while it repaired the periodic problems.

### 5.2 The size of `s2` at a front is not what differs

`ROUND4.md` (section 5.2) and the first version of `SPEC.md` section 17 read the round-3 policy at a contact as "an
`s2` well above the corner". The median of `s2 / n` over the steep faces of each validation problem (the faces with
`x2` at least 0.3 of the problem's largest, gate at least 0.5, `x9 > 0.9`; after the bucket's steps, one seed each)
says otherwise:

| family (pool) | round 3 (r3) | round 4 (r4g) |
|---|---|---|
| contact (rp100) | 0.95 | 1.04 |
| shock tube (rp100) | 1.06 | 1.21 |
| collision, near stagnation (rp100) | 1.04 | 1.25 |
| general, expansion (rp100) | 1.04 | 1.22 |
| box (per100) | 0.90 | 1.01 |
| pulse (per100) | 0.84 | 0.89 |
| Fourier, k <= 3 (per100) | 0.82 | 0.86 |

Round 3's `s2` on the steep faces of a contact is lower than round 4's, and both are above the corner. A constant
in place of the network's `s2 / n` at the flagged faces (G = r5a at iteration 250; relative to S2MAX):

| `s2 / n` at the flagged faces | moving | low-Mach | slow | geometric mean |
|---|---|---|---|---|
| the network's own | 0.898 | 0.906 | 0.881 | 0.895 |
| 0.75 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.85 | 0.940 | 0.939 | 0.960 | 0.946 |
| 0.95 | 0.903 | 0.904 | 0.922 | 0.910 |
| 1.05 | 0.890 | 0.897 | 0.890 | 0.892 |
| 1.15 | 0.909 | 0.926 | 0.861 | 0.899 |
| 1.30 | 1.005 | 1.068 | 0.833 | 0.963 |
| 1.45 | 1.232 | 1.364 | 0.826 | 1.116 |

**No constant does better than 0.89 on the three together**, and the round-4 and round-5 networks of seed 0 sit
at that optimum (1.03 to 1.09 at the contacts). The slow contact alone would take the cap (0.83), where the two others
are at 1.23 and 1.36. The round-3 network's 0.83 / 0.83 / 0.81 on the same problems is not a constant: the gain is
in how `s2` varies across the front.

### 5.3 What the two networks do across a front

The moving contact of the selection set (density 1 to 0.2, `u = -0.6`, N = 200) at the final time, in the C++; the
flow is to the left, so the left foot of the front is its downwind foot. `x4` and `x5` are the smoothness of the
density on the upwind and on the downwind side of the face.

| face | density right of the face, r3 | `x4` | `x5` | `s2 / n`, **r3** | density, r5a | `s2 / n`, **r5a** |
|---|---|---|---|---|---|---|
| 77 (downwind foot) | 0.975 | 0.44 | 0.00 | **1.21** | 0.964 | 1.06 |
| 78 | 0.886 | 0.79 | 0.44 | **1.10** | 0.875 | 1.04 |
| 79 | 0.718 | 0.94 | 0.79 | **0.99** | 0.708 | 1.04 |
| 80 | 0.485 | 1.00 | 0.94 | **0.96** | 0.477 | 1.06 |
| 81 (upwind foot) | 0.264 | 0.55 | 1.00 | **0.88** | 0.271 | 1.08 |

- The round-3 network (round-3 mapping, on the round-4 host) falls from 1.21 at the downwind foot to 0.88 at the
  upwind foot; the round-5 network (r5a, selected checkpoint) holds 1.04 to 1.08.
- r5a's front begins one face earlier (face 76: density 0.996, `s2 / n` 1.08).
- On the upwind side of the front both leave a shelf above the right state 0.2, two cells wide: at 0.2202 for r3
  and at 0.2306 for r5a; three cells further both are at 0.202.

### 5.4 The round-3 network reads the grading off `x4` and `x5`

Median `s2 / n` of the two networks at the flagged faces of the validation problems with a density difference
(`x2 > 1e-3`, gate 1; 12204 faces recorded along rollouts under the hybrid policy of section 5.5), binned by the
two smoothness values; F | G:

| `x4` \ `x5` | -0.1 to 0.1 | 0.1 to 0.3 | 0.3 to 0.5 | 0.5 to 0.7 | 0.7 to 0.9 | 0.9 to 1 |
|---|---|---|---|---|---|---|
| -0.1 to 0.1 | 1.11 \| 1.00 | 1.00 \| 0.98 | 0.92 \| 1.00 | 0.84 \| 1.00 | 0.77 \| 1.01 | 0.62 \| 1.01 |
| 0.5 to 0.7 | 1.20 \| 1.00 | 1.14 \| 0.98 | 1.07 \| 1.00 | 0.96 \| 0.99 | 0.88 \| 0.98 | 0.82 \| 0.99 |
| 0.7 to 0.9 | 1.25 \| 1.00 | 1.17 \| 1.00 | 1.09 \| 0.98 | 1.00 \| 0.97 | 0.89 \| 0.96 | 0.85 \| 0.96 |
| 0.9 to 1 | 1.27 \| 1.01 | 1.20 \| 1.01 | 1.13 \| 1.01 | 1.03 \| 1.00 | 0.93 \| 0.97 | 0.85 \| 0.94 |

- **F falls with `x5`**, from 1.1-1.3 where the density is flat on the downwind side to 0.6-0.85 where it is smooth
  there, and rises mildly with `x4`. With `x5 < -0.5` (a ripple ahead of the front) F is at the cap, 1.45.
- **G is between 0.94 and 1.06 in every cell with at least 20 faces** (0.89 to 1.11 over all occupied cells). It
  does not grade.

### 5.5 The hybrid again, and a distillation

- **Hybrid.** G everywhere, the `s2` of F at the flagged faces (the test of `ROUND4.md`, section 5.5, with a
  round-5 network): selection 0.881 against 0.894 for G alone; contacts 0.830 / 0.832 / 0.814.
- **Distillation.** One 10-input network fitted to the hybrid's outputs by regression, on faces recorded along
  rollouts of the training pools under the hybrid policy. On the validation pools the rms difference of `s2 / n`
  from the hybrid, over the flagged faces with a density difference, falls from 0.29 (G) to 0.09. In rollouts:
  selection 0.888, contacts 0.871 / 0.873 / 0.855. A 10-input network can represent a part of the grading next to
  the general policy, and that part is worth a little under half of the hybrid's gain on the contacts.

### 5.6 Rules by hand, better than the round-3 network

At the flagged faces only, G elsewhere. The three contacts and their geometric mean:

| `s2 / n` at the flagged faces | moving | low-Mach | slow | mean |
|---|---|---|---|---|
| G's own | 0.902 | 0.906 | 0.888 | 0.899 |
| F's (the hybrid) | 0.830 | 0.832 | 0.814 | 0.825 |
| `1.10 + 0.2 x4 - 0.45 x5` | 0.828 | 0.829 | 0.853 | 0.837 |
| `1.10 - 0.45 x5` | 0.960 | 0.979 | 0.938 | 0.959 |
| `0.85 + 0.2 x4` | 0.864 | 0.859 | 0.890 | 0.871 |
| `1.25 + 0.2 x4 - 0.60 x5` | 0.776 | 0.780 | 0.808 | 0.788 |
| `1.05 + 0.40 x4 - 0.40 x5` | 0.766 | 0.759 | 0.791 | 0.772 |
| G's own `+ 0.5 (1 - x5) - 0.35 (1 - x4)` | 0.758 | 0.748 | 0.762 | 0.756 |
| G's own `+ 0.7 (1 - x5) - 0.35 (1 - x4)` | 0.739 | 0.743 | 0.759 | 0.747 |
| G's own `+ 0.45 (1 - x5)` | 0.875 | 0.906 | 0.805 | 0.861 |
| G's own `- 0.35 (1 - x4)` | 0.890 | 0.883 | 0.894 | 0.889 |

- **A steeper grading than the round-3 network's does better than it**: 0.75-0.79 against 0.83.
- **Both feet are needed.** The term of the downwind foot alone gives 0.86 (coefficient 0.45), the term of the
  upwind foot alone 0.89, the two together 0.76 (coefficients 0.5 and 0.35).
- A linear rule `c0 + c4 x4 + c5 x5` (cut off below at 0.2 in the grid and at 0.5 in the first four rules of the
  table, and above at the cap; the rule run with both cut-offs gives the same four digits) is fixed by its values
  at the downwind foot
  (`x4 = 1, x5 = 0`: `c0 + c4`), inside the front (`x4 = x5 = 1`) and at the upwind foot (`x4 = 0, x5 = 1`:
  `c0 + c5`). Over a grid of 32 such triples (downwind 1.25, 1.45; inside 0.75 to 1.05; upwind 0.35 to 0.80) the
  best is 1.45 / 1.05 / 0.65, the rule `1.05 + 0.40 x4 - 0.40 x5` of the table; every triple with 1.25 at the
  downwind foot is at 0.83 or worse.

**On all 17 selection problems and on the validation pools:**

| | G alone | the rule `1.10 + 0.35 x4 - 0.50 x5` (1.45 / 0.95 / 0.60) | G's own `+ 0.5 (1 - x5) - 0.35 (1 - x4)` |
|---|---|---|---|
| selection (17) | 0.8941 | 0.8722 | 0.8663 |
| moving / low-Mach / slow contact | 0.902 / 0.906 / 0.888 | 0.765 / 0.760 / 0.799 | 0.758 / 0.748 / 0.762 |
| wave_k3 | 1.0005 | 1.0300 | 1.0006 |
| collide / collide_strong | 0.934 / 0.827 | 0.929 / 0.830 | 0.931 / 0.821 |
| general | 0.9705 | 0.9647 | 0.9625 |
| largest loss among the other problems | | wave_k3, +3.0 % | transonic, +0.06 % |

- **The replacing rule costs 3 % on the wave of 67 cells per wavelength**: its flanks are flagged, and the rule
  puts its own value in place of the network's there.
- **The additive rule does not**: it adds to the network's dose only where `x4` or `x5` departs from 1, which on a
  resolved flank they do not. None of the 14 other problems changes by more than 0.9 %, and the largest changes are
  gains (general -0.8 %, collide_strong -0.7 %).

The replacing rule by family, on the validation pools (mean loss relative to S2MAX; G alone, then with the rule):

| pool | family (problems) | G alone | with the rule |
|---|---|---|---|
| per100 | box (23) | 0.939 | 0.907 |
| per100 | Fourier, k <= 3 (42) | 1.016 | 1.023 |
| per100 | Fourier, k > 3 (21) | 0.716 | 0.709 |
| per100 | all (128) | 0.875 | 0.871 |
| per200 | box (17) | 0.925 | 0.868 |
| per200 | Fourier, k > 3 (17) | 0.915 | 0.924 |
| per200 | Fourier and pulse (17) | 0.768 | 0.789 |
| per200 | all (128) | 0.916 | 0.913 |
| rp100 | contact (15) | 0.936 | 0.888 |
| rp100 | all (128) | 0.992 | 0.986 |
| rp200 | contact (15) | 0.922 | 0.845 |
| rp200 | all (128) | 0.982 | 0.973 |
| long200 | all (64) | 0.771 | 0.771 |

The grading gains on contacts and boxes (3 to 8 %), costs up to 3 % on waves with a pulse on them, and is worth
0.3 to 0.9 % of the loss of a bucket that holds such fronts (nothing in the long bucket).

### 5.7 A continuous mask in place of the two thresholds

For an input of the network the two thresholds must become continuous. With

    m = clamp(10 (x9 - 0.8), 0, 1) * clamp(1 - lam (max u - min u) / tol, 0, 1)

and G's own `+ m (0.6 (1 - x5) - 0.35 (1 - x4))` at every face:

| mask | selection (17) | moving / low-Mach / slow contact | collide_strong |
|---|---|---|---|
| G alone | 0.8941 | 0.902 / 0.906 / 0.888 | 0.827 |
| window 8, tol 1e-3 | 0.8623 | 0.732 / 0.723 / 0.753 | 0.823 |
| window 8, tol 1e-2 | 0.8618 | 0.732 / 0.723 / 0.753 | 0.815 |
| window 8, tol 5e-2 | 0.8616 | 0.732 / 0.723 / 0.753 | 0.812 |
| velocity window 4, tol 1e-2 | 0.8616 | 0.732 / 0.723 / 0.753 | 0.812 |
| window 8, tol 1e-2, `1 - x` cut off at 1 | 0.8633 | 0.745 / 0.733 / 0.753 | 0.813 |

The score does not depend on the tolerance or on the velocity window to 0.001. Round 6 takes the window of `x9`,
`tol = 1e-2` and the uncut terms: its inputs `x10 = m (1 - x5)` and `x11 = m (1 - x4)` (`SPEC.md`, sections 2 and
18).

## 6. What was not done, and what the numbers are not

- **The gate with a dead zone** (`ROUND4.md`, sections 4.5 and 7) was not taken up: no operator key, no retraining.
  The failing cell at 100 cells per wavelength and cfl 0.1 is still there (section 3.5).
- **The pressure-feature derivative is still not regularised**; the round clips from the first iteration, as round
  4. No run froze.
- **Section 5 is the twin, one seed.** The scans, rules and tables of sections 5.2 to 5.7 use r5a (iterations 250
  and 300, not the selected checkpoint) and the round-3 network of seed 0 (the medians of section 5.2: r4g and
  r3). Only the profile of section 5.3 is from
  the C++, at the selected checkpoint. The rules are not part of the operator.
- **The rules were fitted on the selection set's own contacts.** The coefficients of section 5.6 and the mask of
  section 5.7 were chosen on the three contacts and checked on the other 14 selection problems. On the validation
  pools only the replacing rule of section 5.6 was run, not the additive rule and not the mask. The suite was not
  used for them. The suite's contacts are of the same kind (a density jump in a
  uniform flow), so they are not an independent test of the rules either.
- **Why training does not find the grading from `x9` is not measured.** What is measured: the round-5 network of
  seed 0 does not grade (section 5.4), a warm start from a network that does loses its contacts within 50
  iterations (section 5.1), and the grading by the replacing rule is worth 0.3 to 0.9 % of a bucket's training
  loss (section 5.6). That the gain is too
  small and too indirect a function of the ten inputs for 600 iterations to find is a reading.
- **The mechanism is a reading too.** Section 5 shows that the graded dose lowers the error and where it differs
  from the ungraded one; it does not show how (the shelf of section 5.3 is one observation at one time).
- **The suite is not a held-out test of the design of rounds 4 and 5** (`ROUND4.md`, section 6). Round 5 itself
  made no design decision on it: its networks were run on the suite once, after training.
- **Which code ran.** The three seeds were trained with the operator of commit 548e12d. The suite, the sweeps and
  the probes of section 3 used the binary with the round-6 inputs, which gives the same output and dump files bit
  for bit for networks with 8, 9 and 10 inputs (36 runs compared).
- **One dimension, the first-order host.**

## 7. Assessment and next steps

**What round 5 settled**
1. **`x9` is used, for the level.** Every seed gains on the selection set (1.0-1.4 %) and on the long bucket
   (1.5-2.1 %), at collisions and at stagnation, and loses the gain on the selection set when `x9` is taken away
   (the long bucket was not run without it). The three seeds agree to 0.001 on the selection set.
2. **The gain does not reach the suite.** 0.912 against 0.910, 0.885 against 0.885 over 71 runs. Two cases are
   better for every seed by more than 0.003 (Toro5, the blast) and one is worse (CollidingStreams: by 12 % at
   N = 400 and 10 % at N = 800 in the mean of the seeds, and at N = 400 by 20 % at cfl 0.2 and 4 % at cfl 0.8; not
   examined: the training data has N = 100 and 200). Within that margin Smooth_cfl0.4_N100 is worse for every seed
   as well (0.856-0.866 against 0.852-0.855).
3. **`x9` did not bring the contacts back.** The indicator test of round 4 gave the round-3
   `s2` to isolated fronts; what that `s2` has and the later networks lack is a grading across the front, which is
   a function of `x4` and `x5` at faces that `x9` only selects. With the selection made, the network still has to
   find the grading, and in 600 iterations from a cold start, or 50 from a start that has it, it does not.
4. **The reading of round 4 was wrong in one point.** `ROUND4.md` (section 5.2, corrected there by a note) and
   the first version of `SPEC.md`, section 17, describe the round-3 policy at a contact as a larger `s2`. The
   medians say the opposite (0.95 against 1.04), and no constant reaches the round-3 score (section 5.2).
5. **The grading is worth more than round 3 had**: 0.72-0.75 on the three contacts by a rule of two terms, against
   0.81-0.83 for the round-3 network and 0.87-0.91 for rounds 4 and 5.

**Open after round 5**
- Everything open after round 4 (`ROUND4.md`, section 7): Sod and TwoRare 2-5 % worse than S2MAX, low Fourier modes
  at small cfl, N = 800, the pressure-feature derivative.
- **The gate feedback** at 100 cells per wavelength and cfl 0.1, unchanged; the dead zone is not built.
- **CollidingStreams at N = 400 and above**, worse than in round 4.
- **Why training does not grade.** A direct test would be the gradient of the training loss with respect to a
  grading term at iteration 0 of a cold start, against its batch-to-batch spread.

**Next step (round 6)**
- **The two terms of the rule as inputs**: `x10 = m (1 - x5)` and `x11 = m (1 - x4)` with the continuous mask `m`
  of section 5.7 (`SPEC.md`, section 18; `train.py --round 6`). With them the grading is a linear function of two
  inputs that are zero away from isolated fronts, instead of a product of four inputs that the hidden layers
  have to form.

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 5 [--seed 1|2] \
        --out build/train/r5a --iters 600 --val-every 50 --sel-N 200 --sel-alt --save-ckpts      # r5a, r5as1, r5as2
    ... --round 5 --init-from learned/weights/round5/r3_it450_as10.txt ...                       # r5h (stopped at it 68)
    XLA_FLAGS=... python learned/train.py ... --resume   # after an interruption: the run's arguments but --overwrite
    python learned/evaluate.py <weights> --round 5 --label R5 --extra-N 100,200,800 --extra-cfl 0.2,0.8 --out ... --md ...

The checkpoints, configurations and logs are in `learned/weights/round5/`:
- the selected checkpoints of the three seeds: r5a (it 350), r5as1 (it 600), r5as2 (it 350);
- r5a at iterations 250 and 300, the general network of section 5;
- `r3_it450_as10.txt`, the round-3 network r3 as a 10-input network (sections 5 and 5.1);
- the configuration and log of r5h.

The scans, rules and tables of sections 4.2, 4.3 and 5 were made with scripts that are not in the repository; they
use `learned/twin.py`, `learned/train.py` and `learned/netio.py` only, and every rule is given in the text.
