# Round 7 of the learned dose

Since round 4 a gate on the resolution input `x8` holds the networks at the corner (S2MAX) where the density is
resolved. One cell of the resolution study has failed in every round since: an entropy wave of 100 cells per
wavelength at cfl 0.1, where the networks have 1.5 times S2MAX's error. Round 4 named the cause, a feedback between
the network's output and the gate's input, and proposed a dead zone (`ROUND4.md`, sections 4.5 and 7); rounds 5 and
6 left the gate as it was (`ROUND6.md`, section 7).

Round 7 measures the loop, tries the candidates that could cut it, and changes the gate.

- **Operator.** One new key, `gate8win=<W>`: the gate reads the mean of `x8` over the faces within `W` faces
  (`SPEC.md`, section 19). `gate8win=0`, the default, is the gate of round 4, bit for bit. Round 7 uses `W = 8`;
  the network, its 12 inputs and the other operator keys are round 6's.
- **Training.** `train.py --round 7`; evaluation `evaluate.py --round 7`. The data, the loss and the recipe are
  round 6's.
- **Weights, configurations and logs** of every run reported here: `learned/weights/round7/`.

## Two notes added after the first version

**Corrections.** An independent check of this text against the data found no wrong number in the result blocks
of the Summary, in the table of section 9 or in the tables of sections 5 to 7. It found statements of the text
that the data do not carry. They are corrected in place:
- the gain on the periodic pools without retraining: 5.5 to 6.3 % for the round-6 networks; the 5 to 7 % are
  the distilled networks' (Summary, sections 5.3 and 9);
- the numbers of section 2.3 at the last full step;
- the mean of `x8` on the waves run: within 0.011 of the profile's own value at cfl 0.1 and within 0.014 at cfl
  0.9 (sections 7.5, 8 and 9);
- the smooth test at cfl 0.95 and N = 100 among the runs that are behind the gate alone (Summary);
- which runs of round 6 are above S2MAX (section 7.3), and the two runs of Sod and TwoRare that are below it
  (Summary, sections 7.3 and 8);
- the round-6 networks under the window gate at cfl 0.9: at most 0.8 % above S2MAX, not without loss (section 9);
- single digits and references in sections 3.2, 5.1, 6.3, 7.1, 7.5 and 9, and wording where a mean could be
  read as a statement about every network or every range.

**Round 8: the startup steps, and what they do to the cells at cfl 0.9.** In every run of this file the first
five steps take the host's dose (upwind) at the acoustic time step (`SPEC.md`, section 4). Round 8 measured
what that costs on a resolved entropy wave at `eps = 1` (`SPEC.md`, section 20): with the corner in those five
steps S2MAX's error at T = 1 and cfl 0.9 is lower by 91, 83, 66 and 40 % at 200, 100, 50 and 25 cells per
wavelength (by 57 to 2 % at cfl 0.5, by 7 % or less at cfl 0.1). At cfl 0.9 a ratio to S2MAX at T = 1
therefore compares mostly the same five steps. The three cells that this file reports above S2MAX are that
effect (C++, N = 200, `eps = 1`, cfl 0.9; `sdose=1` is round 8's key for the operator's dose from the first
step, set for the network and for S2MAX):

| `L1 / L1(S2MAX)` | 66.7 cells | 50 cells | 33.3 cells |
|---|---|---|---|
| r7d / r7ds1 / r7ds2, T = 1 (the runs of this file) | 1.007 / 1.007 / 1.007 | 1.020 / 1.020 / 1.017 | 1.029 / 1.030 / 1.022 |
| T = 4 | 0.960 / 0.961 / 0.960 | 0.919 / 0.925 / 0.923 | 0.799 / 0.801 / 0.799 |
| T = 16 | 0.845 / 0.837 / 0.838 | 0.743 / 0.735 / 0.731 | 0.572 / 0.550 / 0.531 |
| T = 1, `sdose=1` | 0.812 / 0.802 / 0.808 | 0.678 / 0.674 / 0.675 | 0.531 / 0.530 / 0.531 |
| T = 4, `sdose=1` | 0.815 / 0.798 / 0.806 | 0.684 / 0.662 / 0.662 | 0.522 / 0.502 / 0.502 |
| r6d / r6ds1 / r6ds2 under the window gate, T = 1 | 0.999 / 1.001 / 1.003 | 0.999 / 1.004 / 1.007 | 0.981 / 0.992 / 0.998 |
| the same, T = 1, `sdose=1` | 0.903 / 0.891 / 0.867 | 0.815 / 0.796 / 0.768 | 0.667 / 0.640 / 0.606 |

- **The `s2` that the training raised at cfl 0.9 is a gain.** With the dose from the first step the networks of
  round 7 are at 0.802-0.812, 0.674-0.678 and 0.530-0.531 of S2MAX's error in the three cells, ahead of the
  round-6 networks under the same gate (0.867-0.903, 0.768-0.815, 0.606-0.667); with the startup steps left in,
  the ratio falls below 1 as the run gets longer.
- **What to read differently below.** "Losses that came with the training ... at cfl 0.9" (Summary), "three
  cells are above S2MAX" and "that loss is in the `s2` channel" (section 7.5), "it added losses" (section 8) and
  the first open point of section 9 describe runs to T = 1 with the host's dose in the first five steps. The
  measurements themselves stand. The losses at cfl 0.5 (33 and 25 cells per wavelength) and on RP0 were not
  measured again with the dose from the first step.
- **The scan of constant controls in section 9** has the same origin at cfl 0.9: there the best constant is the
  corner down to 50 cells per wavelength only because of the five steps. With the dose from the first step the
  best constant of the scan is `v = 0.80` at 200 and 100 cells per wavelength (0.877 and 0.811 of S2MAX's
  error), 0.85 at 50 (0.658) and 0.90 at 25 (0.458).
- **Round 8 is in `ROUND8.md`**: the startup steps (section 1), the one-step control that replaces the corner
  under the closed gate (sections 2 and 3), and the networks of this file under both (sections 3 and 5).

## Summary

- **The failure is a band of resolutions, not a cell (section 1).** At cfl 0.1 every round-6 network is worse
  than S2MAX from 65 to 100 cells per wavelength, by up to 51 %, and is S2MAX above 100.5. The loss stays in time
  (1.38-1.43 at T = 4).
- **The loop (section 2).** `x8` divides third and fourth differences of the density by first and second ones,
  and near an extremum of a resolved wave the divisor is nine times smaller than at mid-slope. At 100 cells per
  wavelength the gate passes 0.4 % of the network's output; the grid-scale difference that makes (6.6e-5 of the
  amplitude after 43 steps, 2e-4 after 103) raises `x8` from 0.0015 to 0.31 at faces next to the extrema, where
  the gate then passes 77 %. The open region spreads to 44-48 of 200 faces. The dose becomes a pattern locked to
  the wave (wavenumbers 2k, 4k) and adds the harmonics 3k and 5k to the error.
- **What cuts it (section 3).** A gate of the face's own `x8` moves the failure, whatever its shape: a dead zone,
  round 4's proposal, to where the gate starts (1.09 to 1.14), the square to 66.7 cells per wavelength (1.31).
  The mean of `x8` over the faces within 8 faces cuts it: `x8` stays at the profile's own value to T = 4, and the
  gains from 66.7 cells per wavelength down stay.
- **The gate on a window (section 4).** `gate8win=8`. A single mode sees the gate of round 4; the gate cannot
  change by more than 0.147 from a face to the next (0.25 where a boundary cuts the window); the guarantees are
  unchanged. In both implementations, with tests (`golden_test.py`, part 13; `verify_prototype.py`, check 16).
- **The gate alone (section 5): the round-6 networks, not retrained, with the window gate.**
  - The failing cell is at 0.997 for each network (gate of round 4: 1.47-1.51), and no point of a scan from 44 to
    100 cells per wavelength is above S2MAX.
  - Suite 0.847 (0.844-0.851) against 0.857, all of it in the smooth test at cfl 0.4 (0.73 against 0.86 at
    N = 100). The Riemann problems, the contacts and the sweeps do not move (71 runs: 0.844 against 0.847).
  - The periodic validation pools are 5.5 to 6.3 % better (the distilled networks that the fine-tunes start
    from: 5 to 7 %). The well-resolved Fourier family, above 1 in rounds 5 and 6, is at 0.92-0.93 (N = 100) and
    0.99 (N = 200).
  - It costs at 33 and 25 cells per wavelength at cfl 0.5 (0.693 against 0.648, 0.572 against 0.548).
- **Training with the window gate (section 6).** r7d, r7ds1, r7ds2, **the networks of the round**: the three
  fine-tunes of round 6 with that one change. Selection set 0.8527 / 0.8540 / 0.8523 (round 6: 0.8545 / 0.8547 /
  0.8542). On the periodic pools training adds 0.9 to 2.3 % to what the gate gave (in round 6: 0.2 to 1.0 %), and
  the mean is better in 9 of the 10 ranges of the Courant number and level in the tenth. 17 of the 256 periodic
  problems are above S2MAX by more than 0.3 % for each network; the round-6 networks under the same gate have 5,
  9 and 10.
  From random weights (r7c, one seed: r6c's recipe with the window gate; against r6c): selection 0.8539 against
  0.8547, the two periodic buckets at 0.800 and 0.844 against 0.868 and 0.911.
- **Result, three seeds (section 7; C++, round-4 host, relative to S2MAX).**
  - Suite **0.849** (0.846-0.853); the gate alone 0.847; round 6 0.857; round 5 0.912. **The gain on the suite is
    the gate's: training under it adds nothing there.** Each seed is behind the round-6 network of the same seed
    under the same gate, by 0.002, 0.002 and 0.005. Over the suite and the sweeps (71 runs): 0.846, 0.844 and
    0.847.
  - Against the gate alone, every seed against every seed by more than 0.003: Toro3 is better (0.888 against
    0.911; Toro4 and Toro5 are better for each seed against the same seed); RP0 (0.695 against 0.663) and the
    smooth test are worse: at cfl 0.4 with N = 100 (0.772 against 0.728) and with N = 400 (1.011 against 1.001),
    and at cfl 0.95 with N = 100 (1.017 against 1.009).
  - **Resolved waves: 0.611 over the 45 cells of the resolution table** (the gate alone 0.663, round 6 0.674,
    round 5 0.647). The failing cell is at 0.986 / 0.992 / 0.991, and the modes of 12.5 and 8 cells per
    wavelength, which round 6 had lost, are ahead of round 5 (0.447 against 0.493).
  - **Losses that came with the training**: three cells of that table are above S2MAX, at cfl 0.9 (1.007,
    1.019, 1.027; up to 1.030 between the columns), in the `s2` channel with the gate holding; 33 and 25 cells
    per wavelength at cfl 0.5 are behind rounds 5 and 6 (0.735, 0.628). *Round 8: the three cells at cfl 0.9 are
    an effect of the five startup steps on a run to T = 1, not a loss of the dose (the note above).*
  - Better than S2MAX on 15 of the 21 cases for every seed, better than FRONT on 16, 17 and 15. Sod (1.010) and
    TwoRare (1.022) are still worse than S2MAX (of their 12 runs in the sweeps two are below it: Sod at cfl 0.2,
    TwoRare at N = 100). Of the 71 runs 13 / 12 / 13 are above S2MAX by more than 0.3 % (the gate alone: 11 /
    11 / 12).
  - The run from random weights (r7c): suite 0.858 (r6c: 0.860), 71 runs 0.8605 (0.8564), the resolution table
    0.615 (0.665) with the failing cell at 0.979 (1.509); RP0 0.757 (0.697). Behind every seed of the fine-tunes
    on the suite and on the 71 runs.
- **Limits (section 8).** The window and its width were chosen on runs of the round-6 networks, the suite of one
  of them included. The three seeds repeat round 6's and share its starts. Why training under the window raises
  `s2` on resolved waves at cfl 0.9, and what RP0 lost, were not examined beyond the channel (*round 8: at cfl
  0.9 the raised `s2` is a gain; the note above*).
- **Next (section 9).** A scan of constant controls made after the runs of this round: on resolved waves the best
  constant `s2` depends on the Courant number and on the resolution, and at small time steps it is well beyond
  the corner that the closed gate returns to (at cfl 0.1 and 100 cells per wavelength: 0.559 of S2MAX's error,
  the networks 0.990). Proposed: that control as the value under the closed gate; and a term against harm in the
  objective and in the selection, where the mean of the loss ratios lets a gain on one problem pay for a loss on
  another.

## 1. The failing cell

### 1.1 Over the rounds

The resolution study advects an entropy wave `rho = 1 + 0.3 cos(2 pi k x)` over one period at N = 200 and reports
`L1(rho)` relative to S2MAX (`ROUND4.md`, section 4.5). Since round 4 the gate holds the networks at S2MAX at 200
cells per wavelength and lets them gain from 50 cells down. One cell of the table fails, and it has failed in every
round since:

| 100 cells per wavelength, cfl 0.1, `eps = 1` | seed 0 | seed 1 | seed 2 | other runs |
|---|---|---|---|---|
| round 4 (r4g, r4gs1, r4gs2) | 1.518 | 1.488 | 1.511 | |
| round 5 (r5a, r5as1, r5as2) | 1.163 | 1.490 | 1.564 | |
| round 6 (r6d, r6ds1, r6ds2) | 1.511 | 1.500 | 1.474 | from random weights (r6c): 1.509; the distilled networks, before training: 1.523, 1.478, 1.544 |

The networks, their inputs (9, 10 and 12) and their training differ from round to round; the gate is the same. Next
to that cell the round-6 networks are at 1.04-1.12 at 66.7 cells per wavelength (cfl 0.1), and one seed is at 1.18
at 100 cells per wavelength, Mach 0.05, cfl 0.5 (the others: 0.94, 0.93).

### 1.2 It is a band of resolutions

The table has the columns 200, 100, 66.7 and 50. Between them (C++, cfl 0.1, `eps = 1`, one period; N = 200 to 340
with k = 2 to 5; the three round-6 networks, gate of round 4):

| cells per wavelength | 100 | 100 | 86.7 | 85 | 75 | 73.3 | 68 | 66.7 | 65 | 60 | 55 | 52 | 50 | 44 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N, k | 200, 2 | 300, 3 | 260, 3 | 340, 4 | 300, 4 | 220, 3 | 340, 5 | 200, 3 | 260, 4 | 300, 5 | 220, 4 | 260, 5 | 200, 4 | 220, 5 |
| r6d | 1.511 | 1.511 | 1.397 | 1.375 | 1.237 | 1.226 | 1.130 | 1.121 | 1.091 | 0.995 | 0.918 | 0.822 | 0.815 | 0.644 |
| r6ds1 | 1.500 | 1.501 | 1.351 | 1.325 | 1.178 | 1.158 | 1.075 | 1.050 | 1.023 | 0.922 | 0.839 | 0.755 | 0.732 | 0.578 |
| r6ds2 | 1.474 | 1.477 | 1.327 | 1.302 | 1.159 | 1.145 | 1.056 | 1.041 | 1.011 | 0.912 | 0.837 | 0.754 | 0.735 | 0.577 |
| FRONT | 0.656 | 0.637 | 0.633 | 0.625 | 0.622 | 0.629 | 0.617 | 0.628 | 0.621 | 0.616 | 0.619 | 0.616 | 0.619 | 0.616 |

At 110, 113, 130, 150, 170 and 200 cells per wavelength each network is at 1.0000.

- **From 65 to 100 cells per wavelength every network is worse than S2MAX**, by up to 51 %, and the loss grows
  with the resolution up to the edge. From 60 cells down every network gains (r6d: 0.995 at 60).
- **Above 100.5 cells per wavelength they are S2MAX**: there `x8 = 0` on the exact profile (`SPEC.md`, section 2),
  the gate is closed, and it stays closed.
- At 100 cells per wavelength the ratio is the same on two grids: 1.511 / 1.500 / 1.474 at N = 200 (k = 2) and
  1.511 / 1.501 / 1.477 at N = 300 (k = 3).
- **It does not go away with time**: at T = 2 and T = 4 the three networks are at 1.489 / 1.480 / 1.442 and
  1.434 / 1.420 / 1.381 at 100 cells per wavelength (section 1.3 for one of them).

The failure is largest where the gate has just begun to open: at 100 cells per wavelength `x8` is 0.0015 on the
exact profile and the gate passes 0.4 % of the network's deviation from the corner.

### 1.3 In time

The same wave (100 cells per wavelength, cfl 0.1; r6ds2) at other end times, relative to S2MAX at the same time:

| T | 0.05 | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| steps | 103 | 203 | 403 | 803 | 1203 | 1603 | 2003 | 4003 | 8003 |
| `L1 / L1(S2MAX)` | 1.007 | 1.018 | 1.186 | 1.378 | 1.439 | 1.463 | 1.474 | 1.442 | 1.381 |
| largest `x8` | 0.309 | 0.366 | 0.402 | 0.411 | 0.414 | 0.418 | 0.419 | 0.425 | 0.435 |
| mean `x8` | 0.081 | 0.095 | 0.107 | 0.115 | 0.119 | 0.120 | 0.122 | 0.123 | 0.117 |
| faces with `x8 > 0.2` (of 200) | 16 | 24 | 32 | 40 | 40 | 44 | 44 | 44 | 44 |

The gate is open at single faces after 100 steps and the state it reaches does not change after 800: the loss is
not a transient. With S2MAX `x8` stays at 0.0015 at every face for the whole run.

## 2. The loop, measured

Round 4 named the cause, a feedback between the network's output and the gate's input, from the growth of the
largest `x8` and from a dead-zone test on the twin (`ROUND4.md`, section 4.5). This section measures where the gate
opens and what the open gate does. One network (r6ds2), the wave of section 1.3 (N = 200, k = 2, amplitude
A = 0.3, cfl 0.1), in the C++: the density of the network run and of the S2MAX run at the same time, and `x8` from
each by the formula of `SPEC.md`, section 2.

### 2.1 What `x8` reads

`x8` compares the third and fourth differences of the density at a face, `T` and `Q`, with the first and second
ones, `D_C` and `S`:

    R4 = (1 / 4) sqrt((T^2 + Q^2) / (D_C^2 + S^2 + t^2)),    x8 = clamp(1 + log2(R4) / 10, 0, 1),    0 if R4 <= 2^-10

On a pure mode with `theta = 2 pi / m` (m cells per wavelength) `R4 = sin^2(theta / 2)`, the same at every face. At
m = 100 that is 9.87e-4, just above `2^-10` = 9.77e-4: `x8 = 0.0015`.

The denominator is not the same at every face. On this wave `D_C` reaches 1.9e-2 at mid-slope and vanishes at the
extrema, where only `S` is left, at most 1.2e-3. Within two cells of an extremum `sqrt(D_C^2 + S^2)` is 1.9e-3 on
average, at mid-slope 1.7e-2: **near an extremum a perturbation of a given size moves `R4` nine times as far.**

### 2.2 Where the gate opens

| | T = 0.02 | 0.05 | 0.2 | 1 |
|---|---|---|---|---|
| steps | 43 | 103 | 403 | 2003 |
| largest difference of the two densities, in units of A | 6.6e-5 | 2.0e-4 | 1.1e-3 | 5.3e-3 |
| its largest wavenumbers (the grid holds 0..100) | 98, 94, 90, 86 | 6, 18, 22, 14 | 14, 18, 10, 6 | 14, 10, 18, 6 |
| largest `x8` | 0.215 | 0.309 | 0.402 | 0.419 |
| faces with `x8 > 0.2` | 12 | 16 | 32 | 44 |
| their mean distance to the nearest extremum, in cells (all faces: 12.5) | 2.7 | 1.5 | 3.1 | 4.4 |
| mean `x8`, faces within 2 cells of an extremum | 0.154 | 0.237 | 0.326 | 0.363 |
| mean `x8`, 2 to 5 cells | 0.071 | 0.106 | 0.210 | 0.284 |
| mean `x8`, 5 to 12.5 cells | 0.070 | 0.076 | 0.077 | 0.072 |
| mean `x8`, 12.5 to 25 cells (mid-slope) | 0.013 | 0.053 | 0.069 | 0.083 |

- **The first difference between the two runs is at the grid scale**: after 43 steps its largest wavenumbers are
  86 to 98 of 100, at 6.6e-5 of the amplitude. The gate passes 0.4 % of the network's deviation, and that
  deviation differs from face to face.
- **`x8` rises at the extrema of the wave.** After 43 steps 12 faces are above 0.2, on average 2.7 cells from an
  extremum; after 103 steps 16 faces, 1.5 cells from one. At the face of the largest `x8` after 103 steps (one
  cell from an extremum) the wave's own `D_C` and `S` are 1.2e-3 each and its own `T` and `Q` 4.7e-6 each; the
  difference of the two runs has `T` = 2.9e-5 and `Q` = 4.2e-5 there, six and nine times the wave's own. That
  gives `R4 = 0.25 * 5.7e-5 / 1.7e-3 = 8.3e-3` and `x8 = 0.31`: the gate passes 77 % of the network's output at that
  face.
- **The perturbation is not larger at the extrema.** After 103 steps `sqrt(T^2 + Q^2)` of the difference is 3.6e-5
  on average within two cells of an extremum and 7.2e-5 at mid-slope. `x8` is larger at the extrema because the
  denominator is smaller there (section 2.1).
- **From there the open region spreads**: 44 faces above 0.2 at T = 1, and the mean `x8` between 2 and 5 cells
  from an extremum goes from 0.07 to 0.28.

### 2.3 What the open gate does

The last step of the run to T = 1 (2003 steps; `x8` and the dose from the dump of that step), the three round-6
networks. The last step of a run is cut to end at the final time: here its Courant number is 0.093 instead of
0.1. At the last full step (2002 steps) the rows of `x8`, `s2` and the level change by at most 0.003 (the mean
level of r6d becomes 0.30), except the largest level (1.35, 1.34 and 1.22); the count of faces and the
wavenumbers of `x8` are the same.

| | r6d | r6ds1 | r6ds2 |
|---|---|---|---|
| `L1 / L1(S2MAX)` | 1.511 | 1.500 | 1.474 |
| largest `x8`; mean | 0.459; 0.128 | 0.432; 0.126 | 0.419; 0.122 |
| faces with `x8 > 0.2` (of 200) | 48 | 48 | 44 |
| `s2 / (1 - x0^2) - 0.75`: mean; largest | +0.062; +0.251 | +0.069; +0.262 | +0.065; +0.254 |
| level `a + 1`: mean; largest | 0.31; 1.36 | 0.30; 1.32 | 0.30; 1.17 |
| largest wavenumbers of `x8` over the faces | 2k, 4k, 6k | 2k, 4k, 6k | 2k, 4k, 6k |
| S2MAX minus exact: harmonic k; 2k; 3k | 6.3e-4; 1e-15; 1e-15 | | |
| network minus S2MAX: harmonic k; 2k; 3k; 5k | 1.9e-4; 8e-8; 3.6e-4; 4.6e-4 | 2.0e-4; 2e-7; 3.8e-4; 4.5e-4 | 1.9e-4; 9e-8; 3.6e-4; 4.2e-4 |

- **The dose is a pattern locked to the wave**: `x8` has the wavenumbers 2k, 4k, 6k (both kinds of extremum), and
  `s2` is raised by 0.06 `(1 - x0^2)` on average and by 0.25 at single faces. The level is raised as well; on this
  wave it has no effect, since its unit, the velocity range, is zero (`ROUND4.md`, section 4.5).
- **The pattern distorts the wave.** S2MAX's error is in the wave's own harmonic (6.3e-4 in k, nothing in 2k or
  3k): a phase and amplitude error of one mode. The network adds 3.6e-4 to 3.8e-4 in 3k and 4.2e-4 to 4.6e-4 in 5k,
  and nothing in 2k: a dose with the wavenumbers 2k, 4k acting on a wave of wavenumber k.
- **A larger `s2` by itself is not the loss.** FRONT, with a larger constant `s2`, is at 0.656 in this cell. The
  loss comes with a dose that differs from face to face.

### 2.4 The other rows of the table

The same wave (100 cells per wavelength, T = 1) at the other time steps and at Mach 0.05, the three round-6
networks (r6d / r6ds1 / r6ds2), gate of round 4:

| | largest `x8` | faces with `x8 > 0.2` | `L1 / L1(S2MAX)` |
|---|---|---|---|
| `eps = 1`, cfl 0.9 | 0.09 / 0.22 / 0.14 | 0 / 2 / 0 | 1.000 / 1.000 / 1.000 |
| `eps = 1`, cfl 0.5 | 0.40 / 0.22 / 0.20 | 28 / 3 / 1 | 1.027 / 0.999 / 0.992 |
| `eps = 1`, cfl 0.1 | 0.46 / 0.43 / 0.42 | 48 / 48 / 44 | 1.511 / 1.500 / 1.474 |
| Mach 0.05, cfl 0.9 | 0.09 / 0.22 / 0.19 | 0 / 4 / 0 | 1.000 / 0.996 / 0.995 |
| Mach 0.05, cfl 0.5 | 0.39 / 0.24 / 0.20 | 27 / 11 / 1 | 1.183 / 0.937 / 0.931 |

**The gate opens itself in every row**: `x8` is 0.0015 on the exact profile and 0.09 to 0.46 at the end. How far it
gets depends on the time step and on the seed, and so does the sign of the result: with at most 11 faces above
0.2 the error stays within 1 % of S2MAX's or drops (0.93 and 0.94 at Mach 0.05, cfl 0.5, where FRONT is at 0.83);
with 27 faces or more the network loses (1.03, 1.18, 1.47 to 1.51). Round 4's reading, that the loop closes where the
corner damps grid-scale perturbations slowly, fits this table as well; the damping itself is still not measured.

## 3. What cuts the loop

The loop runs through single faces: a face whose `x8` is raised passes more of the network's output at that face.
The candidates below change the gate and nothing else. All were run in the C++ on round-6 networks without
retraining, most of them in an experimental build that is not in the repository (the two that are: the dead zone,
`gate8lo`, and the window mean, `gate8win`).

- **Dead zone**: `g8 = clamp((x8 - LO) / (0.4 - LO), 0, 1)`, round 4's proposal.
- **Power**: `g8^2`, `g8^3`.
- **Filtered density**: `x8` of the gate from the density smoothed 2 or 4 times with (1, 2, 1) / 4.
- **Window minimum**: the smallest `x8` within 8 faces.
- **Window mean**: the mean of `x8` over the faces within W faces.
- **Ratio of window sums**: `R4` from the sums of `T^2 + Q^2` and of `D_C^2 + S^2 + t^2` over the faces within W
  faces.

In every variant the network's own input `x8` is that of the face.

### 3.1 At cfl 0.1

`L1(rho)` relative to S2MAX, r6ds2, `eps = 1`, cfl 0.1, one period at N = 200:

| cells per wavelength | 100 | 66.7 | 50 | 40 | 33.3 | 25 |
|---|---|---|---|---|---|---|
| gate of round 4 | 1.474 | 1.041 | 0.735 | 0.500 | 0.310 | 0.173 |
| dead zone, `LO = 0.2` | 1.000 | 1.000 | 1.088 | 0.781 | 0.462 | 0.172 |
| `g8^2` | 1.000 | 1.306 | 0.980 | 0.691 | 0.431 | 0.172 |
| `g8^3` | 1.000 | 0.943 | 1.095 | 0.806 | 0.508 | 0.171 |
| dead zone `LO = 0.2` and `g8^2` | 1.000 | 1.000 | 1.000 | 0.910 | 0.574 | 0.171 |
| density filtered twice | 1.330 | 0.782 | 0.592 | 0.430 | 0.329 | 0.195 |
| density filtered four times | 1.130 | 0.825 | 0.618 | 0.480 | 0.363 | 0.194 |
| window minimum, W = 8 | 1.000 | 0.953 | 0.825 | 0.735 | 0.660 | 0.450 |
| ratio of window sums, W = 8 | 0.927 | 0.744 | 0.582 | 0.446 | 0.334 | 0.178 |
| window mean, W = 4 | 0.985 | 0.715 | 0.560 | 0.455 | 0.355 | 0.191 |
| **window mean, W = 8** | **0.997** | **0.747** | **0.581** | **0.457** | **0.348** | **0.191** |
| window mean, W = 16 | 0.997 | 0.758 | 0.586 | 0.458 | 0.349 | 0.192 |
| FRONT | 0.656 | 0.628 | 0.619 | 0.617 | 0.617 | 0.622 |

- **A gate of the face's own `x8` moves the failure, whatever its shape.** The dead zone closes the gate up to 51
  cells per wavelength and the loss reappears where the gate starts: 1.09 at 50 cells. The square moves it to 66.7
  cells (1.31), the cube to 50 (1.10). The dead zone with the square is at 1.000 down to 50 cells, where the gate of
  round 4 gains 26 %.
- **Smoothing the density weakens the loop and does not cut it** (1.33, 1.13 at 100 cells).
- **The window minimum cuts it and closes the gate where it should be open**: 0.45 at 25 cells per wavelength,
  where the gate of round 4 is at 0.17.
- **The window mean cuts it and keeps the gains**: 0.997 at 100 cells, and from 66.7 to 40 cells it is better
  than the gate of round 4 (0.75 against 1.04, 0.58 against 0.74, 0.46 against 0.50); at 33 and 25 cells it gives
  back a little (0.35 against 0.31, 0.19 against 0.17).

**The dead zone on a finer scan** (r6ds2, cfl 0.1, N = 200 to 320 with k = 2 to 6):

| cells per wavelength | 100 | 80 | 70 | 66.7 | 64 | 60 | 56 | 55 | 52 | 50 | 48 | 44 | 33.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gate of round 4 | 1.474 | 1.232 | 1.090 | 1.041 | 0.988 | 0.912-0.932 | 0.836 | 0.837 | 0.754 | 0.735 | 0.663 | 0.577 | 0.310 |
| `LO = 0.15` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.121 | 1.142 | 1.007 | 0.994 | 0.889 | 0.781 | 0.409 |
| `LO = 0.2` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.088 | 0.971 | 0.870 | 0.462 |
| `LO = 0.25` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.526 |

- With `LO = 0.15` the gate starts at 59 cells per wavelength and the network is at 1.12 and 1.14 at 56 and 55
  cells; with `LO = 0.2` it starts at 50 cells and the network is at 1.09 there. The distilled network of seed 0
  gives the same picture (1.15 at 55 cells with `LO = 0.15`; 1.28 at 66.7 cells with `LO = 0.1`, which starts at 71).
- With `LO = 0.25` the gate starts at 42 cells per wavelength, between two points of this scan. It gives up
  everything down to 44 cells, where the gate of round 4 is at 0.58.
- The two runs at 60 cells per wavelength (N = 240 with k = 4, N = 300 with k = 5) differ by 2 %.

### 3.2 Which window

The wave of 100 cells per wavelength at cfl 0.1 over longer times (r6ds2; the largest `x8` of the last step in
brackets):

| | T = 1 | T = 2 | T = 4 |
|---|---|---|---|
| gate of round 4 | 1.474 (0.42) | 1.442 (0.43) | 1.381 (0.44) |
| window mean, W = 4 | 0.985 (0.05) | 0.979 (0.07) | 0.953 (0.26) |
| **window mean, W = 8** | **0.997 (0.004)** | **0.997 (0.006)** | **0.997 (0.009)** |
| ratio of window sums, W = 8 | 0.927 (0.23) | 0.902 (0.25) | 0.898 (0.26) |
| ratio of window sums, W = 16 | 0.997 | 0.997 (0.004) | 0.997 (0.005) |

- **With W = 8 the mean holds `x8` at the profile's own value**: below 0.01 up to T = 4 (8003 steps).
- **With W = 4 the loop still runs, slowly**: `x8` is at 0.26 at single faces by T = 4. The error is lower than
  S2MAX's there (0.95), as it is for the ratio of sums with W = 8 (0.90, `x8` at 0.26): a gate that is partly open
  on this wave raises `s2`, and a larger `s2` helps at cfl 0.1. Neither is the gate doing what it was built for,
  and the gate of round 4 shows what the same loop gives when it runs to its end.
- W = 6 was run to T = 1 only: at 100 cells per wavelength the mean gives 0.995-0.996 and the ratio of sums
  0.889-0.917 (the three seeds at N = 300, two of them at N = 200).
- **On the suite** (r6ds2, 21 cases, run before the choice): the mean with W = 4, 6 and 8 gives 0.8466, 0.8449 and
  0.8443, the ratio of sums with W = 8 0.8461; the gate of round 4 0.8546. The four differ in the smooth test at
  cfl 0.4 (N = 100: 0.744, 0.725, 0.726 and 0.749; N = 200: 0.933, 0.920, 0.904 and 0.910) and by at most 0.003 in
  every other case.

Round 7 takes the mean with W = 8, the window that `x9` already uses.

## 4. The gate on a window

### 4.1 Definition

Key `gate8win=<W>` (`SPEC.md`, section 19; C++ `Params::gate8win`, twin `Opts.gate8win`), an integer, default 0.
With `W > 0` the gate of round 4 reads the mean of `x8` over the faces within `W` faces in place of `x8` itself:

    periodic:     x8w(f) = (1 / (2 W + 1)) sum_{k = -W..W} x8((f + k) mod N)
    otherwise:    x8w(f) = (1 / n_f) sum_{k = -W..W, 0 <= f + k <= N} x8(f + k)       n_f: the number of terms
    g8 = min(1, x8w / g),      z1 <- g8 z1,      a <- g8 (clamp(z0, -1, 1) + 1) - 1

with `g` the value of `gate8` (0.4). The rest of the operator is round 4's: the mapping, the floor and its units,
the limiter. The network's input `x8` is still that of the face, and neither `x8` nor its mean carries a
derivative in the twin.

- `gate8win=0` is the gate of round 4, bit for bit (the same code path; checked on output files).
- A second key, `gate8lo=<LO>`, is the dead zone of section 3 (`g8 = clamp((x8w - LO) / (g - LO), 0, 1)`). It is
  built and tested in both implementations and off in round 7.

### 4.2 Properties

- **A single mode sees the gate of round 4.** `x8` is the same at every face, so `x8w = x8`: the gate is open from
  25 cells per wavelength down and closed from 100.5 up, as before.
- **The gate cannot follow a single face.** `x8` lies in [0, 1], so `x8w` changes by at most `1 / (2 W + 1)` from a
  face to the next (`1 / (W + 2)` where the window is cut at a boundary), and `g8` by that over `g`: 0.147 per
  face with `W = 8`, `g = 0.4` (0.25 at a boundary). A perturbation that raises `x8` at `n` faces raises `x8w`
  by at most `n / 17`.
- **Where `x8 = 0` on the whole window the dose is the corner exactly.**
- **The guarantees do not change.** The gate scales the network's raw outputs before the mapping, so every pair
  `(mu, s2)` is in the admissible set of `SPEC.md`, section 12, for any window.
- **At a sharp jump the gate is 0.71 in place of 1, on more faces.** A jump between two cells has `x8` =
  (1, 0.95, 0.9, 0.95, 1) on five faces. The window mean is `4.8 / 17 = 0.282` on the 13 faces whose window holds
  all five, so the gate is 0.706 there, and it is open on 16 faces where the gate of round 4 is closed.
- **On a front that has spread the two gates agree.** At the final time of contact (N = 100) and sod (N = 100,
  200) the window gate is 1 on every face where the gate of round 4 is 1; on lax and toro3 (N = 200) it is at
  least 0.90 and 0.78 on those faces, and 0.999 and 0.996 on average (r6ds2).

### 4.3 Tests

- **Golden test, part 13** (`learned/golden_test.py`): the cases of part 12 with `gate8win=8`, and three cases
  with the dead zone, alone and with a window: the twin against the C++ under teacher forcing, field by field;
  the dumped dose against an evaluation of network, gate and mapping in numpy; the corner exactly where the gate
  is closed; the step bound; single modes; the refusals.
- **`verify_prototype.py`, check 16**: two random 12-input networks with the window gate through the checks of
  the earlier rounds (admissibility, conservation, the limiter's bounds, the stability domain); the dose of full
  runs against numpy; `gate8win=0` and `gate8lo=0` write the output file of the run without the keys; and a
  regression on a trained network: r6ds2 on the wave of 100 cells per wavelength at cfl 0.1 is above 1.3 times
  S2MAX's error with the gate of round 4 and at most 1.005 times with `gate8win=8` (measured: 1.474 and 0.997).

Both pass, together with the tests of the earlier rounds (`verify_prototype.py`: 481 checks; `golden_test.py`,
complete run: 698 checks, none failing).

## 5. The round-6 networks under the window gate, without retraining

The three networks of round 6 (r6d, r6ds1, r6ds2) run with `gate8win=8` and nothing else changed. They were
trained with the gate of round 4. Section 5.3 is on the distilled networks that the fine-tunes of rounds 6 and 7
start from, with the round-6 networks' own numbers next to them.

### 5.1 Resolved waves

The table of `ROUND4.md`, section 4.5 (C++, N = 200, one period, `L1(rho)` relative to S2MAX), mean of the three
networks with the window gate; the same networks with the gate of round 4 in brackets (`ROUND6.md`, section 4.5):

| cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `eps = 1`, cfl 0.9 | 1.000 (1.000) | 1.000 (1.000) | 1.001 (1.000) | 1.003 (1.004) | 0.990 (0.990) | 0.949 (0.953) | 0.797 (0.797) | 0.677 (0.677) | 0.878 (0.879) |
| `eps = 1`, cfl 0.5 | 1.000 (1.000) | 0.999 (1.006) | 0.916 (0.919) | 0.835 (0.841) | 0.693 (0.648) | 0.572 (0.548) | 0.410 (0.410) | 0.376 (0.376) | 0.884 (0.884) |
| `eps = 1`, cfl 0.1 | 1.000 (1.000) | **0.997** (1.495) | **0.761** (1.070) | **0.589** (0.760) | 0.345 (0.325) | 0.177 (0.159) | 0.134 (0.143) | 0.165 (0.165) | 0.868 (0.868) |
| Mach 0.05, cfl 0.9 | 1.000 (1.000) | 0.999 (0.997) | 0.929 (0.953) | 0.866 (0.893) | 0.739 (0.763) | 0.620 (0.639) | 0.507 (0.507) | 0.510 (0.510) | 0.777 (0.781) |
| Mach 0.05, cfl 0.5 | 1.000 (1.000) | 0.998 (1.011) | 0.836 (0.827) | 0.720 (0.713) | 0.552 (0.471) | 0.429 (0.416) | 0.323 (0.323) | 0.339 (0.339) | 0.853 (0.853) |

- **The failing cell is gone: 0.997 for each of the three networks** (gate of round 4: 1.474-1.511). Next to it,
  66.7 cells per wavelength at cfl 0.1 is at 0.747-0.776 (1.041-1.121) and 50 cells at 0.581-0.600 (0.732-0.815).
- **At 100 cells per wavelength every row and every network is within 0.3 % of S2MAX** (0.997-1.000); with the
  gate of round 4 they range from 0.931 to 1.511 (section 2.4).
- **The window costs at 33 and 25 cells per wavelength at cfl 0.5**, for every network: 0.693 against 0.648 and
  0.572 against 0.548 at `eps = 1`, 0.552 against 0.471 at Mach 0.05 and 33 cells. There the gate of round 4 opened
  itself further than the profile's own `x8` asks, and the networks were trained with that. Measured on r6ds2 at
  33 cells per wavelength, `eps = 1`, cfl 0.5, at the last full step: `x8` is 0.28 to 0.40 with the gate of round 4
  and 0.26 to 0.36 with the window (the pure mode: 0.318), and `s2 / (1 - x0^2)` is raised by up to 0.197 and by
  up to 0.151 (on average 0.141 and 0.135).
- From 16.7 cells per wavelength down the profile's own `x8` is above 0.4 and both gates are open: the results
  agree to three digits in 12 of 15 cells (the others: 0.878 against 0.879, 0.134 against 0.143, 0.777 against
  0.781).
- **Over the 45 cells: 0.663 against 0.674** (geometric mean; 0.673 / 0.657 / 0.660 against 0.689 / 0.666 / 0.668
  for the three networks). The mean is better in 16 cells and worse in 10. One cell is above 1.002 in the mean
  (`eps = 1`, cfl 0.9, 50 cells: 1.003; gate of round 4: 1.004).

Between the columns, the scan of section 1.2 (cfl 0.1, `eps = 1`) with the window gate:

| cells per wavelength | 100 | 100 | 86.7 | 85 | 75 | 73.3 | 68 | 66.7 | 65 | 60 | 55 | 52 | 50 | 44 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r6d | 0.997 | 0.997 | 0.924 | 0.913 | 0.846 | 0.836 | 0.785 | 0.776 | 0.759 | 0.709 | 0.658 | 0.621 | 0.600 | 0.520 |
| r6ds1 | 0.997 | 0.997 | 0.917 | 0.903 | 0.828 | 0.816 | 0.766 | 0.759 | 0.742 | 0.689 | 0.643 | 0.606 | 0.587 | 0.513 |
| r6ds2 | 0.997 | 0.997 | 0.912 | 0.897 | 0.815 | 0.806 | 0.753 | 0.747 | 0.728 | 0.677 | 0.632 | 0.597 | 0.581 | 0.508 |

| the three networks at cfl 0.1 | T = 1 | T = 2 | T = 4 |
|---|---|---|---|
| 100 cells per wavelength, window | 0.997 / 0.997 / 0.997 | 0.997 / 0.997 / 0.997 | 0.997 / 0.997 / 0.997 |
| 100 cells, gate of round 4 | 1.511 / 1.500 / 1.474 | 1.489 / 1.480 / 1.442 | 1.434 / 1.420 / 1.381 |
| 66.7 cells, window | 0.776 / 0.759 / 0.747 | 0.772 / 0.751 / 0.737 | 0.768 / 0.749 / 0.735 |
| 66.7 cells, gate of round 4 | 1.121 / 1.050 / 1.041 | 1.101 / 1.037 / 1.018 | 0.981 / 0.939 / 0.912 |
| 50 cells, window | 0.600 / 0.587 / 0.581 | 0.595 / 0.578 / 0.569 | 0.593 / 0.573 / 0.565 |
| 50 cells, gate of round 4 | 0.815 / 0.732 / 0.735 | 0.730 / 0.663 / 0.651 | 0.701 / 0.630 / 0.615 |

- **No point of the scan is above S2MAX**, and the error falls with the resolution without a jump: 0.997 at 100
  cells per wavelength, 0.91-0.92 at 87, 0.82-0.85 at 75, 0.68-0.71 at 60, 0.51-0.52 at 44. Above 100.5 cells the
  networks are S2MAX as before (1.0000 at the six points from 110 to 200).
- **The values hold in time**: from T = 1 to T = 4 they move by at most 0.016 at 100, 66.7 and 50 cells per
  wavelength, downwards.
- The same run with `gate8win` left out gives the table of `ROUND6.md`, section 4.5, to the last digit (225
  values): the binary of this round is round 6's where the key is not set.

### 5.2 The suite and the sweeps

C++, 21 cases and 50 sweep runs, relative to S2MAX; the same networks with the gate of round 4 in brackets:

| | all 21 | Riemann (10) | smooth (6) | contacts (3) | pulses and blast (2) | 50 sweep runs | all 71 |
|---|---|---|---|---|---|---|---|
| window | **0.847** (0.844-0.851) | 0.826 (0.823-0.832) | **0.935** (0.934-0.937) | 0.680 (0.676-0.687) | 0.986 (0.985-0.987) | 0.843 (0.842-0.846) | 0.844 (0.843-0.847) |
| gate of round 4 | 0.857 (0.854-0.862) | 0.826 (0.823-0.832) | 0.975 (0.971-0.980) | 0.680 (0.676-0.687) | 0.985 (0.984-0.987) | 0.844 (0.842-0.846) | 0.847 (0.846-0.850) |

| the smooth test at cfl 0.4 | N = 100 | N = 200 | N = 400 |
|---|---|---|---|
| window | **0.728** (0.725-0.735) | **0.910** (0.904-0.918) | 1.001 (0.999-1.001) |
| gate of round 4 | 0.857 (0.848-0.873) | 0.985 (0.968-1.004) | 1.008 (1.004-1.011) |
| FRONT | 0.778 | 0.862 | 1.042 |

- **The suite goes from 0.857 to 0.847, and all of it is the smooth test at cfl 0.4**: 0.73 against 0.86 at
  N = 100 and 0.91 against 0.99 at N = 200 in the mean of the three networks, and each network improves at both.
  The test is `rho = 2 + sin^4(pi x)` on [-1, 1]: wavelengths of 50 and 25 cells at N = 100, of 100 and 50 at
  N = 200. All run checks pass for the three networks.
- **Nothing else moves by more than 0.005**, except MovingSod at cfl 0.8 (0.966 against 0.973). Over the 71 runs
  and the three networks the runs that move by more than 0.002 are, beside these four, DoubleRare123 at N = 200
  (better by 0.003 to 0.004), at cfl 0.8 (worse by 0.003 to 0.004) and at cfl 0.2, MovingSod, Toro5 at N = 800 and
  the smooth test at cfl 0.95 with N = 100.
- **The contacts, the Riemann problems and the sweeps are where they were** (0.680, 0.826, 0.843 against 0.844).

### 5.3 The validation pools

The fine-tunes of round 6 and of round 7 start from the same distilled networks and score them at iteration 0 on
the same validation pools (twin; 5 buckets, the loss relative to S2MAX), with the gate of round 4 and with the
window gate:

| | selection set (17) | other set (13) | per100 | per200 | rp100 | rp200 | long200 |
|---|---|---|---|---|---|---|---|
| seed 0, gate of round 4 | 0.8590 | 0.9193 | 0.8709 | 0.9155 | 0.9933 | 0.9718 | 0.7671 |
| seed 0, window | 0.8591 | 0.9194 | **0.8118** | **0.8536** | 0.9933 | 0.9718 | 0.7672 |
| seed 1, gate of round 4 | 0.8586 | 0.9178 | 0.8745 | 0.9270 | 1.0055 | 0.9639 | 0.7909 |
| seed 1, window | 0.8587 | 0.9179 | **0.8241** | **0.8748** | 1.0055 | 0.9640 | 0.7909 |
| seed 2, gate of round 4 | 0.8596 | 0.9170 | 0.8897 | 0.9271 | 0.9689 | 0.9749 | 0.8038 |
| seed 2, window | 0.8597 | 0.9171 | **0.8430** | **0.8584** | 0.9690 | 0.9749 | 0.8037 |

- **The two periodic buckets are 5 to 7 % better with the window** (per100: 6.8, 5.8, 5.3 %; per200: 6.8, 5.6,
  7.4 %), before any training. These are the distilled networks. The round-6 networks themselves (r6d / r6ds1 /
  r6ds2, on the pools of seed 0): per100 0.821 / 0.811 / 0.810 with the window against 0.869 / 0.863 / 0.863
  with the gate of round 4 (5.5, 6.0 and 6.2 %), per200 0.858 / 0.852 / 0.850 against 0.910 / 0.908 / 0.907
  (5.7, 6.2 and 6.3 %).
- **Nothing else moves**: the Riemann buckets, the long bucket and both selection sets agree to 0.0001.

The loop was not confined to single modes at one time step: it cost 5 to 7 % of the loss on the periodic pools
(the round-6 networks: 5.5 to 6.3 %), which hold Fourier data of up to 8 modes, boxes and pulses at every time
step of the training range.

Split by family on the pools of seed 0 (128 problems each; the three distilled networks, mean loss relative to
S2MAX; the Fourier families by the highest wavenumber in the data):

| family | per100: n | gate of round 4 | window | per200: n | gate of round 4 | window |
|---|---|---|---|---|---|---|
| Fourier, k <= 3 | 42 | 1.025 / 1.014 / 1.024 | **0.923 / 0.925 / 0.924** | 41 | 1.080 / 1.070 / 1.083 | **0.987 / 0.988 / 0.988** |
| Fourier, k > 3 | 21 | 0.708 / 0.710 / 0.709 | 0.618 / 0.625 / 0.616 | 17 | 0.924 / 0.922 / 0.930 | 0.817 / 0.823 / 0.818 |
| pulse | 17 | 0.691 / 0.684 / 0.680 | 0.637 / 0.633 / 0.626 | 19 | 0.720 / 0.713 / 0.711 | 0.657 / 0.654 / 0.648 |
| Fourier + pulse | 9 | 0.672 / 0.675 / 0.669 | 0.622 / 0.628 / 0.618 | 17 | 0.778 / 0.782 / 0.777 | 0.717 / 0.723 / 0.714 |
| Fourier + box | 16 | 0.932 / 0.932 / 0.929 | 0.930 / 0.930 / 0.927 | 17 | 0.924 / 0.925 / 0.922 | 0.919 / 0.921 / 0.917 |
| box | 23 | 0.907 / 0.909 / 0.907 | 0.907 / 0.909 / 0.907 | 17 | 0.859 / 0.858 / 0.858 | 0.859 / 0.858 / 0.858 |
| all | 128 | 0.871 / 0.867 / 0.869 | 0.812 / 0.814 / 0.810 | 128 | 0.916 / 0.912 / 0.916 | 0.854 / 0.855 / 0.852 |

- **The well-resolved Fourier family, above 1 in rounds 5 and 6, is below 1**: 0.92 at N = 100 and 0.99 at
  N = 200 for each of the three networks (the round-6 networks under the window: 0.927 / 0.920 / 0.919 and
  0.988 / 0.986 / 0.986). With the gate of round 4 it is at 1.010-1.025 and 1.070-1.083, before and after the
  fine-tune of round 6 (`ROUND6.md`, section 5.3).
- **Fourier data and pulses gain 7 to 13 %**; boxes do not move (0.000 for boxes alone, 0.002 to 0.005 for
  Fourier data with boxes).

## 6. Training with the window gate

### 6.1 Runs

`train.py --round 7`: round 6's data, loss, clipping, selection set and schedule, a network with 12 inputs, and
`gate8win=8` in the twin. The three seeds repeat the three fine-tunes of round 6 with that one change:

| run | seed | start | iterations | selected |
|---|---|---|---|---|
| **r7d** | 0 | the distilled network of seed 0 (`ROUND6.md`, section 2.2), as r6d | 300 | **it 250** |
| **r7ds1** | 1 | the distilled network of seed 1, as r6ds1 | 300 | **it 300** |
| **r7ds2** | 2 | the distilled network of seed 2, as r6ds2 | 300 | **it 250** |
| r7c | 0 | random weights (the corner network), round 5's recipe, as r6c | 600 | it 450 |

The pools of each seed are those of the round-6 run of that seed, byte for byte, and so are the start and the
schedule (peak rate 1e-3, a validation every 50 iterations, the checkpoint with the lowest selection score).
**The networks of round 7 are r7d, r7ds1 and r7ds2.** r7c is r6c with the window gate (peak rate 2e-3, the
pools of r6c); sections 6.4 and 7.7 report it.

### 6.2 The selection set

Twin, 17 problems at N = 200, relative to S2MAX; in bold the selected checkpoint:

| iteration | r7d (seed 0) | r7ds1 (seed 1) | r7ds2 (seed 2) | r6d | r6ds1 | r6ds2 |
|---|---|---|---|---|---|---|
| 0 | 0.8591 | 0.8587 | 0.8597 | 0.8590 | 0.8586 | 0.8596 |
| 50 | 0.8590 | 0.8598 | 0.8599 | 0.8573 | 0.8590 | 0.8589 |
| 100 | 0.8557 | 0.8569 | 0.8569 | 0.8577 | 0.8563 | 0.8555 |
| 150 | 0.8533 | 0.8562 | 0.8540 | **0.8545** | 0.8575 | 0.8546 |
| 200 | 0.8528 | 0.8544 | 0.8535 | 0.8556 | 0.8562 | 0.8552 |
| 250 | **0.8527** | 0.8542 | **0.8523** | 0.8556 | **0.8547** | **0.8542** |
| 300 | 0.8528 | **0.8540** | 0.8531 | 0.8550 | 0.8551 | 0.8552 |

The 17 problems at the selected checkpoints. Bold: every seed of that round below every seed of the other, by
any margin (the log holds four decimals):

| problem | r7d | r7ds1 | r7ds2 | r6d | r6ds1 | r6ds2 |
|---|---|---|---|---|---|---|
| tube_p10 | 0.9905 | 0.9933 | 0.9851 | 0.9944 | 0.9944 | 0.9901 |
| tube_p100 | 0.9459 | 0.9430 | 0.9435 | 0.9508 | 0.9458 | 0.9486 |
| tube_p1e4 | 0.9392 | 0.9396 | 0.9396 | 0.9424 | 0.9265 | 0.9420 |
| general | 0.9540 | 0.9568 | 0.9518 | 0.9586 | 0.9580 | 0.9539 |
| transonic | 0.9735 | 0.9790 | 0.9745 | 0.9872 | 0.9808 | 0.9772 |
| collide | 0.9322 | 0.9310 | 0.9311 | **0.9257** | **0.9286** | **0.9289** |
| collide_strong | 0.7979 | 0.7956 | 0.7834 | 0.8029 | 0.8035 | 0.7909 |
| expand | 1.0049 | 1.0042 | 1.0051 | **1.0035** | **1.0035** | **1.0039** |
| expand_vac76 | 1.0078 | 1.0087 | 1.0091 | 1.0081 | 1.0104 | 1.0093 |
| contact_moving | 0.6999 | 0.7069 | 0.6977 | 0.7085 | 0.7153 | 0.7013 |
| contact_lowmach | 0.6896 | 0.7001 | 0.6873 | 0.7020 | 0.7076 | 0.6932 |
| wave_k3 | 1.0070 | 1.0071 | 1.0068 | **1.0000** | **1.0019** | **1.0034** |
| wave_M0.05 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| stagnation | 0.5644 | 0.5724 | 0.5793 | 0.5596 | 0.5676 | 0.5840 |
| stagnation_strong | 0.6696 | 0.6601 | 0.6671 | 0.6571 | 0.6632 | 0.6616 |
| contact_slow | 0.7449 | 0.7427 | 0.7457 | **0.7411** | **0.7393** | **0.7421** |
| tube_slow | **0.7914** | **0.7897** | **0.7922** | 0.8042 | 0.7928 | 0.8001 |
| **geometric mean (17)** | **0.8527** | **0.8540** | **0.8523** | 0.8545 | 0.8547 | 0.8542 |
| geometric mean of the first 13 | 0.9114 | 0.9135 | 0.9090 | 0.9150 | 0.9148 | 0.9114 |

- **The selection score is lower than in round 6 for every seed**, by 0.2, 0.1 and 0.2 % (0.8527 / 0.8540 /
  0.8523 against 0.8545 / 0.8547 / 0.8542). The second set (the first 13 problems; not used for the selection) is
  lower by 0.4, 0.1 and 0.3 %.
- **The difference is spread over the problems.** Nine are better for each seed against the same seed of round
  6: `tube_p10`, `tube_p100`, `general`, `transonic`, `collide_strong`, `expand_vac76`, the moving and the
  low-Mach contact (0.5 to 1.8 %) and the slow tube (0.4 to 1.6 %); only the slow tube with every seed below
  every seed of round 6. Three are mixed (`tube_p1e4`, the two stagnation problems) and one is equal.
- **Four are worse for every seed against every seed of round 6**: `collide` (0.2 to 0.7 % against the same
  seed), `expand` (0.1 %), the slow contact (0.5 %) and the resolved wave.
- **The resolved wave at cfl 0.9 is worse than S2MAX, and it gets there during the training.** `wave_k3` is an
  entropy wave of 67 cells per wavelength at cfl 0.9. It is at 1.0025 / 1.0019 / 1.0023 at the start and at
  1.0070 / 1.0071 / 1.0068 at the selected checkpoints; round 6 starts at the same values (to 0.0001) and ends at
  1.0000 / 1.0019 / 1.0034. It is the only problem of the 17 where the two rounds differ by more than 0.003 for
  every pair of seeds. Section 7.5 has the cells around it.

### 6.3 The validation pools

The loss relative to S2MAX at the start and at the selected checkpoint (twin; arithmetic means as in the
objective), with the selected checkpoint of round 6:

| | per100 | per200 | rp100 | rp200 | long200 | mean of the five |
|---|---|---|---|---|---|---|
| r7d, start | 0.8118 | 0.8536 | 0.9933 | 0.9718 | 0.7672 | 0.8795 |
| **r7d, it 250** | **0.7976** | **0.8420** | 0.9800 | 0.9643 | 0.7646 | **0.8697** |
| r6d, it 150 | 0.8691 | 0.9096 | 0.9878 | 0.9657 | 0.7658 | 0.8996 |
| r7ds1, start | 0.8241 | 0.8748 | 1.0055 | 0.9640 | 0.7909 | 0.8919 |
| **r7ds1, it 300** | **0.8048** | **0.8617** | 1.0016 | 0.9543 | 0.7877 | **0.8820** |
| r6ds1, it 250 | 0.8720 | 0.9238 | 1.0026 | 0.9583 | 0.7878 | 0.9089 |
| r7ds2, start | 0.8430 | 0.8584 | 0.9690 | 0.9749 | 0.8037 | 0.8898 |
| **r7ds2, it 250** | **0.8351** | **0.8432** | 0.9655 | 0.9628 | 0.8041 | **0.8821** |
| r6ds2, it 250 | 0.8868 | 0.9175 | 0.9657 | 0.9622 | 0.8043 | 0.9073 |

- **The periodic buckets are 6 to 8 % better than in round 6** (per100: 8.2, 7.7, 5.8 %; per200: 7.4, 6.7,
  8.1 %), and the mean of the five buckets 3.3, 3.0 and 2.8 %.
- **Most of that is the gate; training under it adds more than training did in round 6.** The gate gave 5 to
  7 % before any training (section 5.3). From the start to the selected checkpoint training adds 1.7, 2.3 and
  0.9 % on per100 and 1.4, 1.5 and 1.8 % on per200; in round 6 it added 0.2 to 0.3 % and 0.3 to 1.0 %.
- **The Riemann buckets and the long bucket are round 6's** to 0.008, seed by seed; round 7 is the lower one in
  eight of the nine entries.

By family, on the pools of seed 0 for every network (128 problems per bucket; r6d / r6ds1 / r6ds2, the three
distilled networks under the window, r7d / r7ds1 / r7ds2). Bold: every network of round 7 better than every
network of the two other columns by more than 0.003. The rows "cfl below 0.3" are the problems of the whole
bucket with a cfl below 0.3, whatever their family.

| bucket | family (problems) | round 6 | start of round 7 (window) | round 7 |
|---|---|---|---|---|
| per100 | Fourier, k <= 3 (42) | 1.015 / 1.010 / 1.014 | 0.923 / 0.925 / 0.924 | **0.911 / 0.911 / 0.911** |
|  | Fourier, k > 3 (21) | 0.718 / 0.706 / 0.704 | 0.618 / 0.625 / 0.616 | **0.603 / 0.599 / 0.603** |
|  | pulse (17) | 0.693 / 0.681 / 0.680 | 0.637 / 0.633 / 0.626 | **0.605 / 0.598 / 0.598** |
|  | Fourier + pulse (9) | 0.687 / 0.673 / 0.671 | 0.622 / 0.628 / 0.618 | **0.609 / 0.606 / 0.609** |
|  | Fourier + box (16) | 0.938 / 0.935 / 0.936 | 0.930 / 0.930 / 0.927 | 0.929 / 0.928 / 0.927 |
|  | box (23) | 0.894 / 0.896 / 0.894 | 0.907 / 0.909 / 0.907 | 0.894 / 0.894 / 0.892 |
|  | every family, cfl below 0.3 (34) | 0.813 / 0.810 / 0.815 | 0.716 / 0.723 / 0.714 | **0.699 / 0.697 / 0.698** |
|  | **all** (128) | 0.869 / 0.863 / 0.863 | 0.812 / 0.814 / 0.810 | **0.798 / 0.796 / 0.796** |
| per200 | Fourier, k <= 3 (41) | 1.072 / 1.073 / 1.074 | 0.987 / 0.988 / 0.988 | 0.985 / 0.985 / 0.985 |
|  | Fourier, k > 3 (17) | 0.913 / 0.911 / 0.908 | 0.817 / 0.823 / 0.818 | **0.789 / 0.789 / 0.788** |
|  | pulse (19) | 0.704 / 0.698 / 0.699 | 0.657 / 0.654 / 0.648 | **0.633 / 0.629 / 0.630** |
|  | Fourier + pulse (17) | 0.785 / 0.780 / 0.779 | 0.717 / 0.723 / 0.714 | **0.704 / 0.703 / 0.702** |
|  | Fourier + box (17) | 0.934 / 0.931 / 0.931 | 0.919 / 0.921 / 0.917 | 0.920 / 0.920 / 0.920 |
|  | box (17) | 0.844 / 0.845 / 0.843 | 0.859 / 0.858 / 0.858 | 0.843 / 0.844 / 0.842 |
|  | every family, cfl below 0.3 (37) | 0.905 / 0.901 / 0.902 | 0.797 / 0.803 / 0.796 | **0.781 / 0.780 / 0.780** |
|  | **all** (128) | 0.910 / 0.908 / 0.907 | 0.854 / 0.855 / 0.852 | **0.842 / 0.841 / 0.841** |

- **Fourier data and pulses gain at both steps**: with the gate (section 5.3) and with the training under it
  (the last column against the one before), for every network. At N = 100 the well-resolved Fourier family is at
  0.911, where rounds 5 and 6 are at 1.01 to 1.03; at N = 200 it is at 0.985 (1.07 to 1.09), and there the
  training adds 0.002 to 0.003 to what the gate gave.
- **A pulse on a Fourier background**, which round 6 had made worse than round 5 at N = 200 (0.781 against
  0.763), is at 0.703.
- **A box on a Fourier background keeps what the distilled networks have** (0.928 and 0.920), where the training
  of round 6 lost 0.006 and 0.008 (0.936 and 0.932). At N = 100 it is still behind round 5 (0.917; N = 200:
  0.919).
- **Boxes alone gain what they gained in round 6**: 0.893 and 0.843 against 0.895 and 0.844; the gate does not
  move them (section 5.3).
- **The problems with a cfl below 0.3** are at 0.698 and 0.780, where round 6 has 0.813 and 0.903.
- The three round-6 networks under the window gate, without retraining, are at 0.821 / 0.811 / 0.810 and 0.858 /
  0.852 / 0.850 on the two buckets: every network of round 7 is better than each of them, by 0.012 to 0.025 and
  by 0.008 to 0.017.

By Courant number, the same pools: the round-6 networks under the window gate (r6d / r6ds1 / r6ds2) against
round 7, and the number of problems on which a network is above 1.003 times S2MAX's loss. Bold: every network of
round 7 better than every one of the others by more than 0.003.

| bucket | cfl (problems) | round 6 networks, window gate | round 7 | above 1.003: round 6 networks, window gate | round 7 |
|---|---|---|---|---|---|
| per100 | below 0.3 (34) | 0.736 / 0.721 / 0.727 | **0.699 / 0.697 / 0.698** | 1 / 1 / 1 | 0 / 0 / 0 |
|  | 0.3 to 0.5 (30) | 0.783 / 0.771 / 0.768 | **0.760 / 0.759 / 0.760** | 0 / 1 / 1 | 2 / 2 / 2 |
|  | 0.5 to 0.7 (19) | 0.860 / 0.852 / 0.849 | **0.846 / 0.844 / 0.845** | 1 / 2 / 2 | 3 / 3 / 3 |
|  | 0.7 to 0.85 (25) | 0.860 / 0.854 / 0.846 | **0.840 / 0.838 / 0.836** | 1 / 1 / 1 | 3 / 3 / 3 |
|  | 0.85 and above (20) | 0.936 / 0.932 / 0.930 | **0.924 / 0.923 / 0.922** | 1 / 1 / 1 | 1 / 1 / 1 |
|  | **all** (128) | 0.821 / 0.811 / 0.810 | **0.798 / 0.796 / 0.796** | 4 / 6 / 6 | 9 / 9 / 9 |
| per200 | below 0.3 (37) | 0.810 / 0.800 / 0.804 | **0.781 / 0.780 / 0.780** | 0 / 0 / 0 | 0 / 0 / 0 |
|  | 0.3 to 0.5 (26) | 0.874 / 0.871 / 0.869 | **0.866 / 0.866 / 0.866** | 0 / 0 / 0 | 0 / 0 / 0 |
|  | 0.5 to 0.7 (28) | 0.841 / 0.835 / 0.830 | **0.827 / 0.826 / 0.824** | 0 / 0 / 1 | 3 / 3 / 3 |
|  | 0.7 to 0.85 (25) | 0.905 / 0.903 / 0.900 | 0.903 / 0.902 / 0.902 | 0 / 1 / 1 | 3 / 3 / 3 |
|  | 0.85 and above (12) | 0.908 / 0.901 / 0.895 | **0.886 / 0.885 / 0.885** | 1 / 2 / 2 | 2 / 2 / 2 |
|  | **all** (128) | 0.858 / 0.852 / 0.850 | **0.842 / 0.841 / 0.841** | 1 / 3 / 4 | 8 / 8 / 8 |

- **The mean is better in 9 of the 10 ranges of the Courant number**, there for every network against every
  round-6 network under the same gate by more than 0.003; at cfl 0.7 to 0.85 at N = 200 it is level (0.902
  against 0.903).
- **More single problems are above S2MAX.** Of the 256 problems 17 are above 1.003 for each network of round 7,
  the same 17 for the three, all at a cfl of 0.45 and above. The round-6 networks under the same gate have 5, 9
  and 10, the distilled networks at the start 14, 10 and 13. Above 1.01: 12, 12 and 11 against 4, 5 and 5 (the
  distilled networks: 8, 8 and 8). The worst problem of each network of round 7 is a box at cfl 0.98 and
  N = 100, at 1.060-1.062; the round-6 networks under the same gate are at 1.064-1.066 on it, and the worst of
  the distilled networks is 1.072-1.075. Round 6 with its own gate has 42, 43 and 47 problems above 1.003 and a
  worst one of 1.46 to 1.50.
- The objective is the mean of the loss ratios over a batch; nothing in it holds a single problem below 1.

The Riemann buckets and the long bucket (64 problems), round 6 against round 7; the rows "cfl below 0.1" as
above:

| bucket | family (problems) | round 6 | round 7 |
|---|---|---|---|
| rp100 | collision, near stagnation (32) | 1.035 / 1.034 / 1.035 | 1.033 / 1.035 / 1.037 |
|  | contact (15) | 0.869 / 0.872 / 0.868 | 0.868 / 0.870 / 0.867 |
|  | general, expansion (26) | 1.007 / 0.998 / 1.003 | 0.995 / 0.996 / 1.004 |
|  | stagnation (8) | 0.786 / 0.787 / 0.795 | 0.788 / 0.787 / 0.793 |
|  | shock tube (47) | 1.017 / 1.009 / 1.015 | 1.004 / 1.007 / 1.015 |
|  | every family, cfl below 0.1 (23) | 1.069 / 1.031 / 1.061 | 1.028 / 1.028 / 1.063 |
|  | **all** (128) | 0.988 / 0.983 / 0.987 | 0.980 / 0.982 / 0.987 |
| rp200 | collision, near stagnation (38) | 1.006 / 1.005 / 1.007 | 1.003 / 1.003 / 1.008 |
|  | contact (15) | 0.821 / 0.826 / 0.818 | 0.818 / 0.822 / 0.816 |
|  | general, expansion (34) | 1.021 / 1.030 / 1.019 | 1.022 / 1.025 / 1.018 |
|  | stagnation (12) | 0.860 / 0.861 / 0.865 | 0.861 / 0.862 / 0.865 |
|  | shock tube (29) | 0.967 / 0.973 / 0.968 | 0.965 / 0.972 / 0.966 |
|  | every family, cfl below 0.1 (17) | 0.963 / 0.976 / 0.964 | 0.962 / 0.974 / 0.963 |
|  | **all** (128) | 0.966 / 0.970 / 0.966 | 0.964 / 0.967 / 0.965 |
| long200 | collision, near stagnation (32) | 0.841 / 0.844 / 0.849 | 0.839 / 0.843 / 0.848 |
|  | general, expansion (3) | 1.030 / 1.029 / 1.028 | 1.026 / 1.027 / 1.025 |
|  | stagnation (26) | 0.623 / 0.623 / 0.628 | 0.623 / 0.623 / 0.627 |
|  | shock tube (3) | 0.944 / 0.940 / 0.939 | 0.935 / 0.937 / 0.937 |
|  | every family, cfl below 0.1 (10) | 0.868 / 0.869 / 0.875 | 0.867 / 0.869 / 0.873 |
|  | **all** (64) | 0.766 / 0.767 / 0.771 | 0.765 / 0.767 / 0.771 |

- **No family moves for every seed.** Seed 0 is better at N = 100 on the shock tubes (1.004 against 1.017), the
  general problems (0.995 against 1.007) and the slow problems (1.028 against 1.069); seeds 1 and 2 are within
  0.005 of round 6 in every row.
- The contacts are at round 6's values (0.868 and 0.819 against 0.870 and 0.822).

### 6.4 From random weights

r7c against r6c (`ROUND6.md`, section 3.3): the same start, pools and schedule, the window gate in place of the
gate of round 4; one run each. Twin; the selection score, three contacts of the selection set and the two periodic
validation buckets:

| iteration | r7c: selection | moving / low-Mach / slow contact | per100 | per200 | r6c: selection | contacts | per100 | per200 |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.0000 | 1.00 / 1.00 / 1.00 | 1.000 | 1.000 | 1.0000 | 1.00 / 1.00 / 1.00 | 1.000 | 1.000 |
| 50 | 0.9771 | 0.90 / 0.91 / 0.87 | 0.845 | 0.893 | 0.9771 | 0.90 / 0.91 / 0.89 | 0.886 | 0.931 |
| 100 | 0.9029 | 0.88 / 0.88 / 0.87 | 0.812 | 0.861 | 0.9061 | 0.88 / 0.89 / 0.86 | 0.876 | 0.924 |
| 150 | 0.8875 | 0.82 / 0.83 / 0.82 | 0.809 | 0.854 | 0.8920 | 0.84 / 0.84 / 0.83 | 0.874 | 0.916 |
| 200 | 0.8761 | 0.79 / 0.78 / 0.79 | 0.805 | 0.848 | 0.8827 | 0.81 / 0.81 / 0.82 | 0.872 | 0.913 |
| 250 | 0.8665 | 0.76 / 0.76 / 0.78 | 0.807 | 0.849 | 0.8700 | 0.78 / 0.79 / 0.78 | 0.872 | 0.916 |
| 300 | 0.8592 | 0.73 / 0.72 / 0.76 | 0.802 | 0.845 | 0.8635 | 0.74 / 0.74 / 0.77 | 0.873 | 0.912 |
| 350 | 0.8582 | 0.73 / 0.73 / 0.76 | 0.802 | 0.845 | 0.8606 | 0.74 / 0.75 / 0.76 | 0.869 | 0.914 |
| 400 | 0.8551 | 0.72 / 0.70 / 0.76 | 0.800 | 0.844 | 0.8567 | 0.72 / 0.71 / 0.76 | 0.870 | 0.912 |
| 450 | **0.8539** | 0.71 / 0.70 / 0.76 | 0.800 | 0.844 | 0.8556 | 0.72 / 0.70 / 0.76 | 0.868 | 0.912 |
| 500 | 0.8547 | 0.72 / 0.71 / 0.76 | 0.800 | 0.844 | 0.8554 | 0.72 / 0.70 / 0.76 | 0.869 | 0.912 |
| 550 | 0.8551 | 0.72 / 0.70 / 0.76 | 0.800 | 0.844 | **0.8547** | 0.71 / 0.70 / 0.75 | 0.868 | 0.911 |
| 600 | 0.8557 | 0.72 / 0.71 / 0.76 | 0.800 | 0.844 | 0.8562 | 0.72 / 0.70 / 0.76 | 0.868 | 0.912 |

In bold the selected checkpoints (r7c: it 450; r6c: it 550).

- **Selection 0.8539 against 0.8547**, the second set 0.9106 against 0.9117. The contacts arrive as in round 6
  (0.71 / 0.70 / 0.76 against 0.71 / 0.70 / 0.75 at the selected checkpoints), without a distilled start.
- **The periodic buckets are where the two runs differ**: 0.800 and 0.844 against 0.868 and 0.911 at the selected
  checkpoints, and from the first validation on (0.845 against 0.886 at iteration 50). The two buckets of Riemann
  problems and the long bucket agree to 0.001 (0.979 / 0.964 / 0.766 against 0.979 / 0.965 / 0.767).

## 7. Evaluation in C++

The selected checkpoint of each seed on the suite (21 cases) and on the N and cfl sweeps of its 10 Riemann problems
(50 runs): `evaluate.py --round 7`, every method on the round-4 host (`ROUND4.md`, section 2); the operator keys
are round 4's with `gate8win=8`. All run checks passed for every network (finite state, `viol_joint < 1e-14`, FCT
bound violation `< 1e-12`, no face outside the validated stability domain), and the network clipped no pressure
at the floor. Three sets of results are compared; the baselines (S2MAX, FRONT, LW-FCT) are the same in each,
value by value:

- **round 7**: r7d, r7ds1, r7ds2, trained and run with the window gate;
- **the round-6 networks with the window gate** (section 5): r6d, r6ds1, r6ds2, trained with the gate of round 4
  and run with the window gate. This is what the gate gives by itself;
- **round 6**: the same three networks with the gate of round 4 (`ROUND6.md`, section 4).

### 7.1 The suite

Geometric means of `L1(rho)` relative to S2MAX:

| network | all 21 | without CollidingStreams (20) | Riemann (10) | Riemann without CollidingStreams (9) | smooth (6) | contacts (3) | pulses and blast (2) | better than S2MAX on |
|---|---|---|---|---|---|---|---|---|
| r7d (seed 0, it 250) | 0.853 | 0.882 | 0.831 | 0.893 | 0.947 | 0.684 | 0.985 | 15 |
| r7ds1 (seed 1, it 300) | 0.846 | 0.875 | 0.817 | 0.878 | 0.946 | 0.684 | 0.989 | 15 |
| r7ds2 (seed 2, it 250) | 0.849 | 0.880 | 0.825 | 0.889 | 0.947 | 0.680 | 0.991 | 15 |
| **round 7, three seeds, mean** | **0.849** | **0.879** | **0.824** | **0.887** | **0.947** | **0.683** | **0.989** | 15.0 |
| round 7, three seeds, range | 0.846-0.853 | 0.875-0.882 | 0.817-0.831 | 0.878-0.893 | 0.946-0.947 | 0.680-0.684 | 0.985-0.991 | 15-15 |
| r6d, window | 0.851 | 0.879 | 0.832 | 0.892 | 0.937 | 0.687 | 0.985 | 17 |
| r6ds1, window | 0.844 | 0.874 | 0.823 | 0.885 | 0.934 | 0.678 | 0.985 | 15 |
| r6ds2, window | 0.844 | 0.875 | 0.823 | 0.888 | 0.934 | 0.676 | 0.987 | 15 |
| **round 6 networks, window gate, three seeds, mean** | **0.847** | **0.876** | **0.826** | **0.889** | **0.935** | **0.680** | **0.986** | 15.7 |
| round 6 networks, window gate, three seeds, range | 0.844-0.851 | 0.874-0.879 | 0.823-0.832 | 0.885-0.892 | 0.934-0.937 | 0.676-0.687 | 0.985-0.987 | 15-17 |
| **round 6, three seeds, mean** | **0.857** | **0.887** | **0.826** | **0.889** | **0.975** | **0.680** | **0.985** | 15.0 |
| round 6, three seeds, range | 0.854-0.862 | 0.884-0.891 | 0.823-0.832 | 0.885-0.892 | 0.971-0.980 | 0.676-0.687 | 0.984-0.987 | 15-15 |
| **round 5, three seeds, mean** | **0.912** | **0.948** | **0.856** | **0.927** | **0.983** | **0.913** | **0.994** | 14.3 |
| round 5, three seeds, range | 0.907-0.914 | 0.944-0.952 | 0.855-0.858 | 0.922-0.933 | 0.977-0.987 | 0.901-0.921 | 0.994-0.994 | 14-15 |
| FRONT (`dose=lw s2f=0.85`) | 0.972 | 0.970 | 0.979 | 0.975 | 0.973 | 0.936 | 0.991 | 14 |
| LW-FCT | 1.374 | 1.396 | 1.135 | 1.152 | 1.980 | 1.475 | 1.069 | 2 |

- **The suite is at 0.849** (0.846-0.853). **The round-6 networks with the window gate are at 0.847**
  (0.844-0.851), and round 6 at 0.857 (0.854-0.862).
- **The gate gives the gain on the suite; training under it adds nothing there.** The gate takes 1.25, 1.10 and
  1.20 % off the suite of the three round-6 networks. Each network of round 7 is behind the round-6 network of
  the same seed under the same gate, by 0.002, 0.002 and 0.005, and ahead of that network with the gate of round
  4 by 1.1, 0.9 and 0.6 %.
- **By group** (round 7; the gate alone; round 6): smooth flow 0.947; 0.935; 0.975. The Riemann problems 0.824;
  0.826; 0.826. The contacts 0.683; 0.680; 0.680. The pulses and the blast 0.989; 0.986; 0.985.
- Against FRONT round 7 is at 0.874 (0.870-0.877), against LW-FCT at 0.618 (0.616-0.621). With one of the three
  near-identical contacts kept (19 cases): 0.869 (0.865-0.872); the gate alone 0.866, round 6 0.878.
- **Better than S2MAX on 15 of 21 cases for every seed**, better than FRONT on 16, 17 and 15.

### 7.2 Case by case

Mean of the three seeds (range). Bold: every seed of that set better than every seed of the other one of the
first two sets by more than 0.003.

| case | `L1(rho)` of S2MAX | FRONT | round 7: mean (range) | round 6 networks, window gate: mean (range) | round 6: mean (range) |
|---|---|---|---|---|---|
| Sod | 4.729e-03 | 0.997 | 1.010 (1.008-1.012) | 1.008 (1.007-1.010) | 1.008 (1.007-1.010) |
| Lax | 8.885e-03 | 0.962 | 0.896 (0.894-0.897) | 0.900 (0.898-0.901) | 0.899 (0.899-0.900) |
| Toro3 | 4.484e-02 | 0.955 | **0.888** (0.866-0.901) | 0.911 (0.907-0.916) | 0.911 (0.907-0.916) |
| Toro4 | 4.445e-02 | 0.953 | 0.878 (0.869-0.892) | 0.893 (0.881-0.906) | 0.893 (0.881-0.907) |
| Toro5 | 1.644e-01 | 1.007 | 0.759 (0.746-0.767) | 0.778 (0.764-0.791) | 0.779 (0.765-0.792) |
| MovingSod | 4.007e-03 | 0.967 | 0.891 (0.889-0.892) | 0.890 (0.889-0.892) | 0.892 (0.889-0.894) |
| RP0 | 4.630e+00 | 0.937 | 0.695 (0.673-0.713) | **0.663** (0.656-0.668) | 0.663 (0.656-0.668) |
| CollidingStreams | 2.659e-02 | 1.017 | 0.428 (0.422-0.433) | 0.428 (0.414-0.443) | 0.428 (0.414-0.443) |
| DoubleRare123 | 1.605e-02 | 0.998 | 0.998 (0.996-0.999) | 0.996 (0.996-0.997) | 0.995 (0.994-0.997) |
| TwoRare | 1.498e-02 | 1.004 | 1.022 (1.020-1.023) | 1.021 (1.021-1.022) | 1.021 (1.021-1.022) |
| Smooth_cfl0.95_N100 | 4.074e-03 | 1.020 | 1.017 (1.015-1.018) | **1.009** (1.006-1.011) | 1.010 (1.007-1.013) |
| Smooth_cfl0.95_N200 | 1.024e-03 | 1.057 | 1.002 (1.002-1.002) | 1.000 (1.000-1.001) | 1.001 (1.000-1.002) |
| Smooth_cfl0.95_N400 | 2.564e-04 | 1.126 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Smooth_cfl0.4_N100 | 5.560e-03 | 0.778 | 0.772 (0.771-0.774) | **0.728** (0.725-0.735) | 0.857 (0.848-0.873) |
| Smooth_cfl0.4_N200 | 1.367e-03 | 0.862 | 0.907 (0.906-0.908) | 0.910 (0.904-0.918) | 0.985 (0.968-1.004) |
| Smooth_cfl0.4_N400 | 3.397e-04 | 1.042 | 1.011 (1.009-1.012) | **1.001** (0.999-1.001) | 1.008 (1.004-1.011) |
| Contact_p1 | 3.890e-03 | 0.935 | 0.680 (0.677-0.682) | 0.678 (0.674-0.685) | 0.678 (0.674-0.685) |
| Contact_p1000 | 3.879e-03 | 0.937 | 0.682 (0.679-0.684) | 0.680 (0.676-0.686) | 0.680 (0.676-0.686) |
| Contact_p100000 | 3.878e-03 | 0.937 | 0.685 (0.682-0.687) | 0.683 (0.679-0.689) | 0.683 (0.679-0.689) |
| CollidingPulses | 2.164e-03 | 1.000 | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) | 1.000 (1.000-1.000) |
| Blast | 7.602e-02 | 0.983 | 0.977 (0.970-0.983) | 0.972 (0.971-0.974) | 0.971 (0.969-0.973) |

- **Against the gate alone one case is better for every seed: Toro3**, 0.888 (0.866-0.901) against 0.911
  (0.907-0.916). That is the value of round 5 and of the distilled networks (0.889, 0.890; `ROUND6.md`, section
  4.2), which the training of round 6 had lost. In the mean of the seeds Toro4 (0.878 against 0.893), Toro5
  (0.759 against 0.778) and Lax (0.896 against 0.900) are better as well, with ranges that overlap or nearly
  touch.
- **Four cases are worse for every seed**:
  - RP0, 0.695 (0.673-0.713) against 0.663 (0.656-0.668);
  - the smooth test at cfl 0.4 with N = 100, 0.772 (0.771-0.774) against 0.728 (0.725-0.735), and with N = 400,
    1.011 (1.009-1.012) against 1.001 (0.999-1.001);
  - the smooth test at cfl 0.95 with N = 100, 1.017 (1.015-1.018) against 1.009 (1.006-1.011). Its two
    wavelengths are 50 and 25 cells: this is the loss of section 7.5.
- **Against round 6** every seed is better on Toro3 and on the smooth test at cfl 0.4 with N = 100 and 200
  (0.772 against 0.857, 0.907 against 0.985), and worse on RP0.
- Sod (1.010) and TwoRare (1.022) are worse than S2MAX as before. The blast is at 0.977 (0.970-0.983), with the
  gate alone at 0.972 (0.971-0.974).

### 7.3 Other resolutions and time steps

The 10 Riemann problems at N = 100, 200, 800 (cfl of the case) and at cfl 0.2, 0.8 (N = 400): round 7, mean of the
three seeds; the round-6 networks with the window gate in brackets.

| case | N = 100 | N = 200 | suite (N = 400) | N = 800 | cfl 0.2 | cfl 0.8 |
|---|---|---|---|---|---|---|
| Sod | 1.033 (1.031) | 1.033 (1.031) | 1.010 (1.008) | 1.024 (1.020) | 0.985 (0.981) | 1.013 (1.012) |
| Lax | 0.931 (0.937) | 0.915 (0.918) | 0.896 (0.900) | 0.873 (0.875) | 0.748 (0.770) | 0.973 (0.973) |
| Toro3 | 0.870 (0.872) | 0.905 (0.910) | 0.888 (0.911) | 0.912 (0.926) | 0.811 (0.831) | 0.961 (0.963) |
| Toro4 | 0.896 (0.885) | 0.926 (0.929) | 0.878 (0.893) | 0.908 (0.931) | 0.796 (0.824) | 0.962 (0.964) |
| Toro5 | 0.888 (0.889) | 0.843 (0.846) | 0.759 (0.778) | 0.823 (0.765) | 0.693 (0.704) | 0.885 (0.896) |
| MovingSod | 0.957 (0.963) | 0.951 (0.953) | 0.891 (0.890) | 0.887 (0.878) | 0.907 (0.890) | 0.966 (0.966) |
| RP0 | 0.714 (0.701) | 0.694 (0.674) | 0.695 (0.663) | 0.713 (0.670) | 0.726 (0.685) | 0.859 (0.861) |
| CollidingStreams | 0.488 (0.485) | 0.392 (0.397) | 0.428 (0.428) | 0.572 (0.572) | 0.304 (0.308) | 0.604 (0.601) |
| DoubleRare123 | 0.982 (0.981) | 0.999 (0.998) | 0.998 (0.996) | 0.997 (0.996) | 0.945 (0.942) | 1.003 (1.003) |
| TwoRare | 0.994 (0.993) | 1.012 (1.011) | 1.022 (1.021) | 1.019 (1.019) | 1.023 (1.022) | 1.004 (1.004) |
| **geometric mean (10)** | **0.858 (0.856)** | **0.840 (0.840)** | **0.824 (0.826)** | **0.861 (0.852)** | **0.759 (0.762)** | **0.914 (0.915)** |
| **without CollidingStreams (9)** | **0.914 (0.912)** | **0.914 (0.913)** | **0.887 (0.889)** | **0.901 (0.890)** | **0.841 (0.842)** | **0.957 (0.959)** |
| FRONT, geometric mean (10) | 0.979 | 0.979 | 0.979 | 0.978 | 0.975 | 0.990 |

- **Over the 50 sweep runs** round 7 is at 0.845 (0.842-0.847), the gate alone at 0.843 (0.842-0.846), round 6
  at 0.844 (0.842-0.846). **Over all 71 runs: 0.846 (0.844-0.849), 0.844 (0.843-0.847) and 0.847 (0.846-0.850).**
  Each network of round 7 is behind the round-6 network of the same seed under the same gate, by 0.001, 0.001
  and 0.004; against round 6 itself two seeds are 0.2 and 0.3 % better and one is 0.1 % worse.
- **No column separates the two sets**: the ranges of the geometric means of the 10 problems overlap in each.
  The largest difference of the means is at N = 800 (0.861 against 0.852; 0.850-0.867 against 0.851-0.853).
- **Over the 71 runs, every seed against every seed by more than 0.003**: round 7 is better in 4 (Toro3; Lax,
  Toro3 and Toro4 at cfl 0.2) and worse in 10: the four cases of section 7.2, RP0 at N = 100, 200 and 800 and at
  cfl 0.2 (0.714 against 0.701, 0.694 against 0.674, 0.713 against 0.670, 0.726 against 0.685; at cfl 0.8 it is
  level, 0.859 against 0.861), Toro5 at N = 800 (0.823 against 0.765) and MovingSod at cfl 0.2 (0.907 against
  0.890).
- **Training under the window moved the Riemann problems both ways** (means of the seeds). Toro3, Toro4 and
  Toro5 gain 1.7 to 2.6 % at N = 400, and with Lax 1.5 to 3.4 % at cfl 0.2. RP0 loses 1.9 to 6.4 % at the four
  resolutions and 6.0 % at cfl 0.2, Toro5 7.6 % at N = 800. RP0 is still far ahead of round 5 (0.903 at
  N = 400).
- **Sod is still worse than S2MAX** at every resolution (1.010-1.033) and better at cfl 0.2 (0.985); TwoRare is
  worse in five of its six runs (1.004-1.023) and better at N = 100 (0.994). The runs worse than S2MAX by more than
  2 % in the mean of the seeds, over the 71: Sod at N = 100, 200 and 800 (1.033, 1.033, 1.024), TwoRare (1.022) and
  TwoRare at cfl 0.2 (1.023). The worst single run is Sod at N = 100 and 200: 1.034.
- **Runs above S2MAX, of the 71** (by more than 0.3 %; the three seeds): round 7 13 / 12 / 13, the gate alone
  11 / 11 / 12, round 6 13 / 12 / 13, round 5 14 / 14 / 15. By more than 1 %: 11 / 9 / 11, 8 / 8 / 10, 8 / 9 / 11
  and 13 / 12 / 12. For every network of rounds 6 and 7 ten of these runs are Sod and TwoRare (five each: every
  run of the two but Sod at cfl 0.2 and TwoRare at N = 100, which are below S2MAX). The others are the smooth
  test and DoubleRare123. Round 7: the smooth test at cfl 0.95 with N = 100 and at cfl 0.4 with N = 400 for each
  network, DoubleRare123 at cfl 0.8 for r7d and r7ds2 (1.003, 1.004). The gate alone: the smooth test at cfl 0.95
  with N = 100 for each network, DoubleRare123 at cfl 0.8 for r6ds2 (1.004). Round 6 with its own gate: the
  smooth test at cfl 0.95 with N = 100 and at cfl 0.4 with N = 400 for each network and at cfl 0.4 with N = 200
  for r6d, DoubleRare123 at N = 200 for r6ds2 (1.003).

### 7.4 Small Courant numbers

All in the C++ at N = 200, relative to S2MAX, mean of the three seeds; round 6 in brackets (`ROUND6.md`, section
4.4).

**A contact in a uniform flow, crossing 20 cells:**

| cfl | 0.6 | 0.3 | 0.15 | 0.08 | 0.04 | 0.02 |
|---|---|---|---|---|---|---|
| density 1.000 / 0.125 | 0.851 (0.851) | 0.734 (0.731) | 0.716 (0.710) | 0.715 (0.708) | 0.719 (0.711) | 0.721 (0.713) |
| density 0.575 / 1.750 | 0.889 (0.891) | 0.741 (0.744) | 0.711 (0.710) | 0.714 (0.710) | 0.718 (0.714) | 0.721 (0.716) |
| density 1.000 / 0.800 | 0.899 (0.899) | 0.742 (0.747) | 0.711 (0.709) | 0.714 (0.711) | 0.719 (0.714) | 0.721 (0.716) |
| FRONT (all three) | 0.96-0.97 | 0.95-0.95 | 0.95-0.95 | 0.95-0.95 | 0.95-0.95 | 0.95-0.95 |

The contact gain of round 6 holds: every one of the 54 values is within 0.009 of round 6's, and the worst is
0.900. From cfl 0.08 down round 7 is the higher one for every seed and density, by 0.002 to 0.009.

**Nine selection problems at smaller cfl** (their own cfl is 0.4):

| cfl | 0.4 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|
| tube_p10 | 0.989 (0.993) | 0.946 (0.952) | 0.922 (0.944) | 0.862 (0.868) |
| tube_p100 | 0.944 (0.949) | 0.898 (0.909) | 0.856 (0.866) | 0.791 (0.800) |
| tube_p1e4 | 0.940 (0.937) | 0.876 (0.883) | 0.853 (0.858) | 0.818 (0.819) |
| general | 0.954 (0.957) | 0.918 (0.933) | 0.879 (0.891) | 0.815 (0.827) |
| collide | 0.931 (0.928) | 0.892 (0.892) | 0.799 (0.798) | 0.731 (0.732) |
| collide_strong | 0.792 (0.799) | 0.757 (0.768) | 0.720 (0.724) | 0.693 (0.696) |
| contact_moving | 0.702 (0.708) | 0.640 (0.649) | 0.712 (0.697) | 0.746 (0.727) |
| stagnation | 0.572 (0.571) | 0.386 (0.384) | 0.292 (0.290) | 0.221 (0.221) |
| stagnation_strong | 0.666 (0.661) | 0.569 (0.570) | 0.503 (0.507) | 0.463 (0.469) |

The shock tubes and the general problem are better at the smaller time steps, for every seed against every
seed of round 6 by more than 0.003 at five places (`tube_p10` at cfl 0.1, `tube_p100` at cfl 0.1 and 0.05,
`general` at cfl 0.2 and 0.1). The moving contact is worse in the same sense at cfl 0.1 and 0.05 (0.712 against
0.697, 0.746 against 0.727). Elsewhere the means of the two rounds differ by at most 0.012.

**The blast** (N = 800): 0.977 (0.970-0.983); the level alone 1.037 (1.037-1.038), the `s2` channel alone 0.949
(0.945-0.953). Round 6: 0.971, 1.037 and 0.948.

### 7.5 Resolved waves

The entropy wave of `ROUND4.md`, section 4.5 (`rho = 1 + 0.3 cos(2 pi k x)` over one period at N = 200): round 7,
mean of the three seeds; the round-6 networks with the window gate in brackets (section 5.1).

| cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `eps = 1`, cfl 0.9 | 1.000 (1.000) | 1.000 (1.000) | 1.007 (1.001) | 1.019 (1.003) | 1.027 (0.990) | 0.989 (0.949) | 0.760 (0.797) | 0.617 (0.677) | 0.850 (0.878) |
| `eps = 1`, cfl 0.5 | 1.000 (1.000) | 0.999 (0.999) | 0.908 (0.916) | 0.844 (0.835) | 0.735 (0.693) | 0.628 (0.572) | 0.348 (0.410) | 0.250 (0.376) | 0.890 (0.884) |
| `eps = 1`, cfl 0.1 | 1.000 (1.000) | 0.990 (0.997) | 0.655 (0.761) | 0.434 (0.589) | 0.235 (0.345) | 0.226 (0.177) | 0.170 (0.134) | 0.081 (0.165) | 0.634 (0.868) |
| Mach 0.05, cfl 0.9 | 1.000 (1.000) | 0.999 (0.999) | 0.917 (0.929) | 0.851 (0.866) | 0.717 (0.739) | 0.585 (0.620) | 0.399 (0.507) | 0.434 (0.510) | 0.736 (0.777) |
| Mach 0.05, cfl 0.5 | 1.000 (1.000) | 0.997 (0.998) | 0.753 (0.836) | 0.627 (0.720) | 0.511 (0.552) | 0.441 (0.429) | 0.223 (0.323) | 0.192 (0.339) | 0.859 (0.853) |

- **Over the 45 cells round 7 is at 0.611** (0.614 / 0.609 / 0.612), **the gate alone at 0.663** (0.673 / 0.657 /
  0.660), round 6 at 0.674, round 5 at 0.647 (0.650 / 0.656 / 0.636); FRONT 0.831. Every row is better than with
  the gate alone in its mean over the nine columns: 0.907 against 0.914, 0.670 against 0.702, 0.370 against
  0.432, 0.702 against 0.749, 0.540 against 0.619.
- **The failing cell is at 0.986 / 0.992 / 0.991.** Next to it, 66.7 cells per wavelength at cfl 0.1 is at
  0.635-0.666 (the gate alone: 0.747-0.776; round 6: 1.041-1.121) and 50 cells at 0.423-0.442 (0.581-0.600;
  0.732-0.815).
- **Against the gate alone every seed is better than every seed by more than 0.003 in 22 cells and worse in
  8.** The mean of the seeds is better in 26, worse in 12 and equal (to 0.0005) in 7.
- **The shortest modes, which round 6 had lost, are ahead of round 5.** Over the 10 cells at 12.5 and 8 cells
  per wavelength: 0.447 (0.453 / 0.443 / 0.444), with the gate alone 0.564 as in round 6, round 5 0.493 (0.501 /
  0.514 / 0.465). Both gates are open there; this part comes with the training.
- **Three cells are above S2MAX, all at cfl 0.9 and `eps = 1`: 1.007, 1.019 and 1.027** at 66.7, 50 and 33.3
  cells per wavelength (1.007 for each seed; 1.017-1.020; 1.022-1.030), where the gate alone has 1.001, 1.003 and
  0.990. At 25 cells round 7 is at 0.989 (0.949). Between the columns: 1.030 / 1.030 / 1.024 at 40 cells and
  1.017 / 1.021 / 1.013 at 28.6 (the gate alone: 0.996 / 1.003 / 1.008 and 0.960 / 0.974 / 0.981); at 20 cells
  0.88 (0.87-0.88). **The largest value found is 1.030.**
- **That loss is in the `s2` channel, and the gate holds.** With the level alone each network is at 1.000 at 66.7,
  50, 40, 33.3 and 25 cells per wavelength; with `s2` alone it has the values of the full network (1.007;
  1.017-1.020; 1.024-1.030; 1.022-1.030; 0.986-0.990). At the last full step (the last step of a run is cut to end
  at the final time; these runs end one step earlier) the mean of `x8` over the faces is 0.120-0.126, 0.205-0.213
  and 0.323-0.332 at 66.7, 50 and 33.3 cells (the pure mode: 0.118, 0.201, 0.318), so the gate has not opened
  itself; `s2 / (1 - x0^2)` is raised by 0.041-0.043, 0.073-0.075 and 0.119-0.121 on average, where r6ds2 under the
  same gate raises it by 0.033, 0.058 and 0.098. A larger constant `s2` costs at this time step as well: FRONT is
  at 1.097, 1.071 and 1.005 in the three cells. *Round 8: this is the effect of the five startup steps on runs
  to T = 1. At T = 4 and 16, and at T = 1 with the dose from the first step, the same networks are below S2MAX
  in these cells (the note at the top); with the dose from the first step FRONT is at 0.66 and 0.61 at 50 and
  33.3 cells per wavelength (T = 4).*
- **At cfl 0.5 the cells at 33 and 25 cells per wavelength are worse than in rounds 5 and 6** (`eps = 1`):
  0.735 and 0.628, where the gate alone has 0.693 and 0.572, round 6 0.648 and 0.548, round 5 0.676 and 0.569
  (every seed against every seed in each case). At cfl 0.1 the cells at 25 and 16.7 cells per wavelength are
  worse than with the gate alone (0.226 against 0.177, 0.170 against 0.134).
- **Behind FRONT for every seed in 9 cells**: cfl 0.9 at 33 and 25 cells (1.027 against 1.005, 0.989 against
  0.935); cfl 0.5 at 50 and 33 cells (0.844 against 0.834, 0.735 against 0.716); cfl 0.1 at 200, 100 and 66.7
  cells (1.000, 0.990, 0.655 against 0.782, 0.656, 0.628); Mach 0.05, cfl 0.5 at 100 and 66.7 cells (0.997, 0.753
  against 0.828, 0.700). Ahead of FRONT for every seed in 35.

Between the columns at cfl 0.1 (`eps = 1`; the scan of sections 1.2 and 5.1):

| cells per wavelength | 100 | 100 | 86.7 | 85 | 75 | 73.3 | 68 | 66.7 | 65 | 60 | 55 | 52 | 50 | 44 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r7d | 0.986 | 0.983 | 0.861 | 0.832 | 0.741 | 0.716 | 0.646 | 0.635 | 0.613 | 0.545 | 0.482 | 0.440 | 0.423 | 0.342 |
| r7ds1 | 0.992 | 0.990 | 0.873 | 0.854 | 0.760 | 0.739 | 0.678 | 0.666 | 0.641 | 0.573 | 0.506 | 0.460 | 0.438 | 0.349 |
| r7ds2 | 0.991 | 0.990 | 0.863 | 0.843 | 0.749 | 0.731 | 0.664 | 0.665 | 0.635 | 0.569 | 0.511 | 0.463 | 0.442 | 0.352 |
| FRONT | 0.656 | 0.637 | 0.633 | 0.625 | 0.622 | 0.629 | 0.617 | 0.628 | 0.621 | 0.616 | 0.619 | 0.616 | 0.619 | 0.616 |

| the three networks at cfl 0.1 | T = 1 | T = 2 | T = 4 |
|---|---|---|---|
| 100 cells per wavelength | 0.986 / 0.992 / 0.991 | 0.981 / 0.988 / 0.988 | 0.974 / 0.986 / 0.986 |
| 66.7 cells | 0.635 / 0.666 / 0.665 | 0.630 / 0.661 / 0.647 | 0.622 / 0.654 / 0.633 |
| 50 cells | 0.423 / 0.438 / 0.442 | 0.394 / 0.416 / 0.419 | 0.389 / 0.413 / 0.411 |

- **No point of the scan is above S2MAX**: 0.98-0.99 at 100 cells per wavelength, 0.86-0.87 at 87, 0.74-0.76 at
  75, 0.54-0.57 at 60, 0.34-0.35 at 44; every point is below the gate alone (section 5.1), and from 60 cells down
  below FRONT. Above 100.5 cells per wavelength the networks are S2MAX (1.0000 at the six points from 110 to
  200).
- **The values hold in time**: from T = 1 to T = 4 they fall by 0.005 to 0.034.
- **The window holds for the retrained networks up to T = 4.** At the last step of the runs to T = 1, 2 and 4
  the mean of `x8` over the faces is 0.003-0.006 at 100 cells per wavelength (the pure mode: 0.0015), 0.115-0.124
  at 66.7 (0.118) and 0.200-0.212 at 50 (0.201). Single faces are further off: up to 0.06, 0.25 and 0.33. At 66.7
  cells there is a slow drift, with the error ratio falling: the mean of `x8` goes from 0.116 at T = 1 to
  0.122-0.124 at T = 4 and its largest value from 0.16-0.18 to 0.19-0.25. Longer runs were not made.

**The networks of round 7 with the gate of round 4** (the keys of round 6; cfl 0.1, `eps = 1`, T = 1):

| cells per wavelength | 100 | 66.7 | 50 |
|---|---|---|---|
| r7d / r7ds1 / r7ds2, gate of round 4 | 1.776 / 1.750 / 1.756 | 1.218 / 1.198 / 1.194 | 0.839 / 0.822 / 0.815 |
| the same networks, window gate | 0.986 / 0.992 / 0.991 | 0.635 / 0.666 / 0.665 | 0.423 / 0.438 / 0.442 |

The loop is in the gate, whatever the network: with the gate of round 4 the networks trained under the window
fail in the same cell, further than those trained with it (1.75-1.78 against 1.47-1.51).

### 7.6 The front inputs and the two channels

The networks of round 7 with `x10` and `x11` set to zero at every face, and with one output channel at a time (as
`ROUND6.md`, sections 5.1 and 5.2; C++, the three seeds):

- **The contact gain is carried by the two inputs, as in round 6.** Without them the selection problems are at
  0.8887 / 0.8887 / 0.8885 (the full networks: 0.8527 / 0.8540 / 0.8523; round 6 without them: 0.8922 / 0.8903 /
  0.8922) and the three contacts at 0.88-0.90 (0.69-0.75).
- **RP0's loss against round 6 is in the `s2` channel, and it is there without the two inputs.** With the level
  alone RP0 is at 1.000 in both rounds; with `s2` alone it has the value of the full network (0.713 / 0.673 /
  0.701; round 6: 0.668 / 0.656 / 0.667). With `x10 = x11 = 0` it is at 0.932 / 0.908 / 0.930, where the round-6
  networks have 0.906 / 0.871 / 0.903.
- TwoRare's loss against S2MAX is in the `s2` channel as well (1.020-1.023 with `s2` alone, 0.999-1.000 with the
  level alone), in both rounds; Sod has a part in each channel (1.004-1.005 with the level alone, 1.002-1.006 with
  `s2` alone, 1.008-1.012 together).

### 7.7 The run from random weights

r7c at its selected checkpoint, with r6c in brackets (`ROUND6.md`, section 4; r6c with the gate of round 4). One
run each.

- **Suite 0.858 (0.860)**: Riemann 0.837 (0.830), smooth 0.946 (0.976), contacts 0.694 (0.685), pulses and blast
  0.991 (0.987). Better than S2MAX on 14 of the 21 cases (15), better than FRONT on 16 (15). Over the 71 runs
  0.8605 (0.8564). It is behind every seed of the fine-tunes on the suite (0.846-0.853) and on the 71 runs
  (0.844-0.849); in round 6, r6c was inside the range of the seeds on the suite and behind them on the 71 runs.
- **The smooth test gains what the window gives** (0.774 against 0.861 at cfl 0.4, N = 100), **and RP0 loses**:
  0.757 (0.697). Sod is at 1.025 (1.021) and TwoRare at 1.026 (1.024). Runs above S2MAX by more than 0.3 %: 14
  of the 71 (12); by more than 1 %: 10 (11).
- **Resolved waves: 0.615 over the 45 cells of the resolution table (0.665)**; the failing cell is at 0.979
  (1.509), at 0.969 at T = 2 and at 0.931 at T = 4. Three cells are above S2MAX, at cfl 0.9 and `eps = 1`: 1.004,
  1.007 and 1.007 at 66.7, 50 and 33.3 cells per wavelength (the fine-tunes: 1.007, 1.019, 1.027). The modes of
  12.5 and 8 cells per wavelength are at 0.456 (0.566). No point of the scan between the columns at cfl 0.1 is
  above S2MAX.
- **Without the front inputs** the selection problems are at 0.8884 (full: 0.8539) and RP0 at 0.947 (0.757); with
  `x11` set to zero RP0 is at 1.233. As for the fine-tunes (section 7.6), the contact gain is in the two inputs.

## 8. What was not done, and what the numbers are not

- **Training under the window did not improve the suite.** 0.849 against 0.847 for the round-6 networks under
  the same gate, 0.846 against 0.844 over the 71 runs: what round 7 gains on the suite over round 6 (0.857) is
  the gate's. What the training adds is on the validation pools, on the selection set (0.1 to 0.2 %) and on
  single modes (section 7.5).
- **It added losses.** Resolved waves of 29 to 67 cells per wavelength at cfl 0.9 are 1 to 3 % above S2MAX, and
  the modes of 33 and 25 cells at cfl 0.5 are behind rounds 5 and 6; the smooth test at N = 100, RP0, Toro5 at
  N = 800 and MovingSod at cfl 0.2 are behind the gate alone (sections 7.2, 7.3 and 7.5). Of the cause this much
  is measured: the loss at cfl 0.9 is in the `s2` channel with the gate at the profile's own value, and RP0's is
  in the `s2` channel and is there without the front inputs. Why the training raises `s2` there was not examined.
  On the periodic pools the mean improves in 9 of the 10 ranges of the Courant number while the number of
  problems above S2MAX grows (section 6.3). *Round 8: the waves at cfl 0.9 are above S2MAX at T = 1 because of
  the five startup steps; the raised `s2` is a gain there (the note at the top).*
- **The window was chosen on the round-6 networks, with one network's suite in hand.** The candidates of section
  3 were run on r6ds2 over the resolution table (section 3.1 shows its row at cfl 0.1) and to T = 4, the windows
  also on the two other networks at cfl 0.1, and four of them on the suite of r6ds2 (section 3.2). The mean with
  W = 8 was chosen on those runs: the resolution table and the smooth test at cfl 0.4 are not tests of the
  choice. Run after it was fixed: the suite and the sweeps of the two other networks, the validation pools, and
  everything on the retrained networks.
- **No candidate was retrained.** The dead zone, the powers and the other windows were run on networks trained
  with the gate of round 4. A network trained under a dead zone could behave differently; none was trained.
- **The window's bound is not a proof that no loop is left.** The gate cannot change by more than 0.147 per
  face (0.25 where a boundary cuts the window). On the waves run the mean of `x8` stays within 0.011 of the
  profile's own value at cfl 0.1 (to T = 4) and within 0.014 at cfl 0.9 (T = 1; section 7.5). At 66.7 cells per
  wavelength the retrained networks show a slow drift (section 7.5), and nothing longer than T = 4 was run.
- **Why the loop closes at small time steps was not measured.** Round 4's reading, that the corner damps
  grid-scale perturbations slowly there, fits section 2.4; the damping itself was not measured.
- **Above 100.5 cells per wavelength the gate is closed and the networks are S2MAX**, at every time step, also
  where a larger `s2` would gain: at 200 cells per wavelength and cfl 0.1 FRONT is at 0.78. That is the gate's
  design (`ROUND4.md`), not changed here; section 9 has a scan of constant controls.
- **The three seeds are not three independent trainings**, as in round 6: each starts from the distilled network
  of its seed and uses the pools of the round-6 run of that seed. The comparisons with round 6 are seed by seed
  for that reason.
- **From random weights there is one run, one seed** (r7c). It differs from r6c in the gate alone and reaches the
  same level on the suite (0.858 against 0.860); it does not say how far such runs scatter.
- **The round-6 networks under the window gate are at checkpoints selected with the gate of round 4.** Another
  checkpoint of those runs could score differently under the window; that was not looked at.
- **Sod and TwoRare are still worse than S2MAX** in 10 of their 12 runs (Sod 1.010-1.033, and 0.985 at cfl 0.2;
  TwoRare 1.004-1.023, and 0.994 at N = 100), TwoRare in the `s2` channel. On the validation pools the general
  problems and expansions are at 1.02 at N = 200 and the collisions near stagnation at 1.03-1.04 at N = 100
  (section 6.3), as in round 6.
- **The pressure-feature derivative is still not regularised.**
- **The suite is not a held-out test of the design of rounds 4 to 7** (`ROUND4.md`, section 6). In round 7 the
  window was chosen with the suite of one network in hand (above); the checkpoints were chosen on the selection
  set (twin).
- **Which code ran.** r7d, r7ds1, r7ds2 and r7c were trained with the code of commit bcfae64 (the fingerprint of the
  training code that each run records is that commit's) and evaluated with the binary of the same source; so
  were the round-6 networks under the window gate. The candidates of section 3 that are not in the repository
  were run with an experimental build of that source.
- **One dimension, the first-order host.**

## 9. Assessment and next steps

**What round 7 settled**
1. **The failure since round 4 is a loop through single faces of the gate.** It covers a band of resolutions at
   cfl 0.1 (65 to 100 cells per wavelength) and it lasts. Where it starts (the extrema of the wave, where the
   divisor of `x8` is small) and what it does (a dose pattern locked to the wave; the harmonics 3k and 5k) are
   measured (sections 1 and 2).
2. **Reshaping the gate at the face does not cut the loop; a window does.** A dead zone, round 4's proposal,
   moves the failure to where the gate starts. The mean of `x8` over 17 faces holds the gate at the profile's own
   value to T = 4 for the round-6 networks, and for the retrained ones within 0.011 of it at cfl 0.1 (to T = 4)
   and within 0.014 at cfl 0.9 (T = 1) (sections 3, 5.1 and 7.5).
3. **The window gate is worth 1.1 to 1.3 % on the suite and 5.5 to 6.3 % on the periodic validation pools without
   any retraining**, and it takes nothing measurable from the Riemann problems and the contacts. The loop had cost
   well beyond the one cell of the table: on Fourier data, on pulses and on the smooth test at cfl 0.4.
4. **Training under the window improves what its objective measures, and not the suite.** The selection set by
   0.1 to 0.2 %, the periodic pools by 1 to 2 %, single modes at small time steps and the shortest modes (0.611
   against 0.663 over the resolution table). The suite and the 71 runs are level with the gate alone, and
   resolved waves at cfl 0.9 (*at T = 1 only: the note at the top*), RP0 and the smooth test at N = 100 are
   worse.
5. **The loop is in the gate, whatever the network**: with the gate of round 4 the retrained networks fail in the
   same cell, further (1.75-1.78).

**Open after round 7**
- **The losses that come with training**: resolved waves at cfl 0.9 (1 to 3 %, the `s2` channel; *round 8: an
  effect of the startup steps, the note at the top*), 33 and 25 cells per wavelength at cfl 0.5, RP0, Toro5 at
  N = 800, the smooth test at N = 100. In rounds 6 and 7 training improved the mean of its objective and put
  single problems above S2MAX.
- **Sod and TwoRare**, 1 to 3 % worse than S2MAX since round 4 (in 10 of their 12 runs); expansions and
  collisions near stagnation above 1 on the validation pools.
- **On resolved waves the networks are behind the best constant control, most where the gate closes.** A scan
  made after the runs of this round: constant controls `dose=lw s2f=v` (`s2 = v (1 - x0^2)`, the level raised to
  the least the exact set allows; v = 0.5, 0.6, 0.7, then 0.75 to 1.1 in steps of 0.05, then 1.2, 1.3, 1.45) on
  the cells of the resolution table at `eps = 1`, the best v of each cell and its error against the three
  networks' mean:

  | cells per wavelength | 200 | 100 | 66.7 | 50 | 33.3 | 25 | 16.7 | 12.5 | 8 |
  |---|---|---|---|---|---|---|---|---|---|
  | cfl 0.1: best v | 0.85 | 0.90 | 0.95 | 0.95 | 1.00 | 1.00 | 1.05 | 1.05 | 1.10 |
  | its error ratio | 0.782 | 0.559 | 0.413 | 0.337 | 0.224 | 0.161 | 0.130 | 0.062 | 0.644 |
  | round 7 | 1.000 | 0.990 | 0.655 | 0.434 | 0.235 | 0.226 | 0.170 | 0.081 | 0.634 |
  | cfl 0.5: best v | 0.75 | 0.80 | 0.80 | 0.85 | 0.90 | 0.90 | 0.95 | 1.00 | 1.20 |
  | its error ratio | 1.000 | 0.974 | 0.910 | 0.834 | 0.695 | 0.573 | 0.390 | 0.265 | 0.770 |
  | round 7 | 1.000 | 0.999 | 0.908 | 0.844 | 0.735 | 0.628 | 0.348 | 0.250 | 0.890 |
  | cfl 0.9: best v | 0.75 | 0.75 | 0.75 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 |
  | its error ratio | 1.000 | 1.000 | 1.000 | 1.000 | 0.973 | 0.935 | 0.790 | 0.629 | 0.806 |
  | round 7 | 1.000 | 1.000 | 1.007 | 1.019 | 1.027 | 0.989 | 0.760 | 0.617 | 0.850 |

  The best constant is chosen per cell, with the wavelength known: a yardstick, not a control. It is ahead of the
  networks' mean by more than 0.003 in 18 of the 27 cells and behind in 5 (16.7 and 12.5 cells per wavelength at
  cfl 0.5 and 0.9, 8 cells at cfl 0.1). The best v falls with the Courant number (except at 8 cells per wavelength)
  and with the resolution, down to the corner (0.75): beyond the corner the exact set asks for a level above
  `x0^2`, a second-order diffusion that costs most on long waves and at large time steps. At cfl 0.1 the best
  constant is at 0.782, 0.559 and 0.413 at 200, 100 and 66.7 cells per wavelength, where the gate holds the
  networks at 1.000, 0.990 and 0.655: **above 100 cells per wavelength the networks are S2MAX by construction, and
  S2MAX is not the best there at small time steps.** At cfl 0.9 the best constant is the corner down to 50 cells
  per wavelength, where the networks raise `s2`. At 50 cells per wavelength the networks' `s2 / (1 - x0^2)` falls
  with the Courant number (0.894-0.900 at cfl 0.1, 0.855-0.858 at cfl 0.5, 0.823-0.825 at cfl 0.9; last full step),
  in the direction of the best constant (0.95, 0.85, 0.75) and short of it at both ends. *Round 8: the rows at cfl
  0.9, and those at cfl 0.5 on the longest waves, carry the five startup steps; with the dose from the first step
  the best constant at cfl 0.9 is 0.80 to 0.90 (the note at the top).*
- **From round 6**: Toro4 is at 0.878 (round 6: 0.893; round 5: 0.854); a box on a Fourier background at N = 100
  is behind round 5 (0.928 against 0.917); more seeds from random weights; the pressure-feature derivative.
  Closed in this round: single modes of 12.5 cells per wavelength and below (0.447; round 5: 0.493) and a pulse on
  a Fourier background (0.703 at N = 200; round 5: 0.763).
- **One dimension, the first-order host.** The second-order host and two dimensions (`README.md`) are not
  started.

**Next steps**
- **What the closed gate falls back to.** The gate returns the operator to the corner where the profile is
  resolved. The scan above says what a resolved wave asks for instead: an `s2` that depends on the Courant
  number and on the resolution and reaches the corner only at large time steps or on long waves. Proposed for
  round 8: that control of a single mode, from the exact symbol, as the value under the closed gate, with the
  network's output on top where the gate opens. Two things are open: `x8` is zero from 100.5 cells per
  wavelength up, so the resolution has to be measured over a wider range without bringing back the loop of
  section 2; and in this scan a v above 0.75 loses to the corner on the longest wave at cfl 0.3 and above
  (v = 0.8 at 200 cells per wavelength: 1.003 to 1.068), so the fallback has to return to the corner there.
  *Round 8: with the dose from the first step v = 0.8 is ahead of the corner at 200 cells per wavelength at
  every time step run (0.80, 0.83 and 0.88 at cfl 0.1, 0.5 and 0.9); the corner is the limit of long waves.*
- **A term against harm, in the objective and in the selection.** The objective is the mean of the per-problem
  loss ratios and the selection score a geometric mean of ratios: a gain on one problem pays for a loss on
  another. A hinge on the ratio above 1 in the loss, `r + lambda max(0, r - 1)`, its counterpart in the
  selection score, and the number of runs above S2MAX reported next to the means. The test is whether the losses
  that came with this round's training go away without giving back its gains.
- **Which networks to use until then.** Both sets are in `learned/weights/`. The round-6 networks with
  `gate8win=8`: the suite at 0.847, the fewest runs above S2MAX, at most 0.8 % above S2MAX on resolved waves at
  cfl 0.9. The networks of round 7: level on the suite, better on periodic problems at small time steps and on
  the shortest modes.

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 7 [--seed 1|2] \
        --init-from learned/weights/round6/r6dist_s0.txt --lr 1e-3 --out build/train/r7d --iters 300 --val-every 50 \
        --sel-N 200 --sel-alt --save-ckpts                         # r7d; r7ds1 and r7ds2 from r6dist_s1, r6dist_s2
    ... --round 7 --out build/train/r7c --iters 600 --val-every 50 --sel-N 200 --sel-alt --save-ckpts     # r7c
    python learned/evaluate.py <weights> --round 7 --label R7 --extra-N 100,200,800 --extra-cfl 0.2,0.8 \
        --out ... --md ...
    python learned/evaluate.py learned/weights/round6/r6d_it150.txt --round 7 ...     # section 5: the gate alone
    build/main_ldo1d wave 200 ldo dose=net weights=<weights> map4=1 gate8=0.4 gate8win=8 floornu=1 floorw=4 \
        floordu=1 ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1 fctrelax=0.25 fctratio=0.5 var=rho k=2 amp=0.3 \
        u0=1.0 T=1 cfl=0.1 out=<file>
                                  # the wave of section 1 (S2MAX: dose=lw s2=0.75 in place of the network's keys)

`evaluate.py --round 7` runs a network with the keys of round 4 and `gate8win=8`; `--round 6` runs it with the
gate of round 4. The starts of the three fine-tunes are the distilled networks of round 6
(`learned/weights/round6/r6dist_s0.txt`, `r6dist_s1.txt`, `r6dist_s2.txt`), and the networks of section 5 are
round 6's (`r6d_it150.txt`, `r6ds1_it250.txt`, `r6ds2_it250.txt` in the same directory).

The checkpoints, configurations and logs are in `learned/weights/round7/`:
- the selected checkpoints of the three seeds: r7d (it 250), r7ds1 (it 300), r7ds2 (it 250);
- r7c at its selected checkpoint (it 450).

The tables of sections 1 to 3, 5.1, 5.3 and 6.3 (by family and by Courant number), 7.4, 7.5 and 7.6 were made
with scripts that are not in the repository; they use `learned/twin.py`, `learned/train.py`, `learned/netio.py`
and the binary only. The candidates of section 3 other than `gate8lo` and `gate8win` were run with an
experimental build of the binary that is not in the repository either.
