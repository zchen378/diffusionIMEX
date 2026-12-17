# Learned dissipation operator (LDO) for all-Mach IMEX finite-volume schemes

A per-interface dissipation level, chosen by a small network, that can **add** dissipation where it is needed
(shocks, stagnation, post-shock noise) and **remove** it where it is not (smooth flow, contacts), while the
properties that matter are guaranteed by construction rather than by training:

| property | how it is guaranteed |
|---|---|
| conservation | the operator only changes the interface flux |
| fully discrete linear stability | the network output is mapped into the **exact** stable band of the host, coupled IMEX step included (`bands/`) |
| density bounds / positivity | Zalesak FCT: the part below the host's dissipation is limited by one factor per face |
| asymptotic preservation | the dissipation is scaled by material speeds and dx/dt only, never by c/sqrt(eps); the band does not depend on eps |
| energy conservation of the host | conservative energy update + converged pressure solve (host fix, see below) |

This directory is a research prototype that follows the review of the MEC paper
("Learning dissipation and dispersion: a modified-equation constraint for all-Mach IMEX finite-volume schemes").
It starts with the 1D first-order host, where everything can be checked exactly (rounds 1-8), then the 1D
second-order host (phase 3: the operator, its twin, their tests and three trained networks, `learned/PHASE3.md`),
before 2D and the multiphase TV-IMEX solver.

## The operator (first-order host)

At each face, with lambda = dt/dx and the host Rusanov speed s = max(|u_L|, |u_R|):

    F = 1/2 (f_L + f_R) - 1/2 s_eff (U_R - U_L),     mu = lambda * s_eff,     nu = lambda * s

* exact fully discrete stable band of the forward-Euler host: **mu in [nu^2, 1]**
  (mu = nu^2 is Lax-Wendroff, mu = nu the Rusanov host, mu = 1 Lax-Friedrichs);
  the linearised **coupled** IMEX step (implicit pressure included) has exactly the same band, proven for converged
  Picard at every Mach number and checked for 1, 3 or 4 lagged Picard iterations at M <= 1 (`bands/FIRST_ORDER.md`);
  at supersonic M a fixed number of lagged iterations is stable only below a Mach-dependent face Courant number
  (the Mach guard below);
* with the upstream default of **2 lagged Picard iterations** a thin sliver just below mu = 1 is unstable at
  near-sonic Mach numbers for nu > 0.77 (about 0.4% growth per step at nu = 0.9, mu = 1, M = 1).
  The operator then caps the upper edge at `mu_cap_picard2_1d(nu)` (0.994 for nu > 0.77) automatically.
  The host fix below uses 3 Picard iterations, stable on the whole band for M <= 1.5;
* **Mach guard** (round-1 review, `learned/SPEC.md` section 4.1): with the host fix (ce=1, 3 Picard iterations) the
  coupled step is stable on the whole (mu, s2) product set only for nu <= nu*(M): 1 up to M = 1.55, 0.862 at M = 2,
  0.746 at M = 10, 0.7425 as M -> inf (nu = 0.95 at M = 2 grows by 11% per step even at the host dose). `run()` limits
  dt so that nu <= nu_limit(M) at every face (1 up to M = 1.5, linear to 0.7 at M = 2, 0.7 beyond); this binds only
  where M > 1.5 and nu > 0.7, so no stored result changes. ce=1 with 2 Picard iterations is unstable even at subsonic
  M and is refused; the 2-Picard cap holds for M <= 1 only (opt-in guard `mguard=1` on the upstream path);
* the dose is a level `a in [-1, 1]` (a network outputs it through tanh):
  `a = -1 -> nu^2`, `a = 0 -> nu` (the host, reproduced bit for bit), `a = +1 -> 1` (or the Picard-2 cap),
  linear in between;
  at stagnation (nu = 0) the band is [0, 1], so dissipation can still be added there;
* where `a < 0` (less dissipation than the host) the difference is an anti-diffusive flux limited by Zalesak FCT on
  density, with the same factor applied to all components, so the effective level stays inside
  [mu_target, nu], i.e. inside the band.

Dose policies: `host` (a = 0), `lw` (a = -1, i.e. Lax-Wendroff + FCT), `lxf` (a = +1), `const` (any a), `ev`
(entropy viscosity of Guermond et al., mapped into the band), and `net` (round 1 of the learned dose, `learned/`):
a 8-32-32-2 network maps 8 dimensionless face features to the level a and a dispersion coefficient s2 inside the
product set [nu^2, mu_hi] x [-3, 3/4 (1 - nu^2)] of the exact joint set. The dispersion term -(1/6) s2 B2 is part of
the anti-diffusive flux, so the FCT limits it too, and the effective pair stays admissible (convex combination).
`s2=<value>` adds a constant dispersion coefficient to the other doses; `s2=0` (default) reproduces them bit for bit.

## Admissible sets (`bands/`)

Exact fully discrete (von Neumann) admissible sets for the dissipation and dispersion channels, with closed forms,
tables, figures and C++ headers. Two agents derived them and a third reviewed them independently; that review
re-derived every formula and brute-forced every region.

**First-order host** (`bands/FIRST_ORDER.md`, `bands_first_order.hpp`, namespace `ldo::bands1`; proven unless stated):

* 1D: |G|^2 - 1 = 4 S f(S), so the scheme is stable iff nu^2 <= mu <= 1.
  With the dispersion channel s2 (correction c s2 B2, c = -1/6) the joint set in (mu, s2) is convex.
  The full band [nu^2, 1] holds for every s2 in [-3, 3/4 (1 - nu^2)] (exact range slightly wider), so dissipation and
  dispersion can be chosen independently on this product set.
  MEC's dispersion-cancelling value s2 = 1 is feasible only for nu <= 0.7287.
* 2D: the exact set is K = {mu_x + mu_y <= 1, nu_x^2/mu_x + nu_y^2/mu_y <= 1}. Applying the 1D lower bound per
  direction (mu_d = nu_d^2) is unstable (up to 12% growth per step). `box_2d` returns a stable product box.
* Coupled IMEX step: the step is block triangular after a change of variables, so the explicit band is exact for the
  coupled step at every Mach number. This holds in 1D and 2D, with s2 != 0 and at stagnation.
  Power-boundedness of the non-normal step matrix is checked only numerically: transient growth is at most 4.67.
* Two lagged Picard iterations (`imex1.hpp` default): the unstable sliver above.
  It was confirmed on the unmodified host code (`bands/tests/production/check_production.py`).
  The caps are valid for s2 in [-2, 0] only. Near the ends of the s2 range the sliver is larger, so a
  dispersion channel needs 1, 3 or converged Picard iterations.

**Second-order hosts** (`bands/SECOND_ORDER.md`, generated `bands_second_order.hpp`, namespace `ldo::bands2`).
The tableaux are SSP2(3,3,2) and LSDIRK2, and the channels are:
- the multiplier m_h of the reconstructed-jump Rusanov dissipation (host 1);
- an added cell-jump diffusion number mu_l (host 0);
- the dispersion channel s2.

* Explicit subsystem (proven): both stability regions {|P| <= 1} are convex, so every admissible set is convex and a
  box is admissible iff its corners are. At mu_l = 0 the band is [m_lo(nu), r/(2 nu)] with r = 4.52 (SSP2(3,3,2)) or 2
  (LSDIRK2), e.g. [0.0288, 5.65] and [0.0809, 2.5] at nu = 0.4. The exact lower edge is 1024/729 times the long-wave
  estimate for small nu. s2 in [0, 6] never shrinks the region.
* Coupled step (numerical): the explicit region is **not** stable in the coupled step. There are four exceptions:
  - E1: SSP2(3,3,2) at M <~ 0.1, the upper edge drops to about 0.88 r/(2 nu);
  - E2: the lower edge rises at M ~ 0.3-1;
  - E3: the LSDIRK2 host itself (centred slopes) is unstable from nu* = 0.7573 on, first near M = 0.46,
    and at nu = 0.9 over M ~ 0.35-1;
  - E4: the explicit SSP2(3,3,2) box is unstable at stagnation.
  `Model::Coupled` boxes are coupled-safe (numerically verified for M in [1e-6, 1], s2 in [0, 1], both slope limits).
  They are valid up to nu = 1 (SSP2(3,3,2)) and nu = 0.77 (LSDIRK2).
  The code's one-step Fourier matrices match the linear model to 4e-9 (hosts) and 9e-8 (E1) after extrapolation to
  zero amplitude. E1 and E3 are reproduced on the unmodified host code.
* The multiphase TV-IMEX code runs LSDIRK2 at CFL 0.1 by default, far from E3.

Corrections from the independent review, all applied:
- the Picard-2 caps hold for s2 in [-2, 0] only;
- the LSDIRK2 host threshold is nu* = 0.7573, not 0.80;
- `box_2d` contains the host point only for |nu_x|/(1+nt) <= w_x <= 1 - |nu_y|/(1+nt), which includes the default
  w_x = 1/2;
- `box(LSDIRK2, ., nu_max)` returned invalid; fixed, and the box is now valid on [0, nu_max];
- the transient growth for M <= 1e-2 is 1.40, not 1.24.

Not analysed yet:
- the exact 2D joint set with s2 > 0 (only a sufficient condition);
- M > 1 for the second-order hosts and in 2D (the first-order 1D limits were measured in round 1, see the Mach guard);
- the second-order host in 2D;
- minmod's one-sided slopes;
- the multiphase code's dissipation on kinetic-energy jumps.

## Host fix

The upstream first-order host is not energy conservative: after the Picard loop it rebuilds
E = p/(gamma-1) + k(q) instead of applying the conservative energy update. The prototype adds, as options:

* `ce=1`: conservative energy update E = E* - dt/(2dx) [(h q)_{i+1} - (h q)_{i-1}] with the final momentum, p from the EOS;
* `jacobi=1 warm=1`: Jacobi-preconditioned, warm-started GMRES for the pressure system;
* `picard=3`: three Picard iterations.

All three are needed together. `ce=1` alone pushes the unconverged GMRES residual (RP0) or the Picard defect
(supersonic smooth flow at CFL 0.95 with heavy dissipation) into the pressure, which then hits its floor.
With the full fix, mass, momentum and energy are conserved to round-off on every periodic test,
and RP0 runs in about 5 s instead of about 60 s (all solves converge at the suite's CFL 0.4; at CFL 0.9-1 the GMRES of
RP0 and the p0 = 1e5 contact still hits its iteration cap with the default tolerance 1e-10 and restart 30).

## First results (1D, non-learned doses)

`experiments/results/suite_1d.md` (N = 400 unless stated, L1(rho), gain over the uncorrected upstream host).
`MEC` is the published learned correction on the same host; `LW-FCT` and `EV-FCT` are this operator with a = -1 and
with entropy viscosity, both with the host fix.

| test | MEC | host fix only | LW-FCT | EV-FCT |
|---|---|---|---|---|
| Sod / Lax | +25% / +42% | +2% / +3% | +37% / +48% | +34% / +46% |
| Toro 3 / 4 / 5 | +41% / +41% / +31% | +4% / +4% / +5% | +51% / +50% / +54% | +51% / +49% / +54% |
| moving Sod / blast (N=800) | +38% / +36% | +5% / +0% | +53% / +59% | +52% / +59% |
| RP0 (1e5:1 contact) | +65% | +0% | +69% | +69% |
| colliding streams (local Rusanov, no GLF) | -8% | +77% | +81% | +77% |
| double rarefactions (u = -+2 / -+1) | +16% / +8% | +7% / +7% | +29% / +25% | +29% / +24% |
| smooth, CFL 0.95, N = 100 / 400 | +97% / +99% | 0% | +76% / +93% | same as LW |
| smooth, CFL 0.4, N = 100 / 400 | +75% / +79% | 0% | +87% / +97% | same as LW |
| contact, p0 = 1 / 1e5 | +70% / +64% | 0% | +67% / +67% | +67% / +67% |
| colliding pulses (acoustic control) | +1% | 0% | +1% | +1% |

Observations:

* The provably safe classical baseline (Lax-Wendroff + FCT inside the exact band, with the host fix) beats the
  published learned correction on every test except the CFL-0.95 smooth test and the p0 = 1 contact.
  The learned operator therefore has to be measured against LW-FCT, not against the host.
* At CFL 0.4 LW-FCT is second order on the smooth test (orders 1.74, 1.85); MEC is first order there (0.93, 0.97),
  because its dose stays below the Lax-Wendroff corner.
* MEC's advantage at CFL 0.95 (about 9x smaller error than LW-FCT) comes from its dispersion channel;
  LW-FCT also clips smooth extrema (FCT) and terraces in long-time smooth transport.
  Round 8 (`learned/ROUND8.md`, section 1): about half of that factor was a rule of this operator. In the table
  above every method of it takes the host's dose in its first five steps, and MEC does not. With the operator's
  dose from the first step (`sdose=1`) LW-FCT has 5.1, 4.6 and 4.0 times MEC's error on this test (N = 100, 200,
  400) in place of 9.3, 9.1 and 8.0, the corner of the joint set (S2MAX) 1.33, 1.18 and 0.99 times and the
  one-step control (S2OPT) 0.75, 0.85 and 0.83 times.
* LW-FCT overshoots more at the strongest shocks (Toro 3/4/5: 5-6% of the density range against 0.1% for the host).
* The entropy-viscosity sensor adds almost nothing over LW-FCT in 1D: in smooth flow it selects Lax-Wendroff,
  and at shocks the FCT limiter already does the work.
* The host fix alone removes most of the colliding-streams error: it came from energy non-conservation
  on the stagnation plateau, not from dissipation.

## What the learned dose should do next

Start from LW-FCT (a = -1) rather than from the host, and learn the corrections the classical operator lacks,
each inside an exact admissible set:

1. a dispersion channel in smooth regions, inside the joint (mu, s2) set: for the first-order host the product set
   [nu^2, 1] x [-3, 3/4 (1 - nu^2)] (`bands1::band_1d`, `s2_full_min/max`), with 3 Picard iterations;
2. relaxing the FCT bounds at smooth extrema (to remove clipping and terracing);
3. adding dissipation (a > 0) at the strongest shocks to remove overshoots.

The network is trained through a differentiable twin of exactly this operator (`learned/twin.py`). Round 1 (items 1
and 3: the level a and the dispersion channel s2) is specified in `learned/SPEC.md` and implemented in both codes;
`learned/golden_test.py` checks that they agree: initial data bit for bit, every step from the C++ trajectory to
3.7e-16 (rho) and 2.6e-13 (q, E, p at the GMRES tolerance 1e-14), per-face dumps to 5.6e-15, the s2 term's Fourier
symbol to 1.2e-15, the one-step 3x3 Fourier matrices against the linear model, and the gradients against finite
differences. Item 2 (FCT bound relaxation at smooth extrema) is round 3's `fctrelax=<kappa>` (`learned/SPEC.md`,
section 13; off by default). Rounds 4 to 6 add network inputs (`x8` to `x11`) and a second output mapping
(`learned/SPEC.md`, sections 2 and 14-18), round 7 the gate on a window (section 19) and round 8 the dose from
the first step and the one-step control (section 20), all off by default: an 8-input network without the new keys
runs as in round 3, bit for bit.

**Round 1 result** (`learned/ROUND1.md`, reviewed independently):

* **Pipeline:** the training pipeline is correct. The gain comes from the dispersion channel, not from learning.
* **Non-learned control:** S2MAX is LW-FCT with s2 = 0.75 (1 - nu^2) at every face (`dose=lw s2=0.75`). Its
  geometric mean of L1(rho) / L1(LW-FCT) over the 21 suite cases is 0.735 (MEC: 1.053). It is better than LW-FCT on
  19 cases and better than MEC on 18.
* **Networks:** neither trained network is adopted.
  - R1 (trained from LW-FCT) ends near that constant corner on most faces and is 1.5% worse than it (suite
    geometric mean). On the M = 5.35 colliding streams, which are out of its training distribution, it is 35% worse
    than LW-FCT.
  - R2 (trained from the corner) learned to add dissipation behind strong shocks. It reduces the colliding-streams
    error by 17-60% relative to S2MAX at every tested N (100-1600, cfl 0.4) and CFL (0.2-0.9, N = 400). Elsewhere
    its gains depend on the CFL, and it is 10-19% worse than S2MAX on Toro5 at N >= 800.
* **Positivity:** the whole LW-FCT family, both networks included, hits the pressure floor on the colliding streams
  at cfl <= 0.3. The density-only FCT does not prevent it.
* **Round 2:** the plan (exact joint set beyond the corner, a positivity bound, harder and longer training
  problems, held-out selection) is at the end of `learned/ROUND1.md`; its results follow.

**Round 2 result** (`learned/ROUND2.md`, reviewed independently):

* **Pressure positivity:** the method of arXiv:2608.15837 (sections 3.4-3.5) with a conservative floor relaxation
  (`pos=1 prelax=1`, the round-2 host).
  - It conserves mass, momentum and energy exactly and clips nothing.
  - On 495 near-vacuum and strong-shock stress runs it has no hard failure and no runaway in cells with matter;
    the method alone has 29 hard failures.
  - LeBlanc L1(rho) is 4.3e-3, against 7.1e-3 for round 1.
* **Exact joint set:** the network's output mapping (`map2=1`) reaches beyond round 1's corner into the exact
  admissible set (s2 up to 1.45 (1 - nu^2), mu on the whole exact band). The best constant on it (`s2f=0.85`) gives
  0.968 of S2MAX.
* **Network:** chosen on problems disjoint from the suite.
  - Suite (21 cases): 0.927 of S2MAX and 0.681 of LW-FCT. Contacts gain 22 %, and Lax, MovingSod, Toro3 and Toro4
    4-8 %; CollidingStreams loses 8 % and smooth flow at N = 400 4-9 %.
  - On a different mix of problems (held out for earlier checkpoints of the same run) it equals S2MAX. On
    well-resolved smooth flow, the extra dissipation that its larger dispersion coefficient needs costs up to a factor
    2.
  - It is not adopted as a general replacement for S2MAX. Next: resolution-aware training, dissipation behind strong
    shocks, and the FCT relaxation at smooth extrema.

**Round 3 result** (`learned/ROUND3.md`, reviewed independently):

* **Diagnosis.** In round 2 the level channel had no gradient below the frontier, well-resolved smooth flow was rare
  in the data, and the objective did not reward dissipation behind strong shocks.
* **Network r3** (live level channel, single low modes and stagnation problems in the data):
  - suite 0.919 of S2MAX (round 2: 0.927);
  - smooth flow at N = 400, cfl 0.4: 0.926 (round 2: 1.090);
  - CollidingStreams 1.056 (round 2: 1.076).

  The level still sits on the frontier, and a warm start from round 1's R2 loses R2's shock dissipation within 50
  iterations.
* **Noise:** with three seeds per recipe, the round-3 recipe beats round 2's for every seed on the suite (0.911-0.919
  against 0.925-0.927 of S2MAX), on smooth flow and on CollidingStreams, and loses for every seed on the contacts.
  Seed-to-seed differences of single runs are up to 0.8 %.
* **FCT bounds relaxed at smooth extrema** (`fctrelax=0.25`, `learned/SPEC.md` section 13, off by default). The
  relaxation acts only where the curvature is smooth (MOOD-like ratio test).
  - S2MAX gains 2.9 % on the suite (8 % on smooth flow, 3.6 % on Toro3 and Toro4), with nothing measurable lost
    elsewhere.
  - Without the ratio test the relaxation is unstable behind shocks.
  - A network trained on the relaxed host (r3x) beats S2MAX on the smooth suite cases on average (0.954, against 1.024
    for r3). It still loses up to 4 % at cfl 0.95 and 4-18 % on the well-resolved waves at N = 200, and it keeps less
    of the contact gain. On the relaxed host r3 as trained (0.936 of S2MAX) is still the better network.

**Round 4 result** (`learned/ROUND4.md`):

* **Diagnosis.** The round-3 level could not act where the gas is at rest (no dissipation and no derivative up to
  its midpoint), the objective rewarded dissipation behind strong shocks below the noise (60-120 steps), and no
  feature measured the resolution.
* **Operator** (`learned/SPEC.md`, sections 2 and 13-16; off by default, earlier results unchanged):
  - a ninth input `x8`, the local wavelength of the density in octaves, and a gate that returns the dose to S2MAX
    where the profile is resolved (`gate8=0.4`);
  - the level as a floor on the dissipation (`map4=1`), in units of the velocity range within 4 faces
    (`floornu=1 floorw=4 floordu=1`): an artificial viscosity `MU4(a) (max u - min u) dx / 2` with a learned
    coefficient, independent of the time step, local, and zero on a contact in a uniform flow;
  - the relaxed FCT bounds (`fctrelax=0.25`) as part of the host.
* **Training:** a long-horizon bucket of collisions (360 steps), slow problems (cfl 0.02-0.3), clipping from the
  first iteration, 17 selection problems.
* **Network, three seeds** (C++, 21 suite cases, round-4 host, relative to S2MAX):
  - suite 0.910 (0.906-0.916); the round-3 networks on the same host 0.932 (0.929-0.936); FRONT 0.972;
  - the gain over round 3 is one case, CollidingStreams (0.37 against 1.05): on the other 20 cases round 4 is at
    0.951 and round 3 at 0.927;
  - better than round 3 for every seed on CollidingStreams, Toro5 (0.84 against 0.98) and smooth flow (0.982
    against 1.023); worse for every seed on the contacts (0.906 against 0.790), RP0, Toro3, Toro4, Sod (1.03) and
    the blast (1.02);
  - resolved waves: S2MAX to three digits at 200 cells per wavelength at every cfl tested (round 3: 1.06-1.62),
    with the largest failure at 100 cells per wavelength and cfl 0.1 (1.49-1.52), a feedback through the gate;
  - small time steps: a contact in a uniform flow at 0.84-0.94 from cfl 0.6 down to 0.02.
* **The contacts:** the loss is in the `s2` channel. A round-3 `s2` at the faces of isolated monotone density
  fronts in a uniform flow recovers the contact gain in a test on the twin; why training gave it up was not
  measured in round 4. Round 5 gives the network the indicator as a tenth input (`x9`, `learned/SPEC.md` section
  17; result below).
* **Not done:** the regularisation of the pressure-feature derivative. The suite and the selection problems were
  used in this round's design decisions, so neither is a held-out test of it (`learned/ROUND4.md`, section 6).

**Round 5 result** (`learned/ROUND5.md`):

* **Operator** (`learned/SPEC.md`, sections 2 and 17): a tenth network input `x9`, whether the density is
  monotone over the 17 faces around a face. The keys are round 4's.
* **Network, three seeds** (C++, 21 suite cases, round-4 host, relative to S2MAX):
  - suite 0.912 (0.907-0.914), round 4: 0.910 (0.906-0.916): on the suite round 5 is round 4;
  - better than round 4 for every seed on Toro5 (0.808 against 0.839) and on the blast (0.988 against 1.021),
    worse on CollidingStreams (0.419 against 0.374);
  - the selection set (twin) is better for every seed, by 1.0-1.4 % (0.888-0.889 against 0.898-0.902): `x9`
    feeds the level, at collisions and at stagnation;
  - the contacts did not move (0.913; round 3: 0.790).
* **Why the contacts did not move:** the round-3 gain is not a larger `s2` at the front but a grading of `s2`
  across it, `s2 / (1 - x0^2)` about 1.2 at the downwind foot and 0.9 at the upwind foot (the corner is 0.75),
  read off the one-sided smoothness inputs `x4` and `x5`. The round-4 and round-5 networks examined hold one
  value across the front, and no constant does better than 0.89. A rule of two terms,
  `0.6 (1 - x5) - 0.35 (1 - x4)` added to the network's `s2 / (1 - x0^2)` at isolated fronts, puts the three
  selection contacts at 0.72-0.75 on the twin (round 3: 0.81-0.83). A warm start from the round-3 network loses
  the round-3 contacts within 50 iterations, with `x9` as without it.
* **Not done:** the gate with a dead zone; the regularisation of the pressure-feature derivative.

**Round 6 result** (`learned/ROUND6.md`):

* **Operator** (`learned/SPEC.md`, sections 2 and 18): two more network inputs, `x10` and `x11`, the two terms of
  round 5's rule: how far the density is from smooth on the downwind and on the upwind side of a face
  (`1 - x5`, `1 - x4`), masked to isolated density fronts in a gas that moves at one speed. The keys are round 4's.
* **Network, three seeds** (C++, 21 suite cases, round-4 host, relative to S2MAX):
  - suite 0.857 (0.854-0.862), round 5: 0.912 (0.907-0.914): 5.6-6.5 % better seed by seed; over the suite and
    the N and cfl sweeps (71 runs) 0.847 against 0.885;
  - the contacts are at 0.680 (round 5: 0.913; round 3: 0.790), RP0 at 0.663 (0.903); ten cases are better than
    in round 5 and one is worse (Toro4, 0.893 against 0.854), every seed against every seed of round 5 by more
    than 0.003;
  - better than S2MAX on 15 of the 21 cases for every seed, better than FRONT on 16; Sod (1.008) and TwoRare
    (1.021) are still worse than S2MAX;
  - single modes are behind round 5 (0.674 against 0.647 over the 45 cells of the resolution table, three
    quarters of the loss at 12.5 cells per wavelength and below), and the failing cell at 100 cells per
    wavelength and cfl 0.1 is still there (1.47-1.51).
* **How the networks were made:** one network per seed was fitted by regression (`learned/distil_front.py`) to
  a round-5 network with the rule `0.6 x10 - 0.35 x11` added to its `s2 / (1 - x0^2)`, which gives 0.865 on the
  suite, and then trained for 300 iterations (the selected checkpoints are at iterations 150, 250 and 250). A run
  from random weights (one seed) reaches the contact gain by itself: the same selection score (0.8547), 0.860 on
  the suite. Without the two inputs round 5 did not.
* **What the inputs do:** with both set to zero the networks are round-5 networks. The moving and the low-Mach
  contact, RP0 and MovingSod need both; the slow contact, Lax, Toro5 and Sod have most of their gain with one.
  The gain is in the `s2` channel.
* **Not done:** the gate (round 7); the regularisation of the pressure-feature derivative.

**Round 7 result** (`learned/ROUND7.md`):

* **Diagnosis.** The failure at 100 cells per wavelength and cfl 0.1, there since round 4, is a loop through
  single faces of the gate: a grid-scale perturbation raises `x8` next to the extrema of a resolved wave, where
  its divisor is small; the gate opens there and passes more of the network's output. At cfl 0.1 it covers 65 to
  100 cells per wavelength (up to 1.51 times S2MAX's error), and it cost 5.5 to 6.3 % on the periodic validation
  pools. A dead zone (round 4's proposal) or a power of the gate moves the failure and does not remove it.
* **Operator** (`learned/SPEC.md`, section 19; off by default): `gate8win=8`, the gate reads the mean of `x8`
  over the faces within 8 faces. A single mode sees the gate of round 4; the guarantees are unchanged.
* **The gate alone** (the round-6 networks, not retrained; C++, 21 suite cases, round-4 host, relative to S2MAX):
  - the failing cell at 0.997 (1.47-1.51), no point between 44 and 100 cells per wavelength above S2MAX;
  - suite 0.847 (0.844-0.851) against 0.857, all of it in the smooth test at cfl 0.4; the Riemann problems, the
    contacts and the sweeps unchanged (71 runs: 0.844 against 0.847).
* **Networks trained with the window gate, three seeds:**
  - suite 0.849 (0.846-0.853), 71 runs 0.846: level with the gate alone, each seed behind the round-6 network of
    the same seed under the same gate by 0.002 to 0.005 on the suite;
  - resolved waves 0.611 over the 45 cells of the resolution table (the gate alone 0.663, round 6 0.674, round 5
    0.647), the periodic validation pools 1 to 2 % better than with the gate alone;
  - worse than the gate alone on RP0 (0.695 against 0.663) and on the smooth test at N = 100 (0.772 against 0.728
    at cfl 0.4), and 1 to 3 % above S2MAX on resolved waves of 29 to 67 cells per wavelength at cfl 0.9 in runs
    to T = 1. Round 8 found the cause of the last: the first five steps of every run take the host's dose, and
    at cfl 0.9 they carry most of S2MAX's error at T = 1. With the operator's dose from the first step the same
    networks are at 0.80-0.81, 0.67-0.68 and 0.53 of S2MAX's error at 66.7, 50 and 33.3 cells per wavelength
    (the note at the top of `learned/ROUND7.md`);
  - better than S2MAX on 15 of the 21 cases for every seed; Sod (1.010) and TwoRare (1.022) are still worse;
  - from random weights (one run): suite 0.858, the resolution table 0.615 (the same recipe in round 6: 0.860 and
    0.665).
* **Which networks to use:** both sets are in `learned/weights/`: the round-6 networks with `gate8win=8`, or
  the networks of round 7 (better on periodic problems at small time steps and on short modes, with the losses
  above).
* **Not done:** the closed gate returns the operator to the corner, and a scan of constant controls made after
  the round puts the best `s2` on resolved waves well beyond it at small time steps (cfl 0.1, 100 cells per
  wavelength: 0.559 of S2MAX's error, the networks 0.990). That control under the closed gate and a term against
  harm in the objective and the selection are proposed for round 8. The regularisation of the pressure-feature
  derivative.

**Round 8 result** (`learned/ROUND8.md`):

* **The startup steps.** Since round 1 every method of this operator took the host's dose (upwind) in its first
  five steps; the upstream host changes only its time step there, and MEC acts from the first step. On resolved
  waves at cfl 0.9 the five steps were 40 to 91 % of S2MAX's error at T = 1, and 83 to 86 % on the smooth test at
  cfl 0.95, where they were the gap to MEC (S2MAX: 7.1 to 8.0 times MEC's error with them, 1.33 to 0.99 times
  without). `sdose=1` (`learned/SPEC.md`, section 20; off by default) takes the operator's dose from the first
  step.
* **The one-step control.** The corner is not the best control on the frontier of the exact set: the best one for
  a step on a mode has a closed form in the face Courant number and the resolution of the density, `v1(nu, R)`.
  **S2OPT** (`dose=lw s2opt=1 optwin=8`), without a network and without a fitted constant: 0.854 of S2MAX's error
  on the suite and 0.932 over the 71 runs (FRONT 0.891 and 0.952), 0.508 over 25 resolved-wave cells where the
  best constant of each cell gives 0.491; worse than S2MAX on the colliding streams (4 to 5 %), Sod and TwoRare
  (up to 2.3 %).
* **Under the gate** (`gateopt=1 optwin=8`): the network returns to the one-step control where the density is
  resolved. The round-7 networks, not retrained (C++, 21 cases, relative to S2MAX with the same startup rule):
  suite 0.849 as run in round 7, 0.792 with `sdose=1`, 0.758 (0.755-0.761) with the control as well. In their own
  error they have 0.667 of what they had in round 7 on the suite (a tenth on the smooth test at cfl 0.95); the
  contacts, the Riemann problems and the sweeps are unchanged.
* **Training under the new operator** (round 7's recipe, three seeds, from the distilled networks and from the
  round-7 networks) gave no better network. On the selection set the round-7 networks under the new operator are at
  0.827 to 0.828, and every other checkpoint of the six runs is at 0.829 or above (0.830 to 0.832 at their ends).
  By the rule fixed beforehand **the networks of round 8 are the weights of round 7, run with the keys of round
  8**. The networks trained from the distilled ones are level on the suite (0.760 against 0.758), worse on the
  contacts (0.706 against 0.683) and better on resolved waves (0.442 against 0.468 over the 45 cells of the wave
  table; S2OPT 0.495) and on the smooth test at cfl 0.4 (0.581 against 0.598).
* **Result, three seeds:** suite 0.758, 71 runs 0.818; against S2OPT 0.888 and 0.879. What the network adds to
  the control is at jumps (the contacts at 0.753 of S2OPT's error, the Riemann problems at 0.859); on the smooth
  test it adds 1 to 3 % (0.990 and 0.966). Better than S2MAX on 18 of the 21 cases for every network; Sod (1.022)
  and TwoRare (1.027) are still worse.
* **Against MEC** (the 21 cases; MEC as published on the upstream host): 0.384 (0.383-0.386) of MEC's error and
  better in each of the 21 cases, for every network; S2OPT alone 0.433, also better in each. As run in round 7
  the networks were at 7 to 8 times MEC's error on the three cases of the smooth test at cfl 0.95.
* **Which networks to use:** `learned/weights/round8/`, with `sdose=1 gateopt=1 optwin=8` on top of the keys of
  round 7. The networks of the round (`r8e_it000.txt`, `r8es1_it000.txt`, `r8es2_it000.txt`: round 7's weights)
  where contacts matter; the three trained under the new operator (`r8d_it200.txt`, `r8ds1_it200.txt`,
  `r8ds2_it250.txt`) on resolved waves. Without a network: S2OPT.
* **Not done:** a term against harm (Sod, TwoRare; single slow tubes of the validation pools at 2.1 to 2.6 times
  S2MAX's loss for some network); the control as the base of the `s2` channel, so that a zero output of the network
  is S2OPT at every face; the control beyond leading order (7 to 17 % behind the best constant at 25 cells per
  wavelength); the second-order host and two dimensions.

## The operator on the second-order host (phase 3)

The host is the upstream second-order IMEX scheme (SSP2(3,3,2), MUSCL-minmod Rusanov advection, implicit pressure;
`host1d/upstream/1d/imex2.hpp`), run by `main_ldo1d` as `host2` and, with the published MEC correction, `mec2`. The
operator (`host1d/ldo2_1d.hpp`, method `ldo2 slope=flux`; contract `learned/SPEC2.md`) replaces the reconstruction by
a flux form with three channels per face:

    F = 1/2 (g_i + g_{i+1}) - (1/4 - s2/12) B2(g) - 1/2 smax m_h J(w) - 1/2 smax mu (w_{i+1} - w_i)

`m_h` is a fourth-difference dissipation (`m_h = 1`, `mu = 0`, `s2 = 0`: centred-slope MUSCL-Rusanov), `mu` a fraction
of the Rusanov diffusion and `s2` a dispersion coefficient. Each channel stays inside a box, in the face Courant
number `nu`, that keeps the linearised coupled IMEX step stable for `s2` in [1, 2] (`bands/flux_box_second_order.py`,
`bands/bands_second_order_flux.hpp`). Per stage, Zalesak FCT limits the density against the first-order Rusanov flux
(bounds relaxed at smooth extrema), the faces next to cells whose pressure is at the positivity threshold take the
first-order flux (`pfs=2`, below), and the pressure stage is the first-order operator's host fix with positivity
(`ce=1 warm=1 picard=3 pos=1 prelax=1`). The non-learned control is OPT2, `(m_h, mu, s2) = (m_lo(nu), 0, 1 + nu^2)`:
the lower edge of the box in `m_h` and `mu`, with `s2` inside it. `s2 = 1 + nu^2` cancels the leading dispersive error
of linear advection; `m_h = nu^3/3` would cancel the leading dissipative one, and `m_lo` is at or above it, so OPT2
keeps a little of that error. The learned dose (`dose=net`, 3 outputs) moves the three channels inside the box and
starts from OPT2.

Two changes made the dose a continuous function of the state: the box is interpolated linearly between its nodes
in `nu` (with the conservative piecewise-constant rule of the first box, a 1-ulp change of cfl moved the final state
of Sod by 9.0e-4; now by 1.9e-14), and the diffusion channel scales with `nu` (a fixed `mu_l` acts in full in every
step, however short).

Checks: `experiments/verify_ldo2.py` (`slope=minmod dose=host|mec` reproduce `host2` and `mec2` bit for bit; bounds,
conservation, the dose mapping, the features, the gate, the fail-safe, the refused configurations) and
`learned/golden2_test.py`, the C++ against the JAX twin `learned/twin2.py` on 29 configurations: the time step bit for
bit in every step, every step from the C++ state within `max(1e-11, 1e3 gtol)` (the twin solves the pressure systems
exactly, the C++ by GMRES to `gtol`), the last stage's dose and per-face dump bit for bit from the C++'s own stage
state, whole runs within the round-off spread, and the gradients (SPEC2 section 8).

Found on the way (SPEC2 sections 4, 5, 8 and 9): the FCT factor of a face whose antidiffusive flux is at round-off level
is a ratio of round-off quantities, so the state is continuous there but its derivative depends on the rounding (the
derivative of a 30-step Sod rollout changed by up to 3.5e-4 between two evaluation orders); and OPT2 is
under-dissipative in expansions: without the fail-safe below, its pressure reaches the positivity floor on
DoubleRare123 (187 floored final pressures, summed over the steps, N = 200) and in a moderate double rarefaction (`rp`
with `rho` = 1 and 0.8, `u` = -1.6 and 1.8, `p` = 0.4 and 0.3, exact star pressure 4.5e-3: 887 at N = 64), where a
random 12-input network (over the faces of a stronger expansion: mean `m_h` 0.45, mean `nu mu` 0.23) floors none.
Where many pressures are floored the training loss is not smooth in the weights. On RP0 (density ratio 1e5) the C++'s
GMRES, restarted every 30 iterations, stagnates in many pressure solves, and OPT2 blew up at N = 120, 200 and 250
(host2 at N = 100) but not at the other resolutions tried; the twin, which solves exactly, and GMRES without restart
(`grestart=N+8`) run these stably, so `learned/evaluate2.py` uses `grestart=N+8` (SPEC2 section 5).

Resolution gate (SPEC2 section 10; `gate8=`, `gate8win=`, `gate8lo=`). Two training runs without it made the
periodic problems worse than OPT2 within 20 iterations (mean error ratio to OPT2 on the validation problems of
`per200`: 2.58 after 10 iterations, 17.8 after 20) while the Riemann problems stayed near OPT2: OPT2 is accurate on
resolved smooth flow, so small changes of the dose there cost a lot. As on the first-order host, the network's
outputs are scaled by `g8 = min(1, max(0, (x8g - gate8lo) / (gate8 - gate8lo)))`, `x8g` the resolution feature `x8`
of the face or its mean over a window of faces; where the gate is closed the dose is OPT2's bit for bit
(`verify_ldo2.py` part 7, `golden2_test.py`).

Positivity fail-safe (SPEC2 section 11; `pfs=`, `pfsk=`). Checkpoints of two pilot runs under the gate (iterations 40
to 60 of one, 20 and 40 to 60 of the other) left the FCT bounds or ended non-finite on DoubleRare123, although their
dose stays inside the box: two cells at the centre overshoot in velocity, reach the pressure floor and keep ejecting
mass. The box is a set of linear stability, and its least dissipative corner `(m_lo, 0, 2)` fails in the same way
without any network (DoubleRare123 at N = 200: `fct_viol` 3.0e-5, 3234 stage densities raised to the floor). With
`pfs=W` (needs the FCT), every cell whose stage pressure is at most `pfsk p_eps` (10 x 1e-7 by default) sets the FCT
factor to 0, the first-order Rusanov flux, on the faces within `W` of it, for every dose. The base configuration sets
`pfs=2`: on six expansions with OPT2 and six pilot checkpoints, 18 of the 42 runs failed without it and none with it
(max nu 0.473 at cfl 0.4); on the 21 suite cases OPT2 is unchanged bit for bit on 17, DoubleRare123 is 5.0 % less
accurate in L1(rho) and the geometric mean of the error ratios is 1.0030. DoubleRare123 was used to design the rule,
so it is not a held-out test of it. The driver's default stays `pfs=-1` (off).

Training and evaluation (`learned/PHASE3.md`). Three seeds of one recipe (`learned/train2.py`: the round-4 data and
window loss on the twin, 12 inputs, 200 iterations from OPT2's dose, the gate `gate8=0.75 gate8win=8 gate8lo=0.45`,
`pfs=2`; the checkpoint chosen on a selection set of 17 problems in the twin):

* **Suite** (C++, 21 cases, L1(rho), geometric means): 0.873, 0.863 and 0.875 of OPT2's error per seed, 0.130,
  0.129 and 0.130 of `host2`'s (OPT2 0.149, MEC2 0.833). By group, relative to OPT2: contacts 0.70 to 0.71, Riemann
  problems 0.87, the colliding pulses and the blast 0.78 to 0.79, smooth advection 0.98 to 1.03.
* **Case by case:** each seed is more accurate than OPT2 on the same 14 of the 21 cases (RP0 -34 to -35 %, the
  contacts -29 to -31 %, Sod -29 to -30 %) and less accurate on 7: the smooth test at N = 100 and 200 (+0.9 to
  +27.3 %), where the gate is partly open and OPT2 is very accurate, DoubleRare123 (+3.0 to +5.7 %), Toro 3 (+1.8 to
  +2.9 %), TwoRare (+0.1 to +0.2 %).
* **Other N and cfl** (the ten Riemann problems at N = 100, 200, 800 and cfl 0.2, 0.8): 0.880 to 0.881 of OPT2's
  error, better in 38 to 40 of the 50 runs; the gain increases from N = 100 to 800 on six of the ten problems (RP0:
  -16 % at N = 100, -46 % at N = 800). Less accurate than `host2` only on Sod at N = 100 and 200 and at cfl 0.2 and
  0.8, than MEC2 only on Sod (five of its six runs).
* **Robustness:** every run within the checks, but the networks floor about ten times more final pressures than
  OPT2 in the suite and put more cells under the fail-safe, mostly in the blast.
* **Held out from the weights, not from the design:** the suite was used neither for training nor for the choice of
  the checkpoints, but the base configuration was settled with suite problems among others, the fail-safe was
  designed on six expansions, among them DoubleRare123 at N = 400 (a suite case) and at N = 200, 800 and cfl 0.8
  (three of the 50 runs), and checkpoints of the pilot runs were run on the suite before the gate of the final runs
  was fixed.
* **After the evaluation** (`learned/PHASE3.md`, section 5): on the smooth test the gate opens only at the flat
  minima of `2 + sin^4(pi x)`, zeros of order four that `x8` reads as under-resolved waves. With `(kappa r)^2` added
  to the denominator of `R4` (`r` the density range over the 32 cells around the face; in a scratch copy of the
  operator, the networks unchanged, `kappa` chosen on the suite), `kappa = 0.03` closes the gate on the whole smooth
  test, brings the largest loss to OPT2 over the 71 runs from 27.3 % down to 3.5 % and the floored final pressures
  in the suite down by 65 to 77 %, and costs part of the gain on the contacts and Sod (suite 0.885 to 0.887 of OPT2's
  error). The floor is now a key of the operator (`gate8flat=`, `gate8flatw=`; SPEC2 section 10, twin and tests),
  bit-identical to the scratch copy on the 18 runs compared (nine problems, two settings).
* **Which networks to use:** `learned/weights/phase3/` (`p3s0_it160.txt`, `p3s1_it160.txt`, `p3s2_it200.txt`), with
  the keys of `experiments/verify_ldo2.BASE` without `dose=opt`, then `dose=net weights=<file>` and the gate keys
  above (`learned/PHASE3.md`, section 7).
* **Not done:** training under the floor on the gate, the expansions and the pressure floor, Sod at N = 100 and 200
  and at cfl 0.2 and 0.8; two dimensions.

## Layout

    bands/FIRST_ORDER.md, SECOND_ORDER.md     derivations, proofs, verification, review notes
    bands/first_order.py, second_order.py, coupled_second_order.py   generate tables/, figures/ and the headers
    bands/bands_first_order.hpp, bands_second_order.hpp              header-only C++17 band and box functions
    bands/tests/           C++ tests of the headers; production/ cross-checks the models against the host code
    bands/flux_box_second_order.py   the box of the flux-form operator on the second-order host (s2 in [1, 2])
                           -> tables/second_order_flux_*.json and bands_second_order_flux.hpp
    bands/tests/test_bands_second_order_flux.cpp   C++ test of that header against the tables
    host1d/ldo1d.hpp       the operator, FCT, dose policies and host fix on the first-order IMEX host
    host1d/ldo2_1d.hpp     the operator on the second-order host (flux form, box, FCT per stage, pressure update)
    host1d/main_ldo1d.cpp  driver: main_ldo1d <test> <N> <hllc1|host|mec|ldo|host2|mec2|ldo2> [key=value ...]
    host1d/upstream/       unchanged copies of the MEC repository's 1D host, HLLC reference and MEC correction
    experiments/run_suite.py         1D comparison suite -> experiments/results/suite_1d.{md,json}
    experiments/verify_prototype.py  regression checks (bit-exact host, band, FCT bounds, conservation)
    experiments/verify_ldo2.py       regression checks of ldo2 (bit-exact host2/mec2, bounds, conservation, mapping)
    experiments/upstream/            unchanged copies of the MEC repository's exact Riemann solver and MUSCL reference
    host1d/ldo_net.hpp     the network of the learned dose (reads the netio text format)
    learned/SPEC.md        contract between the C++ operator and the JAX twin (features, mapping, s2 term, Mach guard)
    learned/netio.py       network weights I/O and initialisation
    learned/twin.py        differentiable float64 JAX twin of ldo1d (run, step, training rollout)
    learned/golden_test.py C++ vs twin: initial data, teacher-forced steps, dumps, Fourier tests, gradients, benchmark
    learned/exact.py       exact references of the training problems (Riemann problems, periodic entropy waves)
    learned/bands_jax.py   the exact 1D band in JAX (edges and their derivatives; band_capped for the round-2 mapping)
    learned/train.py       training, rounds 1-8 (pools, truncated backpropagation, Adam, 4-device shard_map;
                           rounds 2-8: selection sets run to the final time; --resume, --fct-relax)
    learned/evaluate.py    C++ suite evaluation of trained weights against host, MEC, LW-FCT, EV-FCT, S2MAX, (round 2)
                           LW+s2f0.85, the best constant on the exact joint set, and (round 8) S2OPT, the one-step
                           control
    learned/distil_front.py  round 6: the hand rule on the front inputs and its distillation into a network
    learned/SPEC2.md       phase 3: contract of the operator on the second-order host (C++, twin, tests)
    learned/twin2.py       JAX twin of ldo2 (run, rollout for training; reuses twin.py)
    learned/golden2_test.py  C++ vs twin2: teacher-forced steps, dumps, whole runs, twin internals, gradients
    learned/train2.py      training on the second-order host (train.py's data, loss and loop on twin2; OPT2 baseline)
    learned/evaluate2.py   C++ suite evaluation on the second-order host: host2, MEC2, host2+P, OPT2 and trained weights
    learned/PHASE3.md      phase-3 results: training of three networks on the second-order host, their evaluation in
                           C++, what is held out, how the recipe (gate, fail-safe) was reached
    learned/ROUND1.md      round-1 results, review and round-2 plan
    learned/ROUND2.md      round-2 results: pressure positivity, the exact joint set, training and evaluation
    learned/ROUND3.md      round-3 results: the live level channel, new training data, the FCT relaxation at smooth
                           extrema, seed noise
    learned/ROUND4.md      round-4 results: the resolution feature and its gate, the level as a floor in units of
                           the velocity range, dissipation at rest, three seeds
    learned/ROUND5.md      round-5 results: the monotonicity feature, three seeds, and where the round-3 contact
                           gain comes from (a grading of s2 across the front)
    learned/ROUND6.md      round-6 results: the two front inputs, the rule and its distillation, three seeds and
                           a run from random weights
    learned/ROUND7.md      round-7 results: the loop through the gate, the gate on a window, the round-6 networks
                           under it and three seeds trained with it
    learned/ROUND8.md      round-8 results: the startup steps, the one-step control, the round-7 networks under
                           both, six runs trained under the new operator, and the comparison with MEC
    learned/weights/round1/  the two round-1 checkpoints (not adopted), their configs and training logs
    learned/weights/round2/  the round-2 checkpoints, their configs and training logs
    learned/weights/round3/  the round-3 checkpoints, their configs and training logs
    learned/weights/round4/  the round-4 checkpoints (three final seeds and the earlier runs), configs and logs
    learned/weights/round5/  the round-5 checkpoints (three seeds), configs and logs
    learned/weights/round6/  the round-6 checkpoints (three seeds, the distilled networks they start from, the
                             run from random weights), configs and logs
    learned/weights/round7/  the round-7 checkpoints (three seeds, the run from random weights), configs and logs
    learned/weights/round8/  the round-8 checkpoints (the networks of the round, which are round 7's weights, the
                             three trained under the new operator, one later checkpoint), configs and logs of the
                             six runs
    learned/weights/phase3/  the phase-3 checkpoints (three seeds), configs and logs, and their C++ evaluation
                             (eval_p3.json, eval_p3.md)

## How to run

    python learned_dissipation/experiments/verify_prototype.py      # checks 1-17
    python learned_dissipation/experiments/run_suite.py [--quick]
    python learned_dissipation/learned/golden_test.py               # about 40 min, 4 cores (needs jax, float64 on CPU)
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 1 --out learned_dissipation/build/train/r1          # round 1: 1-1.3 s per iteration on 4 CPUs
    python learned_dissipation/learned/evaluate.py learned_dissipation/learned/weights/round1/r2_it250.txt --round 1 \
        --label R2 --out learned_dissipation/build/eval/r2.json --md learned_dissipation/build/eval/r2.md   # in C++
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 2 --out learned_dissipation/build/train/r2c --iters 1200 --sel-alt --save-ckpts   # about 3 s per iteration
    python learned_dissipation/learned/evaluate.py <weights> --round 2 --label R2N --extra-cfl 0.2,0.8 \
        --out learned_dissipation/build/eval/r2n.json --md learned_dissipation/build/eval/r2n.md         # about 14 min
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 3 --out learned_dissipation/build/train/r3 --iters 1200 --sel-alt --save-ckpts   # about 50 min
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        <the run's arguments but --overwrite> --resume   # after an interruption; bit for bit if the code is unchanged
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 3 --fct-relax 0.25 --out learned_dissipation/build/train/r3x --iters 1200 --sel-alt --save-ckpts
    python learned_dissipation/learned/evaluate.py <weights> --round 3 --fct-relax 0.25 --label R3X --extra-cfl 0.2,0.8 \
        --out learned_dissipation/build/eval/r3x.json --md learned_dissipation/build/eval/r3x.md   # every method relaxed
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 4 [--seed 1|2] --out learned_dissipation/build/train/r4g --iters 600 --sel-alt --save-ckpts
    python learned_dissipation/learned/evaluate.py <weights> --round 4 --label R4 --extra-N 100,200,800 \
        --extra-cfl 0.2,0.8 --out learned_dissipation/build/eval/r4g.json --md learned_dissipation/build/eval/r4g.md
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 5 [--seed 1|2] --out learned_dissipation/build/train/r5a --iters 600 --sel-alt --save-ckpts   # 10 inputs
    python learned_dissipation/learned/evaluate.py <weights> --round 5 --label R5 --extra-N 100,200,800 \
        --extra-cfl 0.2,0.8 --out learned_dissipation/build/eval/r5a.json --md learned_dissipation/build/eval/r5a.md
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 6 [--seed 1|2] --init-from learned_dissipation/learned/weights/round6/r6dist_s0.txt --lr 1e-3 \
        --out learned_dissipation/build/train/r6d --iters 300 --sel-alt --save-ckpts   # 12 inputs; ROUND6.md, Commands
    python learned_dissipation/learned/evaluate.py <weights> --round 6 --label R6 --extra-N 100,200,800 \
        --extra-cfl 0.2,0.8 --out learned_dissipation/build/eval/r6d.json --md learned_dissipation/build/eval/r6d.md
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 7 [--seed 1|2] --init-from learned_dissipation/learned/weights/round6/r6dist_s0.txt --lr 1e-3 \
        --out learned_dissipation/build/train/r7d --iters 300 --sel-alt --save-ckpts   # the gate on a window
    python learned_dissipation/learned/evaluate.py <weights> --round 7 --label R7 --extra-N 100,200,800 \
        --extra-cfl 0.2,0.8 --out learned_dissipation/build/eval/r7d.json --md learned_dissipation/build/eval/r7d.md
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 8 [--seed 1|2] --init-from learned_dissipation/learned/weights/round6/r6dist_s0.txt --lr 1e-3 \
        --out learned_dissipation/build/train/r8d --iters 300 --sel-alt --save-ckpts   # sdose=1, the one-step control
    python learned_dissipation/learned/evaluate.py <weights> --round 8 --label R8 --extra-N 100,200,800 \
        --extra-cfl 0.2,0.8 --out learned_dissipation/build/eval/r8d.json --md learned_dissipation/build/eval/r8d.md

    python learned_dissipation/experiments/verify_ldo2.py           # phase 3: checks of ldo2
    python learned_dissipation/learned/golden2_test.py              # phase 3: C++ vs twin2
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train2.py \
        --out learned_dissipation/build/train/p3s0 --iters 200 --val-every 20 --save-ckpts --sel-alt \
        --gate8 0.75 --gate8win 8 --gate8lo 0.45 [--seed 1|2]   # the phase-3 networks, about 30 min each
    python learned_dissipation/learned/evaluate2.py [<weights> ...] [--label NET[,NET2,...]] \
        [--keys gate8=0.75,gate8win=8,gate8lo=0.45] --extra-N 100,200,800 --extra-cfl 0.2,0.8 \
        --out learned_dissipation/build/eval/p3.json --md learned_dissipation/build/eval/p3.md
        # several weights files: one method each, the non-learned methods run once
        # --keys: the ldo2 keys the networks were trained with (e.g. their resolution gate)
        # --grestart full (default: GMRES without restart, grestart=N+8) | production (the driver's 30)

    python learned_dissipation/bands/first_order.py                 # about 5 min (proofs, checks, tables, figures)
    python learned_dissipation/bands/second_order.py
    python learned_dissipation/bands/coupled_second_order.py        # 20-40 min; --header-only: header + test vectors, < 1 s
    python learned_dissipation/bands/tests/production/check_production.py     # about 20 s
    g++ -std=c++17 -O2 -Wall -Wextra -I learned_dissipation/bands learned_dissipation/bands/tests/test_bands_first_order.cpp -o /tmp/t1 && /tmp/t1 learned_dissipation/bands/tables
    g++ -std=c++17 -O2 -Wall -Wextra learned_dissipation/bands/tests/test_bands_second_order.cpp -o /tmp/t2 && /tmp/t2 learned_dissipation/bands
    python learned_dissipation/bands/flux_box_second_order.py       # phase 3 box; --reuse-nodes: keep the tabulated nodes
    g++ -std=c++17 -O2 -Wall -Wextra learned_dissipation/bands/tests/test_bands_second_order_flux.cpp -o /tmp/t3 && /tmp/t3 learned_dissipation/bands

Requires g++ (C++17) and numpy; the band scripts also use scipy, sympy and matplotlib; `learned/` uses jax. Binaries are built into
`learned_dissipation/build/` (ignored by git).

## Provenance

`host1d/upstream/` and `experiments/upstream/` are byte-for-byte copies of files from the MEC repository
(`src/1d/{imex1,imex2,Godunov-HLLC}.hpp`, `src/mec/mec_{correction,weights}.hpp`,
`experiments/1d/{exact_riemann,config,euler,reference}.py`), kept unchanged so that the prototype can be compared
with the published host bit for bit.
