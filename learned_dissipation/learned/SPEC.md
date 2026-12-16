# Learned dose, rounds 1-8: specification

This file is the contract between the C++ operator (`host1d/ldo1d.hpp`, `host1d/ldo_net.hpp`, `host1d/main_ldo1d.cpp`)
and the differentiable JAX twin (`learned/twin.py`). Both must implement exactly what is written here; the golden test
(`learned/golden_test.py`) checks that they agree.

Round 1 learns two channels per face: the dissipation level `a` and the dispersion coefficient `s2` (sigma_2).
Round 2 adds pressure positivity with a floor relaxation (section 11) and the output mapping on the exact joint set
(section 12). Round 3 changes the training (one training-only derivative of the twin, section 12) and adds an optional
relaxation of the FCT bounds at smooth extrema (section 13). Round 4 gives the network a ninth input, the resolution
feature `x8` (section 2), and a level mapping that acts at rest as well: first linear over the whole band (section 14),
then, for the networks of the round, as a floor on the dissipation with a gate that removes the network's deviation
from the corner where the density profile is resolved (section 15), the floor in units of the Courant number of
the fastest gas nearby (section 16); its host includes the relaxed FCT bounds. Round 5 gives the network a tenth
input, the monotonicity feature `x9` (sections 2 and 17), and round 6 two more, the front features `x10` and `x11`
(sections 2 and 18); the operator and its keys are those of round 4. In round 7 the gate reads the mean of `x8`
over the faces within 8 faces of the face (section 19). In round 8 the dose is the operator's from the first step,
and where the gate is closed the dispersion coefficient is the one-step control, a closed form of the face Courant
number and of the resolution of the density profile, in place of the corner (section 20).
Everything learned runs on the first-order host with the host fix
(`ce=1 jacobi=1 warm=1 picard=3`) and its Mach guard (section 4), which is on by default with the host fix.

## 1. Face stencil and primitive values

Face `f` in `{0, ..., N}` lies between cells `L = f-1` and `R = f`. The four stencil cells are `c_k = f-2+k`,
`k = 0..3` (so `c_1 = L`, `c_2 = R`), read through `imex1d::Ext` (periodic: wrap; transmissive: clamp to `[0, N-1]`).

For each stencil cell, with `r, q, E` the stored conserved values:

    rho_c = max(r(c), RHO_MIN)            (as rL, rR in advective_flux)
    u_c   = q(c) / rho_c
    p_c   = imex1d::pres(r(c), q(c), E(c), eps)     (recomputed from the conserved values, floored at P_MIN)
    k_c   = 0.5 * eps * q(c)^2 / rho_c

Face quantities (identical to the existing operator):

    smax = max(|u_1|, |u_2|, SMALL),   lam = dt/dx,   nu = lam * smax

## 2. Features `x[0..7]`, `x[8]` (round 4), `x[9]` (round 5) and `x[10]`, `x[11]` (round 6)

    x0 = min(nu, 1)
    x1 = clamp(lam * (u_2 - u_1), -1, 1)                 compression (< 0) / expansion (> 0) per step
    x2 = |rho_2 - rho_1| / (rho_2 + rho_1)
    x3 = |p_2 - p_1| / (p_2 + p_1)

Smoothness function (bounded in [-1, 1]; 1 for a linear profile, 0 next to a jump or a flat side, < 0 at an extremum):

    phi(a, b, ref) = 2 a b / (a^2 + b^2 + (1e-6 * ref)^2)

For `v` in `{rho, p}` (using `rho_c`, `p_c` above): `D_L = v_1 - v_0`, `D_C = v_2 - v_1`, `D_R = v_3 - v_2`,
`ref = 0.5 (v_1 + v_2)`, `phi_L = phi(D_L, D_C, ref)`, `phi_R = phi(D_R, D_C, ref)`. With `u_f = 0.5 (u_1 + u_2)` and the
upwind weight of the `c_0` side

    r  = u_f / smax                      (in [-1, 1]; smax as in section 1)
    wu = 0.5 + 0.5 r,   wd = 0.5 - 0.5 r
    up = wu phi_L + wd phi_R,   dn = wu phi_R + wd phi_L       (C++: the two products, then the sum, in this order)

    x4 = up(rho), x5 = dn(rho), x6 = up(p), x7 = dn(p)

In uniform flow (`u_1 = u_2`) this is the upwind/downwind pair (`wu` = 1 or 0); at a symmetric stagnation point
(`u_1 = -u_2`) `up = dn`. The weight is continuous in the state: an earlier rule `u_f >= 0 ? (phi_L, phi_R) :
(phi_R, phi_L)` broke mirror symmetry at `u_f = +-0` (both signs took the `c_0` side: |x4 - x4(mirrored)| up to 1.07 on
a smeared stationary contact and 1.80 on a stationary wave) and switched for `|u_f|` at round-off level.

All features are dimensionless, invariant under rho -> c rho, p -> c p, independent of eps (no sound speed: the dose
stays asymptotic-preserving) and mirror symmetric (x -> -x, u -> -u maps the features of a face to those of the
mirrored face; bit for bit in the C++, since `r -> -r` swaps `wu` and `wd` exactly).

### Resolution feature `x8` (round 4)

Evaluated only for a network with 9 inputs (section 3). `x2` and `x4..x7` compare neighbouring first differences; they
do not say how many cells a profile spans, so a smooth wave over 8 cells and one over 200 look alike. `x8` measures the
local wavelength of the density in octaves. With `v = rho_c` on the six cells `f-3 .. f+2` (through `Ext`; `v_0..v_3`
the stencil cells of section 1, `v_m = v(f-3)`, `v_4 = v(f+2)`):

    D_L = v_1 - v_0,   D_C = v_2 - v_1,   D_R = v_3 - v_2
    T  = (D_R + D_L) - 2 D_C                            third difference at the face
    S  = 0.5 (D_R - D_L)                                centred second difference
    e_0 = (v_m + v_1) - 2 v_0,   e_1 = (v_0 + v_2) - 2 v_1,   e_2 = (v_1 + v_3) - 2 v_2,   e_3 = (v_2 + v_4) - 2 v_3
    Q  = 0.5 ((e_3 + e_0) - (e_2 + e_1))                centred fourth difference
    t  = 1e-6 * (0.5 (v_1 + v_2))
    R4 = 0.25 sqrt((T^2 + Q^2) / (D_C^2 + S^2 + t^2))
    x8 = R4 > 2^-10 ? min(1, 1 + log2(R4) / 10) : 0     (C++: kX8Octaves = 10, kX8Floor = 1 / 1024)

- **Single Fourier mode.** For `v = c + A cos(k x + phase)` with `theta = k dx`, `(T, Q) = -4 sin^2(theta / 2) (D_C, S)`
  and `(D_C, S)` are in quadrature, so `R4 = sin^2(theta / 2)` at every face, whatever the phase and the amplitude (as
  long as `t` is negligible): with `m` cells per wavelength `x8 = 1 + log2(sin^2(pi / m)) / 10`,

  | m | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 25 | 50 | 100 | >= 101 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | x8 | 1 | 0.958 | 0.9 | 0.8 | 0.723 | 0.610 | 0.528 | 0.401 | 0.201 | 0.0015 | 0 |

  The floor `R4 <= 2^-10` is reached at 100.5 cells per wavelength; from there on `x8 = 0` exactly, so every finer
  grid gives the network the same input.
- **Other profiles.** A flat or linear profile gives `T = Q = 0` and `x8 = 0` (`t` keeps the quotient finite on a flat
  one). A jump between two cells gives (0, 1, 0.95, 0.9, 0.95, 1, 0) on the faces from three before it to three after it.
  A `tanh` profile over 1, 2, 4, 8 cells gives about 0.81, 0.65-0.67, 0.44-0.49, 0.27-0.30 at its centre. Sawtooth
  noise on a constant gives 1 for a relative amplitude well above 1e-6 (0.98 at 1e-6, 0.77 at 1e-7, as `t` takes over).
- **Along runs** (S2MAX on the round-4 host, final state, faces with a density difference above 1e-4 of the range;
  10 %, 50 % and 90 % quantiles): smooth N = 400: 0, 0, 0.21; smooth N = 100: 0.20, 0.32, 0.68; contact N = 400: 0.50,
  0.72, 0.85; Sod N = 400: 0.03, 0.60, 0.89; rptwoshocks N = 400: 0.88, 0.96, 1.
- **Invariances.** Dimensionless, invariant under `rho -> c rho`, independent of `u`, `p` and `eps`, and mirror
  symmetric bit for bit: the mirror image swaps `D_L <-> -D_R`, `e_0 <-> e_3`, `e_1 <-> e_2` and changes the sign of
  `D_C` and `T` only (every sum above is evaluated in an order that the swap leaves unchanged).
- **No derivative.** The twin evaluates `x8` under `stop_gradient` (it is a classifier of the local scale, and the
  derivative of the quotient is unbounded where both differences vanish).

### Monotonicity feature `x9` (round 5)

Evaluated only for a network with 10 or 12 inputs (section 3). Every feature above reads at most the six cells
`f-3 .. f+2`. On them the flank of a pulse a dozen cells wide and a contact between two plateaus look alike (the
same jump, the same smoothness, `x8` near 1), and the two want different doses (section 17). `x9` says whether the
density is monotone over the faces within `W = 8` faces of the face (C++ `kX9Window`, twin `X9_W`). With
`v = rho_c` on the `2 W + 2` cells `f-W-1 .. f+W` (through `Ext`) and `d_j = v(j) - v(j-1)` the difference at the
face `j`:

    TV = |d_f| + sum_{k = 1..W} (|d_{f-k}| + |d_{f+k}|)       (accumulated in this order, each pair summed first)
    t  = 1e-6 * (0.5 (v(f-1) + v(f)))
    x9 = min(1, |v(f+W) - v(f-W-1)| / (TV + t))

the net change of the density over the 17 faces as a fraction of its total variation there.

- **Monotone window.** `x9 = TV / (TV + t)`, 1 up to `t / TV`: a jump `J` between two constant states gives
  `J / (J + t)` at the 17 faces within 8 faces of it (0.9999989 for Sod) and 0 at every other face; a ramp and the
  flank of a resolved wave give 1 as well. On a constant state `x9 = 0` (`t` keeps the quotient finite).
- **Extremum in the window.** `x9 < 1`: 0 at the centre of a symmetric pulse, rising to 1 at the face 8 faces from
  the peak (Gaussian pulses of width 1.5, 3, 5, 8 cells: 0.006, 0.20, 0.49, 0.66 four faces from the peak; 0.15, 0.56,
  0.79, 0.89 six faces from it). A box of up to 8 cells has 0 at both edges (the window of an edge holds the other
  one); from 17 cells on each edge is a single jump. Single Fourier modes: at most 0.09, 0.33, 0.73 with 8, 16, 25
  cells per wavelength; with 33 cells or more 1 on the flanks and less at the faces within 7 faces of an extremum
  (mean 0.63, 0.77, 0.89, 0.94 with 33, 50, 100, 200 cells per wavelength). Grid-scale noise on a plateau: mean 0.06.
- **Boundaries.** Periodic: the cells are taken modulo `N`. Transmissive: the cells beyond the boundary repeat the
  last one, so their differences vanish and the window ends at the boundary.
- **Invariances.** Dimensionless, invariant under `rho -> c rho`, independent of `u`, `p`, `eps` and of the time
  step, and mirror symmetric bit for bit (the mirror image swaps the two terms of each pair of `TV` and the two cells
  of the numerator).
- **No derivative.** The twin evaluates `x9` under `stop_gradient`, as `x8`.

### Front features `x10`, `x11` (round 6)

Evaluated only for a network with 12 inputs (section 3). `x4` and `x5` say on which side of a face the density
flattens out. At the feet of an isolated front that is what a graded dispersion dose needs (section 18); next to
an extremum, on a wave and behind a shock the same values mean something else, and the grading is wrong there.
`x10` and `x11` are the departures of the two smoothness values from 1, kept at the faces of a monotone density
front in a gas that moves as a whole and set to zero elsewhere. With `x9` as above, `W = 8` and the velocities
`u_c` on the cells `f-W-1 .. f+W` of the `x9` window (through `Ext`):

    ramp = clamp(10 (x9 - 0.8), 0, 1)                        kX10Slope, kX10Lo (twin X10_SLOPE, X10_LO)
    cu   = clamp(1 - 100 (lam (max u_c - min u_c)), 0, 1)    kX10Flow (twin X10_FLOW)
    m    = ramp * cu                                         ldo1d::face_front_mask, twin.front_mask
    x10  = m (1 - x5)                                        downwind foot
    x11  = m (1 - x4)                                        upwind foot

- **Values.** Both lie in [0, 2] (`x4`, `x5` in [-1, 1]). They are 0 where the density is smooth on both sides
  (`x4 = x5 = 1`: inside a smeared front, on a ramp), 1 where the density is flat on that side, and up to 2 where
  its differences change sign there while `x9` stays above 0.8 (a ripple at the foot of a front that is small
  against its jump).
- **A front in a uniform flow.** `m = 1` (to `1e-5` for a jump of order 1). At the downwind foot of a smeared front
  the density is flat ahead and `(x10, x11)` is about `(1, 0)`; at the upwind foot `(0, 1)`; inside `(0, 0)`; on the
  two plateaus within 8 faces of the front `(1, 1)`, where the density has no difference for the dose to act on. A
  jump between two constant states gives `(1, 1)` at the 17 faces within 8 faces of it and 0 at every other face.
- **The two factors of the mask.** `ramp` is 0 where the non-monotone part of the density over the window is a
  fifth of its total variation or more (`x9 <= 0.8`; with the numbers of the `x9` paragraph: the faces within 6
  faces of the peak of a Gaussian pulse up to 5 cells wide, every face of a wave of 25 cells per wavelength or
  fewer, both edges of a box of up to 8 cells) and on a constant state (`x9 = 0`); it is 1 from `x9 = 0.9` on. `cu`
  is 1 where the 18 cells move at one speed, 1/2 where `lam` times their velocity range is 0.005, and 0 from 0.01
  on: within 8 faces of a shock, in a rarefaction and in an acoustic wave of that strength. A density jump whose
  two sides move at speeds that differ by `lam du` = 0.002, 0.005, 0.025 has `m` = 0.8, 0.5, 0 at its 17 faces.
- **Resolved waves.** On the monotone flanks of a density wave carried by a uniform flow `m = 1` and the features
  are the curvature terms `1 - x5`, `1 - x4`: at most 0.018 on a wave of 200 cells per wavelength and amplitude
  0.3, 0.005 at 32 cells per wavelength (where `m > 0` on 20 of 65 faces). The gate of section 15 removes the
  network's deviation from the corner there in any case.
- **Boundaries.** As `x9`: periodic modulo `N`; transmissive: the window ends at the boundary.
- **Invariances.** Dimensionless; invariant under `rho -> c rho`; the mask depends on the velocity through
  differences only; mirror symmetric bit for bit (`x -> -x`, `u -> -u` maps `max u` to `-min u`, so the range is
  the same number, and leaves `x4`, `x5` and `x9` unchanged; the loop pairs the cells `f-1-k` and `f+k`).
- **Derivative.** The twin evaluates `m` under `stop_gradient` (a switch, as `x8` and `x9`); the factors `1 - x5`
  and `1 - x4` are differentiated as `x4` and `x5` are.

## 3. Network

Layers `(W_l, b_l)`, `l = 0..L-1`, `W_l` of shape `(n_in, n_out)`:

    h_0 = x,   h_{l+1}[k] = tanh(b_l[k] + sum_m h_l[m] W_l[m][k])  (l < L-1),   z = b_{L-1} + h_{L-1} W_{L-1}

Default sizes 8-32-32-2 (1410 parameters); round 4: 9-32-32-2 (1442 parameters, `netio.SIZES9`); round 5: 10-32-32-2
(1474 parameters, `netio.SIZES10`); round 6: 12-32-32-2 (1538 parameters, `netio.SIZES12`). The number of inputs of
the network decides which features are evaluated (8: `x0..x7`; 9: with `x8`; 10: with `x8` and `x9`; 12: with `x8`
to `x11`), in the C++ and in the twin; any other number of inputs is refused. C++ accumulates `b[k]` first, then
`m = 0, 1, ...` in order (as in
`mec_correction.hpp`). The twin may use `jnp.dot` (round-off level differences are expected and allowed).

## 4. Output mapping (always inside the admissible set)

    a  = tanh(z[0])                      level, mapped by s_of_level(a, smax, lam, mu_hi), mu_hi = mu_upper(P, nu)
    t  = tanh(z[1])
    s2 = t >= 0 ? t * s2_hi : -t * s2_lo

    s2 range: if (P.picard2_cap && host.picard == 2): s2_lo = -2, s2_hi = 0
              else                                    s2_lo = -3, s2_hi = 0.75 * (1 - x0^2)

`[nu^2, mu_hi] x [s2_lo, s2_hi]` is inside the exact joint admissible set of the explicit first-order host
(`bands/FIRST_ORDER.md`: the full band [nu^2, 1] holds for s2 in [-3, 3/4 (1-nu^2)]; with 2 Picard iterations the cap
`mu_hi` was derived for the reassembly update (`ce=0`), s2 in [-2, 0] and local Mach numbers M <= 1 only). During the
first `startup` steps the dose is the host: `a = 0`, `s2 = 0` (not with `sdose=1`, section 20). The level used is
`clamp(a, -1, 1)` (also for `dose=const` with `|a| > 1`); the dump and `Stats::sum_a` record the clamped value.

The existing doses (`host`, `lw`, `lxf`, `const`, `ev`) get `s2 = clamp(P.s2_const, s2_lo, s2_hi)` at every face
(after startup); `P.s2_const = 0` (default) must reproduce the current results bit for bit.

### 4.1 Validated stability domain of the coupled step and the Mach guard

The explicit joint set is exact for the coupled IMEX step with converged Picard iterations (`bands/FIRST_ORDER.md`).
With a fixed number of lagged Picard iterations it is stable only in part of the (local Mach number, nu) plane. Measured
with the linearised one-step matrix of `ldo1d::step` (uniform state, `eps = gamma M^2`, a 7 x 7 grid of the product set
plus the host point, 721 wave numbers; spot checks in 50-digit arithmetic at M = 1e-6 and M = 100 .. 1e4; the one-step
Fourier matrices of the C++ and of the twin agree with the model to 1.2e-8 for M >= 0.1, and to 1.4e-5 at M = 0.01
where the round-off of the low-Mach pressure coupling limits the measurement), the largest stable face Courant number
nu*(M) of the whole product set is

| configuration | nu*(M) | domain used, `nu_limit(M)` |
|---|---|---|
| `ce=1 picard=3` (host fix) | 1 up to M = 1.55; 0.991 (1.57), 0.952 (1.65), 0.902 (1.8), 0.862 (2), 0.811 (2.5), 0.787 (3), 0.758 (5), 0.746 (10), 0.7425 (1000) | 1 for M <= 1.5, linear to 0.7 at M = 2, 0.7 beyond |
| `ce=0 picard=3` | 1 up to M = 2.3; 0.977 (2.5), 0.931 (3), 0.877 (5), 0.853 (20), 0.852 (1000) | 1 for M <= 2, linear to 0.8 at M = 3, 0.8 beyond |
| `ce=0 picard=2`, cap on (upstream) | 0.994 up to M = 1.01; 0.708 (1.1), 0.603 (1.5), 0.561 (2), 0.520 (5), 0.514 (20) | 0.99 for M <= 1, 0.45 above |

The worst point is the corner `(mu = 1, s2 = s2_hi)` (the host fix) or `mu = 1` at `nu <= 0.77`, where the 2-Picard cap
is 1 (upstream). Outside its domain the host fix is unstable even at the host dose (nu = 0.95, M = 2: 11% growth per
step; rptwoshocks N = 200, whose far field has M = 5.35, runs with L1(rho) = 0.054 at cfl 0.8 but 1.24 at cfl 0.9
and 2.22 at cfl 0.95, with thousands of pressure-floor clips). `ce=1 picard=2` is unstable even at s2 = 0 on the
capped band, at subsonic Mach numbers (nu* = 0.62 at M = 0.85, 0.55 at M = 1: +2.8e-3 per step at nu = 0.6, M = 1,
mu = 1). `picard=1` is unstable at M = 1.5 already at nu = 0.5. On the guard curve `nu = nu_limit(M)` the worst growth
over 100 Mach numbers in [1e-3, 20] is at round-off level for all three configurations (2.7e-12 to 4e-12 depending on
the sampling; in float64 it grows like M^2, 1.6e-10 at M = 40).

* Local Mach number of a cell: `M_c = |u_c| / c_c`, `c_c = sqrt(gamma p_c / (eps rho_c))` with `rho_c`, `u_c`, `p_c` of
  section 1 (the quantities of the time-step rule); of a face: `M_f = max(M_L, M_R)`.
* `nu_limit(M)` = `nu_a` for `M <= M_a`, `nu_a + (nu_b - nu_a) ((M - M_a) / (M_b - M_a))` for `M_a < M < M_b`, `nu_b`
  otherwise (also for NaN), with `(nu_a, M_a, M_b, nu_b)` from the table: `(1, 1.5, 2, 0.7)`, `(1, 2, 3, 0.8)`,
  `(0.99, 1, 1, 0.45)`. Every other configuration (`picard = 1` or `>= 4` with `ce=0`, `p2cap=0`, the MK closure) has
  no validated domain.
* Mach guard (`ldo1d::run`, `Params::mach_guard`, key `mguard=`; on by default iff `ce=1`): `dt = min(cfl dx / spd,
  T - t)`, then `dt = min(dt, min_f nu_limit(M_f) dx / smax_f)` over the faces `f = 0..N` (cells `f-1`, `f` through
  `Ext`), from the state before the step. Where the guard does not bind, dt is the upstream value bit for bit; it binds
  only where M > 1.5 and nu > 0.7 (host fix), so none of the stored results changes (all of them run at cfl 0.4, or at
  cfl 0.95 on smooth with M <= 1.464). With the guard, rptwoshocks N = 200 with the host fix gives L1(rho) = 0.0552-0.0554
  (host) and 0.0474-0.0490 (lw) at every cfl in [0.7, 1] (0.0554 and 0.0490 for cfl >= 0.85). On the upstream path (`ce=0`) the guard is off by default, so that
  the LDO path with the host dose reproduces the upstream host bit for bit; there the run reports the faces outside
  the domain (section 6).
* Refused configurations (`ldo1d::check_config`, `main_ldo1d` exit status 2, `twin.Opts`): `picard < 1`; `ce=1` with
  `picard != 3`; `dose=net` or `s2 != 0` with `closure=mk` (the band analysis with s2 covers the DK closure only);
  `mguard=1` on a configuration without a validated domain; `cfl` outside (0, 1] (the band is empty for nu > 1).

## 5. Flux with the dispersion channel

Per face, unchanged:

    s_eff = s_of_level(a, smax, lam, mu_hi),   s_low = max(s_eff, smax)
    F_low = 0.5 (f_L + f_R) - 0.5 s_low (U_R - U_L)                       (existing expression, existing order)
    A     = 0.5 (s_low - s_eff) (U_R - U_L)                               (anti-diffusive part, existing)

New, only when `s2 != 0` (so that `s2 = 0` leaves every floating-point operation unchanged):

    g_c = (q_c, q_c u_c, k_c u_c)  for c_0..c_3                            (advective fluxes, as in imex1.hpp's MEC path)
    B2  = 0.5 (g_3 - g_2 - g_1 + g_0)                                      (componentwise)
    A  += -(1/6) s2 B2

The Fourier symbol of this term is the `(2/3) s2 S` factor of the band analysis (c1 = -1/6). Zalesak FCT (existing,
on density, one factor `alpha_f` per face applied to all three components) limits the total `A`, and
`F = F_low + alpha_f A`. The face then runs with

    mu_eff = lam (s_low - alpha_f (s_low - s_eff)),   s2_eff = alpha_f s2,

a convex combination of `(lam s_low, 0)` and `(lam s_eff, s2)`. Both are in the joint set and the joint set is convex,
so `(mu_eff, s2_eff)` is admissible.

## 6. Diagnostics

`Stats` gains `sum_s2` (sum of `s2_eff` over faces), `sum_absA` and `sum_s2w` (sums of `|A_rho|` and of
`|A_rho| s2_eff` over faces, `A_rho` the anti-diffusive density flux before limiting) and `viol_joint` (max over faces
of `max(lo - mu_eff, mu_eff - min(hi, mu_upper), 0)`, with `[lo, hi] = bands1::band_1d(x0, s2_eff)`
(`ldo1d::band_capped` under the round-2 mapping, section 12), and with the 2-Picard cap also
`max(s2_eff, -2 - s2_eff)`; infinity if not ok). `main_ldo1d` writes the `|A_rho|`-weighted mean
`sum_s2w / sum_absA` (0 if `sum_absA = 0`) and `viol_joint` into header slots 18 and 19. The weighting removes faces
whose anti-diffusive flux is at round-off level, where alpha (hence `s2_eff`) is arbitrary: their plain mean differed
by up to 0.08 between the C++ and the twin on runs whose states agree to 1e-6. Slot 11 (limited fraction) keeps its
definition (stored results) and still counts such faces; neither slot is a training signal or a tight golden check.

`viol_joint` certifies membership in the explicit joint set only. It is not a stability certificate: the coupled step
also needs every face inside the validated domain of section 4.1. `Stats` therefore also records `max_mach` (largest
`M_f`), `dom_faces` (faces with `nu > nu_limit(M_f) + 1e-12`), `dom_excess` (max of `nu - nu_limit(M_f)`, 0 if every
face is inside) and `guard_steps` (steps whose dt the guard reduced); `main_ldo1d` prints them (`stability domain:`
line; the header has no free slot), or that the configuration has no validated domain.

## 7. Weights file (`learned/netio.py`)

Text: line 1 `LDONET v1`; line 2 the number of layers `L`; for each layer a line `n_in n_out`, then `n_in` lines of
`n_out` numbers (the rows of `W`), then one line of `n_out` numbers (`b`). Numbers are written with `%.17g`;
`netio.save` refuses a network that the readers refuse. `netio.load` follows the loop of `Net::load` in `ldo_net.hpp`
and reads the numbers with the C library's `strtod` and `strtol`, as `Net::load` does, so the two readers accept the
same files and read the same values. Both refuse, naming the file and line, a missing or extra number, a non-finite
number, 0 or more than 64 layers, a layer size outside 1-1024 or unequal to the previous layer's output size, and
anything but blank lines after the last layer.

## 8. C++ interface

* `host1d/ldo_net.hpp`: `struct Net { load(path); eval(const double* x, double* z) const; n_in, n_out }`.
* `ldo1d::Params`: `Dose::net`, `const Net* net = nullptr`, `double s2_const = 0.0`.
* `main_ldo1d` keys: `dose=net weights=<file>`; `s2=<value>` (constant s2 of the doses host, lw, lxf, const, ev, as in
  section 4; ignored with a warning for `dose=net`); `dump=<file>`: per-face records of the LAST step, `N+1` records
  of 15 doubles: `f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu` (raw native float64, no header; N = number of cells,
  `2 N` for blast; `a` clamped to [-1, 1]); with a 9-input network 16 doubles, `x8` appended; with a 10-input
  network 17, `x8` and `x9`; with a 12-input network 19, `x8` to `x11`;
  `mguard=0|1` (Mach guard, section 4.1). Refused configurations: section 4.1. A weights file whose network does not
  have 8, 9, 10 or 12 inputs and 2 outputs is refused with exit status 1, like an unreadable or malformed file.
* Keys of the golden test (they change no result): `startup=<n>` (startup steps, default 5); `trace=<file>`: the
  state before every step and after the last one, records of `3 + 4 N` doubles `steps t dt rho q E p` (the last
  record holds the final state and `dt = 0`); test `wave` (entropy wave on [0, 1], periodic, eps = 1:
  `rho = 1 + amp cos(2 pi k x)`, `u = p = 1`, keys `k=` and `amp=`; `var=u` or `var=p` puts the wave into u or p
  instead, `M=<Mach>` sets `eps = gamma M^2`, so that the one-step Fourier matrix of (rho, q, E) can be measured;
  `u0=<velocity>` sets the base velocity, default 1, e.g. `u0=0` for a stationary wave with a stagnation point at every
  face).
* All existing checks of `experiments/verify_prototype.py` keep passing; the existing doses with `s2 = 0` stay bit-identical
  (bit-exact host checks, and the stored `experiments/results/suite_1d.json` values for LW-FCT, EV-FCT, host+fix).
* New verify checks: `s2` constant (+0.5, -1.5) and `net` with random weights, on the periodic tests with the host fix:
  `viol_joint < 1e-14`, FCT bounds `< 1e-12`, conservation `< 1e-12`. Stability regression: the one-step Fourier
  matrix of the C++ (test `wave`, `var=rho|u|p`, `M=`) against the linear model, and its spectral radius at the
  product-set corners inside the validated domain of every configuration with one (<= 1 + 1e-9), outside it (> 1:
  the domain is needed); rptwoshocks at cfl 0.9 with the host fix (guard on: L1(rho) < 0.1, no pressure-floor clips,
  no face outside the domain; guard off: unstable); the refused configurations exit with status 2.

## 9. JAX twin (`learned/twin.py`)

* float64 (`jax_enable_x64`), CPU.
* Initial data identical to `main_ldo1d` for: sod, lax, toro3, toro4, toro5, toromod, dblrare, rptworare, rptwoshocks,
  rpcontact, smooth, contact, contact1e3, contact1e5, colliding, blast (default `T`, `cfl`, `eps`, BC, domain; blast on
  the mirrored domain with `2 N` cells), and wave (`k`, `amp`, `var`, `M`, `u0`; section 8).
* `step`: replicates `ldo1d::step` for the DK closure: advective flux with all doses of section 4 (EV not required),
  FCT on/off, `picard` iterations, the pressure system solved exactly (dense or banded direct solve; the C++ solves it
  by GMRES to its tolerance) for the correction to the current Picard iterate, `p + A^{-1} (b - A p)`, so that exactly
  uniform regions stay exactly uniform as with the C++ GMRES (the elimination of `A^{-1} b` leaves round-off noise
  there, which the FCT then limits), the upstream energy reassembly (`ce=0`) or the conservative update (`ce=1`), and every
  floor (`RHO_MIN`, `P_MIN`) where the C++ applies it. The state carries `rho, q, E, p` (`p` is the stored pressure
  used as the first Picard iterate, exactly as `State::p`).
* `run`: replicates `ldo1d::run` (acoustic CFL for the first `startup` steps, `dt = min(cfl dx / spd, T - t)`, the
  Mach guard of section 4.1, loop while `t < T - 1e-13`) and the `Stats` of section 6; refuses what section 4.1
  refuses (`Opts` validation; `cfl` outside (0, 1]); checks the network shapes (8, 9, 10 or 12 inputs, 2 outputs,
  consistent layers).
* Training rollout: `lax.scan` over a fixed maximum number of steps (static; a rollout stops there even if t < T:
  check `reached(t, consts)`, size it with `steps_needed()`, bucket problems by step count, since masked steps cost as
  much as active ones), steps with `t >= T` masked (identity, with the safe dummy `dt = min(cfl dx / max(|u| + c),
  the CFL rule)`: positive and finite also for a flow at rest, where `cfl dx / max(|u|, 1e-14)` gave dt ~ 1e11 and NaN
  gradients), `dt` under `stop_gradient`, `jax.checkpoint` per step (default on), truncated backpropagation
  (`tbptt=K`: `stop_gradient` on the carried state every K active steps); jit-able, vmap-able over initial states of
  the same `N` and BC; `make_rollout` caches the jitted function, converts its inputs to float64 jax arrays (no retrace
  for numpy inputs) and can shard the batch over host devices.
* Gradient defaults: `fct_grad='reg'` with `fct_grad_delta = 1e-6` (the Zalesak ratios differentiated with the inflow
  padded by 1e-6 times the local density bound; 1e-10 gave a biased gradient on FCT-active runs). `fct_grad='exact'`
  and `'frozen'` are diagnostics only (NaN/inf, or biased). For input-sensitive networks the full-horizon gradient
  explodes: train with `tbptt` (20..100) and global-norm clipping (`clip_by_global_norm`, log `global_norm`).
* The loss is discontinuous at round-off level (an operator property shared with the C++, section 10): where the
  anti-diffusive density flux is at round-off level, the Zalesak factor jumps between 0 and 1 and multiplies the O(1)
  momentum and energy parts (the review traced a jump of 0.38 L0 on dblrare at its symmetry plane; the golden test meets
  the same mechanism on rptwoshocks, where an FMA-contracted round-off difference flips alpha at the symmetry-plane face
  and changes q by 4% in one step). AD ignores the jumps; finite differences see them (on lax N = 200 a single step
  size of 1e-5 gave the wrong sign for one direction). Making the limiter continuous at round-off scale would change
  every FCT dose, including the stored LW-FCT/EV-FCT/host+fix results, so it is a round-2 change; until then down-weight
  symmetric stagnation problems (dblrare) in the loss or average them over a few cfl jitters.
* Accepted round-off-level differences to the C++: FMA contraction and fusion (1 ulp); XLA flushes subnormal results to
  zero where g++ keeps them (so the exact-zero tests of the FCT can differ at a subnormal); batched (vmap, sharded) and
  single runs agree only to round-off times the operator's sensitivity, not bit for bit.

## 10. Golden test, gradient check, benchmark (`learned/golden_test.py`)

* C++ runs use the host fix plus `gtol=1e-14 grestart=<N+8> gmaxit=100000` so that the pressure solves converge;
  rpcontact and contact1e5 use `gtol` 3e-10 and 2e-11, the smallest tolerances their GMRES attains (no smaller one
  converges: the relative residual cannot be evaluated more accurately, because of cancellation in `A p` where
  `sig_c h >> 1/(gamma-1)`).
* Final `rho, u, p`: max abs difference / max abs value per field; report every case. Target
  `<= max(1e-9, 10 spread)`; equal step counts only where the run is not chaotic (spread <= 1e-9): on chaotic runs a
  round-off difference can change the number of steps by one without any defect (rptwoshocks with a saturating random
  network: 808 vs 807 steps while every teacher-forced step agrees to 1.6e-14), and the final-state target carries little
  information there; the teacher forcing below is the precise check. The operator is discontinuous at round-off level (one FCT factor per face, computed from
  the density alone, multiplies all three components; the Zalesak branch is chosen by the sign of the density jump;
  inflows at round-off level give arbitrary ratios) and the smoothness features amplify round-off by up to
  `1/(1e-6 ref)`, so on many runs a round-off perturbation grows to 1e-7..1e-1 (the C++ itself moves that much under a
  1-ulp change of `cfl`), and 1e-9 is attainable only where the run is insensitive. The spread of a run is the
  largest final-state change of the C++ under `cfl` + 1 ulp, `cfl` + 2 ulp and a 10x looser `gtol` (the twin solves
  exactly, the C++ to `gtol`), and of the twin under `cfl` + 1 ulp.
* Teacher forcing (the precise check that both implement the same map): from the C++ state before every step
  (`trace=`), the twin's `dt` (with the Mach guard) and one twin step against the C++'s next state, per field relative
  to max |field|: `dt <= 1e-14`, `rho <= 1e-14`, `q, E, p <= max(1e-11, 1e3 gtol)` (the C++ solves to the relative
  residual `gtol`; measured: rho <= 7.8e-16; q, E, p <= 2.6e-13 at gtol 1e-14, up to 2.3e-12 on a startup=0 step, and
  16..250 gtol at the loose tolerances). A step that fails under jit is evaluated once more op by op (no FMA
  contraction, the C++ arithmetic) and counted as FMA-degenerate: at a face whose anti-diffusive density flux is at
  round-off level while its momentum and energy parts are O(1) (the symmetry plane of rptwoshocks with a network dose),
  an FMA-contracted round-off difference flips the FCT factor between 0 and 1 and changes q by 4% (op by op: 2e-16).
* Per-face dump of the last step (features, `a`, `s2`, `alpha`, `mu_eff`, `s2_eff`, `nu`), the twin's computed from the
  C++ state before that step: target `<= 1e-10`.
  - Exemption: `alpha`, `mu_eff` and `s2_eff` are not compared at a face whose C++ anti-diffusive flux is subnormal, or
    whose anti-diffusive density inflow `lam A_rho` in the limiter's sums is subnormal (`A_rho` itself can be a normal
    number there), nor at its two neighbours. g++ keeps such a number and the FCT limits the face, while XLA flushes it
    to zero and leaves the face alone (section 9). The density is the same either way, and the step is checked on its
    own.
* Cases: every dose (host, lw, lxf, const a = -0.5 with s2 = 0.5, const a = 0.3 with s2 = -1.5, net with two random
  networks from `netio.init_random`) on sod; lw and net on toro3, rpcontact, contact1e5, dblrare, smooth (cfl 0.95 and
  0.4), colliding (N = 400) and blast; two constant networks at corners of the (a, s2) product set (a = -1 with
  s2 = s2_hi, a = +1 with s2 = s2_lo) on sod and smooth; lw and net on smooth at cfl 0.99; host, lw and net on
  rptwoshocks at cfl 0.9 (the Mach guard binds at every step) and lw on toro3 at cfl 0.9 (the guard's ramp); N = 200
  otherwise (blast: 400 cells). With the host fix no face may lie outside the validated domain in either
  implementation. The upstream path without the host fix (host and lw; picard 2 with the cap, upstream reassembly,
  GMRES from 0 without preconditioner) on sod, toro3, rpcontact, contact1e5, dblrare, smooth (cfl 0.95), colliding and
  blast, and net (s2 range [-2, 0]) on sod and smooth, with the same checks and a looser `gtol` where that GMRES needs
  one: rpcontact 1e-9 (it attains no `gtol <= 1e-10`), contact1e5 1e-10.
* Fourier test of the dispersion channel on both implementations: test `wave`, one step at `nu = cfl` (`startup=0`,
  `T = cfl dx`), dose const, FCT off: the amplification of mode k within `1e-12` of
  `G = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S]` (mu from `s_of_level`, s2 clamped as in section 4).
* One-step Fourier matrix of (rho, q, E) on both implementations against the linear model
  (`experiments/verify_prototype.py`, `coupled_matrix`): test `wave` with the wave in rho, u or p separately, M = 0.01,
  0.3, 1, 2, nu = 0.3 and 0.9, dose const with (a, s2) in {(-1, -3), (0, -1.5), (0.5, 0.1425), (1, 0.5)} (clamped),
  FCT off, for `picard=3` with `ce=1` and `ce=0` and `picard=2` (cap) with `ce=0`; central differences extrapolated to
  zero amplitude from 1e-6 and 1e-7: `max |G - G_model| / max(1, |G|) <= 1e-6` for M >= 0.1, `5e-5` at M = 0.01 (the
  round-off of the low-Mach pressure coupling limits the measurement to 1.4e-5 for every amplitude). The entropy-wave
  test above has u = 1, so q u = q and k u = k: it cannot detect errors in the momentum and energy components of B2.
* Gradient check: a scalar loss of the final density (`mean((rho - rho0)^2)`, sod and smooth, N = 50, 30 steps, dose net
  from `netio.init_lw`, `fct_grad_delta = 1e-10`, which is exact on these runs: the check of the AD machinery; the
  default pad 1e-6 changes them by up to 3e-2 relative, on the direction with the smallest derivative, and is reported), directional derivatives along 5 random parameter
  directions from `jax.jvp` vs central finite
  differences with the `dt` sequence frozen (`dt` is under `stop_gradient`, section 9), best of h = 1e-3 .. 1e-6; target
  relative error `<= 1e-5` (report outliers caused by FCT switching); the reverse mode (`grad . v`) equals `jvp` to 1e-10.
  These short runs cannot see the bias of the FCT derivative pad; so also: lax and toro3, N = 200, full T, `grad . v`
  along 20 random unit directions against central differences at frozen dt, taken as the median over the step sizes
  1e-3, 3e-4, ..., 1e-6 (the loss jumps at round-off-level FCT decisions, so a single step size is unreliable):
  `|AD - FD| / |FD| <= 0.25` and cosine `>= 0.99` with the default pad (measured 0.027 / 0.99991 on lax and 0.105 /
  0.99931 on toro3; the former pad 1e-10 gives 0.032 / 0.99987 and 2.35 / -0.733).
* Benchmark: jit compile time, forward and forward+backward wall time of the training rollout for N = 100 and 200,
  batch 1 and 8 (vmap), 200 steps.

## 11. Pressure positivity (round 2)

Source: Z. Chen, R. Demattè, W. Boscheri, S. Millmore, *A Structure- and Pressure-Positivity-Preserving
Semi-implicit IMEX Finite Volume Scheme for Ideal MHD ...*, arXiv:2608.15837, sections 3.4-3.5. The pressure floor is
built into the implicit pressure solve by a steep-slope modification of the internal-energy relation. The modified
system is solved by a semi-smooth Newton iteration. Nothing is clipped afterwards, and mass, momentum and energy stay
exactly conservative.

Round 2 adds one conservative step that is not in the paper: the floor relaxation (`prelax=1`, below). The paper's
method bounds the pressure but not the internal energy. Stress tests found near-vacuum runs that blow up and a LeBlanc
tube that loses accuracy; the relaxation removes both.

### Configuration

| C++ (`ldo1d::Params`) | twin (`Opts`) | `main_ldo1d` key | default | meaning |
|---|---|---|---|---|
| `positivity` | `positivity` | `pos=0\|1` | 0 | enable |
| `p_eps` | `p_eps` | `peps=` | 1e-7 | pressure floor p_eps |
| `pos_theta` | `pos_theta` | `ptheta=` | 0.9 | target floor theta p_eps (Corollary 1) |
| `pos_M0` | `pos_M0` | `pm0=` | 1e6 / (gamma - 1) | baseline steep slope M0 |
| `pos_newton` | `pos_newton` | `pnewton=` | 50 | max Newton iterations per solve |
| `pos_relax` | `pos_relax` | `prelax=0\|1` | 0 | floor relaxation (needs `pos=1`) |

Refused by `check_config` and `Opts.validate`, whether or not `pos=1`:
- `pos=1` with `ce=0`: the upstream reassembly is not conservative;
- `pos=1` with `closure=mk`: the MK terms make the off-diagonal entries of `T` sign-indefinite, so Theorem 1 does not
  hold (measured: min p = 0.984 theta p_eps with converged solves); the twin has no MK closure;
- `prelax=1` without `pos=1`;
- `p_eps` not finite or `<= 0`;
- `theta` outside (0, 1);
- `M0` not finite or `<= 1/(gamma - 1)`;
- `pnewton` not an integer `>= 1`; NaN is refused everywhere.

`main_ldo1d` exits with status 2 on an unknown key, and on a test key (`rL uL pL rR uR pR x0 bc`, or `k amp var M u0`)
given to another test.

Hosts:
- **round-2 host:** `ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1`, i.e. `RS.FIX2` and twin `HOST_FIX2`;
- **paper's method alone:** `pos=1 prelax=0`;
- **round-1 host:** `RS.FIX` and `HOST_FIX`, unchanged, so that stored results remain reproducible.

### Modified internal-energy relation

With `V(p) = p / (gamma - 1)` and a slope `M > 1/(gamma - 1)`, the modified relation is
`V_mod(p) = V(p)` for `p >= p_eps` (physical branch) and `V_mod(p) = V(p_eps) + M (p - p_eps)` for `p < p_eps`
(floored branch). It is continuous and strictly increasing. On a branch it is affine,
`V_mod(p) = D_i p + c_i`, with:
- physical branch: `D_i = 1/(gamma - 1)`, `c_i = 0`;
- floored branch: `D_i = M`, `c_i = V(p_eps) - M p_eps`.

### Each Picard iteration (replaces the linear solve of section 9 / `ldo1d::step`)

`h`, `b`, `sig_c` and the matrix `A` are unchanged:
- `(A p)_i = d_i p_i + cp_i p_{Ext(i+2)} + cm_i p_{Ext(i-2)}`;
- `d_i = 1/(gamma-1) + sig_c (h_{i+1} + h_{i-1})`, `cp_i = -sig_c h_{i+1}`, `cm_i = -sig_c h_{i-1}`.

So `A = diag(1/(gamma-1)) + T`. `T` has zero row sums and non-positive off-diagonal entries, also with the clamped
transmissive indices, where coinciding indices add up. The modified system is `V_mod(p) + T p = b`:

1. **Slope (Corollary 1).** `M = max(M0, (V(p_eps) - b_min)_+ / ((1 - theta) p_eps))`, with `b_min = min_i b_i`.
2. **Start.** The start is the Picard iterate entering the solve, `p^0`. For the first iteration this is
   `max(S.p, P_MIN)`, the round-1 start. The starting floored set is `F^0 = {i : p^0_i < p_eps}`.
3. **Newton iteration**, `s = 0, 1, ...`. Solve the branch system
   `J_s p^{s+1} = b - c(F^s)`, with `J_s = A + diag((M - 1/(gamma-1)) 1[i in F^s])` and
   `c(F^s)_i = V(p_eps) - M p_eps` for `i in F^s`, 0 otherwise.
   - **C++.** GMRES with the warm start `p^s` and the Jacobi preconditioner `1 / diag(J_s)`, to `gtol` relative to
     `||b - c(F^s)||`. The floored rows hold entries of about `M p_eps` and dominate that norm, which has two effects:
     - the floored pressures are accurate to about `gtol p_eps`, so the Theorem 1 bound holds to the same relative
       accuracy;
     - the physical rows are solved to `gtol ||b - c||` rather than `gtol ||b||`, that is `||b - c|| / ||b||` times
       less accurately: 86 on LeBlanc, 4e4 with `p_eps = 1e-5`. With the default `p_eps` there is no measurable effect
       on the step: per-step errors 7.1e-11 against 7.8e-11.

     Scaling the floored rows by `1/M` would reverse the trade-off. It was tried: floored pressures then lose about
     `gtol ||b|| / p_eps` relative accuracy (Theorem 1 margin -2.7e-7 `p_eps` at `gtol = 1e-14`), so it is not used.
     A run with a large `p_eps` should use a tighter `gtol`.
   - **Twin.** `p^s + J_s^{-1} (b - c - J_s p^s)`, direct solve. The returned pressure is a separate final solve:
     - `p^0 + J_F^{-1} (b - c(F) - J_F p^0)`, with `F` the floored set of the last Newton iteration;
     - then one Jacobi refinement step `r_i / (J_F)_ii` on the rows of `F`, with `r = b - c(F) - J_F p`, under
       `stop_gradient`.

     The defect form loses about `eps |p^0_i|` absolutely, and a floored row multiplies that by `M`. Measured on the
     periodic rp: a margin of -1.3e-10 `p_eps` before the refinement, -2.6e-16 after.

   Then set `F^{s+1} = {i : p^{s+1}_i < p_eps}`. Stop when `F^{s+1} = F^s`: `p^{s+1}` then solves the modified
   system to the linear-solve accuracy (semi-smooth Newton for a piecewise-linear system; it terminates in finitely
   many steps, Brugnano and Casulli).

   Also stop when `max_i |p^{s+1}_i - p^s_i| <= 1e-13 max_i |p^{s+1}_i|` (`s >= 1`). A cell sitting at `p_eps`,
   where both branches agree, can otherwise flip with the linear-solve error. Stop after `pos_newton` iterations at
   the latest; that solve is counted as non-converged and the last iterate is used.
4. **No clip.** The round-1 `p = max(p, P_MIN)` after the solve is skipped. The solution satisfies
   `min_i p_i >= min(p_eps, p_eps + (b_min - V(p_eps)) / M) >= theta p_eps` (Theorem 1 and Corollary 1). The proof
   uses only zero row sums and non-positive off-diagonal entries of `T`, so it also holds with the transmissive
   boundary rows. This is up to the linear-solve error. At the default `gtol = 1e-10` that error reaches a few `1e-8`
   `p_eps` (stress tests: -2.7e-8 `p_eps`). The bound `pos_margin >= -1e-12 p_eps` of the tests is therefore checked
   with `gtol <= 1e-14`.
5. **Rest of the iteration, unchanged.** The momentum update `q = fq - hdtdx/eps (p_{i+1} - p_{i-1})`, then
   `h = max(gamma p / ((gamma-1) rho_new), 0)` for the next iteration.

**Bit-identity.** If every iterate stays `>= p_eps`, then `F^0` is empty, one Newton iteration is the round-1 solve
(same matrix, right-hand side, warm start and preconditioner), and the skipped clip was a no-op.

### Final pressure (conservative energy update, `ce=1`)

`E^{n+1} = fE - hdtdx (h_last q)_{i+1} + hdtdx (h_last q)_{i-1}` is unchanged. Nothing clips it afterwards; only the
conservative floor relaxation (`prelax=1`, below) changes it.
With `k_new = 0.5 eps q^2 inv_rho` and `pn = (gamma-1) (E^{n+1} - k_new)`, as in round 1:
- if `pn >= p_eps`: `p^{n+1} = pn` (round 1 bit for bit);
- otherwise: `p^{n+1} = p_eps + (e - V(p_eps)) / M_f` (the floored branch of `V_mod^{-1}`), where:
  - `e = E^{n+1} - k_new`;
  - `M_f = max(M_K, (V(p_eps) - e_min)_+ / ((1 - theta) p_eps))`;
  - `M_K` is the slope of the last Picard solve;
  - `e_min = min_i e_i`.

So `p^{n+1} >= theta p_eps` in every cell, and `(rho e)^{n+1} = V_mod(p^{n+1})` with slope `M_f`. On a floored cell
the stored internal energy `E - k` can be small or negative while the stored pressure is the positive surrogate
(paper, Remark 3). The equation-of-state relation is relaxed there only, and nothing is created: header slot 15
(p-floor clips) is 0 by construction.

**Why the final pressure comes from the modified relation and not from a further solve.** The paper assembles
`E = V_mod(p) + k` after a second pressure solve that is followed by no momentum update. The host fix instead updates
`E` in flux form with the final momentum (`ce=1`), whose coupled-step stability and Mach guard are validated
(section 4.1). Keeping that structure leaves every non-floored run bit-identical. The paper's two-stage arrangement
would be a different time integrator that needs its own stability domain.

### Floor relaxation (`prelax=1`; not in the paper)

**Why it is needed.** The modified relation bounds the pressure, not the internal energy `e = E - k`, which is
unbounded below on a floored cell. Kinetic energy that the discrete step creates without paying for it becomes an
internal-energy debt, and conservation charges that debt to the neighbours.

Stress tests used test `rp` with transmissive and periodic boundaries, N = 200 to 1600, cfl 0.1 to 1, and the doses
host, lw and lw with `s2 = 0.75`. With `pos=1 prelax=0` they found two failures:
- **Near vacuum.** Double rarefactions with `u = +-3..5` and periodic collisions and expansions with `u = +-2..10`, at
  cfl 0.1 with the LW doses.
  - 43 of 885 runs end in NaN or run away (3 with `pos=0`). The round-1 network r1 goes from 0 to 13 NaN in 54 runs.
  - The debt grows without bound: `e` reaches -1.9e6 at constant total energy before the NaN.
- **LeBlanc tube** (`rL=1 pL=0.04 rR=1e-3 pR=4e-11 x0=0.25 T=0.9`).
  - The first step accelerates the first light cell to `u ~ 76`; the exact solution never exceeds 0.57.
  - Round 1 clips there, which creates the energy; it then drives a precursor ahead of the shock.
  - `pos=1` instead charges the energy to the heavy gas, about 28 % of its internal energy, which weakens the
    rarefaction.
  - L1(rho) with the host dose at cfl 0.9: 4.2e-2, against 7.1e-3 for round 1.

**Algorithm.** It runs after the conservative energy update and before the final pressure:
- **State.** `rho = rho_new`, `q = q^{n+1}`, `E = E^{n+1}`, `k_i = 0.5 eps q_i^2 inv_rho_i` and `e_i = E_i - k_i`.
- **Triples.** A centre `i` relaxes the triple `c = (i-1, i, i+1)`:
  - periodic: mod N;
  - transmissive: cut to the existing cells, `(0, 1)` for `i = 0` and `(N-2, N-1)` for `i = N-1`.
- **Order.** Pass `p` takes the centres with `i = p (mod 3)`, for passes 0, 1 and 2.
  - With periodic boundaries and `N mod 3 != 0`, the centres whose triples wrap onto those of the first centres get
    passes of their own: for `N mod 3 = 1` centre `N-1` is pass 3; for `N mod 3 = 2` centres `N-2` and `N-1` are
    passes 3 and 4.
  - Periodic `N < 3` and transmissive `N = 1`: nothing.
  - The triples of one pass share no cell, so a pass does not depend on order; each pass uses the values the
    previous pass left.
- **Which centres.** A centre is relaxed when `e_i < 0` (current value) and `Krel > 0`, where `m = sum rho`,
  `Q = sum q`, `K = sum k` over `c` (summed in the order of `c`), and `Krel = K - 0.5 eps Q^2 / m`. `Krel` is the
  triple's kinetic energy relative to its mass-weighted mean velocity `ub = Q / m`.
- **How far.** Relaxing all velocities of the triple by the fraction `beta` toward `ub` releases `Krel beta (2 - beta)`.
  With `need = -e_i`, `beta = 1` if `need >= Krel`, else `beta = 1 - sqrt(1 - need / Krel)`, which releases exactly
  the debt.
- **Momentum.** `q_j' = q_j + beta (rho_j ub - q_j)` for every cell of `c` but the last; the last gets `Q` minus the
  others (accumulated in the order of `c`). Then `k_j' = 0.5 eps q_j'^2 inv_rho_j`.
- **Energy.** The released energy `R = sum (k_j - k_j')` (in the order of `c`) goes to the centre:
  `E_i' = E_i + (k_i' - k_i) + R`. The neighbours keep their internal energy: `E_j' = E_j + (k_j' - k_j)`.

The final pressure above then uses the relaxed `E` and `k`, including `e_min` and `M_f`.

**Properties.**
- **Conservation.** Mass is untouched. Each relaxed triple keeps its momentum exactly (`Q` minus the others) and its
  energy to round-off, so the step stays exactly conservative.
- **No heating beyond the debt.** The released energy is the debt, or the triple's whole relative kinetic energy if
  that is smaller. So the centre ends at `e_i = 0` (or still below), and no cell is heated by the relaxation.
- **Velocity.** Every velocity moves toward the triple's mass-weighted mean, which the heavier cells dominate. So the
  spurious velocity of a light cell is taken out rather than handed to a light neighbour. It is a partially inelastic
  collision of the three cells: a local, momentum-conserving dissipation, as small as the debt allows.
- **Energy of the neighbours.** A neighbour keeps its internal energy to round-off. Its kinetic energy can rise or
  fall, and its total energy follows.
- **Where it acts.** Only on cells with `e < 0`, which would otherwise be floored. A run in which no internal energy
  goes negative is the `prelax=0` run bit for bit: in the C++, and in every forward value of the twin (state, steps,
  Stats, rollout loss). The twin's reverse-mode gradients agree only to round-off (at most 4e-14 relative), because
  XLA compiles the backward pass differently.
- **Round-off sensitivity.** The triggers `e < 0` and `Krel > 0` are discontinuous at round-off level, like the FCT
  factor (section 9). Under jit, XLA may contract `E - k` into an FMA, so a decision can differ from the C++ where
  `|e| ~ ulp(k)`. Op by op the twin is `relax_floored` bit for bit (unit test: 240 random states, N = 1 to 202, both
  boundaries); under jit the values differ by at most 1 ulp. The golden test's op-by-op fallback covers decision flips.
- **Counters.** The relaxation can lift a cell above `V(p_eps)` before the final pressure. Such a cell is not counted
  in `pos_floored_final`, and if no solve floored either, the run shows no floored cell at all while it differs from
  `pos=0`. So a bit-identity test against `pos=0` must also require `pos_relax_cells = 0`.
- **Pressure bound.** Theorem 1 and Corollary 1 concern the solve and are unaffected; the final pressure stays
  `>= theta p_eps`.

**Why triples and the debt limit.** A first version relaxed each face that had a cell with `e < 0`, pairwise, all the
way to the pair's common velocity, and gave all the released energy to the cells with `e < 0`. A stress test on 3,294
runs found two problems with it:
- **Silent failures.** The pair could hand a light debt cell's spurious velocity to a light neighbour with `e >= 0`,
  which was never relaxed again. Full relaxation also released far more than the debt and overheated light cells,
  which then drove the next spurious acceleration. There were three silent failures (finite but wrong), for example
  periodic `u = +-10`, N = 400, cfl 0.9, lw: peak |u| 7.9e8, final debt -150 against a total energy of 50. Round 1 and
  `prelax=0` handled these three cases cleanly.
- **Cold expansions.** In a cold 123 problem (`rho = 1`, `p = 1e-6`, `u = -+0.5`) a round-off debt of -2e-8 fully
  relaxed the diverging centre pair, releasing 6.5e-3 per cell and heating the centre 2600-fold: L1(p) up to 1491
  times round 1.

The triple, debt-limited rule removes both. On the stress grid (11 problems, N = 200, 400, 800, cfl 0.1 to 0.9, doses
host, lw and lw `s2 = 0.75`; 495 runs per host):

| host | hard failures | runaways (peak |u| > 10 x exact) | runaways in cells with `rho >= 1e-3 rho0_min` | worst peak / exact |
|---|---|---|---|---|
| round 1 (`pos=0`) | 1 | 88 | 50 | 1e6 |
| paper's method alone (`prelax=0`) | 29 | 99 | 52 | 4e6 |
| pairwise full relaxation | 0 | 28 | 2 | 7.9e7 |
| triple, debt-limited (this rule) | 0 | 17 | 0 | 32.5 |

The geometric-mean L1 ratios against round 1 are the same for the triple and pairwise rules:
- **Density and pressure.** LeBlanc 0.51 (rho) and 0.43 (p), rptwoshocks 0.76 and 0.81, double rarefactions 0.96 to
  1.03, blast 1.00.
- **Velocity.** L1(u) of the double rarefactions is 1.09 to 1.14 with the triple rule, against 0.90 to 0.98 with the
  pairwise rule. It includes the vacuum cells.

On the cases that broke the pairwise rule the triple rule gives:
- **Periodic u = +-10, N = 400, cfl 0.9, lw.** Peak |u| 58 and debt -0.01, against 7.9e8 and -2.6e6.
- **Six-jump periodic collisions, u = +-5.** Peak |u| 16 and 55, energy conserved to 3e-15.
- **The cold 123 problem.** L1(p) 9.6e-8, the same as round 1 (7.9e-8) and `prelax=0` (9.5e-8).

**Also measured** with the triple rule:
- **Formerly failing near-vacuum cases.** Every near-vacuum configuration that failed with `prelax=0` completes.
  Periodic energy is conserved to 1e-14; round 1 changes it by +3 % to +14 %, and by +1e8 in one run.
- **LeBlanc.** L1(rho) is 4.3e-3 with the host dose at cfl 0.9 and 3.0e-3 with lw. For comparison: `prelax=0` gives
  4.2e-2 and 5.4e-2, round 1 gives 7.1e-3 and 1.2e-2. Round 1's precursor is gone.

### Pressure of a stored state

C++ `ldo1d::cell_pressure`, twin `pres_state`. With `pos=1`:
- if `(gamma-1) (E_i - 0.5 eps q_i^2 / max(rho_i, RHO_MIN)) >= p_eps`: `imex1d::pres(rho_i, q_i, E_i, eps)`;
- otherwise: the stored `S.p_i`.

Without `pos`, it is `imex1d::pres` as before. It replaces every round-1 use of `imex1d::pres` on the state:
- `run()`: the sound speed for dt, and the cell Mach number of the Mach guard;
- `advective_flux`: the cell Mach numbers and the feature pressure `pc`;
- the EV entropy.

So a floored cell is supersonic for the guard (`c ~ sqrt(gamma p_eps / (eps rho))`). The initial state is unchanged
(`S.p = imex1d::pres` of the initial data).

### Diagnostics

`Stats` and twin `info`, printed by `main_ldo1d` on a `positivity:` line (the header has no free slot):
- `pos_floored_solve`: cells with `p < p_eps` after each solve, summed over solves;
- `pos_floored_final`: cells on the floored branch of the final pressure, summed over steps;
- `pos_newton`: Newton iterations, summed;
- `pos_newton_max`: the largest per solve;
- `pos_nonconv`: solves that hit `pos_newton`;
- `pos_min_p`: smallest pressure of any solve or final pressure;
- `pos_margin`: the smallest Theorem 1 margin, `min_i p_i - min(p_eps, p_eps + (b_min - V(p_eps)) / M)` over solves;
- `pos_M_max`: the largest slope used, `M` of the solves and `M_f` of the final pressures;
- `pos_relax_cells`: relaxed centres (cells with `e < 0` whose triple was relaxed), summed over steps;
- `pos_relax_energy`: kinetic energy converted into internal energy by the relaxation, `sum R dx` over steps.

### Twin gradient

What is held fixed:
- the floored set: `stop_gradient` on the branch search, which runs in a `lax.while_loop`;
- the slopes `M` and `M_f`;
- the refinement step;
- the set of relaxed centres (the masks).

The pressure is the solution of that branch's linear system, differentiated through the linear solve. It is the
implicit derivative at fixed `M`, exact where `M = M0`; where Corollary 1 sets `M`, the `dM` term is dropped, which
changes the jvp by at most about 2e-7 relative. A floored cell's pressure depends on the data only at O(1/M). The
relaxation is differentiated as written, on its fixed set of centres; its `beta` (a square root) is guarded where it
is not used, so no NaN enters a gradient.

### Tests

**Golden test** (`learned/golden_test.py`, part 7).

Setup:
- N = 200 and each test's default T;
- the C++ runs with `gtol=1e-14 grestart=N+8 gmaxit=100000`;
- doses lw and net (`netio.init_random(seed=1)`) on each case, plus lw with `s2 = 0.75` on rptwoshocks at cfl 0.25;
- every case runs with the round-2 host `RS.FIX2` / `HOST_FIX2` (`prelax=1`), and the lw cases also with `prelax=0`.

Cases:
- rptwoshocks at cfl 0.25 and 0.1 (thousands of p-floor clips in round 1);
- dblrare;
- test `rp` with `uL = -3, uR = 3` (rho = 1, p = 0.4, near-vacuum);
- test `rp bc=periodic` with `uL = 2, uR = -2, p = 0.1` (a collision and an expansion in one periodic box);
- test `rp` with `uL = -3, uR = 3`, p = 0.4, at cfl 0.1 with lw and `s2 = 0.75`, which ends in NaN with `prelax=0`;
- the LeBlanc tube at cfl 0.9 with the host dose, N = 400 (C++ only).

What it checks:
- teacher-forced steps against the C++, with the section 10 tolerances, and in addition on cells with C++ next-state
  `p < p_eps`: `|p_twin - p_C++| <= 1e-10 p_eps`, identical floored sets, and per-step Newton, floored and relaxed
  counts summing to the C++ totals;
- 0 p-floor clips;
- `pos_min_p >= theta p_eps (1 - 1e-12)`;
- `pos_margin >= -1e-12 p_eps`;
- `pos_nonconv = 0`;
- on periodic runs, mass and energy conserved to 1e-13 relative, and momentum to 1e-13 relative to `sum |q| dx` of
  the initial state (of the final state where the gas starts at rest: the blast);
- every golden case that floors and relaxes nothing (`pos_floored_solve = pos_floored_final = pos_relax_cells = 0`)
  is identical with `pos=0` and `pos=1`, in both implementations (C++ output file; twin state, step count and Stats);
- the rp cfl 0.1 case completes with max|u| <= 2 max|u_0| over the whole run (the final state alone would not catch a
  transient: round 1 reaches 66 at t = 0.014 but ends at 2.0);
- LeBlanc with `prelax=1` has `L1(rho) <= 6e-3` against the exact solution.

**Gradient check with floored cells.** Part 5 adds a `HOST_FIX2` case on an asymmetric flooring problem:
- `rp rL=1 uL=-2.8 pL=0.4 rR=0.8 uR=3.1 pR=0.3`, N = 50, full T, dose net `init_lw`;
- loss with rho, p and q;
- it asserts `pos_floored_solve > 0` and applies the section 10 targets (1e-5 against finite differences, and
  `grad . v = jvp` to 1e-10).

Mirror-symmetric flooring problems are unsuitable: their finite differences are dominated by round-off FCT jumps at
the symmetry plane, with and without positivity.

**New test `rp`** (`main_ldo1d`, twin). A Riemann problem on [0, 1] with keys:
- `rL uL pL rR uR pR` (default: Sod);
- `x0` (0.5), `T` (0.2), `bc=transmissive|periodic` (transmissive);
- with periodic boundaries the jump at `x0` is joined by a second one at x = 0;
- eps = 1, cfl 0.4 as the other Riemann tests.

## 12. Output mapping on the exact joint set (round 2)

Round 1 mapped the network outputs onto the product set `[nu^2, mu_hi] x [-3, s2_hi]`, `s2_hi = 3/4 (1 - nu^2)`,
through `tanh`. That has two consequences:
- **The corner is out of reach.** The corner `(nu^2, s2_hi)` was reached only asymptotically: R1 sat at
  `s2 = 0.99 s2_hi`, and R2 needed `z1 ~ 6`.
- **Larger dispersion coefficients are excluded.** The exact joint set admits larger dispersion coefficients. They
  cancel more of Lax-Wendroff's phase error, at the price of the least extra dissipation `mu_min(nu, s2) - nu^2`
  (`ROUND1.md`, "Linear headroom").

With constant doses on the frontier, `s2 = c (1 - nu^2)` with `mu = mu_min(nu, s2)`, the best `c` depends on the
problem and the resolution. The sweep below ran on the round-1 host, with `c` on the grid
{0.75, 0.85, 0.95, 1, 1.1, 1.25}, over the 17 suite cases other than CollidingPulses, Blast and the contacts at
p = 1e3 and 1e5:

| problem | best c | L1(rho) / S2MAX at that c |
|---|---|---|
| Lax, Toro3, Toro4 | 1.25 (the top of the grid) | 0.88-0.92 |
| contact | 0.95-1.0 | 0.91 |
| smooth, cfl 0.4, N = 100 / 200 / 400 | 0.85-0.95 | 0.78 / 0.83 / 0.92 |
| smooth, cfl 0.95 | 0.75 (the corner) | 1.00 |
| CollidingStreams, TwoRare | 0.75 (the corner) | 1.00 |

"Best c" is the best grid value. For Lax, Toro3 and Toro4 it lies at the top of the grid, so larger values (up to the
cap 1.45) are not ruled out. The best single constant on the grid, `c = 0.85`, gives 0.968 of S2MAX (geometric mean of
L1(rho)) on those 17 cases, and 0.968 on all 21 suite cases on the round-2 host (`evaluate.py`, LW+s2f0.85). A
per-face choice is what the network is for.

### Mapping

Key `map2=1`: C++ `Params::map2`, twin `Opts.map2`. The default is 0, the round-1 mapping. It applies to `dose=net`.

Refused (`check_config`, `Opts.validate`):
- `picard=2`;
- `closure=mk`;
- any dose other than `net`: map2 is the network's mapping, and the constant control on the exact set is `s2f`.

Per face, with `x0 = min(nu, 1)` (feature `x[0]`) and `n = 1 - x0^2`:

- **s2 range.**
  - `s2_lo = -3`, the corner `s2_c = 0.75 n`, and the cap `s2_cap = c_cap n` with `c_cap = 1.45` (`kS2CapFactor`).
  - The cap lies below the upper fold for every `x0`: `s2_max_1d(x0) / n` decreases from infinity at `x0 = 0` to
    1.5 at `x0 -> 1`. So the exact band is never empty, contains `mu = x0`, and stays away from the fold, where it
    collapses to a point and `mu_min` is not differentiable.
  - In floating point the fold test is ill-conditioned near `x0 = 1`, where `s2_max_1d(x0)` and the cap both vanish
    like `1 - x0`. `bands1::band_1d` declared the band empty below the cap for `x0` within 3.3e-15 of 1: 9 of the last
    2e6 doubles below 1 at `s2 = 1.45 n`, 3 at `1.4 n`. Such a face is the fastest face of a cfl = 1 run: on smooth at
    cfl 1 and N = 100, 16 to 28 of the 98 steps after startup (depending on the dose) have a face with
    `0 < 1 - x0 < 3.3e-15`. There `viol_joint` became infinite, the network dose gave NaN where `a <= 0` (and
    `mu = mu_upper` where `a > 0`), and `s2f` gave `mu = mu_upper`. So neither implementation evaluates the fold (next
    item).
- **s2.** The corner is interior and reached at `z1 = 0`, with an O(1) slope on both sides:
  - `z1 >= 0`: `s2 = clamp(s2_c + n z1, s2_lo, s2_cap)`;
  - `z1 < 0`: `s2 = clamp(s2_c + (s2_c - s2_lo) z1, s2_lo, s2_cap)`.
- **Level.** `a = clamp(z0, -1, 1)`, a hard clamp, so the frontier `a = -1` is reached exactly.
- **mu.** `[lo, hi] = ldo1d::band_capped(x0, s2)`; the twin's `bands_jax.band_capped` has the same closed forms and
  brackets, with its own edge solver:
  - closed forms in the Lax-Wendroff and Lax-Friedrichs ranges (as `band_1d`);
  - elsewhere, the edge of `{Psi <= 0}` bracketed by `[x0^2, x0]` (lower) and `[x0, 1]` (upper), which is never empty.
    The C++ finds it with `bands1::detail::convex_edge` (Newton, probing, bisection), the twin with 64 bisection steps
    and one Newton step;
  - in C++ it equals `band_1d` bit for bit wherever `1 - x0 >= 1e-14` and `x0 >= 1.2e-30` (no difference on 3.8e6
    sampled points with `x0 >= 1e-20` and on 6e5 with `x0` in [1e-30, 1e-20], where differences appear only below
    1.12e-30). Below that the two stop at different points above the edge, but no face of a run gets there
    (`x0 >= 1e-27 / dx`: `dt > 1e-13`, `smax >= 1e-14`). Closer to 1 the sampled differences stay below 2e-15;
  - the C++ and the twin agree to about 3e-15 (largest sampled differences: 2.9e-15 at `s2 = 1.45 (1 - x0^2)` with
    `1 - x0` ~ 1e-12 .. 1e-9, 2.4e-15 for `x0` within 1e-13 of 1). The edges are ill-conditioned near the cap, where
    both are within 1.7e-15 of 60-digit references.

  The mapping from the band:
  - `mu_lo = lo`, which equals `x0^2` for `s2 <= s2_c`;
  - `mu_top = min(mu_upper(P, nu), hi)`;
  - `mu_mid = clamp(x0, mu_lo, mu_top)`, the host level kept inside the band;
  - `a <= 0`: `mu = mu_lo + (a + 1)(mu_mid - mu_lo)`;
  - `a > 0`: `mu = mu_mid + a (mu_top - mu_mid)`;
  - and `s_eff = mu / lam`.

  For `s2 <= s2_c` this equals round 1's `s_of_level` in exact arithmetic (`mu_lo = nu^2`, `mu_mid = nu`,
  `mu_top = mu_upper`). It is not bit-identical, since `mu / lam` rounds differently.
- **Startup steps.** The host dose, as before (`a = 0`, `s2 = 0`, `s_eff = s_of_level(0) = smax`).
- **Initialisation.** `netio.init_lw` with output biases `(-1, 0)`: S2MAX up to the output weights. With zero output
  weights (`train.py --round 2`) it is S2MAX to round-off per step.
  - With converged pressure solves (`gtol = 1e-14`) the final states agree to 6e-14 on sod and smooth.
  - At the default `gtol`, a 1-ulp difference grows with the pressure-solve error on smooth (3e-12). Where an FCT
    decision at round-off flips, the difference becomes visible: dblrare 6.9e-3 (one flip at the symmetry plane,
    7.8e-15 with `fct=0`), rptworare 2e-6.

**Constant control.** Key `s2f=<c>`: C++ `Params::s2_frontier`, twin `Opts.s2_frontier`, NaN (off) by default. It
applies to the doses `host`, `lw`, `lxf` and `const`:
- `s2 = clamp(c n, s2_lo, s2_cap)`;
- `mu = clamp(lam s_of_level(a), mu_lo, mu_top)`: the dose's round-1 level, raised to the frontier where it lies below
  it.

For example, `dose=lw s2f=0.85` is the best single constant above, and `dose=lw s2f=0.75` is S2MAX to round-off per
step.

Refused:
- with `dose=net` or `dose=ev`;
- with `s2=` (`s2_const != 0`);
- non-finite values (NaN is `Params::s2_frontier`'s "off" value, so `main_ldo1d` refuses `s2f=nan` in its key
  parser);
- with `picard=2` or `closure=mk`.

### Why it stays admissible

`(mu, s2)` lies in the exact joint set `A(nu)` by construction. FCT and the low-order flux are unchanged:
- `s_low = max(s_eff, smax)`;
- the anti-diffusive part `ds Delta U - (1/6) s2 B2` is limited with one factor per face.

So the effective pair is a convex combination of `(lam s_low, 0)` and `(mu, s2)`. Both lie in `A(nu)`, and `A(nu)` is
convex (`bands/FIRST_ORDER.md`).

`viol_joint` keeps checking it, with `band_capped` in both implementations under the round-2 mapping:
`s2_eff = alpha s2` stays in the mapped range.

### Coupled-step stability and the Mach guard

The coupled step is linearly stable on the extended set inside the round-1 validated domain (`nu <= nu_limit(M)`).
This was checked with the model of `verify_prototype.coupled_matrix` (`picard=3`, `ce=1`):
- `nu` in {0.05 ... 0.99}, `M` in {1e-3 ... 20}, `phi` on 541 points;
- both band edges `mu_min` and `mu_max` at 10 values of `s2` from `s2_c` to `2 n`;
- result: max spectral radius - 1 <= 1.4e-13, against <= 1.4e-12 at the round-1 corner.

So the Mach guard is unchanged. `verify_prototype` adds the C++ one-step Fourier matrix at frontier points: spectral
radius `<= 1 + 1e-9` inside the domain.

### Twin

`learned/bands_jax.py`, `band_capped(x0, s2)`:
- **Bracketing.** On the mapped range `s2 <= 1.45 (1 - x0^2)`, `mu = x0` is admissible: checked on a grid of `x0` and
  `s2 / n` in [0.75, 1.45], where `x0` lies inside the band. So `x0` brackets both edges, `[x0^2, x0]` and `[x0, 1]`,
  and the fold is not needed.
- **Edges.** The closed forms apply in the Lax-Wendroff and Lax-Friedrichs ranges. Elsewhere 64 bisection steps run
  under `stop_gradient`, followed by one differentiable Newton step on `Psi`, which gives the exact implicit
  derivative.
- **Accuracy.** Values agree with the C++ `band_1d` to 6.7e-16 on the 5250 points of the band table in that range,
  and with `ldo1d::band_capped` to about 3e-15 on random samples (largest differences at the cap and for `x0` within
  1e-13 of 1, where the band is that narrow). Against a 40-digit
  reference, the derivatives of the edge solver are accurate to 1.3e-10 (`s2`) and 1.6e-11 (`x0`); float64 central
  differences resolve only 1.3e-7 and 1.3e-6 near `x0 = 1`.
- **Gradients.** They are finite also on the masked branches where the closed form applies. `psi` takes its
  discriminant's square root with a NaN-free derivative.

`mu_min_1d`, `mu_max_1d` and `s2_max_1d` (with the fold) remain for general use.

**Gradient of the clamps (`Opts.clamp_grad`, round 3; training only, no C++ key).**
- **Values.** Both settings compute the same clamps with the same operations, so every value is bit for bit the same
  as the C++.
- **`exact` (default).** The clamp's own derivative: zero for a clamped value.
- **The problem with `exact`.** The level starts on the frontier (`z0 = -1`). Faces that would like less dissipation
  push it below -1, where its derivative vanishes, and through the shared weights they pull the other faces down too.
  So after a few iterations of round 2 the level channel was dead on 92-100 % of the faces (raw `z0` well below -1),
  and faces where more dissipation would help could no longer raise it.
- **`pass`** (`twin.clamp_pass`, a `jax.custom_vjp`). The reverse-mode derivative passes the cotangent `g` to the
  clamped value only when a gradient-descent step would move it back inside:
  - below the lower bound, `min(g, 0)`;
  - above the upper bound, `max(g, 0)`;
  - the active bound receives `g` (the cap `1.45 (1 - x0^2)` depends on `x0`).

  It is applied to the level clamp `[-1, 1]` and to the s2 clamp `[-3, 1.45 (1 - x0^2)]`.
- **Scope.** `pass` has no forward-mode rule, so the golden gradient checks (JVP) use `exact`. It needs `dose='net'`
  with `map2=True`.

### Tests

- **Golden test (part 8).** `map2=1` with a random network (`init_random(seed=1)`), and `init_lw` biases `(-1, 0)` with
  zero output weights (S2MAX):
  - teacher forcing against the C++, for the round-1 cases and the positivity cases;
  - the gradient check of part 5 with `map2=1`:
    - on the asymmetric rp of section 11, with output biases (-0.9, 0.3): 29 floored solve cells, 8 relaxed cells, s2
      beyond the corner everywhere. The part-5 network clamps `a` at -1 under map2 and floors only 2 cells.
    - on sod with biases (-0.5, 0.3);
  - `s2f` = 0.85 and 1.45 with `dose=lw` on sod, lax, toro3 and smooth (cfl 0.4 and 1); `s2f=0.75` and S2MAX on
    every part-8 test (the corner network and `s2f=0.75` must reproduce S2MAX);
  - smooth at cfl = 1 with every dose of the part (the fastest face has `x0` within a few 1e-15 of 1).
- **verify_prototype (check 9):**
  - `viol_joint <= 1e-14`, on the suite cases and smooth at cfl = 1 (with `band_1d`, random network 2 gave NaN there
    and `s2f = 1.25, 1.45` and 3 gave `viol_joint = inf`);
  - FCT bounds;
  - S2MAX reproduced by the corner network and by `s2f=0.75`, to 1e-12 on sod and smooth with converged pressure
    solves (other cases reported);
  - the C++ Fourier matrix at frontier points (`dose=lw s2f=c`, `c` in {1, 1.45}) inside the validated domain;
  - the refusals.

## 13. FCT bounds at smooth extrema (round 3)

The Zalesak FCT of section 5 keeps the limited density of cell `i` inside

    rho_i^max = max of rho^n and rho^L over {i-1, i, i+1},   rho_i^min = max(RHO_MIN, min of the same).

A smooth maximum moving across the grid raises the largest cell average: a parabola with second difference `d`
(`d = rho_{i-1} - 2 rho_i + rho_{i+1}` of its cell averages), translated by `nu` cells in one step, raises it by
`(|d| / 2) nu (1 - nu)` when it starts on a cell face (up to `|d| / 8`). The plain bounds forbid that, so FCT clips
smooth extrema, step after step (terracing). On the smooth suite case at cfl 0.4 this costs S2MAX 9-20 % of its L1
error (N = 100-400; FCT off: 0.909, 0.842, 0.796 of FCT on), concentrated at the maxima; at cfl 0.95 nothing. On a
single-mode entropy wave of amplitude 1e-3 at eps = 1 it costs nothing measurable, but at M = 0.05 and amplitude 0.3
the relaxation below reduces S2MAX's error by 4-8 % at cfl 0.5 and by 26-33 % at cfl 0.9 (N = 50-200;
`learned/ROUND3.md`, section 7.1).

### Relaxed bounds (`fctrelax=<kappa>`, `Params::fct_relax`; `fctratio=<sigma>`, `Params::fct_relax_ratio`)

Off by default (`kappa = 0`): then nothing below is evaluated and every result is unchanged bit for bit. With
`kappa > 0`, per step, from `rho^n` (the stored density, not floored; the boundary extension `Ext` of the host for
every index below):

    d_i = rho_{i-1} - 2 rho_i + rho_{i+1}                                  (evaluated left to right)
    c_i = min(d_{i-1}, d_i, d_{i+1})  if all three > 0
          max(d_{i-1}, d_i, d_{i+1})  if all three < 0                     (minmod: the curvature has one sign over
          0                           otherwise                            the five cells i-2..i+2)
    c_i = 0  if |c_i| < sigma max(|d_{i-1}|, |d_i|, |d_{i+1}|)             (smooth curvature only; default sigma = 1/2)
    c_i = 0  if the boundary is transmissive and i < 2 or i > N - 3        (the stencil i-2..i+2 inside the domain)
    max_j = rho_j >= rho_{j-1} and rho_j >= rho_{j+1},   min_j = rho_j <= rho_{j-1} and rho_j <= rho_{j+1}
    rho_i^max = rho_i^max - kappa c_i   if c_i < 0 and (max_{i-1} or max_i or max_{i+1})
    rho_i^min = rho_i^min - kappa c_i   if c_i > 0 and (min_{i-1} or min_i or min_{i+1})     (before the RHO_MIN floor)

and the FCT of section 5 runs with these bounds (the ratios `Q^+- / P^+-`, the factor per face, the bound check
`fct_viol` of header slot 16).

- **Why the conditions.** Without the ratio test (sigma = 0), the relaxation acted on the dispersive wiggles behind
  shocks: their curvature has one sign over three cells, and a relaxation proportional to it lets them grow step by
  step. On the 10 Riemann problems of the suite (N = 400) with LW-FCT, S2MAX, the control `s2f=0.85` and r3, and
  kappa in {1/8, 1/4, 1/2, 1}, 124 of the 160 combinations got worse:
  - Lax 12-41 %, Toro5 17-77 %;
  - RP0 1.5-2.0 times, and 55-187 times in three combinations;
  - Toro3 with LW-FCT at kappa = 1/8 did not reach T: its time step collapsed.
  The ratio test is a smooth-extremum test like MOOD's `u2` detection (Diot, Clain and Loubere 2012): curvatures of
  one sign and of comparable size (sigma = 1/2 is this operator's choice).
  - For the cell averages of a cosine with `m` cells per wavelength, the test passes at the cell of the maximum for
    `m >= 6` when the maximum sits at the cell's centre (ratio `cos(2 pi / m)`), and for `m >= 9` wherever it sits (on
    a face: 0.53 at `m = 9`, 0.41 at `m = 8`). It fails for `m <= 5`, the 2-5-cell wiggles.
  - When the maximum crosses a face, the cell that has to rise is often the neighbour, whose ratio is lower. Translated
    exactly by `nu` (100 phases x 49 values of `nu`), every rise above the plain bound is covered for `m >= 12`. At
    `m = 11, 10, 9` respectively 5 %, 19 % and 42 % of them are not, with shortfalls of at most 0.013, 0.05 and 0.11
    `|d|`.
  - On Lax and Toro3 (LW-FCT, N = 400) the cells that meet the other conditions have median ratios 0.20 and 0.11 on the
    plain runs, and 2 % of them reach 0.75. On Lax without the ratio test the median is 0.30 and 5-7 % reach 0.75.
- **Only next to an extremum.** In monotone regions the plain bounds do not bind; the extremum condition keeps the
  relaxation away from the feet and tops of smeared jumps, where the curvature has one sign over a few cells.
- **Not at a transmissive boundary.** The clamped extension repeats the boundary value, so a monotone profile looks
  like an extremum at the boundary cell and `d_0 = rho_1 - rho_0` is a first difference. Without the last condition
  the relaxation acted there (RP0 with S2MAX: final density changed by up to 4.6e-5 absolute, 5e-8 relative; found
  in review).
- **The amount.** `kappa |c|` with `kappa >= 1/8` covers the exact translation of a parabola for every `nu`
  (`|c| = |d|` for a parabola). Nothing else bounds the excess; there is no relative cap.

### What it changes

- The limited density respects the relaxed bounds (`fct_viol` to round-off); positivity is unchanged
  (`rho^min >= RHO_MIN`).
- Conservation, the face factors `alpha_f in [0, 1]` and the effective pair `(mu_eff, s2_eff)` inside the joint set
  (section 5) are unchanged: the relaxation changes only how far `alpha_f` may go toward 1.
- The density may now exceed the plain local bounds by up to `kappa |c|` per step at a smooth extremum (reported).

### Diagnostics (C++ only; `Stats::relax_cells`, `Stats::relax_excess`)

With `kappa > 0` `main_ldo1d` prints `fct relaxation: kappa=.. relax_cells=.. relax_excess=..`: the cells whose bound
was relaxed, summed over steps, and the largest excess of the limited density over the plain bounds, relative to
`max(1, |rho^max|)`, over all cells and steps. `relax_cells` counts every relaxed bound, whether or not it binds: also
in the startup steps (no anti-diffusive flux), at round-off-level curvature, and a lower bound floored back to
`RHO_MIN`.

### Twin

`Opts.fct_relax` and `Opts.fct_relax_ratio` (`parse_keys`: `fctrelax=`, `fctratio=`), the same operations in the same
order (`mx - kappa c`, `mn - kappa c`). The conditions are discrete (no gradient); the relaxed bound enters the Zalesak
ratios, so with `fct_grad = 'reg'` the pad `fct_grad_delta * mx` uses the relaxed `mx`.

### Refused

`kappa` negative or not finite; `kappa > 0` with `fct=0`; `sigma` outside [0, 1]; a malformed number (exit status 2 in
`main_ldo1d`, `ValueError` in the twin).

### Tests

- **Golden test (part 9).** `fctrelax=0.25` (sigma 1/2) with LW-FCT, S2MAX and the random network `net1` under map2,
  round-2 host, N = 200: smooth at cfl 0.4 and 0.95, sod, lax, toro3 and the periodic rp of part 7.
  - Teacher forcing against the C++ as in part 2.
  - On smooth flow with LW-FCT and S2MAX the relaxation must change the final density (by more than 1e-6).
  - With `kappa = 1e-300` cells are selected but no bound moves, so the output file must be the plain run's bit for bit.
  - Part 5 has a gradient problem with the relaxation (smooth at cfl 0.4, map2).
- **verify_prototype (check 10).** On the suite cases of check 9, smooth N = 200, colliding and blast, with LW-FCT,
  S2MAX and a random map2 network:
  - the relaxed FCT bounds, the band, the joint set, the domain, finite states, conservation on the periodic tests;
  - on smooth at cfl 0.4 a changed result (LW-FCT and S2MAX) and S2MAX's gain (L1 at most 0.95 of the plain run's);
  - `fctrelax=0` and `kappa = 1e-300` writing the plain run's output file;
  - the refusals.

## 14. Level over the whole band (round 4)

Under the round-2 mapping (section 12) the level is piecewise linear with the host level `mu_mid = clamp(x0, mu_lo,
mu_top)` at `a = 0`. Where the flow is at rest, `x0 = nu = 0`, so `mu_lo = mu_mid = 0` and every `a` in [-1, 0] gives
`mu = 0`: the level has no effect up to its midpoint, and no derivative there either. That is where dissipation is
missing: behind the shocks of a symmetric collision the gas is at rest, the frontier has no dissipation at all, and the
grid-scale noise that the shocks leave stays where it is (`learned/ROUND3.md`, section 5; `learned/ROUND4.md`).

### Mapping

Key `map3=1`: C++ `Params::map3`, twin `Opts.map3`; default 0. It applies to `dose=net` and replaces `map2`. Everything
of section 12 holds unchanged (the s2 range and mapping with the corner at `z1 = 0`, the hard clamp
`a = clamp(z0, -1, 1)`, the band `[mu_lo, mu_top]` from `band_capped`, the startup steps) except the level:

    mu = min(mu_top, mu_lo + (0.5 (a + 1)) (mu_top - mu_lo)),     s_eff = mu / lam

(evaluated in this order; the `min` keeps round-off from exceeding `mu_top` at `a = 1`). So `a = -1` is the frontier,
`a = +1` the top of the band, and the level is linear between them at every face, with slope `(mu_top - mu_lo) / 2`:
at rest `mu = (a + 1) / 2`, where map2 gives 0 up to `a = 0` (measured in the C++ on a uniform state at rest, a = -1,
-0.5, 0, 0.5, 1: map3 `mu` = 2.5e-29, 0.25, 0.5, 0.75, 1; map2 2.5e-29, 2.5e-15, 5e-15, 0.5, 1).

- **The corner is unchanged.** `z = (-1, 0)` gives `(mu, s2) = (mu_lo, s2_c)` as under map2, so the 9-input network
  `netio.init_lw9` with output biases `(-1, 0)` and zero output weights is S2MAX to round-off per step (final states
  within 6e-14 on sod and smooth with converged pressure solves).
- **The same admissible set.** The pairs `(mu, s2)` that map3 can reach are those of map2: for every `s2` of the
  mapped range, `mu` in `[mu_lo, mu_top]`. So admissibility (section 12, "Why it stays admissible"), `viol_joint`, the
  validated stability domain and the Mach guard carry over unchanged; only the parametrisation of the band differs.
- **A level of the same `a` means more dissipation than under map2** wherever `mu_mid < (mu_lo + mu_top) / 2`, i.e. for
  `a` in (-1, 1) at small `nu`. A network trained under one mapping must be run under it (`evaluate.py --level-map`).

Refused (`check_config`, `Opts.validate`): `picard=2`; `closure=mk`; any dose other than `net`; `map2=1` and `map3=1`
together.

### Round-4 host

`run_suite.FIX2 + fctrelax=0.25` (twin: `HOST_FIX2` with `fct_relax=0.25`): the round-2 host with the relaxed FCT
bounds of section 13 (sigma 1/2). Round-4 networks are trained and evaluated on it, and so are their baselines.

### Twin

`Opts.map3`; the level formula with the same operations in the same order. `Opts.clamp_grad = 'pass'` (section 12)
applies with `map2`, `map3` or `map4` (section 15). The number of features follows the network (`twin.features(..., n_feat)`), and the dump
of `step(..., diag=True)` has 16 fields with a 9-input network (`DUMP_FIELDS9`).

### Tests

- **Golden test (part 10).** The random 9-input network `net9` (`init_random(sizes=SIZES9, seed=1)`) and the 9-input
  corner network with `map3=1` on the round-4 host, N = 200: sod, lax, toro3, smooth at cfl 0.4 and 0.95, contact, and
  rptwoshocks at cfl 0.25 (the pressure floor and the floor relaxation under map3: 717 floored cells).
  - Teacher forcing against the C++ as in part 2, and the dump with `x8`.
  - `x8` on single Fourier modes (4 to 200 cells per wavelength) in the C++ and the twin against
    `1 + log2(sin^2(pi k / N)) / 10`, and bit-for-bit mirror symmetry on a random periodic density.
  - The corner network's final state against S2MAX on the same host (C++).
  - Not in the part: the periodic rp of part 7 with `net9`. There the steep slopes of the pressure relation reach
    1.6e17 (4e7 with `net1` under map2), too ill-conditioned for the GMRES of the C++ at `gtol = 1e-14`: the one-step
    difference to the twin's direct solve is 5e-9 in `q` and 3e-8 in `E` and `p` (2e-16 in `rho`), above the
    tolerance 1e-11. Every other check of that case passes (final state, bounds, floors, conservation).
- **verify_prototype (check 11).** Two random 9-input networks with `map3=1` on the round-4 host:
  - on the cases of check 10: the relaxed FCT bounds, the band, the joint set, the domain, finite states, conservation
    on the periodic tests;
  - the dumped `x8` of initial states against an independent numpy implementation of section 2; the dumped `(a, s2)`
    against `netio.forward` on `x0..x8` and the mapping above;
  - the level on uniform states with constant-output networks: the band's lower edge at `a = -1` (Psi = 0), its upper
    end at `a = +1`, linear between (27 states; to 2e-16), and `mu = (a + 1) / 2` at rest;
  - S2MAX reproduced by the corner network to 1e-12 (sod, smooth; converged solves);
  - the refusals.

## 15. Level as a dissipation floor, and the resolution gate (round 4)

The mapping of section 14 makes the level act at rest, but it acts everywhere, and strongly: its slope is
`(mu_top - mu_lo) / 2`, about 1/2 at small `nu`. On the plateau behind a shock of a collision (`nu = 0.075`, frontier
`mu_lo = nu^2 = 0.0056`) a level of `a = -0.96` already adds `mu = 0.02`, four times the frontier's dissipation, and a
network cannot hold its output to a few hundredths over a whole plateau. The network trained under map3 (run
`r4a_map3`, `learned/ROUND4.md`) learned the dissipation that the gas at rest behind a symmetric collision needs, and
with it lost on resolved waves, slow contacts and the plateaus of asymmetric collisions.

Two changes confine the network. The level becomes a floor on the dissipation, on a scale that resolves small values.
And a gate removes the network's deviation from the corner where the density profile is resolved.

### Mapping (`map4=1`)

Key `map4=1`: C++ `Params::map4`, twin `Opts.map4`; default 0. It applies to `dose=net` and replaces `map2` and `map3`.
Everything of section 12 holds unchanged (the s2 range and mapping with the corner at `z1 = 0`, the hard clamp
`a = clamp(z0, -1, 1)`, the band `[mu_lo, mu_top]` from `band_capped`, the startup steps) except the level:

    MU4(a) = expm1(kappa (a + 1) / 2) / expm1(kappa),      kappa = 6   (`kMu4Kappa`, `MU4_KAPPA`)
    mu     = min(mu_top, max(mu_lo, MU4(a))),               s_eff = mu / lam

evaluated as `expm1((0.5 kappa) (a + 1.0)) / expm1(kappa)` with `expm1` of the C library (the twin: `jnp.expm1`, which
may differ from it in the last place).

| a      | -1 | -0.9    | -0.8    | -0.6    | -0.4    | -0.2    | 0       | 0.2     | 0.5    | 0.8    | 1 |
|--------|----|---------|---------|---------|---------|---------|---------|---------|--------|--------|---|
| MU4(a) | 0  | 0.00087 | 0.00204 | 0.00577 | 0.01255 | 0.02491 | 0.04743 | 0.08846 | 0.2212 | 0.5477 | 1 |

- **The level is a lower bound on the dissipation, not a position in the band.** `MU4(a)` does not depend on the face.
  Where the frontier's own dissipation `mu_lo` is at least `MU4(a)`, the face keeps the frontier's level bit for bit.
  So a level `a = -0.2` (floor 0.025) changes the faces with `nu < 0.158` at the corner and no other.
- **Ends.** `a = -1` gives `MU4 = 0`, the frontier at every face. `a = +1` gives `MU4 = 1 >= mu_top` (`mu_upper = 1`
  with 3 Picard iterations), the top of the band at every face. At rest (`mu_lo = 0`, `mu_top = 1`) `mu = MU4(a)`:
  measured in the C++ on a uniform state at rest, `a` = -1, -0.9, -0.6, -0.2, 0, 0.5, 1 give `mu` = 2.5e-29, 0.00087,
  0.00577, 0.0249, 0.0474, 0.2212, 1.
- **Scale.** The slope at `a = -1` is `kappa / (2 expm1(kappa)) = 0.0075`, against 0.5 under map3 at rest: a change of
  the output by 0.04 moves the floor by 3e-4 there. Half of the range of `a` covers floors up to 0.047.
- **The corner is unchanged.** `z = (-1, 0)` gives `(mu, s2) = (mu_lo, s2_c)`, so the 9-input corner network is S2MAX
  to round-off per step (final states within 6e-14 on sod and smooth with converged pressure solves, with the gate
  below as well).
- **The same admissible set.** The pairs `(mu, s2)` that map4 can reach are those of map2 and map3: for every `s2` of
  the mapped range, `mu` in `[mu_lo, mu_top]`. Admissibility, `viol_joint`, the validated stability domain and the
  Mach guard carry over unchanged.

### Gate (`gate8=<g>`)

Key `gate8=<g>`: C++ `Params::gate8`, twin `Opts.gate8`; default 0, no gate. It applies to `dose=net` with `map2`,
`map3` or `map4` and a network with `x8` (9, 10 or 12 inputs). With `x8` the resolution feature of section 2 and
`(z0, z1)` the network outputs:

    g8 = min(1, x8 / g)
    z1 <- g8 z1                                    (then the s2 of section 12 from this z1)
    a  <- g8 (clamp(z0, -1, 1) + 1) - 1            (then the level mapping from this a)

- **Closed gate.** Where `x8 = 0` the dose is the corner exactly, `(a, s2) = (-1, 0.75 (1 - x0^2))`, whatever the
  network says: on resolved profiles (100.5 cells per wavelength and more), linear ramps and constant states. A random
  network on a wave of 200 cells per wavelength ends in S2MAX's state in the C++ (bit for bit over 83 steps at cfl
  0.5 and 403 steps at cfl 0.1; to 2e-13 at cfl 0.9: the run is S2MAX to round-off per step, section 19).
- **Open gate.** From `x8 = g` on the outputs are the network's. With `g = 0.4` that is 25 cells per wavelength and
  fewer, and the face of a jump between two constant states with the two faces on either side of it (`x8` = 1, 0.95,
  0.9, 0.95, 1 there; 0 from the third face on). Between, the deviation from the corner scales linearly in `x8`.
- **The dumped level** (field `a`, `Stats::sum_a`) is the gated one.
- `x8` carries no derivative in the gate, as in the network input (the twin: `stop_gradient`).

The round-4 networks are trained and run with `map4=1 gate8=0.4` and the floor of section 16, `floornu=1 floorw=8`
(`train.py --round 4`; `evaluate.py --round 4` defaults; `--level-map`, `--gate8`, `--floor-nu`, `--floor-w` for
others).

Refused (`check_config`, `Opts.validate`):
- `map4=1` with `picard=2`, with `closure=mk`, with any dose other than `net`, with `map2=1` or `map3=1`;
- `gate8` negative, NaN or infinite; `gate8 > 0` without a mapped network dose (`dose=net` with `map2`, `map3` or
  `map4`); `gate8 > 0` with an 8-input network (C++: `check_config` when the network is set, exit status 2; twin: when
  the flux is evaluated, since `Opts` does not hold the network).

### Twin

`Opts.map4`, `Opts.gate8`; the same operations in the same order. Under `Opts.clamp_grad = 'pass'` (training only):
- the clamp of `z0` is `clamp_pass` as in section 12, applied before the gate, so the derivative with respect to `z0`
  and `z1` carries the factor `g8`, and is zero where the gate is closed;
- the floor is `mu = floor_pass(MU4(a), mu_lo, mu_top)`, with the values of the plain clamps and this derivative:
  - where the floor is active (`mu_lo <= MU4(a) <= mu_top`), the plain one;
  - where `MU4(a) < mu_lo`, the derivative reaches `a` only if it asks for more dissipation, and only while
    `a < -0.9` (`MU4_A_PASS`; a floor below 8.7e-4). Above that level an inactive floor gets no derivative.
  - So a face can bring its level back from the frontier to -0.9, where the floor acts on gas nearly at rest
    (`nu < 0.03`), and from there on a floor moves only where it acts.
  - With `clamp_pass` in its place, every face whose error would fall with more dissipation raised the output of the
    shared network, whatever its `nu`, with nothing pushing back before the floor reached that face. In run
    `r4b_pass` the floor was 0.2 at every face with an open gate after 45 iterations (`learned/ROUND4.md`).

### Tests

- **Golden test (part 10).** The cases of section 14 once more with `map4=1 gate8=0.4` (`net9` on the seven tests,
  the corner network on sod and smooth): teacher forcing and the dump as in part 2.
  - The op-by-op evaluation takes `expm1` from the C library, as the C++ (`cpp_arithmetic`); it fails if a map4 case
    does not call it, or another case does.
  - 10c: the corner network's final state against S2MAX on the same host (C++), under map4 with the gate as well.
  - 10d: `net9` with `map4=1 gate8=0.4` on a wave of 200 cells per wavelength: `x8 = 0` at every face, the dumped
    level -1 and s2 the corner exactly, and the final state S2MAX's to 1e-9 in the C++ and in the twin; on a wave of 8
    cells per wavelength (`x8` about 0.9) the dose leaves the corner.
  - 10e: the refusals above and those of section 16, in both implementations (21 configurations; the twin refuses
    the 8-input network when the run starts).
- **Golden test (part 5c).** `floor_pass`: the derivative cases above on single values; three runs under map4 whose
  states with `clamp_grad = 'exact'` and `'pass'` agree bit for bit:
  - moving gas, level -0.97 (floor inactive, below `MU4_A_PASS`): the exact derivative of the loss with respect to the
    level bias is 0, the passed one is not;
  - moving gas, level -0.5 (floor inactive, above `MU4_A_PASS`): both are 0;
  - gas at rest, level -0.5 (floor active): both are the same nonzero number.
- **verify_prototype (check 12).** On the round-4 host:
  - two random 9-input networks with `map4=1 gate8=0.4` on the cases of check 10: the checks of 11a;
  - the dumped `(a, s2)` of full runs against `netio.forward` on `x0..x8`, the gate and the mapping above (faces with
    the gate closed, partly open and open in every run; the corner bit for bit where it is closed);
  - the level on uniform states with constant-output networks (no gate): `mu = min(mu_top, max(mu_lo, MU4(a)))` to
    1e-15 at 48 states and 7 levels, the band edges at `a = -1` and `+1`, the frontier's level bit for bit where
    `MU4(a) <= mu_lo`, the top's where `MU4(a) >= mu_top`; `mu = MU4(a)` at rest;
  - the gate on uniform states (`x8 = 0`): the corner bit for bit for any constant outputs; a random network on the
    resolved wave equals S2MAX (converged solves, 1e-12) and differs on the unresolved one; `gate8=0` and `map4=0`
    write the same output file as no key;
  - S2MAX reproduced by the corner network under `map4=1 gate8=0.4` to 1e-12 (sod, smooth; converged solves);
  - the refusals.

## 16. The floor in units of a face Courant number (round 4)

The floor of section 15 is a dissipation per step: `mu >= MU4(a)` whatever the time step. A dissipation `mu` per step
is the diffusion coefficient `D = mu dx^2 / (2 dt)`, so that floor diffuses like `1 / dt`. The frontier's own
dissipation does not: at the corner `mu_lo = nu^2`, and `D` falls with the step.

- A constant level on a contact in uniform flow (C++, N = 200, 20 cells crossed, no gate), `L1(rho)` relative to
  S2MAX at cfl 0.4, 0.1, 0.025, 0.00625: `a = 0` (floor 0.047): 1.01, 2.20, 4.80, 9.64; `a = 0.5` (floor 0.22): 1.61,
  5.17, 10.4, 20.9. The error doubles each time the step is cut by 4.
- A network trained with that floor at cfl 0.3 to 0.99 (run `r4c`, `learned/ROUND4.md`) has 0.92 of S2MAX's error
  on such a contact at cfl 0.6, and 1.2, 1.8, 2.3 and 3.0 times it at cfl 0.15, 0.08, 0.04 and 0.02.

### Mapping (`floornu=1`, `floorw=<W>`)

Keys `floornu=1` (C++ `Params::floornu`, twin `Opts.floor_nu`; default 0) and `floorw=<W>` (`Params::floorw`,
`Opts.floor_w`; an integer >= 0, default 0). They apply to `dose=net` with `map4=1`, and change the floor only:

    nuw_f = max of x0_g over the faces g with |g - f| <= W        (W >= 1; x0 = min(nu, 1), section 2)
    nuw_f = max of x0_g over all faces g = 0 .. N                 (W = 0)
    mu    = min(mu_top, max(mu_lo, nuw_f MU4(a))),                s_eff = mu / lam

evaluated as `nuw * (expm1((0.5 kappa) (a + 1.0)) / expm1(kappa))`.

- **The window.** With periodic boundaries the face indices are taken modulo N (face N is face 0); otherwise the
  window holds the faces `0 .. N` of the domain that lie within `W` of `f`. A window that covers the domain (periodic:
  `2 W + 1 >= N`; otherwise `W >= N`) is `W = 0`. The round-4 networks use `W = 4` and the unit of `floordu=1`
  (below); run `r4f` used this unit with `W = 8`, run `r4e` with `W = 0`.
- **The level is a viscosity.** The floor's diffusion coefficient is `nuw MU4(a) dx^2 / (2 dt) = MU4(a) u_w dx / 2`
  with `u_w` the speed of the fastest gas within `W` faces: the fraction `MU4(a)` of that gas's upwind dissipation,
  whatever the step. `a = +1` asks for that upwind dissipation (the band allows it: `mu_top >= x0`), no longer for
  the top of the band.
- **Where the floor acts.** A face whose gas moves at the fraction `r` of the fastest gas of its window has
  `mu_lo = r^2 nuw^2` at the corner, so the floor is active where `MU4(a) > r^2 nuw`: on gas at rest beside moving
  gas for every `a > -1`, on the fastest gas only where `MU4(a) > nuw`. At `nuw = 1` the floor is section 15's.
- **Why a window, not the face's own `x0`.** Behind the shock of a collision the gas is at rest, `x0 = 0`: that is
  where the dissipation is missing (section 15), and the face's own Courant number would give it no unit. Within 8
  faces of the shock the unit is the stream's. A round-4 network raises the level in the shock layer and in the 6 to
  8 cells behind it (`learned/ROUND4.md`).
- **Why not all faces.** With `W = 0` the unit is the Courant number of the step, `lam max |u|` (`cfl` on a full
  step), and gas far away sets the floor of a face. Before the two waves of the Woodward-Colella blast meet, the
  slower one is the shock tube `(1, 0, 0.01 | 1, 0, 100)`, and the faster one moves at 3.1 times its speed
  (C++, N = 800, T = 0.008, `L1(rho)` on `0.6 < x < 1` against the exact tube; "alone": the tube by itself at the
  cfl that gives the same step, 0.129):

  | | S2MAX | constant level 0.5, `W = 0` | constant level 0.5, `W = 8` |
  |---|---|---|---|
  | error in the blast / error alone | 1.003 | 1.772 | 0.999 |
  | error relative to S2MAX: in the blast, alone | | 2.00, 1.13 | 1.13, 1.13 |

  A network trained with `W = 0` gains on the tube alone and loses on the same tube inside the blast, where its
  floor is 3.1 times larger, and loses 9 % over the whole blast; run with `W = 8` it loses nothing there
  (`learned/ROUND4.md`).
- **Nothing moves.** Then `nuw = lam SMALL`, round-off (5e-15 measured), and so is the floor: the unit is the speed
  of the gas nearby, and a state at rest has none.
- **No derivative.** `nuw` is a property of the flow, as the time step is: the twin takes it under `stop_gradient`.
- The corner (`a = -1`: `MU4 = 0`), the admissible set, the gate and the startup steps are those of section 15.

The measurement of the first list with `floornu=1` (uniform flow: every window has the same unit): `a = 0`: 1.00,
1.00, 1.08, 1.14; `a = 0.5`: 1.00, 1.42, 1.65, 1.71. The error tends to that of the scheme with the fraction
`MU4(a)` of the upwind dissipation.

Refused (`check_config`, `Opts.validate`): `floornu=1` without `map4=1` (no mapping, `map2`, `map3`, or a dose other
than `net`); `floorw` without `floornu=1`; a `floorw` that is not an integer >= 0; `floordu=1` without `floornu=1`.

### The velocity range as the unit (`floordu=1`)

Key `floordu=1` (C++ `Params::floordu`, twin `Opts.floor_du`; default 0), with `floornu=1`. The unit of the floor is
the velocity range of the window in place of its largest `x0`:

    nuw_f = min(1, lam (max u - min u))     over the cells left and right of the faces g with |g - f| <= W
    mu    = min(mu_top, max(mu_lo, nuw_f MU4(a)))

with `u = q / max(rho, RHO_MIN)` (the ghost cells of the boundary condition at the two end faces), the window of
`floorw` (`W = 0`, or a window that covers the domain: all faces), evaluated as `min(lam * (umax - umin), 1.0)`. The
round-4 networks use `floornu=1 floorw=4 floordu=1`.

- **A contact has no unit.** Velocity and pressure are continuous across a contact. Where the gas moves as a whole
  the range is round-off and so is the floor, whatever the level: the dose there is the frontier's, with the
  network's `s2`. A shock has the range of its velocity jump, a rarefaction the range of its fan within the window.
- **Why.** With the largest `x0` as the unit the level acts on a contact in a uniform flow as it does behind a
  shock, and the features of the two are alike at the foot of the front (`x8 = 1`, a flat pressure). The network of
  run `r4e` raises the level to 0.5-0.9 at the feet of a moving contact; with its level channel switched off its
  error there falls from 0.94-0.95 of S2MAX's to 0.88-0.91 (C++, N = 200, three contacts; `learned/ROUND4.md`).
- **The level is an artificial viscosity.** The floor's diffusion coefficient is
  `nuw MU4(a) dx^2 / (2 dt) = MU4(a) (max u - min u) dx / 2`: a viscosity proportional to a velocity jump, the form
  of von Neumann and Richtmyer's, with the learned coefficient `MU4(a)` and the jump taken over the window, since
  the oscillations behind a shock of this host extend several cells behind it, where the jump of one cell is small.
  It does not depend on the frame of reference; `lam max |u|` does.
- **The unit is no larger than the fastest gas's except in a collision.** For a shock that runs into gas at rest,
  and for a stream stopped at a wall, the range is the largest speed of the window; between two streams that
  collide head-on it is the sum of their speeds.
- **Locality** matters more than with the largest `x0`: the range of all faces of the Woodward-Colella blast is
  the jump of its fast wave everywhere. The slower wave, constant level 0.5 (the measurement of the table above):
  error in the blast / error alone 0.999 with `W = 4`, 2.60 with `W = 0`.
- **A constant level costs less.** `L1(rho)` relative to S2MAX with a constant level and no network (C++, N = 200
  for sod; the blast's slower wave as above):

  | constant level | unit | sod, cfl 0.4, 0.1, 0.025, 0.00625 | slower wave of the blast |
  |---|---|---|---|
  | 0.5 | velocity range, `W = 4` | 1.00, 0.99, 0.97, 0.96 | 0.99 |
  | 0.5 | largest `x0`, `W = 4` | 1.00, 0.99, 0.97, 0.96 | 1.12 |
  | 0.5 | per step (section 15) | 1.02, 1.16, 1.48, 1.92 | |
  | 1 | velocity range, `W = 4` | 1.01, 1.00, 0.97, 0.96 | |
  | 1 | largest `x0`, `W = 4` | 1.05, 1.05, 1.02, 1.01 | |

  and on a contact in a uniform flow the states are those of the level -1 bit for bit, at every level.
- **A network trained with the other unit**, run `r4e` (the largest `x0` of all faces), evaluated without
  retraining (C++, round-4 host; geometric means of `L1(rho)` relative to S2MAX):

  | unit of the floor | 17 selection problems, N = 200 | its three contacts | 21 suite cases | suite's blast |
  |---|---|---|---|---|
  | largest `x0`, `W = 0` (as trained) | 0.908 | 0.937, 0.942, 0.951 | 0.928 | 1.103 |
  | largest `x0`, `W = 8` | 0.912 | 0.937, 0.942, 0.951 | | 1.018 |
  | velocity range, `W = 8` | 0.900 | 0.904, 0.909, 0.881 | 0.911 | 1.004 |
  | velocity range, `W = 4` | 0.898 | 0.904, 0.909, 0.881 | 0.910 | 0.998 |
  | velocity range, `W = 0` | 0.902 | 0.904, 0.909, 0.881 | | 1.192 |

  The contacts are those of the same network with its level at -1. Two other units lose a gain of the level:
  the speed deficit `nuw - x0` of the face (0.925: the tube at cfl 0.1 goes from 0.81 to 0.99, since the gas behind
  its shock is the fastest of its window) and the range of the speeds `|u|` (0.910: a head-on collision has none).
- **No derivative**, as for the largest `x0`. Where the range is zero, so are the floor and the threshold of
  `floor_pass_at`, and the level receives no derivative from that face in either mode of `clamp_grad`.

### Twin

`Opts.floor_nu`, `Opts.floor_w`, `Opts.floor_du`; `twin.floor_unit(x0, N, bc, W)` returns `nuw` at the `N + 1` faces
(a sliding maximum, `lax.reduce_window`; `x0` under `stop_gradient`), one array per problem of a batch, and
`twin.floor_unit_du(uL, uR, lam, N, bc, W)` the velocity range (a sliding maximum of `max(uL, uR)` and a sliding
minimum of `min(uL, uR)`, all under `stop_gradient`). Maxima and minima are exact, so the unit agrees with the C++
bit for bit given the same `x0`, or the same velocities and `lam`. Under `Opts.clamp_grad = 'pass'` the floor is
`floor_pass_at(nuw MU4(a), mu_lo, mu_top, nuw MU4(-0.9))`: the rule of `floor_pass` (section 15) with the threshold
in the same units, so an inactive floor again passes a request for more dissipation only while `a < -0.9`. The
threshold receives no derivative.

### Tests

- **Golden test (part 10).** The cases of section 15 with `floornu=1 floorw=8` as well, sod at cfl 0.1 and the blast
  up to T = 0.004 (periodic, two waves of different speeds: the window wraps, and the two units differ); `floornu=1`
  alone (`W = 0`) on sod at both cfl, smooth and rptwoshocks; and both sets again with `floordu=1` (`floorw=4`, and
  `W = 0`). Teacher forcing and the dump as in part 2; 10c (the corner network against S2MAX) and 10e (the
  refusals) include them.
- **Golden test (part 5c).** `floor_pass_at`: with the threshold `MU4(-0.9)` the values and derivatives of
  `floor_pass`; with half of it a floor between the two no longer passes; no derivative to the threshold. Runs with
  `floor_nu` whose states with `clamp_grad = 'exact'` and `'pass'` agree bit for bit:
  - moving gas, level -0.97 (`W = 0` and `W = 4`): the exact derivative with respect to the level bias is 0, the
    passed one is not;
  - moving gas, level -0.5: both are 0;
  - two gases side by side at speeds 0.2 and 1, level 0 (the floor is active on the slow gas): both are the same
    nonzero number; with `W = 4` the exact derivative is not zero either;
  - `floor_du`, `W = 4`: the two gases, level 0: the same nonzero number in both modes; a contact in a uniform flow,
    level 0.8 (an active floor with the largest `x0`): both derivatives are below 1e-10 of the one with the largest
    `x0`, and the run is that of the same network with its level at -1 bit for bit (with the largest `x0` it is
    not).
- **verify_prototype (check 13).** On the round-4 host:
  - two random 9-input networks with `map4=1 gate8=0.4 floornu=1`, with and without `floorw=8`, on the cases of
    check 10: the checks of 11a;
  - uniform states: `mu = min(mu_top, max(mu_lo, x0 MU4(a)))` to 1e-15 at 36 states and 8 levels, the frontier's
    level bit for bit where the floor is below it, and the same `mu` bit for bit with `floorw=8`; at rest
    `mu <= 1e-12` for every level;
  - two gases at speeds 0.2 and 1, one step: `mu = min(mu_top, max(mu_lo, nuw MU4(a)))` to 1e-15 at every face,
    with the band edges of each face from the runs at `a = -1` and `a = +1` without `floornu`, for `W = 0` (7
    levels) and for `W = 1, 3, 8, 40` with transmissive and periodic boundaries (4 levels; `nuw` computed from the
    dump's `x0`);
  - a constant level on a contact in uniform flow, the step cut by 4 (cfl 0.025 to 0.00625): the error relative to
    S2MAX grows by less than 1.1 with `floornu=1` and by more than 1.8 without;
  - the slower wave of the blast in the blast and alone (the table above, constant level 0.5): within 2 % with
    `floorw=8`, more than 1.5 times with `W = 0`;
  - S2MAX reproduced by the corner network to 1e-12 (sod, smooth; converged solves); `floornu=0` writes the same
    output file as no key, `floorw=0` and `floorw=1000` the same as `floornu=1` alone;
  - `floordu=1`: the two gases again, `mu = min(mu_top, max(mu_lo, nuw MU4(a)))` at every face with the velocity
    range computed from the initial velocities (`W = 1, 3, 4, 40, 0`; transmissive and periodic): `0.8 lam` at the
    faces within `W` of a jump, nothing elsewhere; on the contact in uniform flow the constant levels 0, 0.5 and 1
    give the states of the level -1 bit for bit (cfl 0.4 and 0.025), the largest `x0` does not; a constant level 0.5
    on sod, the step cut by 4: the error relative to S2MAX grows by less than 1.05 and stays below 1.05 (per step:
    by more than 1.2); the slower wave of the blast: within 2 % in the blast and alone with `floorw=4`, more than
    1.5 times with the range of all faces; the checks of 11a; the corner network gives S2MAX; `floordu=0` writes
    the same output file as no key;
  - the refusals.

## 17. The monotonicity feature in the network (round 5)

Round 4's networks give up the gain of round 3 on isolated contacts (ROUND4.md, section 5): the round-3 policy there,
an `s2` well above the corner on the faces of the front, damages the flanks of pulses and unresolved waves, which
the six-cell stencil of `x0..x8` cannot tell from a contact, and the round-4 objective (slow problems, long horizons,
the resolution study) makes that damage count. A hybrid of the two networks, the round-4 network everywhere with the
round-3 `s2` only where the density is monotone over the faces within 8 faces and the gas moves as a whole, has the
contact gain of round 3 and the pulse gain of round 4 at once on the training objective (twin; ROUND4.md, section 5).
Round 5 gives the network the indicator that separates the two, `x9` of section 2, and nothing else.

(Corrected after round 5, ROUND5.md: the round-3 policy at a contact is not an `s2` well above the corner. On the
steep faces of the front its `s2` is lower than round 4's; what carries the gain is a grading of `s2` across the
front, high at the downwind foot and low at the upwind foot. Round 5's networks did not learn it from `x9`; section
18.)

- **Operator.** No new key. A 10-input network gets `x8` and `x9` (section 3); the mapping, the gate and the floor
  are those of the round-4 networks, `map4=1 gate8=0.4 floornu=1 floorw=4 floordu=1` on the round-4 host
  (`fctrelax=0.25`). `x9` enters the dose only through the network: the gate still reads `x8` alone, and the
  guarantees of sections 12 to 16 (the exact joint set, the FCT bounds, the validated domain) hold for any network
  outputs, hence for any input.
- **A 9-input network in 10 inputs.** A row of zeros appended to `W_0` (`netio.widen`) gives a 10-input network with
  the outputs of the 9-input one bit for bit (the first layer adds `0 * x9`).
- **Twin.** `twin.monotonicity(v, ix)` (the cells of the window in `_indices(N, bc)["w9"]`; the same operations in
  the same order as `ldo1d::face_monotonicity`, so the two agree bit for bit on the same density); `features(...,
  n_feat=10)`; the dump of a 10-input network has the fields `DUMP_FIELDS10`. `netio.SIZES10`, and
  `netio.init_lw10(seed)`: the 9-input initial network of the same seed with one more row of `W_0` from a stream of
  its own.
- **Training.** `train.py --round 5`: round 4 with `--features 10`.

### Tests

- **Golden test (part 11).** A random 10-input network on sod (cfl 0.4 and 0.1), lax, toro3, smooth (cfl 0.4 and
  0.95), contact, rptwoshocks at cfl 0.25 and the blast up to T = 0.004, and the 10-input corner network on sod and
  smooth, with the keys above: teacher forcing and the 17-field dump as in part 2. `x9` of the C++ (the dump of a
  one-step run) and of the twin on initial data against an independent numpy evaluation (1e-12), the C++ against
  the twin bit for bit, and mirrored bit for bit (periodic and transmissive). The corner network against S2MAX
  (1e-9). An 11-input network is refused by both.
- **verify_prototype (check 14).** Two random 10-input networks on the cases of check 10: the checks of 11a. The
  dumped `x9` of initial states against an independent numpy implementation; on a single jump `J / (J + 1e-6
  rho_f)` at the 17 faces within 8 of it and 0 elsewhere; on a wave of 200 cells per wavelength above 0.9999 except
  within 7 faces of an extremum, below 0.2 on 8 cells per wavelength. The dumped `(a, s2)` against `netio.forward`
  on `x0..x9`, the gate and the mapping of section 15. S2MAX reproduced by the 10-input corner network (1e-12). A
  widened 9-input network writes the 9-input network's output file. An 11-input network is refused with status 1.

## 18. The front features in the network (round 6)

The gain of round 3 on isolated contacts is a grading of `s2` across the front (ROUND5.md): above the corner at
the downwind foot, where the density flattens out ahead of the front (`x5` small), below it at the upwind foot
(`x4` small), about the corner inside. The round-3 network reads the grading off `x4` and `x5`. Every training on
the round-4 host (relaxed FCT bounds) removed it (runs r3x, r4h, r5h), with or without `x9` among the inputs; why
is not measured (ROUND5.md, section 6). Added by hand at the faces of isolated fronts only, to the dose of a
round-5 network,

    s2 / (1 - x0^2)  +=  0.5 (1 - x5) - 0.35 (1 - x4)      where x9 >= 0.9 and lam (max u - min u) < 1e-3 over the window

takes the three contacts of the selection set from 0.89-0.91 to 0.75-0.76 of S2MAX's error and changes none of
the other 14 problems by more than 0.9 % (twin; ROUND5.md). Round 6 gives the network the two terms of that rule
as inputs, `x10` and `x11` of section 2, with a continuous mask in place of the two thresholds, and nothing else:
the grading is then a linear function of the inputs that vanishes away from such fronts.

- **Operator.** No new key. A 12-input network gets `x8` to `x11` (section 3); the mapping, the gate and the floor
  are those of the round-4 networks, `map4=1 gate8=0.4 floornu=1 floorw=4 floordu=1` on the round-4 host
  (`fctrelax=0.25`). `x10` and `x11` enter the dose only through the network; the guarantees of sections 12 to 16
  hold for any network outputs, hence for any input.
- **A 10-input network in 12 inputs.** Two rows of zeros appended to `W_0` (`netio.widen`) give a 12-input network
  with the outputs of the 10-input one bit for bit.
- **Twin.** `twin.front_mask(x9, uc, lam, ix)` (the same operations in the same order as `ldo1d::face_front_mask`);
  `features(..., n_feat=12)`; the dump of a 12-input network has the fields `DUMP_FIELDS12`. `netio.SIZES12`, and
  `netio.init_lw12(seed)`: the 10-input initial network of the same seed with two more rows of `W_0` from a stream
  of their own.
- **Training.** `train.py --round 6`: round 5 with `--features 12`.

### Tests

- **Golden test (part 12).** A random 12-input network on the tests of part 11 and on rpcontact, and the 12-input
  corner network on sod and smooth, with the keys above: teacher forcing and the 19-field dump as in part 2. On the
  last step of every case, `x10` and `x11` of the C++ dump against an independent numpy evaluation on the C++ state
  before that step, and the twin's mask against the numpy mask (1e-12); the cases must hold faces with a nonzero
  front feature. The mask mirrored bit for bit (periodic and transmissive). The corner network against S2MAX
  (1e-9). Networks with 11 and 13 inputs are refused by both; a 10-input network with two zero rows gives the
  10-input network's C++ output file, and the twin's one-step dump to 1e-12.
- **verify_prototype (check 15).** Two random 12-input networks on the cases of check 10: the checks of 11a. The
  dumped `x10`, `x11` of initial states after one step of a given `lam` against an independent numpy
  implementation: density waves in a uniform flow, jumps at rest, and density jumps whose sides move apart by
  `lam du` = 0.002, 0.005, 0.025 (mask 0.8, 0.5, 0); on a single jump in a gas that moves as a whole both are 1 at
  the 17 faces within 8 of it and 0 elsewhere. The dumped `(a, s2)` against `netio.forward` on `x0..x11`, the gate
  and the mapping of section 15. S2MAX reproduced by the 12-input corner network (1e-12). A widened 10-input
  network writes the 10-input network's output file. Networks with 11 and 13 inputs are refused with status 1.

## 19. The gate on a window (round 7)

The gate of section 15 reads `x8` of the face itself. On a wave of 100 cells per wavelength `x8` is 0.0015 on the
exact profile and the gate passes 0.4 % of the network's deviation from the corner. At cfl 0.1 that starts a loop
(measured with the final network of round 6, seed 2; ROUND7.md, section 2). The dose differs from face to face and
perturbs the density at the grid scale. `x8` compares third and fourth differences with first and second ones
(section 2), and within two cells of an extremum of the wave the latter are 9 times smaller than at mid-slope:
there a perturbation of 2e-4 of the amplitude raises `x8` to 0.3 within 100 steps, and the larger `x8` passes more
of the network's output at those faces. `x8` ends at 0.42 at its largest (0.36 on average within two cells of an
extremum, 0.12 over all faces) and the error at 1.47 times S2MAX's (1.47 to 1.51 for the three seeds). The loop
runs through single faces. A gate that reads a mean over neighbouring faces cannot follow them.

Key `gate8win=<W>`: C++ `Params::gate8win`, twin `Opts.gate8win`; an integer, default 0, the gate of section 15
(the same code path: `gate8win=0` writes the output file of the run without the key). With `W > 0` the gate reads
the mean of `x8` over the faces within `W` faces of the face:

    periodic:     x8w(f) = (1 / (2 W + 1)) sum_{k = -W..W} x8((f + k) mod N)                 f = 0..N
    otherwise:    x8w(f) = (1 / n_f) sum_{k = -W..W, 0 <= f + k <= N} x8(f + k)              n_f: the number of terms
    g8 = min(1, x8w / g)

with `g` the value of `gate8` and `x8(f)`, `f = 0..N`, the resolution feature of the faces of the domain (section 2;
at a boundary through the ghost cells of `Ext`; periodic: face `N` is face 0). The sum is taken as
`x8(f) + sum_{k = 1..W} (x8(f - k) + x8(f + k))`, a face outside the domain counting 0, in this order in both
implementations. Everything else of section 15 is unchanged: `z1 <- g8 z1`, `a <- g8 (clamp(z0, -1, 1) + 1) - 1`,
the dumped level is the gated one, the network's input `x8` is that of the face, and `x8` carries no derivative.

- **Single mode.** On a single Fourier mode `x8` is the same at every face, so `x8w = x8` and the gate is that of
  section 15 (the table of section 2: open from 25 cells per wavelength down, closed from 100.5 up).
- **The gate cannot follow single faces.** `x8` lies in [0, 1], so from a face to the next `x8w` changes by at most
  `1 / (2 W + 1)` (periodic, and wherever both windows are whole) and by at most `1 / (W + 2)` where the windows
  are cut at a boundary; `g8` by that over `g`: 0.147 per face with `W = 8`, `g = 0.4` (0.25 at a boundary). A
  perturbation that raises `x8` at `n` faces raises `x8w` by at most `n / (2 W + 1)`.
- **Closed gate.** Where `x8 = 0` at every face of the window the dose is the corner exactly,
  `(a, s2) = (-1, 0.75 (1 - x0^2))`.
- **Fronts.** At a jump between two cells `x8` is (1, 0.95, 0.9, 0.95, 1) on five faces (section 2), and
  `x8w = 4.8 / 17 = 0.282` on the 13 faces whose window holds the five: the gate is 0.706 there, in place of 1 on
  the five faces, and it is open on 16 faces on which the gate of section 15 is closed. Once a front has spread
  the two gates agree on it: at the final time of contact (N = 100) and sod (N = 100, 200) the window gate is 1 on
  every face where the gate of section 15 is 1; on lax and toro3 (N = 200) it is at least 0.90 and 0.78 on those
  faces, 0.999 and 0.996 on average (the final network of round 6, seed 2).
- **The guarantees are unchanged.** The gate scales the network's raw outputs before the mapping, so the pairs
  `(mu, s2)` stay in the set of section 12 for any window: admissibility, `viol_joint`, the validated stability
  domain and the Mach guard carry over.
- **The window.** `W = 8` is the window of `x9` (section 2). On the wave of 100 cells per wavelength at cfl 0.1 the
  final networks of round 6 run with `W = 8` end at 0.997 times S2MAX's error (three seeds, T = 1), and `x8` stays
  below 0.01 up to T = 4 (seed 2); with `W = 4` it rises to 0.26 by T = 4 (ROUND7.md).

### Dead zone (`gate8lo=<LO>`)

Key `gate8lo=<LO>`: C++ `Params::gate8lo`, twin `Opts.gate8lo`; default 0, no dead zone (the same code path:
`gate8lo=0` writes the output file of the run without the key). With `0 < LO < g` and `xg` the argument of the
gate (`x8`, or `x8w` with a window):

    g8 = min(1, max(0, (xg - LO) / (g - LO)))

- **Closed gate.** Where `xg <= LO` the dose is the corner exactly. On a pure mode with `m` cells per wavelength
  `x8 = 1 + log2(sin^2(pi / m)) / 10`:

  | cells per wavelength | 25 | 33.3 | 40 | 50 | 57 | 66.7 | 100 | 101 and more |
  |---|---|---|---|---|---|---|---|---|
  | `x8` | 0.401 | 0.318 | 0.266 | 0.201 | 0.164 | 0.118 | 0.0015 | 0 |

  With `LO = 0.2` the gate is closed on a mode of 51 cells per wavelength and more.
- **Open gate.** From `xg = g` on the outputs are the network's. Between `LO` and `g` the deviation from the corner
  scales linearly in `xg - LO`: at a given argument less of the output passes than without the dead zone
  (`xg = 0.3`, `g = 0.4`, `LO = 0.2`: one half in place of three quarters).
- **A run with the gate closed at every face is S2MAX to round-off per step, not bit for bit.** The dose is the
  same pair `(a, s2)`, but the frontier's speed is `mu_lo / lam` under the mapping of section 12 and
  `smax - (smax - lam smax^2)` for `dose=lw`. With converged pressure solves the final states of a random network
  on waves of 100 and 66.7 cells per wavelength agree with S2MAX's to 3e-15 (83 steps, `LO = 0.2`); at the default
  solver tolerance within 3e-11 (cfl 0.1 to 0.9). The same holds for the gate of section 15 on a wave of 200 cells
  per wavelength.
- **Alone it does not cut the loop.** Any `LO > 0` moves the start of the gate to the profiles with `x8` just
  above `LO`, and the loss reappears at that resolution (cfl 0.1; ROUND7.md): with `LO = 0.2` at 50 cells per
  wavelength (1.09 times S2MAX's error, the final network of round 6, seed 2), with `LO = 0.15` at 55 cells per
  wavelength (1.15 times, the distilled network of seed 0). The networks of round 7 run without it.

The round-7 networks are trained and run with `gate8=0.4 gate8win=8` (`train.py --round 7`, `evaluate.py --round
7`; `--gate8win`, `--gate8lo` for other values).

Refused (`check_config`, `Opts.validate`): `gate8win` negative or not an integer (the driver refuses a value that
is not a number, exit status 2); `gate8lo` negative, NaN or infinite; `gate8lo >= gate8`; `gate8win > 0` or
`gate8lo > 0` without a gate (`gate8 = 0`, which includes every dose other than a mapped network). An 8-input
network with a gate is refused as in section 15.

### Twin

`Opts.gate8win`, `Opts.gate8lo`. `gate_window_mean` takes the same sum in the same order from static index arrays
(periodic: modulo `N`; otherwise a face outside the domain has weight 0), under `stop_gradient` like `x8` itself.
Where the gate is closed the derivative with respect to `z0` and `z1` is zero, so those faces do not train the
network.

### Tests

- **Golden test (part 13).** The cases of part 12 once more with `gate8win=8`, and `net12` on sod, smooth (cfl 0.4)
  and contact with `gate8lo=0.2` and with `gate8win=4 gate8lo=0.2`: teacher forcing and the 19-field dump as in
  part 2.
  - 13b: on the last step of every case with `net12`, the dumped `(a, s2)` against a numpy evaluation of the
    network, the gate above (the window mean of the dumped `x8` face by face, the dead zone) and the mapping
    (1e-12); the corner exactly where the gate is closed; the step of the gate's argument from a face to the next
    within the bound above; over the cases, faces where the window moves the gate, faces with the gate partly open
    and faces of the dead zone with a nonzero argument.
  - 13c: `net12` on waves. A single mode of 40 cells per wavelength, first step (`startup=0`): `x8` is 0.27 at
    every face to a spread of 2e-9, the window mean of the dumped `x8` is `x8` within that spread, the twin's
    window mean is numpy's (1e-13), and the dumped `(a, s2)` with and without `gate8win=8` agree within 10 times
    the spread. With the dead zone, alone and with a window of 4 faces, on waves of 100 and 66.7 cells per
    wavelength: the dumped level -1 and `s2` the corner exactly at every face, the final state S2MAX's to 1e-9 in
    the C++ and in the twin; with the gate of section 15 the same network leaves the corner there. On 40 cells per
    wavelength the dose leaves the corner.
  - 13d: the 12-input corner network with the window gate against S2MAX (1e-9).
  - 13e: the refusals above, in both implementations.
- **verify_prototype (check 16).** Two random 12-input networks with `gate8win=8` on the cases of check 10: the
  checks of 11a. The dumped `(a, s2)` of full runs (smooth, contact, sod, lax; with `gate8win=8`, with
  `gate8lo=0.2` and with `gate8win=4 gate8lo=0.2`) against `netio.forward` on `x0..x11`, the gate above and the
  mapping; the corner bit for bit where the gate is closed; the step bound of the gate's argument. With the dead
  zone a random network on waves of 100 and 66.7 cells per wavelength equals S2MAX (converged solves, 1e-12) where
  the gate of section 15 does not, and differs from S2MAX on 40 cells per wavelength. `gate8win=0` and `gate8lo=0`
  write the output file of the run without the keys. The refusals. A regression on a trained network: the final
  network of round 6, seed 2 (`learned/weights/round6/r6ds2_it250.txt`) on the wave of 100 cells per wavelength at
  cfl 0.1, T = 1, is above 1.3 times S2MAX's error with the gate of section 15 and at most 1.005 times with
  `gate8win=8` (measured 1.474 and 0.997); on 66.7 cells per wavelength with `gate8win=8` at most 0.9 times
  (measured 0.747).

## 20. The dose from the first step, and the one-step control (round 8)

Two findings on resolved entropy waves at `eps = 1` (N = 200, `rho = 1 + 0.3 cos(2 pi k x)`, `u = 1`, the round-4
host, L1 density error at T = 1):

- **The startup steps.** In the first `startup` = 5 steps every dose is the host's (section 4: `a = 0`, `s2 = 0`,
  upwind) and the time step is the acoustic one: on the wave a Courant number of `cfl / (1 + c)` with
  `c = sqrt(1.4 / 0.7)`, 0.373 at cfl 0.9 (measured `dt / dx`). Five upwind steps at the Courant number `nu` damp a
  mode by `10 (nu - nu^2) sin^2(phi / 2)` of its amplitude more than five Lax-Wendroff steps. On 200 cells per
  wavelength at cfl 0.9 that is 5.8e-4 of the amplitude, an L1 error of 1.10e-4; S2MAX's measured error is 1.106e-4
  with the host's dose in those steps and 9.7e-6 with the corner in them (`sdose=1`, below). Taken in quadrature
  with the error of the run with `sdose=1`, the estimate gives the measured error within 0.4 % in the six cases
  compared (cfl 0.9 on 200, 100 and 50 cells per wavelength, cfl 0.5 on 200 and 100, cfl 0.1 on 200). With
  `sdose=1` S2MAX's error is lower by 91, 83, 66 and 40 % at cfl 0.9 on 200, 100, 50 and 25 cells per wavelength,
  by 57, 31, 11 and 2 % at cfl 0.5, and by 7 % or less at cfl 0.1.
- **The corner is not the best control on the frontier.** On the frontier `mu = mu_min(nu, s2)` (section 12) a
  control above the corner, `s2 = v (1 - nu^2)` with `v > 3/4`, removes dispersion at the price of dissipation that
  is second order in `v - 3/4`. The value of `v` with the smallest error of one step depends on the Courant number
  and on the resolution of the profile, and it has a closed form to leading order (below).

### The dose from the first step (`sdose=1`)

Key `sdose=0|1`: C++ `Params::startup_dose`, twin `Opts.startup_dose`; default 0, the rule of section 4 (the same
code path: `sdose=0` writes the output file of the run without the key). With `sdose=1` the dose of every step is
the operator's (level, `s2`, the mapping of section 12 where it applies, the gate, the control below); the first
`startup` steps keep the acoustic time step. Nothing changes with `dose=host` or with `startup=0`.

### The one-step control `v1(nu, R)`

On a single mode `exp(i j phi)` one step multiplies the amplitude by (section 12)

    G(phi) = 1 - 2 mu S - i nu sin(phi) (1 + (2/3) s2 S),        S = sin^2(phi / 2)

and the exact transport by `exp(-i nu phi)`. With `s2 = (3/4 + w)(1 - nu^2)` and `mu = mu_min(nu, s2)`, to leading
order in `phi`:

    Re (G - exp(-i nu phi)) = -(mu - nu^2) phi^2 / 2 = -kappa w^2 phi^2 / 2
    Im (G - exp(-i nu phi)) = (nu phi^3 / 6) (1 - nu^2 - s2) = beta phi^3 (1/4 - w)
    kappa = 16 nu^2 (1 - nu^2) / (9 (3 + nu^2)),        beta = nu (1 - nu^2) / 6

`mu_min - nu^2 = kappa w^2 + O(w^3)` is the expansion of the frontier about the corner (against `mu_min` from `Psi`:
within 1.2 % at `w = 0.01` for `nu` from 0.05 to 0.97). The squared modulus `kappa^2 w^4 phi^4 / 4 + beta^2 phi^6
(1/4 - w)^2` is smallest where

    w^3 + A w - A / 4 = 0,        A = 2 beta^2 phi^2 / kappa^2 = 9 R (3 + nu^2)^2 / (128 nu^2)

with `R = sin^2(phi / 2)`, the resolution of the mode (`phi^2 = 4 R` to leading order). The cubic has one real
root, in `[0, 1/4)`. The control is

    v1(nu, R) = 3/4 + w
    A = min(1e4, 9 R ((3 + nu^2) (3 + nu^2)) / max(128 nu^2, 1e-300))                (C++: kOptAmax = 1e4)
    c = cbrt(A / 8 + sqrt(A A / 64 + A A A / 27))
    c > 0:   d = A / (3 c),   w = 0.25 A / (c c + A / 3 + d d)
    else:    w = 0

`c - d` is Cardano's root; the last line evaluates it as `(c^3 - d^3) / (c^2 + c d + d^2)` with `c^3 - d^3 = A / 4`
and `c d = A / 3`, without the cancellation of the two (Newton distance to the root at most 1.1e-16 over random
`(nu, R)`; `c - d` itself: 6e-15). Both implementations evaluate these expressions in this order.

- **Limits.** `R = 0` gives `v1 = 3/4` exactly at any `nu`: the corner. For small `A`, `w = (A / 4)^(1/3)`; for
  large `A`, `w = 1/4 - 1 / (64 A)`: towards `s2 = 1 - nu^2`, where the leading dispersion error vanishes, reached
  to 1.6e-6 at the cap of `A` (`nu -> 0` with `R > 0`, or `R` large). `v1` rises as the wave gets shorter and as
  the Courant number falls (`kappa` vanishes like `nu^2`, so at a small Courant number the frontier costs little):

  | cells per wavelength | 200 | 100 | 50 | 25 | 10 |
  |---|---|---|---|---|---|
  | `v1`, `nu = 0.1` | 0.875 | 0.921 | 0.962 | 0.987 | 0.998 |
  | `v1`, `nu = 0.5` | 0.803 | 0.829 | 0.866 | 0.911 | 0.965 |
  | `v1`, `nu = 0.9` | 0.790 | 0.812 | 0.842 | 0.882 | 0.942 |

- **Against the exact factor.** One-step error `|G - exp(-i nu phi)|` on the frontier relative to the corner's,
  with `v1` and, in brackets, the smallest over a scan of `v` from 0.75 to 1.45 in steps of 0.005:

  | cells per wavelength | 200 | 100 | 50 | 33.3 |
  |---|---|---|---|---|
  | `nu = 0.1` | 0.586 (0.580) | 0.417 (0.408) | 0.250 (0.240) | 0.174 (0.162) |
  | `nu = 0.3` | 0.777 (0.776) | 0.660 (0.656) | 0.500 (0.489) | 0.393 (0.374) |
  | `nu = 0.5` | 0.832 (0.831) | 0.737 (0.735) | 0.598 (0.589) | 0.495 (0.477) |
  | `nu = 0.7` | 0.857 (0.857) | 0.773 (0.772) | 0.645 (0.638) | 0.545 (0.528) |
  | `nu = 0.9` | 0.870 (0.870) | 0.792 (0.790) | 0.668 (0.662) | 0.570 (0.553) |

  The error with `v1` is within 5 % of the smallest from 50 cells per wavelength up (largest ratio 1.041) and within
  10 % at 33.3 (1.076, at `nu = 0.1`).
- **Over a run.** On a resolved wave the error at T = 1 with `sdose=1` follows the one-step ratio: S2OPT (below)
  against S2MAX 0.736 on 100 cells per wavelength at cfl 0.5 (one-step ratio 0.737), 0.661 on 50 at cfl 0.9
  (0.668), 0.585 on 200 at cfl 0.1 (0.586).

### The resolution `Rw` (`optwin=<W>`)

The control reads the resolution from the density of the state before the step, like `x8`. With `num(f) = T^2 +
Q^2` and `den(f) = D_C^2 + S^2 + t^2` the two parts of `R4` at face `f = 0..N` (section 2; at a boundary through the
ghost cells of `Ext`; periodic: face `N` is face 0):

    periodic:     Rw(f) = (1/4) sqrt( sum_{k = -W..W} num((f + k) mod N) / sum_{k = -W..W} den((f + k) mod N) )
    otherwise:    the two sums over the faces of the domain, 0 <= f + k <= N

Each sum is taken as `p(f) + sum_{k = 1..W} (p(f - k) + p(f + k))`, a face outside the domain counting 0, in this
order in both implementations (as the gate's window, section 19). Key `optwin=<W>`: C++ `Params::opt_win`, twin
`Opts.opt_win`; an integer, default 0: `Rw` is the face's own `R4`, without the floor and the logarithm of `x8`.

- **Single mode.** `num = 16 sin^4(theta / 2) (D_C^2 + S^2)` at every face, so `Rw = sin^2(theta / 2)` for any
  window, up to the regularisation `t`: on a wave of 200 cells per wavelength the dumped `s2 / (1 - x0^2)` is
  `v1(x0, sin^2(pi / 200))` within 3e-7 with `W = 0` (largest at the crests, where `D_C = 0`) and within 1.2e-8
  with `W = 8`.
- **Flat window.** Where the density is constant on the cells of the window, `Rw = 0` and the control is the
  corner exactly. `Rw` has no upper bound (at the foot of a front `D_C` and `S` can vanish where `T` and `Q` do
  not); the cap of `A` bounds `v1` below 1.
- **Why a window.** The ratio of the sums weights each face by the size of its differences, and a perturbation at
  single faces moves it little. With the face's own `R4` the control differs from face to face on a profile that is
  not a single mode: on the last step of the smooth test (N = 200, cfl 0.95) `v1` ranges over [0.780, 0.991] with
  `W = 0` and over [0.822, 0.907] with `W = 8`, and at cfl 0.4 the final state of S2OPT moves by 3e-6 under
  perturbations at round-off level with `W = 0` and by 4e-13 with `W = 8` (the spread of section 10). `W = 8` is
  the window of `x9` and of the gate.

### On the exact set (`s2opt=1`)

Key `s2opt=0|1`: C++ `Params::s2opt`, twin `Opts.s2opt`; for the doses `host|lw|lxf|const`. The dispersion
coefficient is the control on the set of section 12,

    s2 = min(1.45 (1 - x0^2), max(-3, v1(x0, Rw) (1 - x0^2)))

(the clamp of section 12; `v1 < 1`, so it does not bind), and the level's dissipation is raised to the band of
section 12 as for `s2f`: `mu = min(mu_top, max(mu_lo, mu(a)))` with `[mu_lo, mu_top]` from `band_capped(x0, s2)`.
**S2OPT** is `dose=lw s2opt=1 optwin=8`: the frontier with the one-step control. It replaces the constant of
`s2f=<v>` by a function of the face Courant number and the resolution; where `Rw = 0` it is S2MAX.

### Under the gate of the network (`gateopt=1`)

Key `gateopt=0|1`: C++ `Params::gate_opt`, twin `Opts.gate_opt`; for `dose=net` with a gate (`gate8 > 0`). The
gate of section 15 scales the network's deviation from the corner; with `gateopt=1` the value it returns to is the
control. After `z1 <- g8 z1` and the mapping of section 12 (`s2 = sc + n z1` for `z1 >= 0`, `sc + (sc + 3) z1`
otherwise; `n = 1 - x0^2`, `sc = 0.75 n`):

    s2 <- s2 + n ((1 - g8) (v1(x0, Rw) - 0.75))
    s2 <- min(1.45 n, max(-3, s2))

so for `z1 >= 0`, before the clamp, `s2 / n = (1 - g8) v1 + g8 (3/4 + z1)` with `z1` the network's output. The
level is unchanged: `a = g8 (clamp(z0, -1, 1) + 1) - 1`. `g8` is the gate of the run (the face's `x8`, the window
mean with `gate8win`, the dead zone with `gate8lo`).

- **Closed gate.** `(a, s2) = (-1, v1 n)`: the dose of S2OPT. A run with the gate closed at every face is S2OPT to
  round-off per step (not bit for bit, as in section 19): a random network on a wave of 200 cells per wavelength
  ends within 5e-15 of S2OPT with converged pressure solves, and 3e-6 from S2MAX.
- **Open gate.** With `g8 = 1` the added term is zero and the dose is the network's: on a wave of 10 cells per
  wavelength the C++ writes the output file of the run without the key.
- **Flat window.** `v1 = 3/4`: the dose of the run without the key.

### Guarantees

Both keys set `s2` inside `[-3, 1.45 (1 - x0^2)]` and leave `mu` on the exact band of that `s2`, so the pairs
`(mu, s2)` stay in the set of section 12: admissibility, `viol_joint`, the validated stability domain, the Mach
guard and the FCT bounds carry over. `sdose=1` applies the same operator in the first steps, at the smaller
Courant numbers of the acoustic step.

Refused (`check_config`, `Opts.validate`): `s2opt=1` with `dose=net` or `dose=ev` (the network takes the control
under its gate), with `s2f` or a nonzero `s2`, with `picard=2`, with the MK closure; `gateopt=1` without a gate
(`gate8 = 0`, which includes every dose other than a mapped network); `optwin` negative or not an integer (the
driver refuses a value that is not a number, exit status 2); `optwin > 0` without `s2opt` and `gateopt`. The twin
has neither `dose=ev` nor the MK closure.

### Twin

`Opts.startup_dose`, `Opts.s2opt`, `Opts.gate_opt`, `Opts.opt_win`. `resolution_parts` returns `(num, den)`,
`opt_resolution` takes the two sums in the order above from the index arrays of the gate's window, and
`one_step_control` evaluates the expressions above (`c > 0` through `where`, with `c` replaced by 1 in the unused
branch). The arguments of the control, `x0` and `Rw`, are under `stop_gradient`: the control enters the dose as a
number, like `x8` and the gate, and the gradient of a rollout leaves out the path from the state to the control.
At `R = 0` the cube root has an infinite derivative; under `stop_gradient` it is never differentiated. With
`startup_dose` the dose mask of the startup steps is off and `run` keeps the acoustic time step.

### Tests

- **Golden test (part 14).** The cases of part 12 with the keys of round 7 and `gateopt=1 optwin=8 sdose=1`
  (`net12`, and the corner network on smooth); S2OPT with `sdose=1` on sod, lax, smooth (cfl 0.4 and 0.95) and
  contact, with `optwin=0` on smooth and `optwin=3` on sod; S2MAX with `sdose=1` on sod and smooth (cfl 0.95);
  without `sdose`: `net12` on sod and S2OPT on smooth. Teacher forcing and the dump as in part 2.
  - 14b: on the last step of every case with the control, the dumped `(a, s2)` against numpy: `Rw` from the state
    before the step, the root of the cubic by bisection, the network, the gate and the mapping (1e-12); the twin's
    `Rw` against numpy (1e-12 relative) and its control against the bisection (1e-14); the corner exactly on a flat
    window. Over the cases: faces where the control moves `s2` under a closed gate and under a partly open one,
    faces of a flat window, faces with `A` at its cap.
  - 14c: `net12` on waves at cfl 0.5. On 200 cells per wavelength (the gate closed at every face) the dumped level
    is -1, `s2 / (1 - x0^2)` is above 0.76, the final state is S2OPT's to 1e-9 in the C++ and in the twin, and more
    than 1e-6 from S2MAX's. On 10 cells per wavelength (the gate open) the C++ writes the output file and the dump
    of the run without `gateopt` and `optwin` bit for bit; the twin's final state is that of its run without them
    to 1e-12 (measured 2.5e-15; the two are different compiled programs).
  - 14d: one step from the initial data of sod and smooth with S2MAX, S2OPT and `net12`: without `sdose` the dumped
    dose is the host's, with it the operator's (numpy, 1e-12) at the same Courant numbers; the twin's first step
    against the dump in both variants (1e-10).
  - 14e: the refusals above (the MK closure in the C++ only).
  - 5d (gradient): one step from the initial data of smooth (N = 100, the gate partly open, the control moving
    `s2`): jvp against central differences (1e-5) and reverse mode against jvp (1e-10); without `gate_opt` another
    state and another gradient; a rollout of 20 steps on sod (windows of constant density): the gradient is finite
    and reverse mode equals jvp.
- **verify_prototype (check 17).** Two random 12-input networks with the keys of round 7 and `gateopt=1 optwin=8
  sdose=1`, and S2OPT with `sdose=1`, on the cases of check 10: the checks of 11a. The control against the exact
  amplification factor in numpy: `kappa`, the root of the cubic (Newton distance below 1e-15), the table of
  errors above with its bounds. S2OPT on single modes, one step: the dumped `s2 / (1 - x0^2)` is `v1(x0, sin^2(pi
  k / N))` at every face with `W = 0` and `W = 8` (200 to 10 cells per wavelength, cfl 0.1, 0.5, 0.9). The dump of the
  last step of full runs (smooth, contact, sod, lax) against numpy with `Rw` from the state before that step
  (`trace=`), for S2OPT and for the random networks under the gate. The two limits of the gate (the closed gate
  with converged solves, 1e-12; the open gate bit for bit). The dose of the first step with and without `sdose`;
  `sdose=1` with `dose=host` and with `startup=0`, and each key of this section at 0, write the output file of the
  run without it. S2OPT against S2MAX on resolved waves at T = 1 against the one-step ratio (within 0.03), and
  S2MAX at cfl 0.9 on 50 cells per wavelength with `sdose=1` at most 0.4 of its error without (measured 0.338).
  The refusals. A regression on a trained network: the final network of round 7, seed 0
  (`learned/weights/round7/r7d_it250.txt`) on waves of 200 and 100 cells per wavelength at cfl 0.5, T = 1,
  `sdose=1`: at least 0.98 of S2MAX's error with the keys of round 7 (the gate is closed), at most 0.86 and 0.77
  with `gateopt=1 optwin=8` (measured 1.000 and 0.997; 0.831 and 0.736).

### Training and evaluation

`train.py --round 8` is round 7 with `--sdose 1` (twin `Opts.startup_dose`: the network, the baseline of the loss,
LW-FCT and the baselines of the selection set take their dose from the first step) and `--gate-opt 1 --opt-win 8`
for the network. The selection events log S2OPT against S2MAX on the selection set, and `--baseline s2opt`
normalises the loss with S2OPT in place of S2MAX (not used in round 8). `evaluate.py --round 8` runs every method
of this operator with `sdose=1`, the network with the keys of round 7 and `gateopt=1 optwin=8`, and adds S2OPT
(`LW-FCT+s2opt`) to the controls; `--sdose 0` and `--gate-opt 0` go back one step each. `MEC` and the upstream host
are not touched. Results: `ROUND8.md`.
