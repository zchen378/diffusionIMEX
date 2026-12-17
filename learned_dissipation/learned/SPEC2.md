# The operator on the second-order host (phase 3): specification

This file is the contract for the operator on the second-order all-Mach IMEX host: the C++ operator
(`host1d/ldo2_1d.hpp`, method `ldo2` of `host1d/main_ldo1d.cpp`) and its JAX twin (`learned/twin2.py`, section 8). Rounds 1-8 ran on
the first-order host (`learned/SPEC.md`); this operator reuses their face features (SPEC.md section 2), network format
(SPEC.md sections 3 and 7) and pressure update (SPEC.md sections 4 and 11), and replaces the advective flux.

Three channels per face, all inside a box that is numerically verified to keep the linearised coupled IMEX step
stable (section 3):

- `m_h`: fourth-difference dissipation (the MUSCL-Rusanov dissipation of the host is `m_h = 1`),
- `mu_l`: second-difference diffusion; the doses set `mu_l = nu mu`, `mu` the fraction of the Rusanov diffusion
  (section 3),
- `s2`: dispersion, in `[1, 2]`.

The box is interpolated linearly between its nodes and `mu_l` scales with `nu`, so that the dose is a continuous
function of the state and its effect per step vanishes with `dt` (section 3 gives the measurements behind both).

## 1. Host and stage structure

The host is `host1d/upstream/1d/imex2.hpp` (copied unchanged from the MEC repository): IMEX SSP2(3,3,2) with

    RK_AE = [[0], [1/2], [1/2, 1/2]],   RK_AI = [[1/4, 0, 0], [0, 1/4, 0], [1/3, 1/3, 1/3]],

the advective part explicit and the pressure part implicit. Stage `s` of a step from the state `S` with time step `dt`
(`ldo2::step`, the stage loop of `imex1d::step2`):

    Qe = S + sum_{j<s} RK_AE[s][j] dt H_j       (explicit stage state; density floored at RHO_MIN)
    Qs = S + sum_{j<s} RK_AI[s][j] dt H_j       (implicit stage base; density floored at RHO_MIN)
    adt = RK_AI[s][s] dt
    (D_rho, D_q, D_E) = advective divergence of Qe                     (sections 2-4)
    rho_s = max(Qs_rho - adt D_rho, RHO_MIN),  fq = Qs_q - adt D_q,  fE = Qs_E - adt D_E
    (q_s, E_s, p_s) = pressure stage of (rho_s, fq, fE) with adt and the guess p_guess   (section 5)
    H_s = (state_s - Qs) / adt,   p_guess = p_s

The last stage is the new state. `p_guess` starts as the stored pressure `S.p`. `Stats::rho_clamp` counts the stage
densities raised to `RHO_MIN`.

Time step (`ldo2::run`, as `imex1d::run2`): `dt = min(cfl dx / max_i spd_i, T - t)`, `spd_i = |u_i| + c_i` in the
first `startup` steps (default 5) or with `acoustic_dt`, `|u_i|` otherwise; `c_i = sqrt(gamma p_i / (eps rho_i))`, `p_i`
from `imex1d::pres` under the upstream pressure stage and from `ldo1d::cell_pressure` otherwise (SPEC.md section 11).
`cfl` must lie in `(0, 1]`.

For the density the explicit stage states are forward-Euler substeps of size `dt/2`: with `D_j = D_rho(Qe_j)` and no
floor active, `Qe_1 = rho^n - dt/2 D_0`, `Qe_2 = Qe_1 - dt/2 D_1` and `rho^{n+1} = rho^n - dt/3 (D_0 + D_1 + D_2) =
1/3 rho^n + 2/3 (Qe_2 - dt/2 D_2)`. Section 4 uses this.

## 2. Advective flux

### Slope `minmod` (the host)

`Slope::minmod` with `Dose::host` is the upstream MUSCL-minmod Rusanov flux (`imex1d::advective_div2`); with `Dose::mec`
it adds the MEC correction (`mec::sigma_face`). The C++ uses the upstream expressions in the upstream order: with the
upstream pressure stage, `ldo2 slope=minmod dose=host` (`dose=mec`) reproduces method `host2` (`mec2`), i.e.
`imex1d::run2` without (with) MEC, bit for bit (section 7).

### Slope `flux` (the operator)

Face `f` lies between cells `i = f-1` and `i+1 = f`; cells are read through `imex1d::Ext` (periodic: wrap;
transmissive: clamp). From the explicit stage state, per cell `c`:

    rho_c = max(r_c, RHO_MIN),   u_c = q_c / rho_c,   k_c = eps q_c^2 / (2 rho_c)
    g_c = (q_c, q_c u_c, k_c u_c)            the advective flux of (rho, q, E)

and per face

    smax = max(|u_i|, |u_{i+1}|, SMALL),   lam = dt / dx (the full step),   nu = smax lam
    B2(g) = 1/2 (g_{i+2} - g_{i+1} - g_i + g_{i-1})
    J(w)  = -1/4 (w_{i+2} - 3 w_{i+1} + 3 w_i - w_{i-1})          w = (r, q, E), the stored cell values
    F = 1/2 (g_i + g_{i+1}) - (1/4 - s2/12) B2(g) - 1/2 smax m_h J(w) - 1/2 (mu_l / lam) (w_{i+1} - w_i).

C++ (`ldo2::advective_div`, per component): `cb = 0.25 - s2/12`, `cd = 0.5 smax m_h (-0.25)`, `cm = 0.5 mu_l / lam`,
`F = 0.5 (g_i + g_{i+1}) - cb (0.5 (g_{i+2} - g_{i+1} - g_i + g_{i-1})) - cd (w_{i+2} - 3 w_{i+1} + 3 w_i - w_{i-1})
- cm (w_{i+1} - w_i)`, evaluated in this order. The divergence is `D_c = (F_{c+1/2} - F_{c-1/2}) / dx`.

With the doses of section 3, `mu_l = nu mu` and the last term is `-1/2 smax mu (w_{i+1} - w_i)`: like the `m_h`
term it is a flux proportional to the flow speed, so its change of the state per step is proportional to `dt`.

**Relation to the band analysis.** For `f = a q` with centred slopes, `q^L = q_i + 1/4 (q_{i+1} - q_{i-1})` and
`q^R = q_{i+1} - 1/4 (q_{i+2} - q_i)` give `1/2 (f(q^L) + f(q^R)) = 1/2 (f_i + f_{i+1}) - 1/4 B2(f)` and
`q^R - q^L = J(q)`. The flux above is then exactly the flux of `bands/SECOND_ORDER.md` section 1 with centred slopes,
with the same `m_h`, `mu_l` and `s2`:

    F = 1/2 (f(q^L) + f(q^R)) - 1/2 (dx/dt) [nu m_h (q^R - q^L) + mu_l (q_{i+1} - q_i)] + (1/12) s2 B2(f).

So `m_h = 1, mu_l = 0, s2 = 0` is centred-slope MUSCL-Rusanov, and `s2 = 1` makes the central part the fourth-order
central flux `7/12 (f_i + f_{i+1}) - 1/12 (f_{i-1} + f_{i+2})`. For the nonlinear system the flux form differences
the cell fluxes `g_c` instead of fluxes of reconstructed states; its linearisation is the one analysed.

**The control (`dose=opt`).** For linear advection with centred slopes and the explicit SSP2(3,3,2) polynomial
`P(z) = 1 + z + z^2/2 + z^3/12`, with `z(phi) = -i nu s (1 + S) - 2 nu m_h S^2 - 2 mu_l S + i (nu/3) s2 s S`
(`S = sin^2(phi/2)`, `s = sin(phi)`; SECOND_ORDER.md section 1) and `mu_l = 0`, the expansion of
`log P(z(phi)) + i nu phi` is (sympy)

    phi^3: i nu (s2 - 1 - nu^2) / 12,     phi^4: -nu (3 m_h - nu^3) / 24,
    phi^5: i nu (2 nu^4 + 5 nu^2 s2 - 5 nu^2 - 5 s2 + 13) / 240.

`m_h = nu^3/3` and `s2 = 1 + nu^2` cancel the phi^3 (dispersive) and phi^4 (dissipative) terms; the leading error is
then `i nu (7 nu^4 - 5 nu^2 + 8) phi^5 / 240`. `m_h < nu^3/3` amplifies long waves, so `nu^3/3` is also the long-wave
stability limit; the box of section 3 lies above it.

## 3. Doses and the box

### Box (`bands/bands_second_order_flux.hpp`, `ldo::bands2f`)

Per face, at `nu` (section 2): `m_h in [m_lo(nu), m_hi(nu)]`, `mu_l in [0, mu_hi(nu)]`, `s2 in [S2_LO, S2_HI] =
[1, 2]`. `m_lo` is 1.05 times the lower edge of `m_h` at `mu_l = 0` of the linearised coupled IMEX step (implicit
pressure stages, Picard converged), the largest over `s2 in {1, 1.25, 1.5, 1.75, 2}` and 34 Mach numbers in
`[1e-6, 1]`; `m_hi` and `mu_hi` are those of the coupled box of `bands/bands_second_order.hpp` (SECOND_ORDER.md
section 6.4). Generated and checked by `bands/flux_box_second_order.py` (tables `bands/tables/
second_order_flux_box.json`, lookup vectors `second_order_flux_lookup_checks.json`; test
`bands/tests/test_bands_second_order_flux.cpp`). `box(nu).valid` is false outside `[0, nu_max]`.

Interpolation between the nodes `nu_k = k/100`: linear. On the bracket `[nu_k, nu_k+1]` (left node = the largest
node `<= nu`; an exact node whose right neighbour is invalid takes the left interval), with
`w = (nu - nu_k) / (nu_k+1 - nu_k)`, each bound is `v_k + w (v_k+1 - v_k)` (`v` = `m_lo`, `m_hi`, `mu_hi`; this
expression in this order in the C++, the Python reference and the twin). The interpolant is not conservative by
construction, so `flux_box_second_order.py` verifies the interpolated box on dense boundary points at `w = 1/8, 1/4,
1/2, 3/4, 7/8` of every interval, besides the nodes, a random brute force and a stagnation check.

Why linear: the conservative rule of `bands_second_order.hpp` (larger lower bound, smaller upper bounds of the two
nodes) is piecewise constant in `nu`, and the opt dose takes `m_h = m_lo(nu)`, so the operator jumped where `nu`
crossed a node; a round-off change of `nu` then moved `m_h` by up to the step between two nodes. Measured with that
rule (C++, base configuration, cfl and cfl + 1 ulp): the final state of Sod (N = 200) changed by 9.0e-4, of the smooth
wave (N = 64, cfl 0.95, where `nu` sits at the node 0.95) by 4.2e-5, of the blast (N = 200) by 3.2e-2; with `box=0`
(no lookup, `m_h = nu^3/3`) by 1.3e-14, 1.5e-10 and 1.9e-3; the upstream hosts `host2` and `mec2` by at most 2.1e-12.
With the linear interpolation: 1.9e-14, 1.1e-10 and 1.6e-3, the size of the changes with `box=0`. What remains on
the blast is therefore not the box; the FCT factor, which can jump between 0 and 1 under a round-off change of the
state (section 4), is a candidate, not isolated.

### Doses (`face_dose`)

    const:  (m_h, mu_l, s2) = (m, nu mu, s2)                           keys m=, mu=, s2= (defaults 1, 0, 1)
    opt:    (m_h, mu_l, s2) = (mfac nu^3/3, nu mu, 1 + optc nu^2)      keys mfac=, mu=, optc= (defaults 1, 0, 1)
    net:    z = network(x0..x{n-1}),
            m_h  = clamp(m_lo + z0, m_lo, m_hi)
            mu_l = clamp(nu z1, 0, mu_hi)
            s2   = clamp(1 + optc nu^2 + z2, 1, 2)

`mu` (and `z1`) is the fraction of the Rusanov diffusion: the flux term is `-1/2 smax mu (w_{i+1} - w_i)` (section 2).
Why: a fixed `mu_l` makes the term `-1/2 (dx/dt) mu_l (w_{i+1} - w_i)`, which changes the state by `1/2 mu_l` times its
second difference in every step, however short; the last step of a run (`dt = T - t`) and the stages of a short step
got the full dose. Measured with a fixed `mu_l` and a random network (`mu_l` up to `mu_hi`): one step of length 1e-12 on
the colliding streams changed the face features of the last stage by up to 0.16. With `mu_l = nu mu` the change per
step is proportional to `dt`.

With `box=1` (default) the doses const and opt are clamped into the box per channel (`Stats::clamped` counts the faces
where a channel moved); `dose=net` is always inside it (`box=0` is refused with it). Where the box is invalid
(`nu > nu_max = 1`), all doses with the box use `(m_h, mu_l, s2) = (1, 0, 1)` and `Stats::invalid` counts the face.
`nu` can exceed `cfl` where a stage velocity exceeds the cell velocities of the step's initial state, which set `dt`
(section 1): next to near-vacuum, e.g. DoubleRare123 (`dblrare`, N = 100, cfl 0.4) reaches `nu = 1.91`. With
`box=0` nothing is clamped (a diagnostic: `s2 = 1 + optc nu^2` then exceeds 2 where `nu > 1`, and no stability
analysis covers the flux).

With the box, the opt dose is `(m_lo(nu), nu mu, 1 + optc nu^2)` for `mfac <= 1`: every node has `m_lo >= nu^3/3`
(section 2), and so has the linear interpolant between two nodes (`nu^3` is convex, so its chord lies above it). This
is the control of phase 3 (`OPT2`). A network with `z0 <= 0`, `z1 <= 0`, `z2 = 0` everywhere (for example zero weights
in the last layer and output biases `(-0.5, -0.5, 0)`) gives the same flux as `OPT2` with `mu = 0`, bit for bit
(section 7).

### Features (dose `net`)

`x0..x{n-1}` are the face features of SPEC.md section 2 (`ldo1d::face_features`, `n = 8, 9, 10` or `12`) of the
explicit stage state `Qe`, with `lam = dt/dx` of the full step and `nu` of this section; the cell values are
`rho_c = max(r_c, RHO_MIN)`, `u_c = q_c / rho_c` and `p_c = max(imex1d::pres(rho_c, q_c, E_c, eps), P_MIN)`. The
network has 3 outputs (`ldo2::kOutputs`); weights in the text format of SPEC.md section 7 (`learned/netio.py`).

## 4. FCT on density (`fct=1`, default with `slope=flux`)

Per stage, Zalesak's limiter between the flux of section 2 and the first-order Rusanov flux of the cell values with
the same `smax`:

    FL_rho = 1/2 (q_i + q_{i+1}) - 1/2 smax (r_{i+1} - r_i)
    FL_q   = 1/2 (q_i u_i + q_{i+1} u_{i+1}) - 1/2 smax (q_{i+1} - q_i)
    FL_E   = 1/2 (k_i u_i + k_{i+1} u_{i+1}) - 1/2 smax (E_{i+1} - E_i)
    A = F - FL (per component)

The bounds come from the density forward-Euler substep of size `dts = dt/2` (section 1): `rhoL_i = r_i - (dts/dx)
(FL_rho,i+1/2 - FL_rho,i-1/2)`, `mx_i = max(r, rhoL over i-1..i+1)`, `mn_i = min(...)`. With `fctrelax=<kappa>`
(`Params::fct_relax`), `fctratio=<sigma>` the bounds are relaxed at smooth extrema exactly as in SPEC.md section 13
(curvature `c` from the second differences of `r` over `i-1..i+1`, kept where the smallest `|d|` is at least `sigma`
times the largest, at a local extremum within `i-1..i+1`, not within two cells of a transmissive boundary;
`mx -= kappa c` for `c < 0`, `mn -= kappa c` for `c > 0`). Then

    mn_i = max(mn_i, theta mn0_i)     theta = relfloor= (Params::fct_relax_floor); mn0 the unrelaxed bound
    mn_i = max(mn_i, RHO_MIN).

The relative floor keeps a relaxed lower bound at a positive fraction of the unrelaxed one: without it the relaxation
can lower the bound of a cell next to near-vacuum to `RHO_MIN` (case DoubleRare123 of the suite fails without it).
Zalesak's factors `R+`, `R-` from the antidiffusive inflows `(dts/dx) A_rho`, one factor per face
`alpha = min(R+_down, R-_up)` by the sign of `A_rho`, applied to all three components: `F = FL + alpha A`.
`Stats::fct_viol` is the largest violation of `[mn, mx]` by the substep with the limited flux, relative to
`max(1, |mx|)`. With `fct=0` the flux of section 2 is used unlimited. With `pfs >= 0` the factor is set to 0 on the
faces next to cells at the pressure threshold before the flux is formed (section 11).

`alpha` is not a continuous function of the state where the antidiffusive flux and the room left by the bounds are
both at round-off level (the factor is then a ratio of round-off quantities; its effect on the flux, `alpha A`, stays at
round-off). Measured with the twin: changing the values of the state before the last step of Sod (N = 200, a random
network) by at most one ulp each moved the `alpha` of a face of the last stage by 1.

Defaults: `fct=1` with `slope=flux`; `fctrelax=0.25` with `fct=1`; `fctratio=0.5`; `relfloor=0.5` with
`fctrelax > 0`; `pfs=-1`. Refused: `fct=1` with `slope=minmod`, `fctrelax > 0` with `fct=0`, `relfloor > 0` with
`fctrelax = 0`.

## 5. Pressure stage

If none of `ce`, `jacobi`, `warm`, `pos` is set, the stage uses the upstream `imex1d::pressure_stage` and
`E_s = max(p_s/(gamma-1) + k_s, k_s + P_MIN/(gamma-1))`. Otherwise it uses the pressure update of the first-order
operator (`ldo2::stage_pressure`; the part of `ldo1d::step` after the advective update: Picard iterations with GMRES or
the positivity solve, conservative energy update, floor relaxation; SPEC.md sections 4 and 11) with the stage's
`adt` in place of `dt`, the stage values `(rho_s, fq, fE)` and the guess `p_guess`. The keys and their refusals are
those of method `ldo` (`ce=1` needs `picard=3`; `pos=1` needs `ce=1`; `prelax=1` needs `pos=1`).

Recommended with the flux form (the base configuration of phase 3): `ce=1 warm=1 picard=3 pos=1 prelax=1`, without
`jacobi`. Measured on RP0 (`rpcontact`, density ratio 1e5, `slope=minmod`): Jacobi-preconditioned GMRES stalls in
the stages (solves at the iteration cap, relative residual 1.3) and the run ends non-finite with `ce=1 jacobi=1`;
without `jacobi` the largest relative residual is 8.4e-10 and the error equals the host's.

GMRES restarts. The driver's GMRES restarts every 30 iterations (`grestart`, default of `imex1d::Params`). On RP0 the
pressure system is ill-conditioned (density ratio 1e5; acoustic Courant number about 1500 in the light gas) and
restarted GMRES stagnates: in the base configuration (`dose=opt`) 20 to 33 % of the pressure solves of the runs at N =
150, 180, 220 and 300 stop at the iteration cap (`gmaxit` 4000; 7 % at N = 400), and OPT2 blows up at N = 120 and 200
(at N = 200 the velocity error in the light gas next to the outflow boundary grows by about 11 % per step from 1e-7 at
step 88 to 3e-3 at step 184; max nu 3.497, 2509 steps instead of 255) and at N = 250 (max nu 0.491 at t = 0.45; the
run to T = 0.5 had not ended after 900 s), but not at N = 150, 180, 220, 300, 400 and 800. A tighter tolerance with
more iterations does not help (N = 200, `gtol=1e-12 gmaxit=20000`: max nu 7.7), and host2 itself blows up at N = 100
(step 9). The twin, which solves the systems exactly, runs OPT2 stably at N = 100, 120, 200 and 250, and so does the
C++ with `grestart=N+8`, GMRES without restart (no solve at the cap; also host2, MEC2 and host2+P at N = 100 and 200;
N = 250 in 2 s). `learned/evaluate2.py` therefore runs every method with `grestart=N+8` by default (`--grestart`); the
driver's default is unchanged, and the numbers of section 11 are with it.

## 6. Driver (`main_ldo1d <test> <N> ldo2 [key=value ...]`) and diagnostics

Keys: `slope=minmod|flux`, `dose=host|mec|const|opt|net` (default `host` with `minmod`, `opt` with `flux`), `m=`,
`mu=`, `s2=`, `mfac=`, `optc=`, `box=0|1`, `weights=<file>`, the gate `gate8= gate8win= gate8lo=` (section 10; also
keys of method `ldo`) and its flatness floor `gate8flat= gate8flatw= gate8flatmono=` (section 10), `fct=0|1`,
`fctrelax=`, `fctratio=`, `relfloor=`, the fail-safe `pfs= pfsk=` (section 11), the pressure keys `ce= jacobi=
warm= picard= pos= prelax= peps= ptheta= pm0= pnewton=`, `startup=<n>`, `dump=<file>`, `dumpstate=<file>`,
`trace=<file>`, and the common keys (`cfl=`, `T=`, `closure=`, `gtol=`, ...). The other keys of method `ldo` (`a=
cev= evmax= p2cap= mguard= map2= map3= map4= floornu= floorw= floordu= s2f= sdose= s2opt= gateopt= optwin=`) are
refused with `ldo2`, and `slope= m= mu= mfac= optc= box= relfloor= dumpstate= pfs= pfsk= gate8flat= gate8flatw=
gate8flatmono=` with the other methods.

Output file: the header of 20 doubles of `main_ldo1d` (SPEC.md section 8) with, for `ldo2`, `diag[0]` = fraction of
limited faces (`alpha < 1`), `diag[3]` = mean `m_h`, `diag[4]` = pressure-floor clips, `diag[5]` = `fct_viol`,
`diag[7]` = mean `s2` (the others 0), then `rho`, `u`, `p`. Means are over all faces of all stages of all steps.

`dump=<file>`: the faces of the last stage of the last step, `N+1` records of `6 + n` doubles: face index, `nu`,
`m_h`, `mu_l`, `s2`, FCT factor `alpha` (1 without FCT), then the `n` features (dose `net`; `n = 0` otherwise).

`dumpstate=<file>`: the explicit stage state `Qe` of that stage (section 1, density floored), the input from which
the dumped faces are computed: `3N` doubles `rho[N] q[N] E[N]` (`ldo2::Ctx::dump_state`).

`trace=<file>` (as with method `ldo`, SPEC.md section 10): the state before every step and after the last one, records
of `3 + 4N` doubles `steps t dt rho[N] q[N] E[N] p[N]` (the last record has `dt = 0`); `ldo2::Ctx::on_step`.

## 7. Tests

`experiments/verify_ldo2.py` (exit status 0 iff every check passes):

1. `ldo2 slope=minmod dose=host|mec` against `host2|mec2`: bit for bit on 15 configurations (Riemann problems, smooth
   advection, contacts, colliding streams, blast, noise, an acoustic wave, the MK closure).
2. The base configuration (with `pfs=2`) on the 10 Riemann problems of `run_suite` (N = 200), smooth advection
   (cfl 0.95 and 0.4), contacts (p = 1 and 1e5), colliding streams, blast and noise: finite, `fct_viol < 1e-12`, no
   stage density raised to `RHO_MIN`, no p-floor clip, invalid faces only where a stage velocity takes `nu` above 1
   (section 3), mass, momentum and energy conserved to 1e-12 on the periodic problems, and the dumped faces carry
   exactly the opt dose.
3. `dose=net` with a zero last layer and output biases `(-0.5, -0.5, 0)` against `dose=opt`: bit for bit.
4. Random networks: the dumped `(m_h, mu_l, s2)` equal the mapping of section 3 applied to the dumped features (an
   independent numpy evaluation, 1e-12) and lie in the box; the periodic runs conserve to 1e-12.
5. The features of one step of length 1e-12 against an independent numpy implementation of SPEC.md section 2 on the
   initial state (1e-8: they are those of the last stage), and `nu` against `smax dt/dx` (as a velocity, 1e-9).
6. The refused configurations of sections 3-6, 10 and 11 exit with status 2.
7. The resolution gate (section 10): random networks with 9, 10 and 12 inputs under a gate closed at every face
   (`gate8=2 gate8lo=1.5`; `x8 <= 1`) bit-identical to `dose=opt` on Sod, RP0, smooth, DoubleRare123 and blast, with
   and without the window; under open gates (the gate of the face; the window `W = 8`; the window with the dead zone
   0.15; `gate8=0.3 gate8win=3 gate8lo=0.1`) on Sod, Toro 3, the colliding streams and smooth advection, the dumped
   `(m_h, mu_l, s2)` equal the mapping of section 3 applied to the outputs scaled by the gate from the dumped `x8`
   (an independent numpy window mean; 1e-12), lie in the box, and the periodic runs conserve to 1e-12. The flatness
   floor: `gate8flat=0` bit-identical to no key (Sod, smooth); with the gate of phase 3 (`gate8=0.75 gate8win=8
   gate8lo=0.45`) and `gate8flat=0.03` the gate closed at every face of the smooth test (N = 100 at cfl 0.95 and 0.4,
   N = 200) and the runs bit-identical to `dose=opt`; under open gates with the floor (the window with the dead zone
   and `kappa = 0.03`; the face's gate with `kappa = 0.01`, `K = 4`) on Sod, Toro 3, the colliding streams and smooth
   advection, the dumped dose equals the mapping with the gate from an independent numpy `x8` with the floor of the
   dumped stage state (`dumpstate=`; 1e-12), in the box, conserving on the periodic runs. The floor faded on
   monotone windows: `gate8flatmono=0` bit-identical to no key (Sod, smooth; with `gate8flat=0.03`); under open gates
   with `gate8flat=0.03 gate8flatmono=1` (the window with the dead zone; the gate of phase 3) on the same four
   problems, the dumped dose equals the mapping with the floor of each face from an independent numpy `x9` of the
   dumped stage state (1e-12), in the box, conserving on the periodic runs.
8. The fail-safe (section 11): bit-identical to `pfs=-1` where no cell reaches the threshold (Sod, Lax, Toro 4,
   smooth, contacts, colliding streams, noise; the driver's `pfs:` line counts no cell); on DoubleRare123, the
   expansion `u = -+3` and a periodic expansion at the boundary, with windows 0, 2 and 5 and thresholds 10 and 1
   `p_eps`, at times when the last stage has cells at the threshold, the dumped factor is 0 on every face within the
   window of a cell of the dumped stage state whose pressure (independent numpy) is at most the threshold; the box
   corner `(m_lo, 0, 2)` leaves the FCT bounds on DoubleRare123 and the `u = -+3` expansion without the fail-safe and
   keeps them with it (finite, no stage density raised to `RHO_MIN`, max nu <= 1).

`bands/tests/test_bands_second_order_flux.cpp`: the header against its tables (the node values and their
construction rule, the 507 lookups of `second_order_flux_lookup_checks.json`) and `max |G| <= 1` at 7500 points of
the interpolated box. `learned/golden2_test.py`: the C++ against the twin (section 8).

## 8. JAX twin (`learned/twin2.py`) and golden test (`learned/golden2_test.py`)

The twin implements `ldo2` with `slope=flux`, `ce=1` and `picard=3`: the doses of section 3, `box`, the gate of
section 10, `fct`, `fctrelax`, `fctratio`, `relfloor`, the fail-safe `pfs`, `pfsk` of section 11, `startup`,
`acoustic_dt` and the pressure keys `pos`, `prelax`, `peps`, `ptheta`, `pm0`, `pnewton` (`opts_from_keys` maps the
driver keys to `Opts2` and refuses the others; its default is the driver's, `pfs=-1`, while `Opts2()` is the base
configuration with `pfs=2`). It takes from `learned/twin.py` the state, the test setups of `main_ldo1d`
(`init_test`), the face features (SPEC.md section 2), the network (`mlp`) and the pressure update of the first-order
operator (SPEC.md sections 4 and 11), called with the stage's `adt`. Entry points:
`run(state, setup, opts, params)`, a Python loop over a jitted step with the time-step rule of `ldo2::run`; `rollout`
and `make_rollout`, a `lax.scan` over a fixed number of steps for training (steps after `T` are masked, `dt` is under
`stop_gradient`, `jax.checkpoint` per step, truncated backpropagation `tbptt=K`); `init_params`, a network whose last
layer is zero with output biases `(-0.5, -0.5, 0)`, whose dose is `OPT2` with `mu = 0` (section 3).

Where the twin differs from the C++:

- it solves the pressure systems exactly, the C++ by GMRES to `gtol`, so the stage states differ at the level of the
  GMRES residual;
- XLA on the CPU flushes subnormal inputs to zero, the C++ keeps them. Measured on Toro 3 (N = 200): a momentum of
  -2.8e-313 in the gas at rest made the C++'s FCT factor of a face 0 (limited) and the twin's 1 (`skip`); the flux was
  the same either way;
- jitted, XLA may contract `a*b + c` into an FMA; op by op (`jax.disable_jit()`) it does not, nor does `g++ -O2` on
  x86-64.

Gradients (the forward values do not depend on these options). `fct_grad='reg'` (default) differentiates the
Zalesak ratios with the denominator padded by `fct_grad_delta = 1e-6` times the local upper density bound (as in
twin.py). `clamp_grad='pass'` (for training) gives the three clamps of the network dose the derivative of
`twin.clamp_pass`: inside the box the full derivative, outside only the part that moves the output back inside. The
features `x8..x11` are under `stop_gradient` (twin.py: switches, not quantities to differentiate), so the gradient of
a rollout leaves out the paths through them.

The derivative with FCT depends on the rounding, mostly at faces whose antidiffusive flux `A` is near round-off
level, where the FCT factor is a ratio of round-off quantities (section 4). Measured on one step from a Sod state
(N = 64, after 21 steps of the base configuration; derivative with respect to the state along a random direction):
the jitted and the op-by-op evaluation differ by 1.1e-7 (relative); 3.5e-16 with `fct=0`; with the faces where
`|A| <= 1e-14` in all three components treated as skipped (a modified copy of the twin; 13 of the 26 limited faces
of the first stage) by 1.8e-8, with `|A| <= 1e-12` by 2.5e-10. Over a rollout (random 8-input network, Sod, N = 64,
30 steps) the derivative of the loss along two random directions differed by 1.6e-4 and 3.5e-4 between the two
evaluations; on a smooth wave (N = 32, 20 steps) by at most 4e-15. Evaluated op by op, forward and reverse mode agree
to 1e-14.

Where pressures are floored the derivative is approximate and, beyond a few floored cells, the loss is not smooth. The
positivity solve takes the parameter `M` and the refinement of the floored rows under `stop_gradient` (twin.py, the
pressure update of SPEC.md section 11), so the gradient leaves out the paths through them. On the Riemann problem
`rL = 1, pL = 0.4, rR = 0.8, pR = 0.3` over its full time (N = 64, random networks, `fct_grad_delta = 1e-10`, without
the fail-safe of section 11), the jitted jvp along three random directions against central differences (best `h` of
1e-3 .. 1e-6): `uL = -1, uR = 1.2` with 9 floored final pressures (summed over the steps, as `pos_floored_final`; 8
inputs, seed 17) within 2.8e-9, with 4 (seed 13) within 1.0e-9; `uL = -1.3, uR = 1.5` with 34 (seed 19) off by 2.8e-6
to 6.3e-5, nearly the same for every `h` (consistent with a left-out path); `uL = -2.8, uR = 3.1` with 4140 (seed 11)
the jvps along eight directions were 6.1e2 to 2.7e4 in magnitude, the medians of the central differences over seven
`h` at most 2.1, and along the first direction the central differences ranged from -3.6 to 56. OPT2 floors hundreds to
thousands of final pressures on such expansions (section 9).

`learned/golden2_test.py` (exit status 0 iff every check passes; the details are in its docstring):

1. Teacher forcing on 33 cases, in the base configuration (with `pfs=2`) unless stated: Sod, Toro 3, RP0
   (`rpcontact`), the contact at `p = 1e5`, DoubleRare123, the smooth wave at cfl 0.95 and 0.4, the colliding streams
   and the blast; the variants `dose=const`, `mfac=2 optc=0.5 mu=0.02`, `box=0`, `fctrelax=0 relfloor=0`,
   `pos=0 prelax=0`, `fct=0 pfs=-1` and `startup=0`; random networks with 8, 10 and 12 inputs on six of these
   problems, and on seven under the gate of section 10 (Sod: `gate8=0.4 gate8win=8 gate8lo=0.15`; the smooth wave:
   `gate8=0.4`, the face's own `x8`; the colliding streams: `gate8=0.3 gate8win=4 gate8lo=0.1`; with the flatness
   floor, Sod as before with `gate8flat=0.03` and the smooth wave with `gate8=0.4 gate8flat=0.01 gate8flatw=4`; with
   the floor faded on monotone windows, Sod as before with `gate8flat=0.03 gate8flatmono=1` and the colliding streams
   with the gate of phase 3 and `gate8flat=0.03 gate8flatmono=1`; with the floor the dose check computes the gate's
   `x8` from `dumpstate=`); four cases on the fail-safe of section 11:
   DoubleRare123 with `pfs=-1`, with `pfs=0 pfsk=3` and with the least dissipative corner of the box
   (`dose=const m=0 s2=2`), and an expansion at the periodic boundary with a 12-input network and `pfs=3` (the last
   three end where the last stage has cells at the threshold, so that the stage check below covers the fail-safe's
   factor 0). From the C++ state before every step: the twin's `dt` against the C++'s (bit for bit in every step of
   every case) and one twin step against the C++'s next state, per field relative to its largest value,
   `<= max(1e-11, 1e3 gtol)` (largest: 3.0e-14 at `gtol = 1e-14` except the colliding streams, 8.9e-13, and 3.4e-12
   with the gate; 2.8e-7 on RP0 and 9.2e-9 on the contact at `p = 1e5`, where GMRES attains only 3e-10 and 2e-11). The
   last stage of the last step, op by op: the dose of every face from the dumped `nu` and features, and every dumped
   field from the C++'s own stage state (`dumpstate=`), both bit for bit (on Toro 3, 20 faces within 10 cells of a
   subnormal stage value are excluded: one of them differs, by the FCT factor above).
2. Whole runs: the final `rho`, `u`, `p` of the twin against the C++'s within `max(1e-9, 10 spread)`, the spread
   being the largest change of the final state under `cfl` + 1 or 2 ulp and a 10 times looser `gtol` (the FCT factor
   and the clamps are discontinuous at round-off level); equal step counts where the spread is at most 1e-9.
3. Twin internals: the box lookup against the 507 lookups of `second_order_flux_lookup_checks.json` (bit for bit),
   `rollout` against `run`, the zero network of `init_params` against `dose=opt` (bit for bit in `run`), a random
   12-input network under a gate closed at every face against `dose=opt` (bit for bit in `run`), the batched
   rollout against single ones.
4. Gradients of a rollout loss (`fct_grad_delta = 1e-10`, `dt` frozen) on Sod (30 steps), the smooth wave (20 steps)
   and the expansion `uL = -1, uR = 1.2` above (full time; its run with the 8-input network must floor final
   pressures: 1, with 3 cells under the fail-safe; 9 with `pfs=-1`), each with an 8-input and a 12-input network, and
   Sod with the 12-input network under the gate (`gate8=0.4 gate8win=8 gate8lo=0.15`; the gate, a function of `x8`,
   carries no derivative either): reverse mode against jvp op by op (`<= 1e-12`); with 8-input networks the jitted jvp
   against central differences within `max(1e-5, 10 spread)`, the spread being the relative difference between the
   jitted and the op-by-op jvp (above); with 12-input networks reported only (`x8..x11` carry no derivative); the
   gradient finite.

## 9. OPT2 in strong expansions

OPT2 (section 3: `m = m_lo`, `mu = 0`, `s2 = 1 + nu^2`) is under-dissipative where two rarefactions open a
near-vacuum: the pressure update of section 5 then floors many pressures (counts summed over the steps, SPEC.md
section 11). The measurements of this section were made without the fail-safe of section 11 (`pfs=-1`, the other
keys of the base configuration). With the C++ (`dose=opt`): DoubleRare123 (`dblrare`, N = 200; exact star pressure
1.9e-3): 534 floored pressures in the solves, 187 floored final pressures, 186 relaxed cells, max nu 1.220, smallest
final density 4.134e-3; with `pfs=2`: 1218, 401 and 389, max nu 0.452, smallest final density 5.821e-3 (426 cells
at the threshold and 1456 faces set to the first-order flux, summed over the stages). `rptworare` (N = 200): no
floored pressure. The Riemann problem `rL = 1, pL = 0.4, rR = 0.8, pR = 0.3` (N = 64, full time) with
`uL = -1.6, uR = 1.8` (exact star pressure 4.5e-3): 887 floored final pressures, 2658 in the solves; the twin also
floors 887 final pressures. The twin on the same problem with `(uL, uR) = (-2.0, 2.2), (-2.2, 2.5), (-2.4, 2.7),
(-2.6, 2.9), (-2.8, 3.1)` (the last: exact star pressure 4.3e-6): 1510, 1925, 2379, 3186 and 3599 floored final
pressures. A random 12-input network (16, 16 hidden units, seed 13, gain 0.5) floors none on these six Riemann
problems (on the last, over the faces and steps: mean `m_h` 0.45, mean `mu_l` 0.23, mean `s2` 1.62). Random 8-input
networks (16, 16 hidden units, gain 0.5; seeds 13, 17, 19) floor 0 to 9 on `uL = -1, uR = 1.2` and 34 to 884 on
`(-1.3, 1.5), (-1.6, 1.8), (-2.0, 2.2), (-2.8, 3.1)`; seed 11 floors 4140 on the last. Such flows are in the training
data (`expand` in train.py) and in the selection sets (`expand_vac76`); their gradients are approximate or, with many
floored cells, not informative (section 8), which the per-problem gradient clipping of train.py bounds.

## 10. Resolution gate of the network dose (`gate8=`, `gate8win=`, `gate8lo=`, `gate8flat=`, `gate8flatw=`,
`gate8flatmono=`)

Why. Two training runs of `learned/train2.py` without a gate (from OPT2's dose, output biases `(0, 0, 0)` and
`(-0.05, -0.05, 0)`; set for 60 iterations, stopped after 24) made the error of the periodic problems worse than
OPT2's while the Riemann problems stayed near OPT2's: the mean error ratio to OPT2 on the validation problems of the
bucket `per200` was 2.58 after 10 iterations and 17.8 after 20 (157.5 with the biases -0.05), and on the selection
problem `wave_M0.05` (one wavelength of a density wave advected at Mach number 0.05) 12.8 and 101 (1096). OPT2 is
accurate on resolved smooth flow (the suite's smooth advection, N = 100, cfl 0.95: L1(rho) 5.4e-4 against 3.2e-2 for
`host2`), so small changes of the dose there change the ratio a lot. The gate of the first-order operator (SPEC.md
sections 15 and 19) holds the dose at its control where the density is resolved; here the control is OPT2.

Definition (dose `net` with a network with `x8`: 9, 10 or 12 inputs; `Params::gate8 > 0`). Per face of a stage, `x8`
is the resolution feature of SPEC.md section 2 (`ldo1d::face_resolution` of the density of the explicit stage state
floored at `RHO_MIN`; the network's input `x8` of the face). The gate's argument `x8g` is `x8` of the face
(`gate8win=0`) or, with `gate8win = W > 0`, the mean of `x8` over the faces within `W` faces (`ldo2::gate_window_mean`,
as `ldo1d` in SPEC.md section 19: periodic, face indices modulo `N`, face `N` is face 0; otherwise the faces `0..N` of
the domain; the sum pairs the faces `f-k` and `f+k`). The scale is

    g8 = min(1, x8g / gate8)                                          gate8lo = 0
    g8 = min(1, max(0, (x8g - gate8lo) / (gate8 - gate8lo)))          0 < gate8lo < gate8 (the dead zone)

and the network's outputs enter the mapping of section 3 as `z_k <- g8 z_k` where `g8 > 0` and `z_k <- 0` where
`g8 = 0` (the closed gate). With a closed gate the dose is `(m_lo, 0, 1 + optc nu^2)`, that of `dose=opt` with `mu = 0`
and `mfac <= 1` (section 3) bit for bit: `m_lo + 0 = m_lo`, `nu 0 = +0`, `(1 + optc nu^2) + 0 = 1 + optc nu^2`. `x8`
of a single mode with `m` cells per wavelength (SPEC.md section 2): 0.401 at `m = 25`, 0.201 at 50, 0.0015 at 100.

Refused (status 2): `gate8` negative or not finite; `gate8 > 0` without `dose=net` and a network with `x8`;
`gate8win` negative or not an integer; `gate8win > 0` without `gate8 > 0`; `gate8lo` negative or not finite;
`gate8lo > 0` unless `gate8 > 0` and `gate8lo < gate8`. Diagnostics: `Stats::sum_g8` (the scale summed over the faces;
1 per face without the gate) and `Stats::gate_closed` (faces with `g8 = 0`); with `gate8 > 0` the driver prints
`gate: mean g8=..., closed ...` (fractions of all faces of all stages and steps).

Twin: `Opts2.gate8`, `gate8win`, `gate8lo`; `twin2.gate_scale` (the window mean of `twin.gate_window_mean`). The gate
carries no derivative (`x8` under `stop_gradient`, as in twin.py): the gradient flows through `g8 z`, not through
`g8`.

### Flatness floor (`gate8flat=`, `gate8flatw=`)

Why. On the suite's smooth test (`rho = 2 + sin^4(pi x)`) the gate of the phase-3 networks opens around the two
minima of the profile and nowhere else (PHASE3.md, section 5). The minima are zeros of order four of `rho - min rho`:
within a few cells of them the first to fourth differences of the density that `x8` compares are all of order
`dx^4`, so `R4` is of order one at every resolution and `x8` reads the flat minimum as an under-resolved wave.

Definition (`Params::gate8flat = kappa > 0`, with `gate8 > 0`; `ldo2::gate_resolution`). The gate's `x8` of face `f`
is that of SPEC.md section 2 with the denominator of `R4` raised by the range of the density around the face:

    R4 = (1/4) sqrt((T^2 + Q^2) / (D_C^2 + S^2 + t^2 + (kappa r)^2)),   r = max - min of rho_c over the cells f-K..f+K-1

with `T, Q, D_C, S, t` as there (`ldo1d::resolution_parts`; the sum `D_C^2 + S^2 + t^2` first), `rho_c` the density
of the explicit stage state floored at `RHO_MIN`, the cells through `Ext` (periodic: modulo `N`; otherwise clamped
to the domain) and `K = gate8flatw` (default 16: 32 cells); then `x8 = min(1, 1 + log2(R4) / 10)` for `R4 > 2^-10`,
else 0. The window mean and the scale above are unchanged, and the network's input `x8` is not floored. Since
`R4 <= |(T, Q)| / (4 kappa r)`, a face reads as under-resolved only where the third and fourth differences of the
density there are not small against `kappa r`. The window `f-K..f+K-1` is symmetric about the face and min and max
are exact, so the floored `x8` is mirror symmetric bit for bit, as `x8`. Cost: `2K` reads per face and stage.

Effect, on profiles (the numpy reference of `experiments/verify_ldo2.py`, `kappa = 0.03`, `K = 16`, window mean
over `W = 8`): a single mode with 8, 12.5, 25 and 50 cells per wavelength keeps its window mean nearly unchanged
(0.723, 0.598, 0.401 and 0.201 without the floor; 0.722, 0.596, 0.383 to 0.387 and 0.147 to 0.160 with it, over the
faces); the initial profile of the smooth test (N = 100, 200, 400) has 31, 35 and 35 faces above 0.45 (`gate8lo` of
phase 3) without the floor and none with it (largest window mean 0.61 to 0.64, and 0.24 to 0.33); a density jump
`1 + 0.5 (1 + tanh(j / w))` (N = 200) has 21, 32 and 51 faces above 0.45 for `w = 1, 2, 4` without the floor and
9, 9 and 0 with it: the floor also closes the gate on the tails of smeared fronts (where the differences fall
geometrically, so that `R4` is of order one), and on fronts smeared over several cells altogether. Measured on the
suite in PHASE3.md, section 5.

Refused (status 2): `gate8flat` negative or not finite; `gate8flat > 0` without `gate8 > 0`; `gate8flatw` not an
integer in `[1, 64]` (`ldo2::kGateFlatMax`); `gate8flatw != 16` without `gate8flat > 0`. Twin: `Opts2.gate8flat`,
`gate8flatw`; `twin2.gate_resolution` (the range by `lax.reduce_window` over the cells `-K..N+K-1` through `Ext`),
under `stop_gradient`, read by the gate in place of the network's `x8` (checked once, op by op, against an independent
numpy evaluation: bit for bit on 64 profiles); the golden test (section 8) checks it against the C++ through the
dumped dose, and `experiments/verify_ldo2.py` the C++ against the numpy reference (section 7).

### The floor faded on monotone windows (`gate8flatmono=`)

Why. The floor closes the gate on the tails of smeared fronts as well (above). With the phase-3 networks, trained
without the floor, `kappa = 0.03` halved their gain on Sod and cut those on RP0 and the contacts by a third
(PHASE3.md, section 5). A front is monotone over a window around it; the flat extrema the floor was made for are not.

Definition (`Params::gate8flatmono = 1`, with `gate8flat = kappa > 0`; `ldo2::gate_flat_mono`). The floor of face `f`
is

    kappa_f = kappa (1 - ramp(x9)),   ramp(x9) = clamp(10 (x9 - 0.8), 0, 1)

with `x9` the monotonicity of SPEC.md section 2 (`ldo1d::face_monotonicity` of `rho_c`, the cells `f-9..f+8`) and
`ramp` the rising edge of the front mask of `x10`, `x11` there (`ldo1d::kX10Slope`, `kX10Lo`): the full floor where
the density has an extremum within the window (`x9 <= 0.8`), none where it is monotone there (`x9 >= 0.9`; then
`(kappa_f r)^2 = 0` and the gate's `x8` is the network's). `kappa_f` replaces `kappa` in `R4` above (the product
`kappa (1 - ramp)` first, then `kappa_f r`). Mirror symmetric bit for bit, as `x9`. Cost: 18 more reads per face and
stage.

Effect, on the profiles above (`kappa = 0.03`, `K = 16`, `W = 8`): the initial profile of the smooth test (N = 100,
200, 400) has 0, 0 and 7 faces above 0.45 (largest window mean 0.428, 0.448 and 0.453). The 7 are the faces at the
three minima and next to them: at N = 400 the flat part around a minimum is wider than the window of `x9`, so the
faces 10 or more cells from the minimum are monotone over it and get no floor (of the faces within 0.12 of a
minimum, 80 of 95 have none at N = 400, 32 of 47 at N = 200 and 8 of 23 at N = 100), and the window mean of the
gate averages them with the floored faces at the minimum. The tanh jumps have 21, 32 and 50 faces above 0.45
(without the floor 21, 32 and 51). Measured on the suite in PHASE3.md, section 6.

Refused (status 2): `gate8flatmono` not 0 or 1; `gate8flatmono=1` without `gate8flat > 0`. Twin:
`Opts2.gate8flatmono`; `twin2.gate_flat_kappa` (`twin.monotonicity` and the ramp of `twin.front_mask`), under
`stop_gradient`; checked against the C++ by the golden test through the dumped dose (section 8) and in the C++
against the numpy reference of `experiments/verify_ldo2.py` (section 7).

## 11. Positivity fail-safe (`pfs=`, `pfsk=`)

Why. Networks trained under the gate of section 10 (two pilot runs of `learned/train2.py` without the fail-safe, 60
iterations, `gate8=0.4 gate8win=8 gate8lo=0.15` and `gate8=0.75 gate8win=8 gate8lo=0.45`) failed on DoubleRare123
although their dose stays inside the box (C++, N = 400, checkpoints every 10 iterations): the checkpoints of
iterations 40, 50 and 60 of the first run and 20, 40, 50 and 60 of the second left the FCT bounds (`fct_viol` 1.2e-5
and 2.3e-5 at iterations 40 and 20) or ended non-finite; the others kept the bounds (iterations 0 to 30 of the first
run, 0, 10 and 30 of the second; max nu up to 2.04, and 9.70 at iteration 30 of the second). In a failing run the two
cells at the centre overshoot in velocity during the startup steps, their pressures reach the positivity floor, and
they keep ejecting mass while their velocity grows (to 1e24 in the trace of a non-finite run); OPT2 reaches
`|u| = 3.16` there and recovers. The box is a set of linear stability: the least dissipative corner of the box,
`(m_h, mu_l, s2) = (m_lo, 0, 2)` (`dose=const m=0 s2=2`, `m_h` clamped to `m_lo`), fails in the same way without the
fail-safe, on DoubleRare123 (N = 200: `fct_viol` 3.0e-5, 3234 stage densities raised to `RHO_MIN`, max nu 11.4) and on
the stronger symmetric expansion `rL = rR = 1, uL = -3, uR = 3, pL = pR = 0.4` (T = 0.1, N = 200: `fct_viol` 0.26, max
nu 8.0e6, max `|u|` 1300 at the end), so the failure is the operator's near vacuum, not the network's.

Definition (`Params::pfs = W >= 0`; needs `fct=1`). Per stage, after Zalesak's factors of section 4: every cell `i`
whose pressure in the explicit stage state, `imex1d::pres(Qe_rho_i, Qe_q_i, Qe_E_i)` (floored at `P_MIN`), is at most
`pfsk p_eps` (`Params::pfsk`, default 10; `p_eps` the key `peps=`, default 1e-7) sets `alpha = 0` on the faces
`i-W .. i+1+W` (periodic: face indices modulo `N`, face `N` is face 0; transmissive: the faces `0..N`). These faces
take the first-order Rusanov flux `FL` of section 4 in all three components. The rule does not look at the dose: it
acts on `const`, `opt` and `net` alike. Where no cell is at the threshold the operator is unchanged bit for bit. A
cell whose pressure was floored in the last pressure stage is at the threshold in the next stage: the floor keeps
`E - k` below `p_eps / (gamma - 1)` and stores the positive surrogate in `p` only (SPEC.md section 11). In the base
configuration of `verify_ldo2.py` (part 2) the fail-safe acts on DoubleRare123 (426 cells, summed over the stages),
the two-shock problem `rptwoshocks` (296), the blast (12) and Toro 3 (5), and on none of the other 13 problems.

Diagnostics: `Stats::pfs_cells` (cells at the threshold, summed over the stages) and `Stats::pfs_faces` (faces given
`alpha = 0`, faces `0..N` summed over the stages); with `pfs >= 0` the driver prints `pfs: cells ..., faces ...`.
Refused (status 2): `pfs` not an integer in `[-1, 16]` (`ldo2::kPfsMax`); `pfs >= 0` with `fct=0` (so also with
`slope=minmod`); `pfsk` not finite or `<= 0`; `pfsk` other than 10 with `pfs = -1`; `pfs=`, `pfsk=` with the other
methods. Default `pfs=-1` (off); the base configuration of phase 3 sets `pfs=2` (`experiments/verify_ldo2.BASE`,
`twin2.BASE`, `golden2_test.BASEK`, the default of `train2.py --pfs`).

Choice of the window and the threshold, measured with a copy of the operator (the same rule, bit for bit on
DoubleRare123): six expansions, DoubleRare123 at N = 400 (`dblrare`), at N = 200 and 800 (the same data with `rp`)
and at N = 400 with cfl 0.8, the `u = -+3` expansion above (N = 400) and an asymmetric one (`rL = 1, uL = -1.5,
pL = 0.4, rR = 0.5, uR = 2.5, pR = 0.2`, T = 0.12, N = 400), each with OPT2 and six checkpoints of the two pilot
runs; a run fails if it is not finite, has `fct_viol > 1e-12` or raises a stage density to `RHO_MIN`. Without the
fail-safe 18 of the 42 runs fail (OPT2 none; its max nu 1.45 at cfl 0.4 and 2.38 at cfl 0.8); with `pfs=2` and the
threshold 10 or 1 `p_eps` none, max nu 0.473 at cfl 0.4 and 0.845 at cfl 0.8; with `pfs=1` and the threshold 1
`p_eps` none, but OPT2 floors up to 27210 final pressures (the `u = -+3` expansion; 320 with `pfs=2`). Two other
rules were tried in the same copy and rejected: the first-order flux on both faces of a cell whose substep velocity
leaves the range of the velocities around it (stable on DoubleRare123, but OPT2's error on the 21 cases of
`learned/evaluate2.py` grew by a factor 3.00 in the geometric mean, by up to 183 on smooth advection), and closing
the network's gate within 4 faces of cells at the threshold (stable for the checkpoints 40 to 60 of the first pilot
run, not for those of the second: 2702 floored final pressures and max nu 11 at iteration 40). DoubleRare123 was
used to design the fail-safe; it is not a held-out test of it.

Cost: OPT2 with `pfs=2` against OPT2 with `pfs=-1` on the 21 suite cases of `learned/evaluate2.py` (C++, L1(rho)):
17 cases bit-identical (no cell at the threshold); DoubleRare123 +5.0% (4.220e-3 to 4.432e-3; floored final
pressures 187 to 451, max nu 1.22 to 0.452), the blast +1.5%, the colliding streams +0.17% (floored final pressures
3068 to 124), Toro 3 -0.28%; geometric mean of the ratios 1.0030.

Twin: `Opts2.pfs` (default 2, the base configuration; `opts_from_keys` maps a missing `pfs=` to -1, the driver's
default), `Opts2.pfsk`, `twin2.pfs_faces`; `run()`'s info has `pfs_cells` and `pfs_faces`. The mask is a comparison
and carries no derivative; the faces it sets have `alpha = 0`, whose derivative is 0.
