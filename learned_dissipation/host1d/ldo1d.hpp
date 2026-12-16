#ifndef LDO1D_HPP
#define LDO1D_HPP
// Learned-dissipation operator (LDO) prototype on the first-order all-Mach IMEX host (1D).
//
// Host: upstream/1d/imex1.hpp, copied unchanged from the MEC repository. This file adds:
//   * a per-face dissipation level a in [-1, 1], mapped into the exact fully discrete band of the
//     forward-Euler host, mu = s_eff*dt/dx in [nu^2, 1] with nu = max(|u_L|,|u_R|)*dt/dx:
//        a = -1 -> mu = nu^2 (Lax-Wendroff, least stable dissipation)
//        a =  0 -> mu = nu   (the Rusanov host, reproduced bit for bit)
//        a = +1 -> mu = 1    (Lax-Friedrichs, most stable dissipation)
//     Any a in [-1, 1] gives a linearly stable frozen-coefficient scheme (see bands/FIRST_ORDER.md);
//   * Zalesak FCT on density: the part of the flux with less dissipation than the host is limited by one
//     factor alpha_f in [0, 1] per face, shared by all components, so mu_eff stays inside [mu_target, mu_host];
//   * dose policies: host, Lax-Wendroff (a = -1), Lax-Friedrichs (a = +1), constant a, entropy viscosity;
//   * an optional conservative energy update after the Picard loop (host fix; see digests/host.md);
//   * with the upstream default of 2 lagged Picard iterations the coupled step has a thin unstable sliver just
//     below mu = 1 for nu > 0.7709 at near-sonic Mach numbers (bands/FIRST_ORDER.md); the upper edge of the
//     band is then capped at bands1::mu_cap_picard2_1d(nu) (Params::picard2_cap). That cap was derived for the
//     reassembly update (ce=0), s2 in [-2, 0] and local Mach numbers M <= 1 only;
//   * the learned dose, round 1 (learned/SPEC.md): a dispersion channel s2 per face (the term -(1/6) s2 B2 of the
//     band analysis, added to the anti-diffusive part, so the FCT limits it as well) and the dose Dose::net, a
//     small network (ldo_net.hpp) that maps 8 dimensionless face features to (a, s2) inside the product set
//     [nu^2, mu_upper] x [s2_lo, s2_hi] of the exact joint admissible set. With s2 = 0 the operator performs
//     exactly the floating-point operations it performed before the dispersion channel existed;
//   * the validated stability domain of the coupled step (learned/SPEC.md, section 4). The band analysis is exact for
//     converged Picard; with a fixed number of lagged Picard iterations the product set is linearly stable only for
//     face Courant numbers nu <= nu_limit(M) at the local Mach number M (measured with the linearised step, confirmed
//     on this code): the host fix (ce=1, picard=3) for nu <= 1 up to M = 1.5 but only for nu < 0.742 as M -> inf
//     (e.g. nu = 0.95 at M = 2 grows by 11% per step, even at the host dose). run() therefore limits dt so that
//     nu_f <= nu_limit(M_f) at every face (the Mach guard: on by default with the host fix, Params::mach_guard),
//     and advective_flux() counts the faces outside the domain (Stats::dom_faces). The guard binds only where the
//     local Mach number exceeds 1.5 and nu exceeds 0.7, so every result outside that regime is unchanged. ce=1
//     requires picard = 3 (with 2 lagged iterations it is unstable even at s2 = 0 on the capped band, at M ~ 0.6-1);
//   * pressure positivity, round 2 (learned/SPEC.md, section 11; arXiv:2608.15837, sections 3.4-3.5; Params::positivity,
//     requires ce=1): the pressure floor p_eps is built into each Picard iteration's pressure solve by the steep-slope
//     modification V_mod of the internal-energy relation V(p) = p / (gamma - 1) below p_eps, solved by a semi-smooth
//     Newton iteration over the floored set (positivity_solve); the final pressure of the conservative energy update
//     is V_mod^{-1}(E - k). Nothing is clipped, so mass, momentum and energy stay conservative; a floored cell stores
//     the positive surrogate pressure (cell_pressure). Where no cell is floored, every result is the round-1 one bit
//     for bit. The floor relaxation (Params::pos_relax, not in the paper) then relaxes every cell with negative internal
//     energy E - k together with its two neighbours toward their mass-weighted mean velocity, just far enough to turn
//     the debt into kinetic energy released by the triple, conserving mass, momentum and energy (relax_floored).
#include <cmath>
#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>
#include "upstream/1d/imex1.hpp"
#include "../bands/bands_first_order.hpp"
#include "ldo_net.hpp"

namespace ldo1d {

using imex1d::Vec;
using imex1d::State;
using imex1d::BC;
using imex1d::Closure;
using imex1d::Ext;
using imex1d::GAMMA;
using imex1d::RHO_MIN;
using imex1d::P_MIN;
using imex1d::SMALL;

enum class Dose { host, lw, lxf, constant, ev, net };

constexpr int kFeatures = 8;     // face features x0..x7 (learned/SPEC.md, section 2), the input of Dose::net
constexpr int kFeatures9 = 9;    // with x8, the resolution feature (round 4): the input of a 9-input network
constexpr int kFeatures10 = 10;  // with x8 and x9, the monotonicity feature (round 5): a 10-input network
constexpr int kFeaturesMax = 12; // with x8, x9 and the front features x10, x11 (round 6): a 12-input network
constexpr int kDumpFields = 15;  // per-face dump record: f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu; the features
                                 // beyond x7 are appended (x8 with a 9-input network, x8 and x9 with a 10-input one,
                                 // x8..x11 with a 12-input one: kDumpFields + 1, + 2 or + 4 doubles per face,
                                 // Ctx::dump_fields)
constexpr int kX9Window = 8;     // x9: the density is compared over the faces within this many faces of the face
constexpr double kX10Lo = 0.8;       // x10, x11: the front mask rises from 0 at x9 = kX10Lo to 1 at x9 = 0.9 (slope
constexpr double kX10Slope = 10.0;   // kX10Slope) ...
constexpr double kX10Flow = 100.0;   // ... and falls from 1 in a uniform flow to 0 where lam times the velocity range
                                     // of the x9 window reaches 1 / kX10Flow

// Network input sizes of Dose::net: 8, 9 (x8), 10 (x8, x9) or 12 (x8..x11).
inline bool valid_inputs(int n) { return n == kFeatures || n == kFeatures9 || n == kFeatures10 || n == kFeaturesMax; }
constexpr double kX8Octaves = 10.0;          // x8 falls from 1 to 0 over this many octaves of sin^2(k dx / 2)
constexpr double kX8Floor = 1.0 / 1024.0;    // 2^-kX8Octaves: x8 = 0 at and below it (100 cells per wavelength)
constexpr double kMu4Kappa = 6.0;            // map4 (section 15): the level is a dissipation floor on an exponential
                                             // scale, MU4(a) = expm1(kappa (a + 1) / 2) / expm1(kappa)

struct Params {
    imex1d::Params host;        // dx, eps, cfl, bc, closure, picard, gmres settings (host.mec must stay false)
    Dose dose = Dose::host;
    double a_const = 0.0;       // Dose::constant
    double c_ev = 1.0;          // Dose::ev: entropy-viscosity constant
    double ev_amax = 0.0;       // Dose::ev: upper level (0 = never above the host, as in classical EV)
    bool fct = true;            // limit the anti-diffusive part (only active where a < 0)
    bool cons_energy = false;   // conservative energy update after the Picard loop
    bool jacobi = false;        // Jacobi (diagonal) right preconditioner for the pressure GMRES
    bool warm = false;          // warm-start GMRES from the current pressure iterate (upstream starts from 0)
    int startup = 5;            // first steps: acoustic CFL (as in the upstream run()) and, unless startup_dose,
                                // the host dose (this operator's rule since round 1; upstream changes only dt)
    bool startup_dose = false;  // section 20: the dose of the operator from the first step on; the first `startup`
                                // steps keep the acoustic CFL (false: host dose in those steps, rounds 1 to 7)
    bool picard2_cap = true;    // host.picard == 2: cap the upper band edge at mu_cap_picard2_1d(nu) (s2 = 0)
    const Net* net = nullptr;   // Dose::net: the network (8 inputs, 9 with x8, 10 with x8 and x9; 2 outputs; not owned)
    double s2_const = 0.0;      // s2 of the non-network doses, clamped into [s2_lo, s2_hi] per face (0: no dispersion term)
    int mach_guard = -1;        // run(): limit dt to the validated (M, nu) domain; -1: on iff cons_energy, 0: off, 1: on
    // pressure positivity (learned/SPEC.md, section 11; needs cons_energy)
    bool positivity = false;              // steep-slope floor in the pressure solve, V_mod^{-1} for the final pressure
    double p_eps = 1e-7;                  // pressure floor p_eps
    double pos_theta = 0.9;               // target floor theta p_eps of the slope rule (Corollary 1), theta in (0, 1)
    double pos_M0 = 1e6 / (GAMMA - 1.0);  // baseline steep slope M0 > 1/(gamma - 1)
    int pos_newton = 50;                  // max semi-smooth Newton iterations per pressure solve
    bool pos_relax = false;               // floor relaxation of cells with negative internal energy (needs positivity)
    // output mapping on the exact joint set (learned/SPEC.md, section 12)
    bool map2 = false;                    // dose=net: the round-2 mapping (corner interior, frontier mu_min(x0, s2))
    bool map3 = false;                    // dose=net: the round-4 mapping (section 14): map2 with the level linear
                                          // over the whole exact band, mu = mu_lo + (a + 1)/2 (mu_top - mu_lo), so that
                                          // it acts from the frontier on also at stagnation (nu = 0); excludes map2
    bool map4 = false;                    // dose=net (section 15): map2 with the level as a floor on the dissipation,
                                          // mu = clamp(MU4(a), mu_lo, mu_top): where the frontier's own dissipation
                                          // exceeds the floor the level changes nothing; excludes map2 and map3
    double gate8 = 0.0;                   // dose=net with map2|map3|map4 and a network with x8 (section 15): the
                                          // deviation of the outputs from the corner is scaled by min(1, x8 / gate8)
                                          // (0: no gate)
    int gate8win = 0;                     // with gate8 > 0 (section 19): the gate reads the mean of x8 over the
                                          // faces within gate8win faces of the face (periodic: face indices modulo
                                          // N; otherwise the faces 0..N of the domain) in place of x8 of the face
                                          // itself (0: the gate of section 15, bit for bit)
    double gate8lo = 0.0;                 // with gate8 > 0 (section 19): a dead zone of the gate, the scale is
                                          // clamp((x8 - gate8lo) / (gate8 - gate8lo), 0, 1): the corner exactly up to
                                          // x8 = gate8lo (0: no dead zone, the scale min(1, x8 / gate8) bit for bit)
    bool floornu = false;                 // dose=net with map4 (section 16): the floor in units of a face Courant
                                          // number, mu = clamp(nuw MU4(a), mu_lo, mu_top): a viscosity whatever the
                                          // time step. nuw is the largest x0 among the faces within floorw faces
    int floorw = 0;                       // window half-width of floornu in faces (periodic: modulo N; otherwise
                                          // the faces of the domain); 0: all faces (the step's Courant number)
    bool floordu = false;                 // with floornu (section 16): the unit of the floor is the velocity range
                                          // of the window, nuw = min(1, lam (max u - min u)) over the cells at the
                                          // faces within floorw faces, in place of the largest x0: zero where the
                                          // gas moves as a whole, so the level cannot act on a contact
    double s2_frontier = std::numeric_limits<double>::quiet_NaN();   // doses host|lw|lxf|const: s2 = c (1 - x0^2)
                                          // on the exact set, mu raised to mu_min(x0, s2) (NaN: off)
    // the one-step control (learned/SPEC.md, section 20)
    bool s2opt = false;                   // doses host|lw|lxf|const: s2 = v1(x0, Rw) (1 - x0^2) on the exact set,
                                          // mu raised to mu_min(x0, s2); v1 minimises the leading-order error of
                                          // one step on a single mode of the resolution Rw (one_step_control)
    bool gate_opt = false;                // dose=net with gate8 > 0: the value under the closed gate is v1 in place
                                          // of the corner, s2 / (1 - x0^2) = (1 - g8) v1 + g8 (3/4 + z1) for z1 >= 0
    int opt_win = 0;                      // window of the resolution Rw of s2opt and gate_opt: the sums of the two
                                          // parts of R4 over the faces within opt_win faces of the face (periodic:
                                          // modulo N; otherwise the faces 0..N of the domain); 0: the face's own
    // FCT bounds at smooth extrema (learned/SPEC.md, section 13)
    double fct_relax = 0.0;               // kappa: relax the density bounds by kappa |minmod of 3 second differences|
                                          // near a local extremum of rho^n (0: off, every result unchanged)
    double fct_relax_ratio = 0.5;         // sigma: only where min |d| >= sigma max |d| over the 3 second differences
                                          // (curvatures of one sign and comparable size, like MOOD's u2 detection)
};

// Round-2 output mapping (learned/SPEC.md, section 12): s2 in [kS2Lo, kS2CapFactor (1 - x0^2)]. The cap lies below the
// upper fold of the exact joint set for every x0 in [0, 1) (s2_max_1d(x0) / (1 - x0^2) decreases from infinity to 1.5),
// so the exact band is never empty and contains mu = x0. band_capped computes it without the fold.
constexpr double kS2CapFactor = 1.45;
constexpr double kS2Lo = -3.0;

// The exact band [mu_min(nu, s2), mu_max(nu, s2)] on the s2 range of the round-2 mapping, nu in [0, 1] and s2 in
// [kS2Lo, kS2CapFactor (1 - nu^2)] (section 12; the twin's bands_jax.band_capped: the same closed forms and brackets).
// There mu = nu is admissible, so the lower edge is bracketed by [nu^2, nu] and the upper one by [nu, 1] and the upper
// fold is not evaluated. bands1::band_1d tests s2 against the fold s2_max_1d(nu), which vanishes like 3 (1 - nu) as nu
// -> 1, as does the cap (2.9 (1 - nu)), and loses its relative accuracy once 1 - nu nears the round-off of nu: for nu
// within 3.3e-15 of 1, as at the fastest face of a cfl = 1 run, it declared the band empty below the cap (9 of the last
// 2e6 doubles below 1 at s2 = 1.45 (1 - nu^2); the network dose then gave NaN where a <= 0 and mu = mu_upper where
// a > 0, s2f gave mu = mu_upper). band_capped is not empty there. Wherever 1 - nu >= 1e-14 and nu >= 1.2e-30 it equals
// band_1d bit for bit (sampled: 3.8e6 points with nu >= 1e-20, 6e5 with nu in [1e-30, 1e-20]); below that the two
// solvers stop at different points above the edge, but no face of a run gets there (nu >= 1e-27 / dx: dt > 1e-13,
// smax >= 1e-14); closer to 1 the sampled differences stay below 2e-15. The edge solver is
// bands1::detail::convex_edge, the twin's is bisection plus one Newton step, so the two agree to ~3e-15, not bit for
// bit. Empty (ok = false) only for nu > 1, NaN or a non-finite s2, as band_1d.
inline ldo::bands1::Band band_capped(double nu, double s2) {
    namespace B = ldo::bands1;
    nu = std::fabs(nu);
    if (!(nu <= 1.0) || !std::isfinite(s2)) return {B::kNaN, B::kNaN, false};
    if (nu == 0.0) return {0.0, 1.0, true};
    const double n2 = nu * nu;
    const bool lw = (s2 >= B::s2_lw_min(nu) && s2 <= B::s2_lw_max(nu));
    const bool lf = (s2 >= B::s2_lf_min(nu) && s2 <= B::s2_lf_max(nu));
    auto F = [&](double m, double& v, double& d) {
        double Sst = 0.0;
        B::psi_1d(m, nu, s2, v, Sst);
        d = 2.0 * Sst * m - 1.0;
    };
    return {lw ? n2 : B::detail::convex_edge(F, n2, nu), lf ? 1.0 : B::detail::convex_edge(F, 1.0, nu), true};
}

// True if the dose uses the round-2 mapping on the exact joint set (section 12; the twin's _exact_map): the network
// dose with map2, or the constant control s2f.
inline bool exact_map(const Params& P) {
    return (P.dose == Dose::net && (P.map2 || P.map3 || P.map4)) || !std::isnan(P.s2_frontier) || P.s2opt;
}

// Upper edge of the admissible band for the coupled step: 1, or the 2-Picard cap (derived for ce=0, s2 in [-2, 0],
// local Mach numbers M <= 1).
inline double mu_upper(const Params& P, double nu) {
    return (P.picard2_cap && P.host.picard == 2) ? ldo::bands1::mu_cap_picard2_1d(nu) : 1.0;
}

// Validated stability domain of the coupled step (learned/SPEC.md, section 4): at a face with local Mach number M the
// whole product set [nu^2, mu_upper] x [s2_lo, s2_hi] is linearly stable for nu <= nu_limit(M), a conservative
// piecewise-linear lower bound of the measured boundary nu*(M) (linearised step, 7 x 7 grid of the product set plus
// the host point, 721 wave numbers; spot checks in 50-digit arithmetic; one-step Fourier matrices of this code agree
// with the model to 9e-9 for M >= 0.1, experiments/verify_prototype.py):
//     nu_limit(M) = nu_a for M <= M_a,  linear from nu_a to nu_b on [M_a, M_b],  nu_b for M >= M_b (also NaN).
//   ce=1 picard=3 (host fix):  1    up to 1.5, 0.7  from 2   (nu* = 1 up to M = 1.55, 0.991 at 1.57, 0.952 at 1.65,
//                                                             0.862 at 2, 0.787 at 3, 0.746 at 10, 0.7425 at 1000)
//   ce=0 picard=3:             1    up to 2,   0.8  from 3   (nu* = 1 up to 2.3, 0.977 at 2.5, 0.931 at 3, 0.853 at 20)
//   ce=0 picard=2, cap on:     0.99 up to 1,   0.45 above 1  (nu* = 0.994 up to M = 1.01, 0.708 at 1.1, 0.603 at 1.5,
//                                                             0.561 at 2, decreasing to about 0.5)
// Every other configuration (MK closure, picard = 1 or >= 4 with ce=0, p2cap=0) has no validated domain (ok = false):
// picard = 1 is unstable at M = 1.5 already at nu = 0.5. ce=1 with picard != 3 is rejected by check_config().
struct Domain {
    bool ok = false;
    double nu_a = 1.0, M_a = 0.0, M_b = 0.0, nu_b = 1.0;
};

inline Domain stability_domain(const Params& P) {
    const imex1d::Params& H = P.host;
    Domain D;
    if (H.closure != Closure::dk) return D;
    if (P.cons_energy) {
        if (H.picard == 3) { D.ok = true; D.nu_a = 1.0; D.M_a = 1.5; D.M_b = 2.0; D.nu_b = 0.7; }
    } else if (H.picard == 3) {
        D.ok = true; D.nu_a = 1.0; D.M_a = 2.0; D.M_b = 3.0; D.nu_b = 0.8;
    } else if (H.picard == 2 && P.picard2_cap) {
        D.ok = true; D.nu_a = 0.99; D.M_a = 1.0; D.M_b = 1.0; D.nu_b = 0.45;
    }
    return D;
}

inline double nu_limit(const Domain& D, double M) {
    if (M <= D.M_a) return D.nu_a;
    if (M < D.M_b) return D.nu_a + (D.nu_b - D.nu_a) * ((M - D.M_a) / (D.M_b - D.M_a));
    return D.nu_b;
}

// Is the Mach guard of run() on? (Params::mach_guard; -1: on iff the host fix's conservative energy update is on.)
inline bool guard_on(const Params& P) { return P.mach_guard < 0 ? P.cons_energy : P.mach_guard != 0; }

// Configurations the operator refuses (std::invalid_argument): fewer than 1 Picard iteration; the conservative energy
// update with picard != 3 (picard = 2 is unstable even at s2 = 0 on the capped band, e.g. +2.8e-3 per step at nu = 0.6,
// M = 1, mu = 1; other counts are not validated); the network dose or a dispersion term with the MK closure (the band
// analysis with s2 covers the DK closure only); the Mach guard on a configuration without a validated domain; pressure
// positivity with the upstream reassembly (ce=0, not conservative) or with the MK closure (its terms make the
// off-diagonal entries of T sign-indefinite, so Theorem 1 does not hold); the floor relaxation without positivity; and
// positivity parameters outside their range (p_eps not finite or <= 0, theta outside (0, 1), M0 not finite or
// <= 1/(gamma - 1), pos_newton < 1; refused also with positivity off, as listed in learned/SPEC.md, section 11; NaN is
// refused); and, for the round-2 mapping (section 12), map2 or s2f with picard = 2 or the MK closure, map2 with a dose
// other than net, s2f with the doses net and ev or together with s2, and a non-finite s2f.
inline void check_config(const Params& P) {
    const imex1d::Params& H = P.host;
    if (H.picard < 1) throw std::invalid_argument("ldo1d: picard must be >= 1");
    if (P.cons_energy && H.picard != 3)
        throw std::invalid_argument("ldo1d: the conservative energy update (ce=1) is validated with picard = 3 only "
                                    "(learned/SPEC.md, section 4)");
    if (H.closure == Closure::mk && (P.dose == Dose::net || P.s2_const != 0.0))
        throw std::invalid_argument("ldo1d: the network dose and the dispersion term need the DK closure");
    if (P.mach_guard > 0 && !stability_domain(P).ok)
        throw std::invalid_argument("ldo1d: no validated stability domain for this configuration (Mach guard)");
    if (P.positivity && !P.cons_energy)
        throw std::invalid_argument("ldo1d: pressure positivity (pos=1) needs the conservative energy update (ce=1); "
                                    "the upstream reassembly is not conservative (learned/SPEC.md, section 11)");
    if (P.positivity && H.closure == Closure::mk)
        throw std::invalid_argument("ldo1d: pressure positivity (pos=1) needs the DK closure: the MK terms make the "
                                    "off-diagonal entries of T sign-indefinite, so Theorem 1 does not hold");
    if (P.map2 && H.picard == 2)
        throw std::invalid_argument("ldo1d: map2 needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)");
    if (P.map3 && H.picard == 2)
        throw std::invalid_argument("ldo1d: map3 needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)");
    if (P.map2 && P.map3) throw std::invalid_argument("ldo1d: map2 and map3 exclude each other");
    if (P.map4 && H.picard == 2)
        throw std::invalid_argument("ldo1d: map4 needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)");
    if (P.map4 && (P.map2 || P.map3)) throw std::invalid_argument("ldo1d: map4 excludes map2 and map3");
    if (P.map4 && H.closure == Closure::mk) throw std::invalid_argument("ldo1d: map4 needs the DK closure");
    if (P.map4 && P.dose != Dose::net)
        throw std::invalid_argument("ldo1d: map4 is an output mapping of the network dose (dose=net)");
    if (P.floornu && !(P.dose == Dose::net && P.map4))
        throw std::invalid_argument("ldo1d: floornu scales the floor of map4 (dose=net with map4=1)");
    if (P.floorw < 0) throw std::invalid_argument("ldo1d: floorw must be >= 0");
    if (P.floorw > 0 && !P.floornu) throw std::invalid_argument("ldo1d: floorw is the window of floornu (floornu=1)");
    if (P.floordu && !P.floornu) throw std::invalid_argument("ldo1d: floordu is the unit of floornu (floornu=1)");
    if (!(P.gate8 >= 0.0 && std::isfinite(P.gate8)))
        throw std::invalid_argument("ldo1d: gate8 must be finite and >= 0");
    if (P.gate8 > 0.0 && !(P.dose == Dose::net && (P.map2 || P.map3 || P.map4)))
        throw std::invalid_argument("ldo1d: gate8 scales the outputs of the network dose under map2, map3 or map4");
    if (P.gate8 > 0.0 && P.net && P.net->n_in < kFeatures9)
        throw std::invalid_argument("ldo1d: gate8 needs a network with x8, its argument (9, 10 or 12 inputs)");
    if (P.gate8win < 0) throw std::invalid_argument("ldo1d: gate8win must be >= 0");
    if (P.gate8win > 0 && !(P.gate8 > 0.0))
        throw std::invalid_argument("ldo1d: gate8win is the window of the gate (gate8 > 0)");
    if (!(P.gate8lo >= 0.0 && std::isfinite(P.gate8lo)))
        throw std::invalid_argument("ldo1d: gate8lo must be finite and >= 0");
    if (P.gate8lo > 0.0 && !(P.gate8 > 0.0 && P.gate8lo < P.gate8))
        throw std::invalid_argument("ldo1d: gate8lo is the dead zone of the gate: 0 <= gate8lo < gate8 (gate8 > 0)");
    const bool s2f_on = !std::isnan(P.s2_frontier);
    if (s2f_on && !std::isfinite(P.s2_frontier)) throw std::invalid_argument("ldo1d: s2f must be finite");
    if (s2f_on && (P.dose == Dose::net || P.dose == Dose::ev))
        throw std::invalid_argument("ldo1d: s2f is a constant control of the doses host|lw|lxf|const");
    if (s2f_on && P.s2_const != 0.0) throw std::invalid_argument("ldo1d: s2f and s2 exclude each other");
    if (s2f_on && H.picard == 2)
        throw std::invalid_argument("ldo1d: s2f needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)");
    if ((P.map2 || P.map3 || s2f_on) && H.closure == Closure::mk)
        throw std::invalid_argument("ldo1d: map2, map3 and s2f need the DK closure");
    if ((P.map2 || P.map3) && P.dose != Dose::net)
        throw std::invalid_argument("ldo1d: map2 and map3 are output mappings of the network dose (dose=net); the "
                                    "constant control on the exact joint set is s2f");
    if (P.s2opt && (P.dose == Dose::net || P.dose == Dose::ev))
        throw std::invalid_argument("ldo1d: s2opt is the one-step control of the doses host|lw|lxf|const (the "
                                    "network takes it under its gate with gateopt)");
    if (P.s2opt && (s2f_on || P.s2_const != 0.0))
        throw std::invalid_argument("ldo1d: s2opt excludes s2f and s2");
    if (P.s2opt && H.picard == 2)
        throw std::invalid_argument("ldo1d: s2opt needs picard = 3 (the 2-Picard cap holds for s2 in [-2, 0] only)");
    if (P.s2opt && H.closure == Closure::mk) throw std::invalid_argument("ldo1d: s2opt needs the DK closure");
    if (P.gate_opt && !(P.gate8 > 0.0))
        throw std::invalid_argument("ldo1d: gateopt sets the value under the closed gate (gate8 > 0)");
    if (P.opt_win < 0) throw std::invalid_argument("ldo1d: optwin must be >= 0");
    if (P.opt_win > 0 && !(P.s2opt || P.gate_opt))
        throw std::invalid_argument("ldo1d: optwin is the window of s2opt and gateopt");
    if (P.pos_relax && !P.positivity)
        throw std::invalid_argument("ldo1d: the floor relaxation (prelax=1) needs pressure positivity (pos=1)");
    if (!(P.p_eps > 0.0 && std::isfinite(P.p_eps)))
        throw std::invalid_argument("ldo1d: the pressure floor p_eps must be finite and > 0");
    if (!(P.pos_theta > 0.0 && P.pos_theta < 1.0)) throw std::invalid_argument("ldo1d: pos_theta must be in (0, 1)");
    if (!(P.pos_M0 > 1.0 / (GAMMA - 1.0) && std::isfinite(P.pos_M0)))
        throw std::invalid_argument("ldo1d: pos_M0 must be finite and > 1/(gamma - 1)");
    if (P.pos_newton < 1) throw std::invalid_argument("ldo1d: pos_newton must be >= 1");
    if (!(P.fct_relax >= 0.0 && std::isfinite(P.fct_relax)))
        throw std::invalid_argument("ldo1d: fct_relax must be finite and >= 0");
    if (P.fct_relax > 0.0 && !P.fct)
        throw std::invalid_argument("ldo1d: fct_relax relaxes the FCT bounds; it needs fct=1");
    if (!(P.fct_relax_ratio >= 0.0 && P.fct_relax_ratio <= 1.0))
        throw std::invalid_argument("ldo1d: fct_relax_ratio must be in [0, 1]");
}

struct Stats {
    long faces = 0, limited = 0, below_host = 0;
    double viol_lo = 0.0, viol_hi = 0.0;   // max violation of mu_eff >= nu^2 and mu_eff <= mu_upper (should stay 0)
    double sum_a = 0.0;                    // sum of the level a (clamped to [-1, 1]) over faces
    long clip_p = 0;                       // cells where the pressure floor was hit
    double fct_viol = 0.0;                 // max violation of the FCT density bounds after limiting (should be ~0)
    long solves = 0, capped = 0;           // pressure solves, and solves that stopped at the iteration cap
    double max_relres = 0.0;               // worst final relative residual of a pressure solve
    double sum_s2 = 0.0;                   // sum of s2_eff = alpha s2 over faces
    double sum_s2w = 0.0, sum_absA = 0.0;  // sum of |A_rho| s2_eff and of |A_rho| (mean s2_eff, header slot 18)
    double viol_joint = 0.0;               // max violation of the explicit joint set: band_1d(x0, s2_eff) (band_capped
                                           // under section 12), capped at mu_upper, and the 2-Picard s2 range [-2, 0]
                                           // (not a stability certificate)
    long dom_faces = 0;                    // faces with nu > nu_limit(M_f) + 1e-12 (validated domain; 0 if !ok)
    double dom_excess = 0.0;               // max over faces of nu - nu_limit(M_f) (0 if every face is inside)
    double max_mach = 0.0;                 // largest face Mach number M_f = max(M_L, M_R)
    long guard_steps = 0;                  // steps whose dt the Mach guard reduced
    // pressure positivity (learned/SPEC.md, section 11; only with Params::positivity)
    long pos_floored_solve = 0;            // cells with p < p_eps after each solve, summed over solves
    long pos_floored_final = 0;            // cells on the floored branch of the final pressure, summed over steps
    long pos_newton = 0;                   // semi-smooth Newton iterations (branch solves), summed over solves
    long pos_newton_max = 0;               // the largest number of Newton iterations of one solve
    long pos_nonconv = 0;                  // solves that stopped at pos_newton iterations without converging
    double pos_min_p = std::numeric_limits<double>::infinity();   // smallest pressure of any solve or final pressure
    double pos_margin = std::numeric_limits<double>::infinity();  // smallest Theorem 1 margin over solves,
                                           // min_i p_i - min(p_eps, p_eps + (b_min - V(p_eps)) / M)
    double pos_M_max = 0.0;                // largest slope used (M of a solve, M_f of a final pressure)
    long pos_relax_cells = 0;              // cells relaxed by the floor relaxation (debt cells), summed over steps
    double pos_relax_energy = 0.0;         // kinetic energy turned into internal energy by it, sum of R dx over steps
    // FCT bounds at smooth extrema (learned/SPEC.md, section 13; only with Params::fct_relax > 0)
    long relax_cells = 0;                  // cells whose upper or lower density bound was raised (lowered), summed
                                           // over steps
    double relax_excess = 0.0;             // max over cells and steps of the limited density beyond the unrelaxed
                                           // bounds, relative to max(1, |unrelaxed upper bound|)
};

// s2 range of the output mapping (learned/SPEC.md, section 4). [nu^2, mu_upper] x [s2_lo, s2_hi] lies inside the
// exact joint admissible set of the first-order host (bands/FIRST_ORDER.md: the full band [nu^2, 1] holds for s2 in
// [-3, 3/4 (1 - nu^2)]); with 2 Picard iterations the cap mu_upper is valid for s2 in [-2, 0] only.
inline void s2_range(const Params& P, double x0, double& s2_lo, double& s2_hi) {
    if (P.picard2_cap && P.host.picard == 2) { s2_lo = -2.0; s2_hi = 0.0; }
    else { s2_lo = -3.0; s2_hi = 0.75 * (1.0 - x0 * x0); }
}

// Smoothness of two consecutive differences, in [-1, 1]: 1 for a linear profile, 0 next to a jump or a flat side,
// < 0 at an extremum.
inline double smooth_phi(double a, double b, double ref) {
    const double e = 1e-6 * ref;
    return 2.0 * a * b / (a * a + b * b + e * e);
}

// Resolution feature x8 of face f (learned/SPEC.md, section 2; round 4) from the density rho_c on the six cells
// f-3..f+2. With D_C = v_2 - v_1 and the mean second difference S at the face, their own second differences T and Q
// satisfy (T, Q) = -4 sin^2(k dx / 2) (D_C, S) on a single Fourier mode at any phase, so R4 = |(T, Q)| / (4 |(D_C, S)|)
// is sin^2(k dx / 2) there; x8 = clamp(1 + log2(R4) / 10, 0, 1): 0 for a flat profile or one with 100 cells per
// wavelength or more, 0.2 more per halving of the cells per wavelength, 0.9 at a jump on the face, 1 at grid scale.
// Mirror symmetric bit for bit (x -> -x maps D_L <-> -D_R, D_C -> -D_C, e_0 <-> e_3, e_1 <-> e_2).
inline void resolution_parts(const Ext& rc, int f, double& num, double& den) {
    const double vm = rc(f - 3), v0 = rc(f - 2), v1 = rc(f - 1), v2 = rc(f), v3 = rc(f + 1), v4 = rc(f + 2);
    const double DL = v1 - v0, DC = v2 - v1, DR = v3 - v2;
    const double T = (DR + DL) - 2.0 * DC;
    const double S = 0.5 * (DR - DL);
    const double e0 = (vm + v1) - 2.0 * v0, e1 = (v0 + v2) - 2.0 * v1;
    const double e2 = (v1 + v3) - 2.0 * v2, e3 = (v2 + v4) - 2.0 * v3;
    const double Q = 0.5 * ((e3 + e0) - (e2 + e1));
    const double t = 1e-6 * (0.5 * (v1 + v2));
    num = T * T + Q * Q;
    den = DC * DC + S * S + t * t;
}
inline double face_resolution(const Ext& rc, int f) {
    double num = 0.0, den = 0.0;
    resolution_parts(rc, f, num, den);
    const double R4 = 0.25 * std::sqrt(num / den);
    return (R4 > kX8Floor) ? std::min(1.0, 1.0 + std::log2(R4) / kX8Octaves) : 0.0;
}

// The one-step control v1(nu, R) (learned/SPEC.md, section 20): on the frontier mu = mu_min(nu, s2) with
// s2 = (3/4 + w)(1 - nu^2), the error of one step on a single mode with sin^2(phi / 2) = R is, to leading order in
// phi, (kappa w^2 phi^2 / 2, beta phi^3 (1/4 - w)) in its real and imaginary parts, with
// kappa = 16 nu^2 (1 - nu^2) / (9 (3 + nu^2)) (the dissipation the frontier adds: mu_min - nu^2 = kappa w^2 + ..) and
// beta = nu (1 - nu^2) / 6 (the dispersion that s2 leaves). Its modulus is smallest at the real root of
//     w^3 + A w - A / 4 = 0,    A = 2 beta^2 phi^2 / kappa^2 = 9 R (3 + nu^2)^2 / (128 nu^2)    (phi^2 = 4 R),
// w = c - d with c = cbrt(A / 8 + sqrt(A^2 / 64 + A^3 / 27)) and d = A / (3 c) (Cardano), evaluated without the
// cancellation of the two as w = (c^3 - d^3) / (c^2 + c d + d^2) = (A / 4) / (c^2 + A / 3 + d^2). w rises from 0
// (R = 0: the corner) to 1/4 (the third-order choice s2 = 1 - nu^2), like (A / 4)^(1/3) for small A. A is capped at
// kOptAmax (w = 1/4 - 1.6e-6); R = 0 gives 3/4 exactly, at any nu. The twin's one_step_control: the same expressions.
constexpr double kOptAmax = 1e4;
inline double one_step_control(double nu, double R) {
    const double n2 = nu * nu;
    const double A = std::min(kOptAmax, 9.0 * R * ((3.0 + n2) * (3.0 + n2)) / std::max(128.0 * n2, 1e-300));
    const double c = std::cbrt(A / 8.0 + std::sqrt(A * A / 64.0 + A * A * A / 27.0));
    if (!(c > 0.0)) return 0.75;
    const double d = A / (3.0 * c);
    return 0.75 + 0.25 * A / (c * c + A / 3.0 + d * d);
}

// Monotonicity feature x9 of face f (learned/SPEC.md, section 2; round 5) from the density rho_c on the 2 W + 2 cells
// f-W-1..f+W, W = kX9Window: |rho_c(f+W) - rho_c(f-W-1)| over the sum of the moduli of the 2 W + 1 differences of
// neighbouring cells plus 1e-6 of the mean density at the face. 1 where the density is monotone over the window (a
// front between two plateaus, a ramp), less where it has an extremum there (0 at the centre of a symmetric pulse),
// 0 on a constant state. The cells are read through Ext (periodic: modulo N; transmissive: the cells beyond the
// boundary repeat the last one, so their differences vanish). Mirror symmetric bit for bit: the sum pairs the faces
// f-k and f+k (x -> -x swaps the two terms of a pair).
inline double face_monotonicity(const Ext& rc, int f) {
    double tv = std::fabs(rc(f) - rc(f - 1));
    for (int k = 1; k <= kX9Window; ++k)
        tv += std::fabs(rc(f - k) - rc(f - k - 1)) + std::fabs(rc(f + k) - rc(f + k - 1));
    const double t = 1e-6 * (0.5 * (rc(f - 1) + rc(f)));
    return std::min(1.0, std::fabs(rc(f + kX9Window) - rc(f - kX9Window - 1)) / (tv + t));
}

// Front mask of face f (learned/SPEC.md, section 2; round 6), the common factor of x10 and x11: m = ramp(x9) cu, with
// ramp(x9) = clamp(kX10Slope (x9 - kX10Lo), 0, 1) (0 where the density has an extremum within the x9 window, 1 where
// it is monotone there) and cu = clamp(1 - kX10Flow lam (max u_c - min u_c), 0, 1) over the same 2 W + 2 cells
// f-W-1..f+W (1 where the gas moves as a whole, 0 where lam times the velocity range reaches 1 / kX10Flow: in a
// compression or an expansion). m is 1 at the faces of an isolated monotone density front carried by a uniform flow
// (a contact) and 0 on a constant state. Mirror symmetric bit for bit: x -> -x, u -> -u swaps max and -min, so the
// range is the same number; the loop pairs the cells f-1-k and f+k.
inline double face_front_mask(const Ext& uc, int f, double lam, double x9) {
    double uh = std::max(uc(f - 1), uc(f)), ul = std::min(uc(f - 1), uc(f));
    for (int k = 1; k <= kX9Window; ++k) {
        const double a = uc(f - 1 - k), b = uc(f + k);
        uh = std::max(uh, std::max(a, b));
        ul = std::min(ul, std::min(a, b));
    }
    const double ramp = std::min(1.0, std::max(0.0, kX10Slope * (x9 - kX10Lo)));
    const double cu = std::min(1.0, std::max(0.0, 1.0 - kX10Flow * (lam * (uh - ul))));
    return ramp * cu;
}

// Face features x[0..7] of face f (learned/SPEC.md, section 2) from the per-cell primitive values
// rho_c = max(rho, RHO_MIN), u_c = q / rho_c, p_c = cell_pressure(S, c, P) (imex1d::pres without positivity; learned/
// SPEC.md, section 11), read through Ext on the stencil
// c_k = f-2+k, k = 0..3. nu = lam * max(|u_1|, |u_2|, SMALL). With nf >= 9 also x[8] = face_resolution(rc, f), with
// nf >= 10 also x[9] = face_monotonicity(rc, f), with nf = 12 also the front features x[10] = m (1 - x[5]) and
// x[11] = m (1 - x[4]), m = face_front_mask(uc, f, lam, x[9]): the departure of the downwind (x10) and of the upwind
// (x11) density smoothness from 1, kept at isolated monotone fronts in a uniform flow only. Both vanish where the
// density is smooth on both sides (x4 = x5 = 1), near an extremum and in a compression or an expansion; x10 marks
// the downwind foot of a front (the flat side ahead of it), x11 the upwind foot.
inline void face_features(const Ext& rc, const Ext& uc, const Ext& pc, int f, double lam, double nu,
                          double x[kFeaturesMax], int nf = kFeatures)
{
    const double r0 = rc(f - 2), r1 = rc(f - 1), r2 = rc(f), r3 = rc(f + 1);
    const double p0 = pc(f - 2), p1 = pc(f - 1), p2 = pc(f), p3 = pc(f + 1);
    const double u1 = uc(f - 1), u2 = uc(f);
    x[0] = std::min(nu, 1.0);
    x[1] = std::min(1.0, std::max(-1.0, lam * (u2 - u1)));
    x[2] = std::fabs(r2 - r1) / (r2 + r1);
    x[3] = std::fabs(p2 - p1) / (p2 + p1);
    // upwind weight of the c_0 side: wu = (1 + r)/2, r = u_f / smax in [-1, 1] (u_f = (u_1 + u_2)/2): 1 in uniform
    // flow to the right, 0 to the left, 1/2 at a symmetric stagnation point. Continuous in the state and mirror
    // symmetric bit for bit (x -> -x, u -> -u gives r -> -r, which swaps wu and wd exactly).
    const double smax = std::max({std::fabs(u1), std::fabs(u2), SMALL});
    const double r = (0.5 * (u1 + u2)) / smax;
    const double wu = 0.5 + 0.5 * r, wd = 0.5 - 0.5 * r;
    auto up_dn = [wu, wd](double v0, double v1, double v2, double v3, double& up, double& dn) {
        const double DL = v1 - v0, DC = v2 - v1, DR = v3 - v2, ref = 0.5 * (v1 + v2);
        const double sl = smooth_phi(DL, DC, ref), sr = smooth_phi(DR, DC, ref);
        up = wu * sl + wd * sr;
        dn = wu * sr + wd * sl;
    };
    up_dn(r0, r1, r2, r3, x[4], x[5]);
    up_dn(p0, p1, p2, p3, x[6], x[7]);
    if (nf >= kFeatures9) x[8] = face_resolution(rc, f);
    if (nf >= kFeatures10) x[9] = face_monotonicity(rc, f);
    if (nf == kFeaturesMax) {
        const double m = face_front_mask(uc, f, lam, x[9]);
        x[10] = m * (1.0 - x[5]);
        x[11] = m * (1.0 - x[4]);
    }
}

// Violation of the explicit joint admissible set at one face: max(lo - mu_eff, mu_eff - min(hi, mu_upper), 0) with
// [lo, hi] = bands1::band_1d(min(nu, 1), s2_eff) (band_capped under the round-2 mapping, whose s2_eff = alpha s2 stays in
// its range), and with the 2-Picard cap also max(s2_eff, -2 - s2_eff) (the cap holds for s2 in [-2, 0] only); infinity
// if the band is empty or mu_eff is NaN. Membership in this set is necessary, not sufficient, for stability: the
// coupled step also needs nu inside the validated domain (Stats::dom_faces).
inline double joint_violation(const Params& P, double nu, double mu_eff, double s2_eff) {
    const double x0 = std::min(nu, 1.0);
    const ldo::bands1::Band b = exact_map(P) ? band_capped(x0, s2_eff) : ldo::bands1::band_1d(x0, s2_eff);
    if (!b.ok || std::isnan(mu_eff)) return std::numeric_limits<double>::infinity();
    double v = std::max({b.lo - mu_eff, mu_eff - std::min(b.hi, mu_upper(P, nu)), 0.0});
    if (P.picard2_cap && P.host.picard == 2) v = std::max({v, s2_eff, -2.0 - s2_eff});
    return v;
}

// GMRES(m) with an optional diagonal right preconditioner and optional warm start. Same Arnoldi/Givens
// structure as imex1d::gmres; returns the final relative residual ||b - A x|| / ||b||.
inline double gmres_pc(const std::function<void(const Vec&, Vec&)>& Amul, const Vec& b, Vec& x,
                       const Vec* minv, bool warm, double tol, int maxit, int m, bool& capped)
{
    const int N = (int)b.size();
    if (!warm || (int)x.size() != N) x.assign(N, 0.0);
    Vec Ax(N), rvec(N), w(N), z(N);
    auto dot = [&](const Vec& a, const Vec& c) { double s = 0; for (int i = 0; i < N; ++i) s += a[i] * c[i]; return s; };
    auto prec = [&](const Vec& v, Vec& out) { for (int i = 0; i < N; ++i) out[i] = minv ? (*minv)[i] * v[i] : v[i]; };
    const double bnrm = std::sqrt(std::max(dot(b, b), 1e-300));
    int iters = 0;
    capped = false;
    while (true) {
        Amul(x, Ax);
        for (int i = 0; i < N; ++i) rvec[i] = b[i] - Ax[i];
        const double beta = std::sqrt(dot(rvec, rvec));
        if (beta / bnrm < tol) return beta / bnrm;
        if (iters >= maxit) { capped = true; return beta / bnrm; }
        const int mm = std::min(m, maxit - iters);
        std::vector<Vec> V(mm + 1, Vec(N));
        std::vector<Vec> Hh(mm + 1, Vec(mm, 0.0));
        Vec cs(mm, 0.0), sn(mm, 0.0), g(mm + 1, 0.0);
        for (int i = 0; i < N; ++i) V[0][i] = rvec[i] / beta;
        g[0] = beta;
        int j = 0;
        for (; j < mm; ++j) {
            prec(V[j], z);
            Amul(z, w);
            for (int l = 0; l <= j; ++l) {
                Hh[l][j] = dot(w, V[l]);
                for (int i = 0; i < N; ++i) w[i] -= Hh[l][j] * V[l][i];
            }
            Hh[j + 1][j] = std::sqrt(dot(w, w));
            if (Hh[j + 1][j] > 1e-300)
                for (int i = 0; i < N; ++i) V[j + 1][i] = w[i] / Hh[j + 1][j];
            for (int l = 0; l < j; ++l) {
                const double t = cs[l] * Hh[l][j] + sn[l] * Hh[l + 1][j];
                Hh[l + 1][j] = -sn[l] * Hh[l][j] + cs[l] * Hh[l + 1][j];
                Hh[l][j] = t;
            }
            const double d = std::hypot(Hh[j][j], Hh[j + 1][j]);
            cs[j] = Hh[j][j] / d; sn[j] = Hh[j + 1][j] / d;
            Hh[j][j] = d; Hh[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j]; g[j] = cs[j] * g[j];
            ++iters;
            if (std::fabs(g[j + 1]) / bnrm < tol) { ++j; break; }
        }
        Vec y(j, 0.0);
        for (int l = j - 1; l >= 0; --l) {
            double s = g[l];
            for (int c = l + 1; c < j; ++c) s -= Hh[l][c] * y[c];
            y[l] = s / Hh[l][l];
        }
        Vec dxv(N, 0.0);
        for (int l = 0; l < j; ++l)
            for (int i = 0; i < N; ++i) dxv[i] += y[l] * V[l][i];
        prec(dxv, z);
        for (int i = 0; i < N; ++i) x[i] += z[i];
    }
}

struct Ctx {
    Vec eta_prev;
    double dt_prev = 0.0;
    bool have_prev = false;
    int steps = 0;
    Stats st;
    bool want_dump = false;   // keep the per-face records of the latest step in `dump`
    Vec dump;                 // (N+1) records of dump_fields doubles: f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu
                              // and the network inputs beyond x7 (x8; x8, x9; x8..x11)
    int dump_fields = kDumpFields;   // kDumpFields plus the features beyond x7 (set by advective_flux)
    // optional observer (main_ldo1d trace=): run() calls it with the state, t and dt before every step, and once
    // with dt = 0 after the last step; it only reads the state, so it changes no result
    std::function<void(const State&, double t, double dt)> on_step;
};

// Mathematical entropy of the (rescaled) Euler equations and its flux.
inline double entropy(double r, double p) {
    r = std::max(r, RHO_MIN); p = std::max(p, P_MIN);
    return -r * std::log(p / std::pow(r, GAMMA)) / (GAMMA - 1.0);
}

// Map a level a in [-1,1] to the effective dissipation speed s_eff, given the host speed smax and lam = dt/dx.
//   mu = lam*s_eff;  mu(a=-1) = nu^2, mu(0) = nu, mu(+1) = mu_hi (1, or the 2-Picard cap)  (nu = lam*smax)
inline double s_of_level(double a, double smax, double lam, double mu_hi = 1.0) {
    a = std::min(1.0, std::max(-1.0, a));
    if (a == 0.0) return smax;
    if (a > 0.0) return smax + a * std::max(0.0, mu_hi / lam - smax);
    return smax + a * (smax - lam * smax * smax);
}

// Pressure of a stored state (learned/SPEC.md, section 11), used wherever round 1 recomputed imex1d::pres from the state
// (run(): sound speed and Mach guard; advective_flux: cell Mach numbers and feature pressure; the EV entropy).
// Without positivity: imex1d::pres. With positivity: imex1d::pres where the conserved values give a pressure >= p_eps
// (computed exactly as in imex1d::pres, without its floor); otherwise (a floored cell, whose stored internal energy E - k
// can be small or negative, or NaN) the stored pressure S.p, the positive surrogate V_mod^{-1}(E - k) of step().
inline double cell_pressure(const State& S, int i, const Params& P) {
    const double eps = P.host.eps;
    if (P.positivity) {
        const double raw = (GAMMA - 1.0) * (S.E[i] - eps * 0.5 * S.q[i] * S.q[i] / std::max(S.rho[i], RHO_MIN));
        if (!(raw >= P.p_eps)) return S.p[i];
    }
    return imex1d::pres(S.rho[i], S.q[i], S.E[i], eps);
}

inline void advective_flux(const State& S, const Params& P, double dt, Ctx& cx,
                           Vec& Fr, Vec& Fm, Vec& FE)
{
    const imex1d::Params& H = P.host;
    const int N = (int)S.rho.size();
    const double lam = dt / H.dx;
    Ext r{S.rho, N, H.bc}, q{S.q, N, H.bc}, E{S.E, N, H.bc};
    Fr.assign(N + 1, 0.0); Fm.assign(N + 1, 0.0); FE.assign(N + 1, 0.0);
    Vec Ar(N + 1, 0.0), Am(N + 1, 0.0), AE(N + 1, 0.0), sL(N + 1, 0.0), sE(N + 1, 0.0), s2f(N + 1, 0.0);

    const bool startup = cx.steps < P.startup && !P.startup_dose;   // host dose (section 20: not with sdose)
    const bool use_net = (P.dose == Dose::net);
    if (use_net && (!P.net || !valid_inputs(P.net->n_in) || P.net->n_out != 2))
        throw std::invalid_argument("ldo1d: Dose::net needs a network with 8, 9, 10 or 12 inputs and 2 outputs");
    const int nf = use_net ? P.net->n_in : kFeatures;   // 9: with the resolution feature x8; 10: also x9; 12: also
                                                        // the front features x10, x11
    const bool gated = use_net && P.gate8 > 0.0;        // section 15
    const bool dead = gated && P.gate8lo > 0.0;         // section 19: the gate with a dead zone
    const double g8den = P.gate8 - P.gate8lo;
    if (gated && nf < kFeatures9)
        throw std::invalid_argument("ldo1d: gate8 needs a network with x8, its argument (9, 10 or 12 inputs)");
    const double mu4_norm = std::expm1(kMu4Kappa);

    // local Mach number per cell, M_c = |u_c| / c_c with c_c = sqrt(gamma p_c / (eps rho_c)) (as in run()), for the
    // stability-domain diagnostic (Stats::dom_faces, max_mach); a separate computation, so it changes no result
    const Domain dom = stability_domain(P);
    Vec Mc(N);
    for (int i = 0; i < N; ++i) {
        const double rr = std::max(S.rho[i], RHO_MIN);
        const double cc = std::sqrt(GAMMA * cell_pressure(S, i, P) / (H.eps * rr));
        Mc[i] = std::fabs(S.q[i] / rr) / cc;
    }
    const Ext mce{Mc, N, H.bc};

    // per-cell primitive values (learned/SPEC.md, section 1) and advective fluxes g = (q, q u, k u), only where they
    // are used: the features (Dose::net, dump) and the dispersion term (s2 != 0 after the startup steps)
    const bool feats = use_net || cx.want_dump;
    const bool disp = !startup && (use_net || P.s2_const != 0.0 || !std::isnan(P.s2_frontier) || P.s2opt);
    Vec rc, uc, pc, gm, ge;
    if (feats || disp) {
        rc.resize(N); uc.resize(N); pc.resize(N); gm.resize(N); ge.resize(N);
        for (int i = 0; i < N; ++i) {
            rc[i] = std::max(S.rho[i], RHO_MIN);
            uc[i] = S.q[i] / rc[i];
            pc[i] = cell_pressure(S, i, P);
            const double kc = 0.5 * H.eps * S.q[i] * S.q[i] / rc[i];
            gm[i] = S.q[i] * uc[i];
            ge[i] = kc * uc[i];
        }
    }
    const Ext rce{rc, N, H.bc}, uce{uc, N, H.bc}, pce{pc, N, H.bc}, gme{gm, N, H.bc}, gee{ge, N, H.bc};
    // section 19: the argument of the gate with gate8win > 0, per face: the mean of x8 over the faces within gate8win
    // faces of it (periodic: face indices modulo N, face N is face 0; otherwise the faces 0..N of the domain). The
    // sum pairs the faces f-k and f+k, so that the mean is mirror symmetric bit for bit, as x8 is
    Vec x8w;
    if (gated && P.gate8win > 0) {
        Vec x8f(N + 1);
        for (int f = 0; f <= N; ++f) x8f[f] = face_resolution(rce, f);
        x8w.resize(N + 1);
        const bool per = (H.bc == BC::periodic);
        for (int f = 0; f <= N; ++f) {
            double sum = x8f[f];
            int cnt = 1;
            for (int k = 1; k <= P.gate8win; ++k) {
                double xl = 0.0, xr = 0.0;
                if (per) {
                    xl = x8f[(((f - k) % N) + N) % N];
                    xr = x8f[(f + k) % N];
                    cnt += 2;
                } else {
                    if (f - k >= 0) { xl = x8f[f - k]; ++cnt; }
                    if (f + k <= N) { xr = x8f[f + k]; ++cnt; }
                }
                sum += xl + xr;
            }
            x8w[f] = sum / cnt;
        }
    }
    // section 20: the resolution of the one-step control, per face: Rw = (1/4) sqrt(sum num / sum den) over the
    // faces within opt_win faces (the parts of R4, resolution_parts; periodic: face indices modulo N, face N is
    // face 0; otherwise the faces 0..N of the domain). Each sum pairs the faces f-k and f+k, as the gate's window
    Vec Rw;
    if (!startup && (P.s2opt || (gated && P.gate_opt))) {
        Vec rn(N + 1), rd(N + 1);
        for (int f = 0; f <= N; ++f) resolution_parts(rce, f, rn[f], rd[f]);
        Rw.resize(N + 1);
        const bool per = (H.bc == BC::periodic);
        for (int f = 0; f <= N; ++f) {
            double sn = rn[f], sd = rd[f];
            for (int k = 1; k <= P.opt_win; ++k) {
                double nl = 0.0, nr = 0.0, dl = 0.0, dr = 0.0;
                if (per) {
                    const int l = (((f - k) % N) + N) % N, r2 = (f + k) % N;
                    nl = rn[l]; nr = rn[r2]; dl = rd[l]; dr = rd[r2];
                } else {
                    if (f - k >= 0) { nl = rn[f - k]; dl = rd[f - k]; }
                    if (f + k <= N) { nr = rn[f + k]; dr = rd[f + k]; }
                }
                sn += nl + nr;
                sd += dl + dr;
            }
            Rw[f] = 0.25 * std::sqrt(sn / sd);
        }
    }
    cx.dump_fields = kDumpFields + (nf - kFeatures);
    if (cx.want_dump) cx.dump.assign((size_t)(N + 1) * cx.dump_fields, 0.0);

    // entropy-viscosity residual per cell (needs the previous step)
    Vec nuE;
    if (P.dose == Dose::ev && !startup && cx.have_prev) {
        nuE.assign(N, 0.0);
        Vec eta(N), psi(N);
        double mean = 0.0;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double pp = cell_pressure(S, i, P);
            eta[i] = entropy(rr, pp); psi[i] = eta[i] * S.q[i] / rr; mean += eta[i];
        }
        mean /= N;
        double norm = 0.0;
        for (int i = 0; i < N; ++i) norm = std::max(norm, std::fabs(eta[i] - mean));
        norm = std::max(norm, 1e-12 * (std::fabs(mean) + 1.0));
        Ext pe{psi, N, H.bc};
        for (int i = 0; i < N; ++i) {
            const double R = (eta[i] - cx.eta_prev[i]) / cx.dt_prev + (pe(i + 1) - pe(i - 1)) / (2.0 * H.dx);
            nuE[i] = P.c_ev * H.dx * H.dx * std::fabs(R) / norm;      // [length^2 / time]
        }
    }

    // section 16: the unit of the map4 floor with floornu, per face: the largest x0 (face Courant number) among the
    // faces within floorw faces of it (periodic: face indices modulo N; otherwise the faces 0..N of the domain), or
    // among all faces (floorw = 0, and a window that covers the domain). With floordu: the velocity range of the same
    // window, min(1, lam (max u - min u)) over the cells at its faces (zero where the gas moves as a whole)
    Vec nuw;
    if (use_net && P.map4 && P.floornu) {
        Vec x0f(N + 1), uhi(N + 1), ulo(N + 1);
        double numax = 0.0, umax = 0.0, umin = 0.0;
        for (int f = 0; f <= N; ++f) {
            const double uL = q(f - 1) / std::max(r(f - 1), RHO_MIN), uR = q(f) / std::max(r(f), RHO_MIN);
            x0f[f] = std::min(lam * std::max({std::fabs(uL), std::fabs(uR), SMALL}), 1.0);
            uhi[f] = std::max(uL, uR);
            ulo[f] = std::min(uL, uR);
            numax = std::max(numax, x0f[f]);
            umax = (f == 0) ? uhi[f] : std::max(umax, uhi[f]);
            umin = (f == 0) ? ulo[f] : std::min(umin, ulo[f]);
        }
        nuw.assign(N + 1, P.floordu ? std::min(lam * (umax - umin), 1.0) : numax);
        const int W = P.floorw;
        const bool per = (H.bc == BC::periodic);
        if (W > 0 && (per ? 2 * W + 1 < N : W < N))
            for (int f = 0; f <= N; ++f) {
                double m = 0.0, uh = 0.0, ul = 0.0;
                bool first = true;
                for (int k = -W; k <= W; ++k) {
                    int g = f + k;
                    if (per) g = ((g % N) + N) % N;       // face N is face 0
                    else if (g < 0 || g > N) continue;
                    m = std::max(m, x0f[g]);
                    uh = first ? uhi[g] : std::max(uh, uhi[g]);
                    ul = first ? ulo[g] : std::min(ul, ulo[g]);
                    first = false;
                }
                nuw[f] = P.floordu ? std::min(lam * (uh - ul), 1.0) : m;
            }
    }

    for (int f = 0; f <= N; ++f) {
        const double rL = std::max(r(f - 1), RHO_MIN), rR = std::max(r(f), RHO_MIN);
        const double qL = q(f - 1), qR = q(f);
        const double EL = E(f - 1), ER = E(f);
        const double uL = qL / rL, uR = qR / rR;
        const double kL = 0.5 * H.eps * qL * qL / rL, kR = 0.5 * H.eps * qR * qR / rR;
        const double smax = std::max({std::fabs(uL), std::fabs(uR), SMALL});
        const double nu = lam * smax;
        const double mu_hi = mu_upper(P, nu);

        // --- features and s2 range ---
        double x[kFeaturesMax] = {std::min(nu, 1.0)};   // the other entries zero
        if (feats) face_features(rce, uce, pce, f, lam, nu, x, nf);
        double s2_lo = 0.0, s2_hi = 0.0;
        s2_range(P, x[0], s2_lo, s2_hi);

        // --- dose: level a in [-1, 1] and dispersion coefficient s2 in [s2_lo, s2_hi] (host during startup) ---
        double a = 0.0, s2 = 0.0;
        if (!startup) {
            switch (P.dose) {
                case Dose::host: a = 0.0; break;
                case Dose::lw: a = -1.0; break;
                case Dose::lxf: a = 1.0; break;
                case Dose::constant: a = P.a_const; break;
                case Dose::net: {
                    double z[2];
                    P.net->eval(x, z);
                    if (P.map2 || P.map3 || P.map4) {   // section 12: hard clamp of the level, the corner at z1 = 0
                        a = z[0];
                        double z1 = z[1];
                        // section 15: the deviation from the corner (a, z1) = (-1, 0) scaled by the gate
                        // (section 19: its argument is the window mean of x8 with gate8win > 0; with gate8lo > 0
                        // nothing up to gate8lo, all of it from gate8 on)
                        const double x8g = x8w.empty() ? x[8] : x8w[f];
                        const double g8 = !gated ? 1.0
                                        : dead ? std::min(1.0, std::max(0.0, (x8g - P.gate8lo) / g8den))
                                               : std::min(1.0, x8g / P.gate8);
                        if (gated) z1 = g8 * z1;
                        const double n = 1.0 - x[0] * x[0], sc = 0.75 * n, cap = kS2CapFactor * n;
                        s2 = (z1 >= 0.0) ? sc + n * z1 : sc + (sc - kS2Lo) * z1;
                        // section 20: under the closed gate the one-step control in place of the corner
                        if (gated && P.gate_opt) s2 += n * ((1.0 - g8) * (one_step_control(x[0], Rw[f]) - 0.75));
                        s2 = std::min(cap, std::max(kS2Lo, s2));
                        if (gated) a = g8 * (std::min(1.0, std::max(-1.0, a)) + 1.0) - 1.0;
                    } else {
                        a = std::tanh(z[0]);
                        const double t = std::tanh(z[1]);
                        s2 = (t >= 0.0) ? t * s2_hi : -t * s2_lo;
                    }
                    break;
                }
                case Dose::ev: {
                    if (!nuE.empty()) {
                        const double Ef = std::max(nuE[(f - 1 + N) % N], nuE[f % N]);
                        const double fl = (H.bc == BC::periodic) ? Ef
                                        : std::max(nuE[std::min(std::max(f - 1, 0), N - 1)], nuE[std::min(f, N - 1)]);
                        const double mu_ev = 2.0 * dt * fl / (H.dx * H.dx);
                        if (mu_ev <= nu) a = (nu > nu * nu) ? (mu_ev - nu) / (nu - nu * nu) : 0.0;
                        else a = (mu_hi > nu) ? (mu_ev - nu) / (mu_hi - nu) : 0.0;
                        a = std::min(P.ev_amax, std::max(-1.0, a));
                    }
                    break;
                }
            }
            // constant s2 of the other doses; s2_const = 0 leaves s2 = 0 whatever the state (also NaN: the clamp
            // would return NaN there), so the operator without the dispersion term is reproduced exactly
            if (!use_net && P.s2_const != 0.0) s2 = std::min(s2_hi, std::max(s2_lo, P.s2_const));
            if (!std::isnan(P.s2_frontier)) {   // section 12: the constant control on the exact set
                const double n = 1.0 - x[0] * x[0];
                s2 = std::min(kS2CapFactor * n, std::max(kS2Lo, P.s2_frontier * n));
            }
            if (P.s2opt) {   // section 20: the one-step control on the exact set
                const double n = 1.0 - x[0] * x[0];
                s2 = std::min(kS2CapFactor * n, std::max(kS2Lo, one_step_control(x[0], Rw[f]) * n));
            }
            // the level actually used (s_of_level clamps it the same way, so no result changes): the dump and
            // Stats::sum_a record it, also for dose=const with |a| > 1
            a = std::min(1.0, std::max(-1.0, a));
        }
        // round-2 mapping (section 12): mu on the exact band [mu_min(x0, s2), min(mu_upper, mu_max(x0, s2))]
        double s_eff;
        if (!startup && exact_map(P)) {
            const double x0 = x[0];
            const ldo::bands1::Band bd = band_capped(x0, s2);
            const double mu_lo = bd.lo, mu_top = std::min(mu_hi, bd.hi);
            const double mu_mid = std::min(mu_top, std::max(mu_lo, x0));
            double mu;
            if (use_net && P.map3)   // section 14: linear over the whole band, so the level acts at nu = 0 as well
                mu = std::min(mu_top, mu_lo + (0.5 * (a + 1.0)) * (mu_top - mu_lo));
            else if (use_net && P.map4) {   // section 15: the level is a floor on the dissipation
                const double m4 = std::expm1((0.5 * kMu4Kappa) * (a + 1.0)) / mu4_norm;
                mu = std::min(mu_top, std::max(mu_lo, P.floornu ? nuw[f] * m4 : m4));   // (section 16)
            }
            else if (use_net) mu = (a <= 0.0) ? mu_lo + (a + 1.0) * (mu_mid - mu_lo) : mu_mid + a * (mu_top - mu_mid);
            else mu = std::min(mu_top, std::max(mu_lo, lam * s_of_level(a, smax, lam, mu_hi)));
            s_eff = mu / lam;
        } else {
            s_eff = s_of_level(a, smax, lam, mu_hi);
        }
        const double s_low = std::max(s_eff, smax);   // monotone low-order speed (>= host)

        // low-order flux: identical expression to the upstream host when s_low == smax
        Fr[f] = 0.5 * (qL + qR)           - 0.5 * s_low * (rR - rL);
        Fm[f] = 0.5 * (qL * uL + qR * uR) - 0.5 * s_low * (qR - qL);
        FE[f] = 0.5 * (kL * uL + kR * uR) - 0.5 * s_low * (ER - EL);
        // anti-diffusive part (non-zero only where s_eff < smax, i.e. a < 0, or s2 != 0)
        const double ds = 0.5 * (s_low - s_eff);
        Ar[f] = ds * (rR - rL); Am[f] = ds * (qR - qL); AE[f] = ds * (ER - EL);
        if (s2 != 0.0) {
            // dispersion term c1 s2 B2 (c1 = -1/6, Fourier symbol (2/3) s2 S of the band analysis), with
            // B2 = (g_3 - g_2 - g_1 + g_0)/2 from the advective fluxes of the stencil cells c_k = f-2+k (as in the
            // MEC path of imex1.hpp); part of the anti-diffusive flux, so the FCT below limits it as well
            const double B2r = 0.5 * (q(f + 1) - q(f) - q(f - 1) + q(f - 2));
            const double B2m = 0.5 * (gme(f + 1) - gme(f) - gme(f - 1) + gme(f - 2));
            const double B2e = 0.5 * (gee(f + 1) - gee(f) - gee(f - 1) + gee(f - 2));
            Ar[f] += -(1.0 / 6.0) * s2 * B2r;
            Am[f] += -(1.0 / 6.0) * s2 * B2m;
            AE[f] += -(1.0 / 6.0) * s2 * B2e;
        }
        sL[f] = s_low; sE[f] = s_eff; s2f[f] = s2;
        cx.st.sum_a += a;
        if (cx.want_dump) {
            double* D = &cx.dump[(size_t)f * cx.dump_fields];
            D[0] = f;
            for (int k = 0; k < kFeatures; ++k) D[1 + k] = x[k];
            D[9] = a; D[10] = s2;
            for (int k = kFeatures; k < nf; ++k) D[kDumpFields + (k - kFeatures)] = x[k];
        }
    }

    // --- Zalesak FCT on density (bounds from rho^n and the low-order rho^L over {i-1,i,i+1}) ---
    Vec alpha(N + 1, 1.0);
    Vec bmax, bmin, bmax0, bmin0;
    if (P.fct) {
        Vec rhoL(N), Pp(N), Pm(N), Rp(N, 1.0), Rm(N, 1.0);
        bmax.assign(N, 0.0); bmin.assign(N, 0.0);
        for (int i = 0; i < N; ++i) rhoL[i] = S.rho[i] - lam * (Fr[i + 1] - Fr[i]);
        Ext rl{rhoL, N, H.bc};
        // section 13: second differences d_i of rho^n and the local maxima / minima of rho^n (relaxation only)
        const bool relax = P.fct_relax > 0.0;
        Vec d2, lmax, lmin;
        if (relax) {
            d2.resize(N); lmax.resize(N); lmin.resize(N);
            bmax0.assign(N, 0.0); bmin0.assign(N, 0.0);
            for (int i = 0; i < N; ++i) {
                d2[i] = r(i - 1) - 2.0 * r(i) + r(i + 1);
                lmax[i] = (r(i) >= r(i - 1) && r(i) >= r(i + 1)) ? 1.0 : 0.0;
                lmin[i] = (r(i) <= r(i - 1) && r(i) <= r(i + 1)) ? 1.0 : 0.0;
            }
        }
        Ext dd{d2, N, H.bc}, lx{lmax, N, H.bc}, ln{lmin, N, H.bc};
        for (int i = 0; i < N; ++i) {
            double mx = std::max({r(i - 1), r(i), r(i + 1), rl(i - 1), rl(i), rl(i + 1)});
            double mn = std::min({r(i - 1), r(i), r(i + 1), rl(i - 1), rl(i), rl(i + 1)});
            if (relax) {
                bmax0[i] = mx; bmin0[i] = std::max(mn, RHO_MIN);
                // c = minmod(d_{i-1}, d_i, d_{i+1}): non-zero only where the curvature has one sign over i-2..i+2
                const double dm = dd(i - 1), d0 = dd(i), dp = dd(i + 1);
                double c = 0.0;
                if (dm > 0.0 && d0 > 0.0 && dp > 0.0) c = std::min({dm, d0, dp});
                else if (dm < 0.0 && d0 < 0.0 && dp < 0.0) c = std::max({dm, d0, dp});
                // smooth curvature only: the smallest |d| at least sigma times the largest
                if (std::fabs(c) < P.fct_relax_ratio * std::max({std::fabs(dm), std::fabs(d0), std::fabs(dp)})) c = 0.0;
                // transmissive: not where the stencil i-2..i+2 reaches past the boundary (the clamped extension makes
                // a monotone profile look like an extremum there, and d_0 a first difference)
                if (H.bc != BC::periodic && (i < 2 || i > N - 3)) c = 0.0;
                bool hit = false;
                if (c < 0.0 && lx(i - 1) + lx(i) + lx(i + 1) > 0.0) { mx -= P.fct_relax * c; hit = true; }
                if (c > 0.0 && ln(i - 1) + ln(i) + ln(i + 1) > 0.0) { mn -= P.fct_relax * c; hit = true; }
                if (hit) cx.st.relax_cells++;
            }
            mn = std::max(mn, RHO_MIN);
            bmax[i] = mx; bmin[i] = mn;
            const double inL = lam * Ar[i], inR = -lam * Ar[i + 1];          // anti-diffusive inflow into cell i
            const double pp = std::max(0.0, inL) + std::max(0.0, inR);
            const double pm = std::min(0.0, inL) + std::min(0.0, inR);
            const double qp = mx - rhoL[i], qm = mn - rhoL[i];
            Rp[i] = (pp > 0.0) ? std::min(1.0, std::max(0.0, qp) / pp) : 1.0;
            Rm[i] = (pm < 0.0) ? std::min(1.0, std::min(0.0, qm) / pm) : 1.0;
        }
        Ext rp{Rp, N, H.bc}, rm{Rm, N, H.bc};
        for (int f = 0; f <= N; ++f) {
            if (Ar[f] == 0.0 && Am[f] == 0.0 && AE[f] == 0.0) continue;
            alpha[f] = (Ar[f] >= 0.0) ? std::min(rp(f), rm(f - 1)) : std::min(rp(f - 1), rm(f));
        }
    }
    for (int f = 0; f <= N; ++f) {
        const double al = alpha[f];
        Fr[f] += al * Ar[f]; Fm[f] += al * Am[f]; FE[f] += al * AE[f];
        // diagnostics: the effective level must stay inside [nu^2, mu_upper], and the effective pair
        // (mu_eff, s2_eff), a convex combination of (lam s_low, 0) and (lam s_eff, s2), inside the joint set
        const double rL = std::max(r(f - 1), RHO_MIN), rR = std::max(r(f), RHO_MIN);
        const double smax = std::max({std::fabs(q(f - 1) / rL), std::fabs(q(f) / rR), SMALL});
        const double nu = lam * smax;
        const double mu_eff = lam * (sL[f] - al * (sL[f] - sE[f]));
        const double s2_eff = al * s2f[f];
        cx.st.viol_lo = std::max(cx.st.viol_lo, nu * nu - mu_eff);
        cx.st.viol_hi = std::max(cx.st.viol_hi, mu_eff - mu_upper(P, nu));
        cx.st.sum_s2 += s2_eff;
        // |A_rho|-weighted mean of s2_eff (header slot 18): faces whose anti-diffusive flux is at round-off level, where
        // alpha is arbitrary, carry no weight
        const double wA = std::fabs(Ar[f]);
        cx.st.sum_absA += wA;
        cx.st.sum_s2w += wA * s2_eff;
        cx.st.viol_joint = std::max(cx.st.viol_joint, joint_violation(P, nu, mu_eff, s2_eff));
        // validated stability domain: nu <= nu_limit(M_f), M_f = max(M_L, M_R)
        const double Mf = std::max(mce(f - 1), mce(f));
        cx.st.max_mach = std::max(cx.st.max_mach, Mf);
        if (dom.ok) {
            const double ex = nu - nu_limit(dom, Mf);
            if (ex > 1e-12) cx.st.dom_faces++;
            cx.st.dom_excess = std::max(cx.st.dom_excess, ex);
        }
        cx.st.faces++;
        if (sE[f] < sL[f]) { cx.st.below_host++; if (al < 1.0) cx.st.limited++; }
        if (cx.want_dump) {
            double* D = &cx.dump[(size_t)f * cx.dump_fields];
            D[11] = al; D[12] = mu_eff; D[13] = s2_eff; D[14] = nu;
        }
    }
    if (P.fct) {   // the limited density update must respect the local bounds (up to round-off)
        for (int i = 0; i < N; ++i) {
            const double rn = S.rho[i] - lam * (Fr[i + 1] - Fr[i]);
            const double sc = std::max(1.0, std::fabs(bmax[i]));
            cx.st.fct_viol = std::max(cx.st.fct_viol, std::max(rn - bmax[i], bmin[i] - rn) / sc);
            if (!bmax0.empty()) {   // section 13: how far the relaxation let the density go past the plain bounds
                const double sc0 = std::max(1.0, std::fabs(bmax0[i]));
                cx.st.relax_excess = std::max(cx.st.relax_excess, std::max(rn - bmax0[i], bmin0[i] - rn) / sc0);
            }
        }
    }
}

// Pressure solve of one Picard iteration with pressure positivity (learned/SPEC.md, section 11; arXiv:2608.15837,
// sections 3.4-3.5). The round-1 matrix A (diagonal 1/(gamma-1) + sig_c (h_{i+1} + h_{i-1}), couplings
// -sig_c h_{i+-1} to p_{Ext(i+-2)}, and the MK terms if any) is A = diag(1/(gamma-1)) + T; the modified system is
// V_mod(p) + T p = b with V_mod(p) = V(p) = p/(gamma-1) for p >= p_eps and V(p_eps) + M (p - p_eps) below, the slope
// M = max(M0, (V(p_eps) - b_min)_+ / ((1 - theta) p_eps)) (Corollary 1). Semi-smooth Newton over the floored set F
// (Brugnano-Casulli), from the incoming Picard iterate p^0 and F^0 = {p^0 < p_eps}: iteration s solves the branch system
// J_s p^{s+1} = b - c(F^s), J_s = A + diag((M - 1/(gamma-1)) 1[F^s]), c_i = V(p_eps) - M p_eps on F^s (0 elsewhere),
// by the round-1 GMRES (host fix: warm start p^s, Jacobi preconditioner 1/diag(J_s); upstream: from 0, unpreconditioned),
// then F^{s+1} = {p^{s+1} < p_eps}. The relative residual is taken against ||b - c(F^s)||, whose floored rows hold
// ~M p_eps: that makes the floored pressures accurate to ~gtol p_eps (the Theorem 1 bound to the same relative
// accuracy) and the physical rows accurate to gtol ||b - c|| rather than gtol ||b|| (learned/SPEC.md, section 11). It stops when F^{s+1} = F^s (p^{s+1} solves the modified system to the linear-solve
// accuracy), or for s >= 1 when max|p^{s+1} - p^s| <= 1e-13 max|p^{s+1}| (a cell at p_eps, where both branches agree,
// flipping with the linear-solve error), or after pos_newton iterations (counted as non-converged; the last iterate is
// used). No clip afterwards: min p >= min(p_eps, p_eps + (b_min - V(p_eps)) / M) >= theta p_eps (Theorem 1) up to the
// linear-solve error. With F^0 empty and no cell below p_eps the single iteration is the round-1 solve bit for bit
// (D_i = 1/(gamma-1), the same expressions, right-hand side, warm start and preconditioner). p: in/out. Returns M.
inline double positivity_solve(const Params& P, const Vec& hp, const Vec& hm, const Vec& beta_mk, double sig_c,
                               const Vec& b, Vec& p, Ctx& cx)
{
    const imex1d::Params& H = P.host;
    const int N = (int)b.size();
    const double gm1 = GAMMA - 1.0, pe = P.p_eps, Vpe = pe / gm1;   // V(p_eps)
    double bmin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < N; ++i) bmin = std::min(bmin, b[i]);
    const double M = std::max(P.pos_M0, std::max(Vpe - bmin, 0.0) / ((1.0 - P.pos_theta) * pe));
    const double cF = Vpe - M * pe;                                  // c_i on the floored branch
    std::vector<char> F(N), Fn(N);
    for (int i = 0; i < N; ++i) F[i] = p[i] < pe;
    Vec D(N), rhs(N), minv, pold;                                    // D_i: slope of V_mod on the branch of cell i
    if (P.jacobi) minv.resize(N);
    auto Jmul = [&](const Vec& pin, Vec& out) {                      // J_s p, as the round-1 Amul with D_i for 1/gm1
        Ext pq{pin, N, H.bc};
        for (int i = 0; i < N; ++i) {
            out[i] = (D[i] + sig_c * (hp[i] + hm[i])) * pq(i)
                   - sig_c * hp[i] * pq(i + 2) - sig_c * hm[i] * pq(i - 2);
            if (!beta_mk.empty()) out[i] -= beta_mk[i] * (pq(i + 1) - pq(i - 1));
        }
    };
    int its = 0;
    bool conv = false;
    while (its < P.pos_newton) {
        for (int i = 0; i < N; ++i) {
            D[i] = F[i] ? M : 1.0 / gm1;
            rhs[i] = F[i] ? b[i] - cF : b[i];
            if (P.jacobi) minv[i] = 1.0 / (D[i] + sig_c * (hp[i] + hm[i]));
        }
        pold = p;
        if (!P.jacobi && !P.warm) {
            imex1d::gmres(Jmul, rhs, p, H.gmres_tol, H.gmres_maxit, H.gmres_restart);   // upstream solver
        } else {
            bool capped = false;
            const double rr = gmres_pc(Jmul, rhs, p, P.jacobi ? &minv : nullptr, P.warm,
                                       H.gmres_tol, H.gmres_maxit, H.gmres_restart, capped);
            cx.st.solves++; if (capped) cx.st.capped++;
            cx.st.max_relres = std::max(cx.st.max_relres, rr);
        }
        ++its;
        for (int i = 0; i < N; ++i) Fn[i] = p[i] < pe;
        if (Fn == F) { conv = true; break; }                          // the floored set repeats
        if (its >= 2) {                                               // s >= 1: the iterate has stopped moving
            double dmax = 0.0, pmax = 0.0;
            for (int i = 0; i < N; ++i) {
                dmax = std::max(dmax, std::fabs(p[i] - pold[i]));
                pmax = std::max(pmax, std::fabs(p[i]));
            }
            if (dmax <= 1e-13 * pmax) { conv = true; break; }
        }
        F.swap(Fn);
    }
    cx.st.pos_newton += its;
    cx.st.pos_newton_max = std::max(cx.st.pos_newton_max, (long)its);
    if (!conv) cx.st.pos_nonconv++;
    double pmin = std::numeric_limits<double>::infinity();
    for (int i = 0; i < N; ++i) {
        if (p[i] < pe) cx.st.pos_floored_solve++;
        pmin = std::min(pmin, p[i]);
    }
    cx.st.pos_min_p = std::min(cx.st.pos_min_p, pmin);
    cx.st.pos_margin = std::min(cx.st.pos_margin, pmin - std::min(pe, pe + (bmin - Vpe) / M));
    cx.st.pos_M_max = std::max(cx.st.pos_M_max, M);
    return M;
}

// Floor relaxation (learned/SPEC.md, section 11; Params::pos_relax; not in arXiv:2608.15837). After the conservative
// energy update, every cell i with negative internal energy e_i = E_i - k_i (a debt that the discrete step booked
// against kinetic energy it created) is relaxed together with its neighbours, the triple c = (i-1, i, i+1) (periodic:
// mod N; transmissive: cut to the existing cells), toward the triple's mass-weighted mean velocity ub = Q / m
// (m = sum rho, Q = sum q), by the fraction beta of the way that releases exactly the debt: the triple's kinetic energy
// relative to ub is Krel = sum k - 0.5 eps Q^2 / m, relaxing by beta releases Krel beta (2 - beta), so beta =
// 1 - sqrt(1 - need / Krel) with need = -e_i, or beta = 1 if need >= Krel. q_j' = q_j + beta (rho_j ub - q_j) for all but
// the last cell of c, the last one Q - (the others), k' = 0.5 eps q'^2 inv_rho; the released energy R = sum (k - k') goes
// to the debt cell (E_i' = E_i + (k_i' - k_i) + R), the neighbours keep their internal energy (E_j' = E_j + (k_j' - k_j)).
// Mass is untouched and the triple keeps its momentum and energy; no more energy is released than the debt (so no cell
// is heated beyond e = 0 by it), and the mean velocity is dominated by the heavier cells, so the spurious velocity of a
// light cell is taken out rather than handed to a light neighbour. Centres i = pass (mod 3), passes 0, 1, 2; with
// periodic boundaries and N mod 3 != 0 the centres whose triples wrap onto those of the first ones get passes of their
// own (N mod 3 = 1: centre N-1 in pass 3; N mod 3 = 2: centres N-2 and N-1 in passes 3 and 4), so that the triples of a
// pass share no cell; periodic N < 3 and transmissive N = 1: nothing. Each pass uses the values the previous one left.
// A centre is relaxed iff e_i < 0 and Krel > 0. rho: the new density (>= RHO_MIN), inv_rho = 1/rho; q, E, k (k_i =
// 0.5 eps q_i^2 inv_rho_i) are updated in place.
inline void relax_floored(const Vec& rho, const Vec& inv_rho, Vec& q, Vec& E, Vec& k, const Params& P, Ctx& cx)
{
    const imex1d::Params& H = P.host;
    const int N = (int)rho.size();
    const bool per = (H.bc == BC::periodic);
    if (per ? N < 3 : N < 2) return;
    auto pass_of = [&](int i) {
        if (per && N % 3 == 1 && i == N - 1) return 3;
        if (per && N % 3 == 2 && i == N - 2) return 3;
        if (per && N % 3 == 2 && i == N - 1) return 4;
        return i % 3;
    };
    for (int pass = 0; pass < 5; ++pass) {
        for (int i = 0; i < N; ++i) {
            if (pass_of(i) != pass) continue;
            const double ei = E[i] - k[i];
            if (!(ei < 0.0)) continue;
            int c[3];
            int nc = 0;
            if (per) { c[0] = (i - 1 + N) % N; c[1] = i; c[2] = (i + 1) % N; nc = 3; }
            else { if (i > 0) c[nc++] = i - 1; c[nc++] = i; if (i < N - 1) c[nc++] = i + 1; }
            double m = 0.0, Q = 0.0, K = 0.0;
            for (int j = 0; j < nc; ++j) { m += rho[c[j]]; Q += q[c[j]]; K += k[c[j]]; }
            const double Krel = K - 0.5 * H.eps * Q * Q / m;
            if (!(Krel > 0.0)) continue;
            const double need = -ei;
            const double beta = (need >= Krel) ? 1.0 : 1.0 - std::sqrt(1.0 - need / Krel);
            const double ub = Q / m;
            double qn[3], kn[3], Qp = 0.0;
            for (int j = 0; j < nc; ++j) {
                if (j < nc - 1) { qn[j] = q[c[j]] + beta * (rho[c[j]] * ub - q[c[j]]); Qp += qn[j]; }
                else qn[j] = Q - Qp;
                kn[j] = 0.5 * H.eps * qn[j] * qn[j] * inv_rho[c[j]];
            }
            double Rel = 0.0;
            for (int j = 0; j < nc; ++j) Rel += k[c[j]] - kn[j];
            for (int j = 0; j < nc; ++j) {
                const int cj = c[j];
                E[cj] = (cj == i) ? E[cj] + (kn[j] - k[cj]) + Rel : E[cj] + (kn[j] - k[cj]);
                q[cj] = qn[j];
                k[cj] = kn[j];
            }
            cx.st.pos_relax_cells++;
            cx.st.pos_relax_energy += Rel * H.dx;
        }
    }
}

// One first-order IMEX step: explicit LDO advective flux + implicit pressure subsystem (upstream algorithm).
inline void step(State& S, const Params& P, double dt, Ctx& cx)
{
    check_config(P);
    const imex1d::Params& H = P.host;
    const int N = (int)S.rho.size();
    const double dtdx = dt / H.dx, hdtdx = 0.5 * dtdx;
    const double sig_c = hdtdx * hdtdx / H.eps, gm1 = GAMMA - 1.0;

    Vec eta_now;
    if (P.dose == Dose::ev) {
        eta_now.resize(N);
        for (int i = 0; i < N; ++i)
            eta_now[i] = entropy(S.rho[i], cell_pressure(S, i, P));
    }

    Vec Fr, Fm, FE;
    advective_flux(S, P, dt, cx, Fr, Fm, FE);
    Vec rho_new(N), fq(N), fE(N), inv_rho(N);
    for (int i = 0; i < N; ++i) {
        rho_new[i] = std::max(S.rho[i] - dtdx * (Fr[i + 1] - Fr[i]), RHO_MIN);
        fq[i] = S.q[i] - dtdx * (Fm[i + 1] - Fm[i]);
        fE[i] = S.E[i] - dtdx * (FE[i + 1] - FE[i]);
        inv_rho[i] = 1.0 / rho_new[i];
    }

    Vec q_pic = fq, p(N), b(N), h(N);
    for (int i = 0; i < N; ++i) p[i] = std::max(S.p[i], P_MIN);
    Ext fqe{fq, N, H.bc};
    Vec h_last(N);
    double M_K = 0.0;   // positivity: steep slope of the last Picard solve

    for (int it = 0; it < H.picard; ++it) {
        for (int i = 0; i < N; ++i)
            h[i] = std::max(GAMMA * p[i] / (gm1 * rho_new[i]), 0.0);
        h_last = h;
        Ext he{h, N, H.bc};
        Vec hp(N), hm(N), beta_mk;
        for (int i = 0; i < N; ++i) { hp[i] = he(i + 1); hm[i] = he(i - 1); }
        if (H.closure == Closure::mk) {
            beta_mk.resize(N);
            for (int i = 0; i < N; ++i) beta_mk[i] = 0.5 * hdtdx * q_pic[i] * inv_rho[i];
        }
        for (int i = 0; i < N; ++i) {
            const double k_const = (H.closure == Closure::mk)
                ? 0.5 * H.eps * q_pic[i] * fq[i] * inv_rho[i]
                : 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            b[i] = fE[i] - k_const - hdtdx * (hp[i] * fqe(i + 1) - hm[i] * fqe(i - 1));
        }
        auto Amul = [&](const Vec& pin, Vec& out) {
            Ext pe{pin, N, H.bc};
            for (int i = 0; i < N; ++i) {
                out[i] = (1.0 / gm1 + sig_c * (hp[i] + hm[i])) * pe(i)
                       - sig_c * hp[i] * pe(i + 2) - sig_c * hm[i] * pe(i - 2);
                if (!beta_mk.empty()) out[i] -= beta_mk[i] * (pe(i + 1) - pe(i - 1));
            }
        };
        if (P.positivity) {
            // modified system V_mod(p) + T p = b by semi-smooth Newton; no clip afterwards (learned/SPEC.md, section 11)
            M_K = positivity_solve(P, hp, hm, beta_mk, sig_c, b, p, cx);
        } else {
            if (!P.jacobi && !P.warm) {
                imex1d::gmres(Amul, b, p, H.gmres_tol, H.gmres_maxit, H.gmres_restart);   // upstream path
            } else {
                Vec minv;
                if (P.jacobi) {   // diagonal of the operator (the MK terms have zero diagonal)
                    minv.resize(N);
                    for (int i = 0; i < N; ++i) minv[i] = 1.0 / (1.0 / gm1 + sig_c * (hp[i] + hm[i]));
                }
                bool capped = false;
                const double rr = gmres_pc(Amul, b, p, P.jacobi ? &minv : nullptr, P.warm,
                                           H.gmres_tol, H.gmres_maxit, H.gmres_restart, capped);
                cx.st.solves++; if (capped) cx.st.capped++;
                cx.st.max_relres = std::max(cx.st.max_relres, rr);
            }
            for (int i = 0; i < N; ++i) p[i] = std::max(p[i], P_MIN);
        }
        Ext pe{p, N, H.bc};
        for (int i = 0; i < N; ++i)
            q_pic[i] = fq[i] - hdtdx / H.eps * (pe(i + 1) - pe(i - 1));
    }

    if (!P.cons_energy) {
        for (int i = 0; i < N; ++i) {                      // upstream reassembly (not energy conservative)
            const double k_pic = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            S.rho[i] = rho_new[i];
            S.q[i] = q_pic[i];
            S.E[i] = std::max(p[i] / gm1 + k_pic, k_pic + P_MIN / gm1);
            S.p[i] = std::max(gm1 * (S.E[i] - k_pic), P_MIN);
        }
    } else if (!P.positivity) {
        // conservative energy update with the final momentum and the enthalpy of the last linear solve:
        // E^{n+1} = E* - dt/(2dx) [(h q)_{i+1} - (h q)_{i-1}]  (telescopes), then p from the EOS.
        Ext hl{h_last, N, H.bc}, qn{q_pic, N, H.bc};
        for (int i = 0; i < N; ++i) {
            const double k_new = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            double En = fE[i] - hdtdx * (hl(i + 1) * qn(i + 1) - hl(i - 1) * qn(i - 1));
            double pn = gm1 * (En - k_new);
            if (pn < P_MIN) { pn = P_MIN; En = k_new + P_MIN / gm1; cx.st.clip_p++; }
            S.rho[i] = rho_new[i];
            S.q[i] = q_pic[i];
            S.E[i] = En;
            S.p[i] = pn;
        }
    } else {
        // the same conservative energy update; with pos_relax the floor relaxation (relax_floored, conservative) of the
        // cells with negative internal energy; the final pressure is V_mod^{-1}(E - k): pn = (gamma-1) (E - k) where
        // pn >= p_eps (round 1 bit for bit), else the floored branch p = p_eps + (e - V(p_eps)) / M_f, e = E - k,
        // M_f = max(M_K, (V(p_eps) - e_min)_+ / ((1 - theta) p_eps)), so that p >= theta p_eps in every cell
        // (learned/SPEC.md, section 11). No clip: Stats::clip_p stays 0.
        Ext hl{h_last, N, H.bc}, qn{q_pic, N, H.bc};
        Vec En(N), kn(N);
        for (int i = 0; i < N; ++i) {
            kn[i] = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            En[i] = fE[i] - hdtdx * (hl(i + 1) * qn(i + 1) - hl(i - 1) * qn(i - 1));
        }
        if (P.pos_relax) relax_floored(rho_new, inv_rho, q_pic, En, kn, P, cx);
        double emin = std::numeric_limits<double>::infinity();
        for (int i = 0; i < N; ++i) emin = std::min(emin, En[i] - kn[i]);
        const double pe = P.p_eps, Vpe = pe / gm1;
        const double Mf = std::max(M_K, std::max(Vpe - emin, 0.0) / ((1.0 - P.pos_theta) * pe));
        for (int i = 0; i < N; ++i) {
            double pn = gm1 * (En[i] - kn[i]);
            if (!(pn >= pe)) { pn = pe + ((En[i] - kn[i]) - Vpe) / Mf; cx.st.pos_floored_final++; }
            cx.st.pos_min_p = std::min(cx.st.pos_min_p, pn);
            S.rho[i] = rho_new[i];
            S.q[i] = q_pic[i];
            S.E[i] = En[i];
            S.p[i] = pn;
        }
        cx.st.pos_M_max = std::max(cx.st.pos_M_max, Mf);
    }

    if (P.dose == Dose::ev) { cx.eta_prev = eta_now; cx.dt_prev = dt; cx.have_prev = true; }
}

// Mach guard (learned/SPEC.md, section 4): the largest dt with nu_f = dt smax_f / dx <= nu_limit(M_f) at every face,
// M_f = max(M_L, M_R), smax_f = max(|u_L|, |u_R|, SMALL), from the per-cell |u| and Mach numbers (faces 0..N through
// Ext, as advective_flux reads them).
inline double guard_dt(const Domain& D, const Vec& uabs, const Vec& Mc, BC bc, double dx) {
    const int N = (int)uabs.size();
    const Ext ue{uabs, N, bc}, me{Mc, N, bc};
    double dtg = std::numeric_limits<double>::infinity();
    for (int f = 0; f <= N; ++f) {
        const double smax = std::max({ue(f - 1), ue(f), SMALL});
        dtg = std::min(dtg, nu_limit(D, std::max(me(f - 1), me(f))) * dx / smax);
    }
    return dtg;
}

// Time loop with the upstream time-step rule (acoustic CFL for the first `startup` steps, convective after), limited by
// the Mach guard where it is on (guard_on(P)): dt = min(cfl dx / spd, T - t, guard_dt). Where the guard does not bind,
// dt is the upstream value bit for bit. The sound speed of a cell uses cell_pressure (with positivity, the stored
// surrogate pressure of a floored cell, which is therefore supersonic for the guard).
inline int run(State& S, const Params& P, double T, Ctx& cx)
{
    check_config(P);
    const imex1d::Params& H = P.host;
    if (!(H.cfl > 0.0 && H.cfl <= 1.0))
        throw std::invalid_argument("ldo1d: cfl must be in (0, 1] (the band [nu^2, 1] is empty for nu > 1)");
    const int N = (int)S.rho.size();
    const bool guard = guard_on(P);
    const Domain dom = stability_domain(P);
    Vec uabs(N), Mc(N);
    double t = 0.0;
    while (t < T - 1e-13) {
        double spd = SMALL;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double uu = std::fabs(S.q[i] / rr);
            const double cc = std::sqrt(GAMMA * cell_pressure(S, i, P) / (H.eps * rr));
            spd = std::max(spd, (H.acoustic_dt || cx.steps < P.startup) ? uu + cc : uu);
            uabs[i] = uu; Mc[i] = uu / cc;
        }
        double dt = std::min(H.cfl * H.dx / spd, T - t);
        if (guard) {
            const double dtg = guard_dt(dom, uabs, Mc, H.bc, H.dx);
            if (dtg < dt) { dt = dtg; ++cx.st.guard_steps; }
        }
        if (cx.on_step) cx.on_step(S, t, dt);
        step(S, P, dt, cx);
        t += dt; ++cx.steps;
    }
    if (cx.on_step) cx.on_step(S, t, 0.0);
    return cx.steps;
}

}  // namespace ldo1d
#endif
