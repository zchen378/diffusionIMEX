#ifndef LDO2_1D_HPP
#define LDO2_1D_HPP
// ldo2_1d.hpp -- the learned dissipation operator on the SECOND-ORDER all-Mach IMEX host (learned/SPEC2.md).
//
// Host: upstream/1d/imex2.hpp (MUSCL-minmod Rusanov advective flux with the advective speed, IMEX SSP2(3,3,2) with
// implicit pressure stages; copied unchanged from the MEC repository). Slope::minmod with Dose::host (Dose::mec) and
// the upstream pressure keys reproduces imex1d::run2 without (with) MEC bit for bit.
//
// Flux form (Slope::flux; SPEC2 section 2): the advective face flux of a stage, from the cell values of the explicit
// stage state,
//   F = 1/2 (g_{i} + g_{i+1}) - (1/4 - s2/12) B2(g) - 1/2 smax m_h J(q) - 1/2 (dx/dt) mu_l (q_{i+1} - q_i),
//   g = (q, q^2/rho, k q/rho) the advective flux of (rho, q, E), k = eps q^2/(2 rho), B2(g) = 1/2 (g_{i+2} - g_{i+1} -
//   g_i + g_{i-1}), J(q) = -1/4 (q_{i+2} - 3 q_{i+1} + 3 q_i - q_{i-1}), smax = max(|u_i|, |u_{i+1}|, SMALL), dt the
//   full step. For f = a q this is the centred-slope MUSCL flux with the corrections of bands/SECOND_ORDER.md
//   (m_h = 1, mu_l = 0, s2 = 0: centred-slope MUSCL; s2 = 1: the fourth-order central flux plus m_h dissipation).
// Channels per face, inside the coupled-safe box of bands/bands_second_order_flux.hpp at nu = smax dt/dx:
//   m_h in [m_lo(nu), m_hi(nu)] (fourth-difference dissipation), mu_l in [0, mu_hi(nu)] (second-difference
//   diffusion), s2 in [1, 2] (dispersion). The doses set mu_l = nu mu: mu is the fraction of the Rusanov diffusion
//   1/2 smax (q_{i+1} - q_i), so that, like the m_h term, the diffusion flux scales with the flow speed and its change
//   per step with dt (a fixed mu_l would add 1/2 mu_l times the second difference in every step, however short).
// Doses (SPEC2 section 3): constant (m, mu, s2: m_h = m, mu_l = nu mu, s2), opt (the control: m_h = m_fac nu^3/3,
// mu_l = nu mu, s2 = 1 + opt_c nu^2, clamped into the box; with the box its m_h is the box's lower edge, 1.14-1.36
// nu^3/3 at the nodes and more between them), net (a network of the face features x0..x{n-1} of the stage state, ldo1d::face_features, with three
// outputs z:
//   m_h = clamp(m_lo + z0, m_lo, m_hi), mu_l = clamp(nu z1, 0, mu_hi), s2 = clamp(1 + opt_c nu^2 + z2, 1, 2)).
// Gate of the net dose (Params::gate8, gate8win, gate8lo; SPEC2 section 10): the outputs z scaled by
//   g8 = min(1, x8g / gate8) or, with the dead zone, clamp((x8g - gate8lo) / (gate8 - gate8lo), 0, 1), where x8g is
//   the resolution feature x8 of the face or its mean over the faces within gate8win faces (as ldo1d, learned/SPEC.md
//   sections 15 and 19); with a closed gate (g8 = 0) z = 0 and the dose is OPT2's (m_lo, 0, 1 + opt_c nu^2).
//   With Params::gate8flat = kappa > 0 the gate's x8 (not the network's input x8) has (kappa r)^2 added to the
//   denominator of R4, r the range of the density over the cells f-gate8flatw .. f+gate8flatw-1 (the flatness floor:
//   a flat extremum, where all differences of R4 vanish together, no longer reads as an under-resolved wave).
//   With Params::gate8flatmono = 1 the floor of face f is kappa (1 - ramp(x9)), ramp the rising edge of the front
//   mask (learned/SPEC.md section 2): no floor where the density is monotone over the x9 window (a front between two
//   states and its tails), the full floor where it has an extremum there.
// FCT (Params::fct; SPEC2 section 4): per stage, Zalesak's limiter on density between this flux and the first-order
// Rusanov flux of the cell values, bounds from the stage state and its low-order forward-Euler update over dt/2 (the
// SSP2(3,3,2) density update is a convex combination of such substeps), relaxed at smooth extrema as ldo1d (learned/
// SPEC.md section 13) with a relative floor: a relaxed lower bound stays >= fct_relax_floor times the unrelaxed one.
// One factor per face, shared by the three components.
// Positivity fail-safe (Params::pfs, pfsk; SPEC2 section 11): with the FCT, the factor is 0 (the first-order flux)
// on every face within pfs faces of a cell whose stage pressure imex1d::pres is at most pfsk p_eps, whatever the dose.
// Pressure stage (SPEC2 section 5): the upstream one, or the first-order operator's pressure update (conservative
// energy, warm start, Picard count, pressure positivity and floor relaxation; ldo1d.hpp) with the stage's time step.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "ldo1d.hpp"
#include "ldo_net.hpp"
#include "upstream/1d/imex2.hpp"
#include "../bands/bands_second_order_flux.hpp"

namespace ldo2 {

using imex1d::Vec;
using imex1d::State;
using imex1d::BC;
using imex1d::Closure;
using imex1d::Ext;
using imex1d::GAMMA;
using imex1d::RHO_MIN;
using imex1d::P_MIN;
using imex1d::SMALL;
using imex1d::RK_S;
using imex1d::RK_AE;
using imex1d::RK_AI;

enum class Slope { minmod, flux };
enum class Dose { host, mec, constant, opt, net };

constexpr int kOutputs = 3;          // network outputs z0 (m_h), z1 (mu_l), z2 (s2)
constexpr int kDumpBase = 6;         // dump record: f, nu, m_h, mu_l, s2, alpha, then the n_feat features

struct Params {
    ldo1d::Params base;        // base.host (dx, eps, cfl, bc, closure, picard, gmres) and the keys of the pressure
                               // update: cons_energy, jacobi, warm, positivity, pos_relax, p_eps, pos_theta, ...
    Slope slope = Slope::minmod;
    Dose dose = Dose::host;
    double m_const = 1.0, mu_const = 0.0, s2_const = 1.0;   // Dose::constant: m_h, mu (mu_l = nu mu), s2;
                                                            // mu_const is also the mu of Dose::opt
    double m_fac = 1.0;        // Dose::opt: m_h = m_fac nu^3/3 before the box
    double opt_c = 1.0;        // Dose::opt: s2 = 1 + opt_c nu^2; Dose::net: the centre of s2
    bool box = true;           // clamp (m_h, mu_l, s2) into the box (constant and opt doses; the net dose always)
    bool fct = false;          // stage-wise FCT on density against the first-order Rusanov flux (flux form)
    double fct_relax = 0.0;        // kappa (learned/SPEC.md section 13): relax the bounds at smooth extrema
    double fct_relax_ratio = 0.5;  // sigma: the curvature ratio of the relaxation
    double fct_relax_floor = 0.0;  // theta: a relaxed lower bound stays >= theta times the unrelaxed one
    int startup = 5;           // first steps with the acoustic CFL (upstream run2)
    const ldo1d::Net* net = nullptr;   // Dose::net: 8, 9, 10 or 12 inputs, 3 outputs (not owned)
    double gate8 = 0.0;        // Dose::net with x8 (9, 10 or 12 inputs; SPEC2 section 10): the outputs are scaled by
                               // min(1, x8g / gate8); 0: no gate
    int gate8win = 0;          // with gate8 > 0: x8g is the mean of x8 over the faces within gate8win faces (0: x8)
    double gate8lo = 0.0;      // with gate8 > 0: the dead zone, scale clamp((x8g - gate8lo) / (gate8 - gate8lo), 0, 1)
    double gate8flat = 0.0;    // with gate8 > 0: the flatness floor kappa of the gate's x8 (SPEC2 section 10); 0: off
    int gate8flatw = 16;       // with gate8flat > 0: the range r is over the cells f-gate8flatw .. f+gate8flatw-1
    int gate8flatmono = 0;     // with gate8flat > 0: 1 scales the floor by 1 - ramp(x9) (none on monotone windows)
    int pfs = -1;              // with fct (SPEC2 section 11): the first-order flux on the faces within pfs faces of a
                               // cell with stage pressure <= pfsk p_eps; -1: off
    double pfsk = 10.0;        // with pfs >= 0: the threshold in units of base.p_eps
};

constexpr int kPfsMax = 16;   // the largest window of the positivity fail-safe
constexpr int kGateFlatMax = 64;   // the largest half-width gate8flatw of the flatness floor's range

struct Stats {
    long faces = 0, limited = 0, clamped = 0, invalid = 0;
    double sum_m = 0.0, sum_mu = 0.0, sum_s2 = 0.0, sum_alpha = 0.0;
    double sum_g8 = 0.0;       // the gate's scale summed over the faces (1 at every face without the gate)
    long gate_closed = 0;      // faces with a closed gate (g8 = 0)
    double fct_viol = 0.0, min_alpha = 1.0, max_nu = 0.0;
    long rho_clamp = 0;        // stage densities raised to RHO_MIN
    long relax_cells = 0;      // cells whose FCT bound was relaxed (summed over stages)
    long pfs_cells = 0;        // cells at the fail-safe's threshold (summed over stages; SPEC2 section 11)
    long pfs_faces = 0;        // faces given the first-order flux by the fail-safe (faces 0..N, summed over stages)
};

struct Ctx {
    ldo1d::Ctx c1;             // counters of the pressure update (ldo1d::Stats)
    Stats st;
    int steps = 0;
    bool want_dump = false;
    Vec dump;                  // last stage of the last step: N+1 records of kDumpBase + n_feat doubles
    int dump_fields = kDumpBase;
    Vec dump_state;            // with want_dump: the explicit stage state of that stage, rho[N] q[N] E[N]
    // optional observer (main_ldo1d trace=): run() calls it with the state, t and dt before every step, and once
    // after the last step with dt = 0
    std::function<void(const State&, double t, double dt)> on_step;
};

inline bool upstream_pressure(const Params& P) {
    return !P.base.cons_energy && !P.base.jacobi && !P.base.warm && !P.base.positivity;
}

inline int n_features(const Params& P) { return P.dose == Dose::net && P.net ? P.net->n_in : 0; }

// Configurations the operator refuses (std::invalid_argument), besides those of ldo1d::check_config on the pressure keys.
inline void check_config(const Params& P) {
    ldo1d::check_config(P.base);
    if (P.base.dose != ldo1d::Dose::host || P.base.host.mec)
        throw std::invalid_argument("ldo2: base.dose must be host and base.host.mec false (the dose is Params::dose)");
    if (P.slope == Slope::minmod && !(P.dose == Dose::host || P.dose == Dose::mec))
        throw std::invalid_argument("ldo2: slope=minmod takes the doses host and mec only");
    if (P.slope == Slope::flux && (P.dose == Dose::host || P.dose == Dose::mec))
        throw std::invalid_argument("ldo2: slope=flux takes the doses const, opt and net");
    if (P.slope == Slope::minmod && P.fct) throw std::invalid_argument("ldo2: fct is a key of the flux form");
    if (P.dose == Dose::net) {
        if (!P.net || !ldo1d::valid_inputs(P.net->n_in) || P.net->n_out != kOutputs)
            throw std::invalid_argument("ldo2: dose=net needs a network with 8, 9, 10 or 12 inputs and 3 outputs");
        if (!P.box) throw std::invalid_argument("ldo2: the network dose is always inside the box (box=1)");
    }
    if (!(P.gate8 >= 0.0 && std::isfinite(P.gate8))) throw std::invalid_argument("ldo2: gate8 must be finite and >= 0");
    if (P.gate8 > 0.0 && !(P.dose == Dose::net && P.net && P.net->n_in >= ldo1d::kFeatures9))
        throw std::invalid_argument("ldo2: gate8 scales the outputs of dose=net with x8, its argument (9, 10 or 12 "
                                    "inputs)");
    if (P.gate8win < 0) throw std::invalid_argument("ldo2: gate8win must be >= 0");
    if (P.gate8win > 0 && !(P.gate8 > 0.0))
        throw std::invalid_argument("ldo2: gate8win is the window of the gate (gate8 > 0)");
    if (!(P.gate8lo >= 0.0 && std::isfinite(P.gate8lo)))
        throw std::invalid_argument("ldo2: gate8lo must be finite and >= 0");
    if (P.gate8lo > 0.0 && !(P.gate8 > 0.0 && P.gate8lo < P.gate8))
        throw std::invalid_argument("ldo2: gate8lo is the dead zone of the gate: 0 <= gate8lo < gate8 (gate8 > 0)");
    if (!(P.gate8flat >= 0.0 && std::isfinite(P.gate8flat)))
        throw std::invalid_argument("ldo2: gate8flat must be finite and >= 0");
    if (P.gate8flat > 0.0 && !(P.gate8 > 0.0))
        throw std::invalid_argument("ldo2: gate8flat is the flatness floor of the gate (gate8 > 0)");
    if (P.gate8flatw < 1 || P.gate8flatw > kGateFlatMax)
        throw std::invalid_argument("ldo2: gate8flatw must be in [1, " + std::to_string(kGateFlatMax) + "]");
    if (P.gate8flatw != 16 && !(P.gate8flat > 0.0))
        throw std::invalid_argument("ldo2: gate8flatw is the range window of gate8flat (gate8flat > 0)");
    if (P.gate8flatmono != 0 && P.gate8flatmono != 1)
        throw std::invalid_argument("ldo2: gate8flatmono must be 0 or 1");
    if (P.gate8flatmono == 1 && !(P.gate8flat > 0.0))
        throw std::invalid_argument("ldo2: gate8flatmono scales the flatness floor (gate8flat > 0)");
    if (P.base.host.closure == Closure::mk && P.slope == Slope::flux)
        throw std::invalid_argument("ldo2: the flux form needs the DK closure");
    if (!(P.fct_relax >= 0.0 && std::isfinite(P.fct_relax)))
        throw std::invalid_argument("ldo2: fct_relax must be finite and >= 0");
    if (P.fct_relax > 0.0 && !P.fct) throw std::invalid_argument("ldo2: fct_relax relaxes the FCT bounds; it needs fct=1");
    if (!(P.fct_relax_ratio >= 0.0 && P.fct_relax_ratio <= 1.0))
        throw std::invalid_argument("ldo2: fct_relax_ratio must be in [0, 1]");
    if (!(P.fct_relax_floor >= 0.0 && P.fct_relax_floor <= 1.0))
        throw std::invalid_argument("ldo2: fct_relax_floor must be in [0, 1]");
    if (P.fct_relax_floor > 0.0 && P.fct_relax == 0.0)
        throw std::invalid_argument("ldo2: fct_relax_floor bounds the relaxation; it needs fct_relax > 0");
    if (P.pfs < -1 || P.pfs > kPfsMax)
        throw std::invalid_argument("ldo2: pfs must be -1 (off) or a window in [0, " + std::to_string(kPfsMax) + "]");
    if (P.pfs >= 0 && !P.fct) throw std::invalid_argument("ldo2: pfs sets FCT factors; it needs fct=1");
    if (!(P.pfsk > 0.0 && std::isfinite(P.pfsk))) throw std::invalid_argument("ldo2: pfsk must be finite and > 0");
    if (P.pfsk != 10.0 && P.pfs < 0) throw std::invalid_argument("ldo2: pfsk is the threshold of pfs (pfs >= 0)");
    for (double v : {P.m_const, P.mu_const, P.s2_const, P.m_fac, P.opt_c})
        if (!std::isfinite(v)) throw std::invalid_argument("ldo2: dose parameters must be finite");
    if (P.startup < 0) throw std::invalid_argument("ldo2: startup must be >= 0");
}

// (m_h, mu_l, s2) of a flux-form face from the dose (SPEC2 section 3). x: the face features (Dose::net); g8: the
// gate's scale of the face (SPEC2 section 10; 1 without the gate).
inline void face_dose(const Params& P, double nu, const double* x, double g8, double& m_h, double& mu_l, double& s2,
                      bool& clamped, bool& invalid)
{
    clamped = invalid = false;
    const ldo::bands2f::Box bx = ldo::bands2f::box(nu);
    if (P.dose == Dose::constant) { m_h = P.m_const; mu_l = nu * P.mu_const; s2 = P.s2_const; }
    else if (P.dose == Dose::opt) {
        m_h = P.m_fac * nu * nu * nu / 3.0; mu_l = nu * P.mu_const; s2 = 1.0 + P.opt_c * nu * nu;
    }
    else {   // Dose::net
        double z[kOutputs];
        P.net->eval(x, z);
        // the outputs scaled by the gate; a closed gate (g8 = 0) uses none of them (z = +0: OPT2's dose bit for bit)
        if (g8 < 1.0) for (double& v : z) v = (g8 > 0.0) ? g8 * v : 0.0;
        if (!bx.valid) { m_h = 1.0; mu_l = 0.0; s2 = ldo::bands2f::S2_LO; invalid = true; return; }
        m_h = std::min(std::max(bx.m_lo + z[0], bx.m_lo), bx.m_hi);
        mu_l = std::min(std::max(nu * z[1], 0.0), bx.mu_hi);
        s2 = std::min(std::max(1.0 + P.opt_c * nu * nu + z[2], ldo::bands2f::S2_LO), ldo::bands2f::S2_HI);
        return;
    }
    if (!P.box) return;
    if (!bx.valid) { m_h = 1.0; mu_l = 0.0; s2 = ldo::bands2f::S2_LO; invalid = true; return; }
    const double m0 = m_h, mu0 = mu_l, s0 = s2;
    m_h = std::min(std::max(m_h, bx.m_lo), bx.m_hi);
    mu_l = std::min(std::max(mu_l, 0.0), bx.mu_hi);
    s2 = std::min(std::max(s2, ldo::bands2f::S2_LO), ldo::bands2f::S2_HI);
    clamped = (m_h != m0 || mu_l != mu0 || s2 != s0);
}

// The gate's x8 of face f with the flatness floor (SPEC2 section 10; gate8flat = kappa > 0, gate8flatw = K): the parts
// of R4 (ldo1d::resolution_parts) with (kappa r)^2 added to the denominator, r = max - min of rho_c over the cells
// f-K .. f+K-1 (through Ext), then the floor and the logarithm of ldo1d::face_resolution. Mirror symmetric bit for bit
// (the window is symmetric about the face; min and max are exact).
inline double gate_resolution(const Ext& rc, int f, double kappa, int K)
{
    double num = 0.0, den = 0.0;
    ldo1d::resolution_parts(rc, f, num, den);
    double lo = rc(f - K), hi = lo;
    for (int c = f - K + 1; c <= f + K - 1; ++c) {
        const double v = rc(c);
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    const double fl = kappa * (hi - lo);
    den += fl * fl;
    const double R4 = 0.25 * std::sqrt(num / den);
    return (R4 > ldo1d::kX8Floor) ? std::min(1.0, 1.0 + std::log2(R4) / ldo1d::kX8Octaves) : 0.0;
}

// The flatness floor of face f with gate8flatmono = 1 (SPEC2 section 10): kappa (1 - ramp(x9)), x9 the monotonicity
// of the density over the window of ldo1d::face_monotonicity and ramp(x9) = clamp(kX10Slope (x9 - kX10Lo), 0, 1), the
// rising edge of the front mask of x10, x11 (learned/SPEC.md section 2): the full floor where the density has an
// extremum within the window (x9 <= 0.8), none where it is monotone there (x9 >= 0.9). Mirror symmetric bit for bit,
// as x9.
inline double gate_flat_mono(const Ext& rc, int f, double kappa)
{
    const double x9 = ldo1d::face_monotonicity(rc, f);
    const double ramp = std::min(1.0, std::max(0.0, ldo1d::kX10Slope * (x9 - ldo1d::kX10Lo)));
    return kappa * (1.0 - ramp);
}

// The argument of the gate with gate8win = W > 0 (SPEC2 section 10; ldo1d, learned/SPEC.md section 19): per face, the
// mean of x8f over the faces within W faces of it (periodic: face indices modulo N, face N is face 0; otherwise the
// faces 0..N of the domain). The sum pairs the faces f-k and f+k in the order of ldo1d (mirror symmetric bit for bit).
inline Vec gate_window_mean(const Vec& x8f, int N, BC bc, int W)
{
    Vec x8w(N + 1);
    const bool per = (bc == BC::periodic);
    for (int f = 0; f <= N; ++f) {
        double sum = x8f[f];
        int cnt = 1;
        for (int k = 1; k <= W; ++k) {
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
    return x8w;
}

// Advective divergence of a stage. (rho, q, E): the explicit stage state; adt = a_ss dt; dt_full: the step;
// dts: the forward-Euler substep of the density for the FCT bounds (dt/2).
inline void advective_div(const Vec& rho, const Vec& q, const Vec& E, const Params& P, double adt, double dt_full,
                          double dts, Ctx& cx, bool last, Vec& Dr, Vec& Dq, Vec& DE)
{
    const imex1d::Params& H = P.base.host;
    const int N = (int)rho.size();
    Ext r{rho, N, H.bc}, qe{q, N, H.bc}, Ee{E, N, H.bc};
    const double dtd = adt / H.dx;
    const double lam = dt_full / H.dx;
    Dr.assign(N, 0.0); Dq.assign(N, 0.0); DE.assign(N, 0.0);
    Vec Fr(N + 1), Fm(N + 1), FE(N + 1);
    Vec dm(N + 1, 1.0), dmu(N + 1, 0.0), ds2(N + 1, 0.0), dnu(N + 1, 0.0), alpha(N + 1, 1.0), dg8(N + 1, 1.0);
    const int nf = n_features(P);
    const bool want_dump = cx.want_dump && last;
    std::vector<double> feats(want_dump ? (size_t)(N + 1) * nf : 0);

    if (P.slope == Slope::minmod) {
        // upstream imex2.hpp advective flux (Dose::host) and MEC correction (Dose::mec), the same expressions in the
        // same order
        double rsc = 0.0, usc = 0.0;
        if (P.dose == Dose::mec) {
            for (int i = 0; i < N; ++i) {
                rsc = std::max(rsc, std::fabs(rho[i]));
                usc = std::max(usc, std::fabs(q[i] / std::max(rho[i], RHO_MIN)));
            }
        }
        auto slope = [&](const Ext& a, int c) { return imex1d::mm2(a(c) - a(c - 1), a(c + 1) - a(c)); };
        for (int f = 0; f <= N; ++f) {
            const double rL = r(f - 1) + 0.5 * slope(r, f - 1);
            const double rR = r(f) - 0.5 * slope(r, f);
            const double qL = qe(f - 1) + 0.5 * slope(qe, f - 1);
            const double qR = qe(f) - 0.5 * slope(qe, f);
            const double EL = Ee(f - 1) + 0.5 * slope(Ee, f - 1);
            const double ER = Ee(f) - 0.5 * slope(Ee, f);
            const double rLs = std::max(rL, RHO_MIN), rRs = std::max(rR, RHO_MIN);
            const double uL = qL / rLs, uR = qR / rRs;
            const double kL = 0.5 * H.eps * qL * qL / rLs;
            const double kR = 0.5 * H.eps * qR * qR / rRs;
            const double smax = std::max({std::fabs(uL), std::fabs(uR), SMALL});
            double fr = 0.5 * (qL + qR)           - 0.5 * smax * (rR - rL);
            double fm = 0.5 * (qL * uL + qR * uR) - 0.5 * smax * (qR - qL);
            double fe = 0.5 * (kL * uL + kR * uR) - 0.5 * smax * (ER - EL);
            double m_h = 1.0, s2 = 0.0;
            if (P.dose == Dose::mec) {
                double rs[4], us[4], ps[4], gr[4], gm[4], ge[4];
                for (int o = 0; o < 4; ++o) {
                    const int c = f - 2 + o;
                    const double rc = std::max(r(c), RHO_MIN), qc = qe(c), Ec = Ee(c);
                    rs[o] = r(c); us[o] = qc / rc;
                    ps[o] = imex1d::pres(rc, qc, Ec, H.eps);
                    const double kc = 0.5 * H.eps * qc * qc / rc;
                    gr[o] = qc; gm[o] = qc * (qc / rc); ge[o] = kc * (qc / rc);
                }
                double s1, s2m;
                mec::sigma_face(rs, us, ps[1], ps[2], lam, H.eps, rsc, usc, s1, s2m, true);
                const double B2r = 0.5 * (gr[3] - gr[2] - gr[1] + gr[0]);
                const double B2m = 0.5 * (gm[3] - gm[2] - gm[1] + gm[0]);
                const double B2e = 0.5 * (ge[3] - ge[2] - ge[1] + ge[0]);
                const double dFr = 0.5 * smax * s1 * (rR - rL) + (1.0 / 12.0) * s2m * B2r;
                const double dFm = 0.5 * smax * s1 * (qR - qL) + (1.0 / 12.0) * s2m * B2m;
                const double dFe = 0.5 * smax * s1 * (ER - EL) + (1.0 / 12.0) * s2m * B2e;
                const double cap = 0.9 * std::min(rLs, rRs) / (2.0 * dtd);
                const double th = std::min(1.0, cap / std::max(std::fabs(dFr), 1e-300));
                fr += th * dFr;
                fm += th * dFm;
                fe += th * dFe;
                m_h = 1.0 - th * s1; s2 = th * s2m;
            }
            Fr[f] = fr; Fm[f] = fm; FE[f] = fe;
            dm[f] = m_h; ds2[f] = s2; dnu[f] = smax * lam;
        }
    } else {
        // flux form
        Vec rcv, ucv, pcv;
        if (nf > 0) {
            rcv.resize(N); ucv.resize(N); pcv.resize(N);
            for (int i = 0; i < N; ++i) {
                rcv[i] = std::max(rho[i], RHO_MIN);
                ucv[i] = q[i] / rcv[i];
                pcv[i] = std::max(imex1d::pres(rcv[i], q[i], E[i], H.eps), P_MIN);
            }
        }
        Ext rc{rcv, N, H.bc}, uc{ucv, N, H.bc}, pc{pcv, N, H.bc};
        // SPEC2 section 10: the gate's scale per face, from x8 of the stage state (the feature x8 of the face, or its
        // window mean)
        const bool gated = P.dose == Dose::net && P.gate8 > 0.0;
        if (gated) {
            Vec x8f(N + 1);
            if (P.gate8flat > 0.0 && P.gate8flatmono == 1)
                for (int f = 0; f <= N; ++f)
                    x8f[f] = gate_resolution(rc, f, gate_flat_mono(rc, f, P.gate8flat), P.gate8flatw);
            else if (P.gate8flat > 0.0)
                for (int f = 0; f <= N; ++f) x8f[f] = gate_resolution(rc, f, P.gate8flat, P.gate8flatw);
            else
                for (int f = 0; f <= N; ++f) x8f[f] = ldo1d::face_resolution(rc, f);
            const Vec x8g = (P.gate8win > 0) ? gate_window_mean(x8f, N, H.bc, P.gate8win) : x8f;
            const double den = P.gate8 - P.gate8lo;
            for (int f = 0; f <= N; ++f)
                dg8[f] = (P.gate8lo > 0.0) ? std::min(1.0, std::max(0.0, (x8g[f] - P.gate8lo) / den))
                                           : std::min(1.0, x8g[f] / P.gate8);
        }
        Vec Ar, Am, AE;
        if (P.fct) { Ar.assign(N + 1, 0.0); Am.assign(N + 1, 0.0); AE.assign(N + 1, 0.0); }
        for (int f = 0; f <= N; ++f) {
            double gr[4], gm[4], ge[4];
            for (int o = 0; o < 4; ++o) {
                const int c = f - 2 + o;
                const double rcc = std::max(r(c), RHO_MIN), qc = qe(c);
                const double kc = 0.5 * H.eps * qc * qc / rcc;
                gr[o] = qc; gm[o] = qc * (qc / rcc); ge[o] = kc * (qc / rcc);
            }
            const double r0 = std::max(r(f - 1), RHO_MIN), r1 = std::max(r(f), RHO_MIN);
            const double u0 = qe(f - 1) / r0, u1 = qe(f) / r1;
            const double smax = std::max({std::fabs(u0), std::fabs(u1), SMALL});
            const double nu = smax * lam;
            double x[ldo1d::kFeaturesMax] = {0.0};
            if (nf > 0) ldo1d::face_features(rc, uc, pc, f, lam, nu, x, nf);
            double m_h, mu_l, s2;
            bool clamped, invalid;
            face_dose(P, nu, x, dg8[f], m_h, mu_l, s2, clamped, invalid);
            if (clamped) cx.st.clamped++;
            if (invalid) cx.st.invalid++;
            const double cb = 0.25 - s2 / 12.0, cd = 0.5 * smax * m_h * (-0.25), cm = 0.5 * mu_l / lam;
            const double fr = 0.5 * (gr[1] + gr[2]) - cb * (0.5 * (gr[3] - gr[2] - gr[1] + gr[0]))
                - cd * (r(f + 1) - 3.0 * r(f) + 3.0 * r(f - 1) - r(f - 2)) - cm * (r(f) - r(f - 1));
            const double fm = 0.5 * (gm[1] + gm[2]) - cb * (0.5 * (gm[3] - gm[2] - gm[1] + gm[0]))
                - cd * (qe(f + 1) - 3.0 * qe(f) + 3.0 * qe(f - 1) - qe(f - 2)) - cm * (qe(f) - qe(f - 1));
            const double fe = 0.5 * (ge[1] + ge[2]) - cb * (0.5 * (ge[3] - ge[2] - ge[1] + ge[0]))
                - cd * (Ee(f + 1) - 3.0 * Ee(f) + 3.0 * Ee(f - 1) - Ee(f - 2)) - cm * (Ee(f) - Ee(f - 1));
            dm[f] = m_h; dmu[f] = mu_l; ds2[f] = s2; dnu[f] = nu;
            if (want_dump) for (int k = 0; k < nf; ++k) feats[(size_t)f * nf + k] = x[k];
            if (!P.fct) { Fr[f] = fr; Fm[f] = fm; FE[f] = fe; continue; }
            // low-order flux: first-order Rusanov of the cell values (the same smax)
            const double k0 = 0.5 * H.eps * qe(f - 1) * qe(f - 1) / r0, k1 = 0.5 * H.eps * qe(f) * qe(f) / r1;
            Fr[f] = 0.5 * (qe(f - 1) + qe(f))           - 0.5 * smax * (r(f) - r(f - 1));
            Fm[f] = 0.5 * (qe(f - 1) * u0 + qe(f) * u1) - 0.5 * smax * (qe(f) - qe(f - 1));
            FE[f] = 0.5 * (k0 * u0 + k1 * u1)           - 0.5 * smax * (Ee(f) - Ee(f - 1));
            Ar[f] = fr - Fr[f]; Am[f] = fm - Fm[f]; AE[f] = fe - FE[f];
        }
        if (P.fct) {
            const double lamf = dts / H.dx;
            Vec rhoL(N), Rp(N, 1.0), Rm(N, 1.0), bmax(N), bmin(N);
            for (int i = 0; i < N; ++i) rhoL[i] = rho[i] - lamf * (Fr[i + 1] - Fr[i]);
            Ext rl{rhoL, N, H.bc};
            const bool relax = P.fct_relax > 0.0;
            Vec d2, lmax, lmin;
            if (relax) {
                d2.resize(N); lmax.resize(N); lmin.resize(N);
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
                    // learned/SPEC.md section 13: c = minmod of the second differences over i-1..i+1, kept where the
                    // smallest |d| is at least sigma times the largest, at a local extremum within i-1..i+1, not where
                    // the stencil i-2..i+2 reaches past a transmissive boundary
                    const double dmm = dd(i - 1), d0 = dd(i), dp = dd(i + 1);
                    double c = 0.0;
                    if (dmm > 0.0 && d0 > 0.0 && dp > 0.0) c = std::min({dmm, d0, dp});
                    else if (dmm < 0.0 && d0 < 0.0 && dp < 0.0) c = std::max({dmm, d0, dp});
                    if (std::fabs(c) < P.fct_relax_ratio * std::max({std::fabs(dmm), std::fabs(d0), std::fabs(dp)}))
                        c = 0.0;
                    if (H.bc != BC::periodic && (i < 2 || i > N - 3)) c = 0.0;
                    const double mn0 = mn;
                    bool hit = false;
                    if (c < 0.0 && lx(i - 1) + lx(i) + lx(i + 1) > 0.0) { mx -= P.fct_relax * c; hit = true; }
                    if (c > 0.0 && ln(i - 1) + ln(i) + ln(i + 1) > 0.0) { mn -= P.fct_relax * c; hit = true; }
                    mn = std::max(mn, P.fct_relax_floor * mn0);   // SPEC2 section 4: the relative floor
                    if (hit) cx.st.relax_cells++;
                }
                mn = std::max(mn, RHO_MIN);
                bmax[i] = mx; bmin[i] = mn;
                const double inL = lamf * Ar[i], inR = -lamf * Ar[i + 1];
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
            if (P.pfs >= 0) {
                // SPEC2 section 11: alpha = 0 on the faces i-pfs..i+1+pfs of every cell i whose stage pressure is at
                // most pfsk p_eps (periodic: face indices modulo N, face N is face 0)
                const double thr = P.pfsk * P.base.p_eps;
                std::vector<char> zf(N + 1, 0);
                for (int i = 0; i < N; ++i) {
                    if (!(imex1d::pres(rho[i], q[i], E[i], H.eps) <= thr)) continue;
                    cx.st.pfs_cells++;
                    for (int f = i - P.pfs; f <= i + 1 + P.pfs; ++f) {
                        if (H.bc == BC::periodic) {
                            const int g = ((f % N) + N) % N;
                            zf[g] = 1;
                            if (g == 0) zf[N] = 1;
                        } else if (f >= 0 && f <= N) {
                            zf[f] = 1;
                        }
                    }
                }
                for (int f = 0; f <= N; ++f)
                    if (zf[f]) { alpha[f] = 0.0; cx.st.pfs_faces++; }
            }
            for (int f = 0; f <= N; ++f) {
                Fr[f] += alpha[f] * Ar[f]; Fm[f] += alpha[f] * Am[f]; FE[f] += alpha[f] * AE[f];
            }
            for (int i = 0; i < N; ++i) {   // diagnostics: the forward-Euler update with the limited flux in bounds
                const double rn = rho[i] - lamf * (Fr[i + 1] - Fr[i]);
                const double sc = std::max(1.0, std::fabs(bmax[i]));
                cx.st.fct_viol = std::max(cx.st.fct_viol, std::max(rn - bmax[i], bmin[i] - rn) / sc);
            }
        }
    }
    for (int f = 0; f <= N; ++f) {
        cx.st.faces++;
        cx.st.sum_m += dm[f]; cx.st.sum_mu += dmu[f]; cx.st.sum_s2 += ds2[f]; cx.st.sum_alpha += alpha[f];
        cx.st.sum_g8 += dg8[f];
        if (dg8[f] == 0.0) cx.st.gate_closed++;
        if (alpha[f] < 1.0) cx.st.limited++;
        cx.st.min_alpha = std::min(cx.st.min_alpha, alpha[f]);
        cx.st.max_nu = std::max(cx.st.max_nu, dnu[f]);
    }
    if (want_dump) {
        cx.dump_state.assign(rho.begin(), rho.end());
        cx.dump_state.insert(cx.dump_state.end(), q.begin(), q.end());
        cx.dump_state.insert(cx.dump_state.end(), E.begin(), E.end());
        const int W = kDumpBase + nf;
        cx.dump_fields = W;
        cx.dump.assign((size_t)(N + 1) * W, 0.0);
        for (int f = 0; f <= N; ++f) {
            double* D = &cx.dump[(size_t)f * W];
            D[0] = f; D[1] = dnu[f]; D[2] = dm[f]; D[3] = dmu[f]; D[4] = ds2[f]; D[5] = alpha[f];
            for (int k = 0; k < nf; ++k) D[kDumpBase + k] = feats[(size_t)f * nf + k];
        }
    }
    for (int i = 0; i < N; ++i) {
        Dr[i] = (Fr[i + 1] - Fr[i]) / H.dx;
        Dq[i] = (Fm[i + 1] - Fm[i]) / H.dx;
        DE[i] = (FE[i + 1] - FE[i]) / H.dx;
    }
}

// Pressure update of a stage with the keys of the first-order operator (ldo1d::step, the part after the advective
// update), with the stage's effective time step dt_eff and the incoming pressure guess p_in.
inline void stage_pressure(const Vec& rho_new, const Vec& fq, const Vec& fE, const Vec& p_in, double dt_eff,
                           const ldo1d::Params& P, ldo1d::Ctx& cx, Vec& q_o, Vec& E_o, Vec& p_o)
{
    const imex1d::Params& H = P.host;
    const int N = (int)rho_new.size();
    const double hdtdx = 0.5 * dt_eff / H.dx;
    const double sig_c = hdtdx * hdtdx / H.eps, gm1 = GAMMA - 1.0;
    Vec inv_rho(N);
    for (int i = 0; i < N; ++i) inv_rho[i] = 1.0 / rho_new[i];
    Vec q_pic = fq, p(N), b(N), h(N);
    for (int i = 0; i < N; ++i) p[i] = std::max(p_in[i], P_MIN);
    Ext fqe{fq, N, H.bc};
    Vec h_last(N);
    double M_K = 0.0;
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
            M_K = ldo1d::positivity_solve(P, hp, hm, beta_mk, sig_c, b, p, cx);
        } else {
            if (!P.jacobi && !P.warm) {
                imex1d::gmres(Amul, b, p, H.gmres_tol, H.gmres_maxit, H.gmres_restart);
            } else {
                Vec minv;
                if (P.jacobi) {
                    minv.resize(N);
                    for (int i = 0; i < N; ++i) minv[i] = 1.0 / (1.0 / gm1 + sig_c * (hp[i] + hm[i]));
                }
                bool capped = false;
                const double rr = ldo1d::gmres_pc(Amul, b, p, P.jacobi ? &minv : nullptr, P.warm,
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
    q_o = q_pic; E_o.resize(N); p_o.resize(N);
    if (!P.cons_energy) {
        for (int i = 0; i < N; ++i) {
            const double k_pic = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            E_o[i] = std::max(p[i] / gm1 + k_pic, k_pic + P_MIN / gm1);
            p_o[i] = std::max(gm1 * (E_o[i] - k_pic), P_MIN);
        }
    } else if (!P.positivity) {
        Ext hl{h_last, N, H.bc}, qn{q_pic, N, H.bc};
        for (int i = 0; i < N; ++i) {
            const double k_new = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            double En = fE[i] - hdtdx * (hl(i + 1) * qn(i + 1) - hl(i - 1) * qn(i - 1));
            double pn = gm1 * (En - k_new);
            if (pn < P_MIN) { pn = P_MIN; En = k_new + P_MIN / gm1; cx.st.clip_p++; }
            E_o[i] = En; p_o[i] = pn;
        }
    } else {
        Ext hl{h_last, N, H.bc}, qn{q_pic, N, H.bc};
        Vec En(N), kn(N);
        for (int i = 0; i < N; ++i) {
            kn[i] = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            En[i] = fE[i] - hdtdx * (hl(i + 1) * qn(i + 1) - hl(i - 1) * qn(i - 1));
        }
        if (P.pos_relax) { ldo1d::relax_floored(rho_new, inv_rho, q_pic, En, kn, P, cx); q_o = q_pic; }
        double emin = std::numeric_limits<double>::infinity();
        for (int i = 0; i < N; ++i) emin = std::min(emin, En[i] - kn[i]);
        const double pe = P.p_eps, Vpe = pe / gm1;
        const double Mf = std::max(M_K, std::max(Vpe - emin, 0.0) / ((1.0 - P.pos_theta) * pe));
        for (int i = 0; i < N; ++i) {
            double pn = gm1 * (En[i] - kn[i]);
            if (!(pn >= pe)) { pn = pe + ((En[i] - kn[i]) - Vpe) / Mf; cx.st.pos_floored_final++; }
            cx.st.pos_min_p = std::min(cx.st.pos_min_p, pn);
            E_o[i] = En[i]; p_o[i] = pn;
        }
        cx.st.pos_M_max = std::max(cx.st.pos_M_max, Mf);
    }
}

// One step of IMEX SSP2(3,3,2) in the upstream stage structure (imex1d::step2).
inline void step(State& S, const Params& P, double dt, Ctx& cx)
{
    const imex1d::Params& H = P.base.host;
    const int N = (int)S.rho.size();
    const double gm1 = GAMMA - 1.0;
    std::vector<Vec> Hr(RK_S, Vec(N, 0.0)), Hq(RK_S, Vec(N, 0.0)), HE(RK_S, Vec(N, 0.0));
    Vec Qer(N), Qeq(N), QeE(N), Qsr(N), Qsq(N), QsE(N);
    Vec p_guess = S.p;
    const bool up = upstream_pressure(P);
    for (int s = 0; s < RK_S; ++s) {
        for (int i = 0; i < N; ++i) {
            double er = S.rho[i], eq = S.q[i], eE = S.E[i];
            double ir = S.rho[i], iq = S.q[i], iE = S.E[i];
            for (int j = 0; j < s; ++j) {
                er += RK_AE[s][j] * dt * Hr[j][i];
                eq += RK_AE[s][j] * dt * Hq[j][i];
                eE += RK_AE[s][j] * dt * HE[j][i];
                ir += RK_AI[s][j] * dt * Hr[j][i];
                iq += RK_AI[s][j] * dt * Hq[j][i];
                iE += RK_AI[s][j] * dt * HE[j][i];
            }
            Qer[i] = std::max(er, RHO_MIN); Qeq[i] = eq; QeE[i] = eE;
            Qsr[i] = std::max(ir, RHO_MIN); Qsq[i] = iq; QsE[i] = iE;
        }
        const double adt = RK_AI[s][s] * dt;
        Vec Dr, Dq, DE;
        advective_div(Qer, Qeq, QeE, P, adt, dt, 0.5 * dt, cx, s == RK_S - 1, Dr, Dq, DE);
        Vec rho_s(N), fq(N), fE(N);
        for (int i = 0; i < N; ++i) {
            const double rs = Qsr[i] - adt * Dr[i];
            if (rs < RHO_MIN) cx.st.rho_clamp++;
            rho_s[i] = std::max(rs, RHO_MIN);
            fq[i] = Qsq[i] - adt * Dq[i];
            fE[i] = QsE[i] - adt * DE[i];
        }
        Vec qs, ks, ps, Es(N);
        if (up) {
            imex1d::pressure_stage(rho_s, fq, fE, p_guess, adt, H, qs, ks, ps);
            for (int i = 0; i < N; ++i) Es[i] = std::max(ps[i] / gm1 + ks[i], ks[i] + P_MIN / gm1);
        } else {
            stage_pressure(rho_s, fq, fE, p_guess, adt, P.base, cx.c1, qs, Es, ps);
        }
        for (int i = 0; i < N; ++i) {
            Hr[s][i] = (rho_s[i] - Qsr[i]) / adt;
            Hq[s][i] = (qs[i] - Qsq[i]) / adt;
            HE[s][i] = (Es[i] - QsE[i]) / adt;
            if (s == RK_S - 1) {
                S.rho[i] = rho_s[i];
                S.q[i] = qs[i];
                S.E[i] = Es[i];
                S.p[i] = ps[i];
            }
        }
        p_guess = ps;
    }
}

// Time loop of imex1d::run2: dt = cfl dx / max(|u|) (|u| + c in the first `startup` steps or with acoustic_dt).
inline int run(State& S, const Params& P, double T, Ctx& cx)
{
    check_config(P);
    const imex1d::Params& H = P.base.host;
    const int N = (int)S.rho.size();
    double t = 0.0;
    while (t < T - 1e-13) {
        double spd = SMALL;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double uu = std::fabs(S.q[i] / rr);
            const double pc = upstream_pressure(P) ? imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps)
                                                   : ldo1d::cell_pressure(S, i, P.base);
            const double cc = std::sqrt(GAMMA * pc / (H.eps * rr));
            spd = std::max(spd, (H.acoustic_dt || cx.steps < P.startup) ? uu + cc : uu);
        }
        const double dt = std::min(H.cfl * H.dx / spd, T - t);
        if (cx.on_step) cx.on_step(S, t, dt);
        step(S, P, dt, cx);
        t += dt; ++cx.steps;
    }
    if (cx.on_step) cx.on_step(S, t, 0.0);
    return cx.steps;
}

}  // namespace ldo2
#endif
