// Driver for the 1D learned-dissipation-operator prototype.
//   main_ldo1d <test> <N> <method> [key=value ...]
// methods: hllc1 (explicit Godunov-HLLC), host (upstream first-order IMEX), mec (upstream + MEC correction),
//          ldo (this prototype), host2 (upstream second-order IMEX, imex2.hpp), mec2 (host2 + MEC correction),
//          ldo2 (the operator on the second-order host, ldo2_1d.hpp; keys below and learned/SPEC2.md).
// keys: closure=dk|mk  dose=host|lw|lxf|const|ev|net  a=<level>  cev=<c_E>  evmax=<level>  fct=0|1  ce=0|1
//       jacobi=0|1  warm=0|1  p2cap=0|1  picard=<n>  cfl=<C>  T=<t_end>  gtol=  grestart=  gmaxit=  out=<file>
// keys of the learned dose (method ldo; learned/SPEC.md):
//       weights=<file>  dose=net (required): network weights in the text format of learned/netio.py
//                       (8 inputs, 9 with the resolution feature x8, 10 with x8 and the monotonicity feature x9,
//                       12 with x8, x9 and the front features x10, x11; 2 outputs); the network gives the level a
//                       and the dispersion coefficient s2
//       s2=<value>      constant dispersion coefficient of the doses host|lw|lxf|const|ev, clamped per face into
//                       [s2_lo, s2_hi] ([-3, 0.75 (1 - min(nu,1)^2)], or [-2, 0] with picard=2 and p2cap=1);
//                       default 0 (no dispersion term, the results of the operator without the channel bit for bit);
//                       ignored for dose=net
//       map2=0|1        round-2 output mapping of dose=net on the exact joint set (learned/SPEC.md, section 12): level
//                       a = clamp(z0, -1, 1), s2 piecewise linear in z1 with the corner 0.75 (1 - x0^2) at z1 = 0 and the
//                       range [-3, 1.45 (1 - x0^2)], mu on the exact band [mu_min(x0, s2), mu_max(x0, s2)]; default 0;
//                       refused with a dose other than net, with picard=2 and with closure=mk
//       map3=0|1        round-4 output mapping of dose=net (learned/SPEC.md, section 14): map2 with the level linear over
//                       the whole exact band, mu = mu_lo + (a + 1)/2 (mu_top - mu_lo), so that the level acts from the
//                       frontier on also at stagnation; default 0; refused as map2 is, and together with map2
//       map4=0|1        (learned/SPEC.md, section 15) map2 with the level as a floor on the dissipation: mu =
//                       clamp(MU4(a), mu_lo, mu_top), MU4(a) = expm1(3 (a + 1)) / expm1(6); default 0; refused as map2
//                       is, and together with map2 or map3
//       gate8=<x8>      (section 15) dose=net with map2|map3|map4 and a network with x8: the deviation of the outputs
//                       from the corner (a, z1) = (-1, 0) is scaled by min(1, x8 / gate8), so that the dose is S2MAX
//                       where the density profile is resolved (x8 = 0); default 0 (no gate)
//       gate8win=<W>    (section 19) with gate8 > 0: the gate reads the mean of x8 over the faces within W faces of
//                       the face (periodic: face indices modulo N; otherwise the faces of the domain) in place of x8
//                       of the face itself; an integer >= 0, default 0 (the gate above)
//       gate8lo=<x8>    (section 19) with gate8 > 0: a dead zone of the gate, the scale is
//                       clamp((x8 - gate8lo) / (gate8 - gate8lo), 0, 1) (x8: the gate's argument), so that the dose
//                       is S2MAX up to gate8lo (0.2: a wave of 50 cells per wavelength); 0 <= gate8lo < gate8;
//                       default 0 (no dead zone)
//       floornu=0|1     (section 16) dose=net with map4: the floor in units of a face Courant number,
//                       mu = clamp(nuw MU4(a), mu_lo, mu_top), so that the level is a viscosity whatever the time
//                       step; default 0; refused without map4
//       floorw=<W>      (section 16) with floornu=1: nuw of a face is the largest x0 among the faces within W faces of
//                       it (periodic: modulo N; otherwise the faces of the domain), the fastest gas nearby; default
//                       0: among all faces (the step's Courant number, = cfl on a full step); refused without floornu
//       floordu=0|1     (section 16) with floornu=1: the unit of the floor is the velocity range of the window,
//                       nuw = min(1, lam (max u - min u)) over the cells at the faces within floorw faces, in place
//                       of the largest x0: zero where the gas moves as a whole, so that the level cannot act on a
//                       contact; default 0; refused without floornu
//       s2f=<c>         constant control on the exact set for the doses host|lw|lxf|const: s2 = c (1 - x0^2) clamped to
//                       [-3, 1.45 (1 - x0^2)], mu raised to mu_min(x0, s2) where the dose lies below it (dose=lw s2f=0.75 is
//                       S2MAX to round-off per step); refused with dose=net|ev, with s2=, with picard=2 and with closure=mk
//       sdose=0|1       (section 20) the dose of the operator from the first step on: the first `startup` steps keep
//                       the acoustic CFL, but not the host dose; default 0 (host dose in those steps, rounds 1 to 7)
//       s2opt=0|1       (section 20) the one-step control on the exact set for the doses host|lw|lxf|const:
//                       s2 = v1(x0, Rw) (1 - x0^2), mu raised to mu_min(x0, s2); v1 in [3/4, 1) minimises the
//                       leading-order error of one step on a single mode of the resolution Rw (the corner where the
//                       profile is flat, towards the third-order s2 = 1 - x0^2 at the grid scale); default 0; refused
//                       with dose=net|ev, with s2f=, with s2=, with picard=2 and with closure=mk
//       gateopt=0|1     (section 20) dose=net with gate8 > 0: the value under the closed gate is v1 in place of the
//                       corner, s2 / (1 - x0^2) = (1 - g8) v1 + g8 (3/4 + z1) for z1 >= 0 (g8: the gate); default 0;
//                       refused without a gate
//       optwin=<W>      (section 20) with s2opt=1 or gateopt=1: Rw from the sums of the two parts of R4 (section 2)
//                       over the faces within W faces of the face (periodic: face indices modulo N; otherwise the
//                       faces of the domain); an integer >= 0, default 0 (the face's own R4)
//       dump=<file>     per-face records of the last step: N+1 records of 15 doubles (raw native float64, no header),
//                       f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu  (a = s2 = 0 if the last step is a startup step
//                       without sdose=1);
//                       with a 9-input network 16 doubles, x8 appended; with a 10-input one 17, x8 and x9; with
//                       a 12-input one 19, x8..x11
// keys of the golden test (method ldo; learned/golden_test.py), none of them changes a result:
//       startup=<n>     number of startup steps (acoustic CFL and host dose; default 5: the upstream host takes
//                       the acoustic CFL in its first 5 steps; sdose=1 keeps the operator's dose in them)
//       trace=<file>    the state before every step and after the last one (raw native float64, no header):
//                       records of 3 + 4N doubles, steps t dt rho[N] q[N] E[N] p[N] (steps = completed steps;
//                       the last record holds the final state and dt = 0)
// stability domain (method ldo; learned/SPEC.md, section 4):
//       mguard=0|1      Mach guard: limit dt so that every face is inside the validated (local Mach number, nu) domain
//                       of the configuration (ldo1d::nu_limit). Default: 1 with ce=1 (the host fix), 0 otherwise, so
//                       that the upstream path (ce=0) reproduces the upstream host bit for bit. The run prints the
//                       largest face Mach number and the number of faces outside the domain.
//       Refused (exit status 2): ce=1 with picard != 3, picard < 1, dose=net or s2 != 0 with closure=mk, mguard=1 on a
//       configuration without a validated domain, cfl outside (0, 1].
// pressure positivity, round 2 (method ldo; learned/SPEC.md, section 11; the round-2 host is ce=1 jacobi=1 warm=1
// picard=3 pos=1 prelax=1):
//       pos=0|1         pressure floor built into the pressure solve (steep-slope modified internal-energy relation,
//                       semi-smooth Newton) and the final pressure V_mod^{-1}(E - k); no clip, and the method itself
//                       never modifies E (prelax=1 redistributes it, conservatively, within triples of cells). Default 0
//                       (round 1); where no cell is floored the results are the round-1 ones bit for bit.
//       peps=<p_eps>    pressure floor (default 1e-7)        ptheta=<theta>   target floor theta p_eps (default 0.9)
//       pm0=<M0>        baseline steep slope (default 1e6/(gamma-1))      pnewton=<n>   max Newton iterations (default 50)
//       prelax=0|1      floor relaxation (needs pos=1; not in the paper): after the conservative energy update every cell
//                       with negative internal energy E - k is relaxed with its two neighbours toward their mass-weighted
//                       mean velocity, releasing exactly its debt as internal energy (conservative). Default 0; the
//                       round-2 host is ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1.
//       Refused (exit status 2): pos=1 with ce=0 or closure=mk, prelax=1 without pos=1, peps not finite or <= 0,
//       ptheta outside (0, 1), pm0 not finite or <= 1/(gamma-1), pnewton not an integer >= 1, a malformed number.
//       With pos=1 the run prints the line
//         positivity: p_eps=.. theta=.. M0=.. pnewton=.. pos_floored_solve=.. pos_floored_final=.. pos_newton=..
//                     pos_newton_max=.. pos_nonconv=.. pos_min_p=.. pos_margin=.. pos_M_max=.. pos_relax=..
//                     pos_relax_cells=.. pos_relax_energy=..
//       (one line, key=value, doubles in %.17g; the Stats fields of section 11: cells below p_eps after the solves and
//       floored cells of the final pressures, Newton iterations summed and per-solve maximum, non-converged solves,
//       smallest pressure, smallest Theorem 1 margin, largest slope (M and M_f), and the relaxed cells and the kinetic
//       energy the relaxation turned into internal energy). Header slot 15 (p-floor clips) is 0 with pos=1.
// FCT bounds at smooth extrema, round 3 (method ldo; learned/SPEC.md, section 13):
//       fctrelax=<kappa> raise the upper density bound of the Zalesak FCT of a cell by kappa |c| where c < 0 and
//                       the cell or a neighbour is a local maximum of rho^n (lower the lower bound by kappa c where
//                       c > 0 next to a local minimum), c = minmod(d_{i-1}, d_i, d_{i+1}), d_i = rho_{i-1} - 2 rho_i +
//                       rho_{i+1}, and c = 0 where |c| < sigma max(|d_{i-1}|, |d_i|, |d_{i+1}|); the lower bound is
//                       floored at RHO_MIN afterwards. Default 0 (off: every result unchanged).
//       fctratio=<sigma> the curvature ratio of fctrelax (default 0.5, in [0, 1]).
//                       Refused (exit status 2): a negative or non-finite kappa, sigma outside [0, 1], a malformed
//                       number, kappa > 0 with fct=0.
//                       With kappa > 0 the run prints the line
//         fct relaxation: kappa=.. relax_cells=.. relax_excess=..
//       (cells with a relaxed bound, summed over steps; the largest excess of the limited density over the plain
//       bounds, relative to max(1, |upper bound|)). Header slot 16 (FCT bound violation) refers to the relaxed bounds.
// Every key must be one of those listed here (exit status 2 otherwise), and the keys of test rp (rL uL pL rR uR pR x0
// bc) and of test wave (k amp var M u0) are refused on the other tests.
// output file (out=): header of 20 doubles, then rho, u, p (N doubles each). Header: N xlo xhi eps steps |
//   mass momentum energy at t = 0 | at t = T | limited fraction, viol_lo, viol_hi, mean a, p-floor clips,
//   FCT bound violation, below-host fraction, mean s2_eff (weighted by |A_rho|), viol_joint (slots 11-19; ldo only,
//   0 otherwise).
// test "noise": periodic uniform flow at M = 1 (rho = u = 1, p = 1/gamma, eps = 1) with 1e-6 random noise.
// test "wave": entropy wave on [0, 1], periodic, eps = 1: rho = 1 + amp cos(2 pi k x), u = 1, p = 1, T = 1;
//   keys k=<wave number> (default 1) and amp=<amplitude> (default 1e-3). With startup=0 and T = cfl dx the run is
//   one step at nu = cfl (the Fourier test of the dispersion channel in learned/golden_test.py). var=u or var=p puts
//   the wave into u or p instead of rho (default rho); M=<Mach> sets eps = gamma M^2 (local Mach number M of the base
//   state; default eps = 1); u0=<velocity> sets the base velocity (default 1; u0=0: a stationary wave, every face a
//   stagnation point). With these keys the one-step Fourier matrix of (rho, q, E) can be measured
//   (learned/golden_test.py, experiments/verify_prototype.py).
// test "rp": a Riemann problem on [0, 1] (learned/SPEC.md, section 11), eps = 1, cfl 0.4: keys rL uL pL rR uR pR
//   (default Sod: 1 0 1 0.125 0 0.1; rho and p must be > 0), x0=<jump> (default 0.5), T (default 0.2),
//   bc=transmissive|periodic (default transmissive; periodic: the jump at x0 is joined by a second one at x = 0, e.g.
//   rL=rR=1 pL=pR=0.1 uL=2 uR=-2 gives a collision at x0 and an expansion at x = 0 in one periodic box).
// Test set and initial data follow experiments/1d/main1d.cpp of the MEC repository.
#include <cstdio>
#include <cstdlib>
// keys of method ldo2 (learned/SPEC2.md):
//       slope=minmod|flux  minmod: the upstream MUSCL-minmod flux with dose=host (default) or dose=mec, imex1d::run2
//                       without (with) MEC bit for bit under the upstream pressure keys; flux: the flux form with the
//                       channels (m_h, mu_l, s2) of SPEC2 section 2 and dose=const|opt (default)|net
//       m=, mu=, s2=    dose=const: m_h, mu, s2 (defaults 1, 0, 1), mu_l = nu mu (mu: the fraction of the Rusanov
//                       diffusion); mu= is also the mu of dose=opt (default 0)
//       mfac=, optc=    dose=opt: m_h = mfac nu^3/3, s2 = 1 + optc nu^2 (defaults 1, 1); optc is also the centre of
//                       s2 of dose=net
//       box=0|1         clamp the dose of the face into the coupled-safe box of bands/bands_second_order_flux.hpp
//                       (default 1; dose=net needs box=1)
//       weights=<file>  dose=net: a network with 8, 9, 10 or 12 inputs and 3 outputs (SPEC2 section 3)
//       gate8=, gate8win=, gate8lo=   dose=net with x8 (9, 10 or 12 inputs): the resolution gate of SPEC2 section 10,
//                       as with method ldo (the outputs z scaled by the gate; closed: the dose of dose=opt); default 0
//       gate8flat=<kappa>, gate8flatw=<K>   with gate8 > 0: the flatness floor of the gate's x8 (SPEC2 section 10),
//                       (kappa r)^2 added to the denominator of R4, r the range of the density over the cells f-K ..
//                       f+K-1; kappa finite >= 0, default 0 (off); K in [1, 64], default 16 (only with gate8flat > 0)
//       gate8flatmono=0|1   with gate8flat > 0: 1 scales the floor by 1 - ramp(x9), none where the density is
//                       monotone over the x9 window (SPEC2 section 10); default 0
//       fct=0|1         stage-wise FCT on density against the first-order Rusanov flux (flux form; default 1)
//       fctrelax=, fctratio=, relfloor=   FCT bounds at smooth extrema: kappa (default 0.25 with fct=1), sigma
//                       (default 0.5) and the relative floor theta (default 0.5 with kappa > 0) (SPEC2 section 4)
//       pfs=<W>, pfsk=<k>   the positivity fail-safe of SPEC2 section 11 (fct=1): the FCT factor 0 (the first-order
//                       flux) on the faces within W faces of a cell whose stage pressure is at most k p_eps, for every
//                       dose; W in [0, 16], default -1 (off); k > 0, default 10
//       ce=, jacobi=, warm=, picard=, pos=, prelax=, peps=, ptheta=, pm0=, pnewton=   the pressure update of the first
//                       -order operator (learned/SPEC.md, sections 4 and 11); all off: the upstream pressure stage
//       startup=<n>     the first n steps with the acoustic CFL (default 5, as imex1d::run2)
//       dump=<file>     the faces of the last stage of the last step: N+1 records of 6 + n_in doubles (face, nu, m_h,
//                       mu_l, s2, FCT factor, then the network features with dose=net)
//       dumpstate=<file>   the explicit stage state of that stage (the input of its faces): 3N doubles rho[N] q[N]
//                       E[N] (learned/golden2_test.py recomputes the dumped faces from it)
//       trace=<file>    as with method ldo: the state before every step and after the last one, records of 3 + 4N
//                       doubles (steps t dt rho[N] q[N] E[N] p[N]; learned/golden2_test.py)
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>
#include "ldo1d.hpp"
#include "upstream/1d/Godunov-HLLC.hpp"
#include "upstream/1d/imex2.hpp"
#include "ldo2_1d.hpp"

using std::vector;

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <test> <N> <method> [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string test = argv[1];
    const int Nphys = std::atoi(argv[2]);
    const std::string method = argv[3];
    std::map<std::string, std::string> kv;
    for (int k = 4; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (!eq) { std::fprintf(stderr, "bad option %s\n", argv[k]); return 2; }
        kv[std::string(argv[k], eq - argv[k])] = std::string(eq + 1);
    }
    // every key must be known, and a test's own keys are refused on the other tests (learned/SPEC.md, section 11)
    static const std::set<std::string> known = {
        "M", "T", "a", "amp", "bc", "ce", "cev", "cfl", "closure", "dose", "dump", "dumpstate", "evmax", "fct",
        "gmaxit",
        "grestart", "gtol", "jacobi", "k", "mguard", "out", "p2cap", "pL", "pR", "peps", "picard", "pm0", "pnewton",
        "map2", "map3", "map4", "gate8", "gate8lo", "gate8win", "floornu", "floorw", "floordu", "pos", "prelax",
        "gate8flat", "gate8flatw", "gate8flatmono",
        "ptheta", "s2f", "rL", "rR", "s2", "startup", "trace", "u0", "uL", "uR", "var", "warm", "weights", "x0",
        "fctrelax", "fctratio", "sdose", "s2opt", "gateopt", "optwin",
        "slope", "m", "mu", "mfac", "optc", "box", "relfloor", "pfs", "pfsk"};
    for (const auto& kvp : kv)
        if (!known.count(kvp.first)) { std::fprintf(stderr, "unknown key %s\n", kvp.first.c_str()); return 2; }
    // the keys of one operator are refused with the other (a key that would otherwise be ignored)
    static const std::set<std::string> keys_ldo2 = {"slope", "m", "mu", "mfac", "optc", "box", "relfloor",
                                                    "dumpstate", "pfs", "pfsk", "gate8flat", "gate8flatw",
                                                    "gate8flatmono"};
    static const std::set<std::string> keys_ldo1 = {
        "a", "cev", "evmax", "p2cap", "mguard", "map2", "map3", "map4", "floornu", "floorw", "floordu", "s2f", "sdose",
        "s2opt", "gateopt", "optwin"};
    for (const auto& kvp : kv) {
        if (keys_ldo2.count(kvp.first) && method != "ldo2") {
            std::fprintf(stderr, "%s= is a key of method ldo2\n", kvp.first.c_str()); return 2; }
        if (keys_ldo1.count(kvp.first) && method == "ldo2") {
            std::fprintf(stderr, "%s= is a key of method ldo, not of ldo2\n", kvp.first.c_str()); return 2; }
    }
    for (const char* key : {"rL", "uL", "pL", "rR", "uR", "pR", "x0", "bc"})
        if (test != "rp" && kv.count(key)) { std::fprintf(stderr, "%s= is a key of test rp only\n", key); return 2; }
    for (const char* key : {"k", "amp", "var", "M", "u0"})
        if (test != "wave" && kv.count(key)) { std::fprintf(stderr, "%s= is a key of test wave only\n", key); return 2; }
    auto get = [&](const char* key, const std::string& dflt) {
        auto it = kv.find(key); return it == kv.end() ? dflt : it->second; };
    // strict number of a key (test rp, positivity keys): the whole value must parse; false (with a message) otherwise
    auto num = [&](const char* key, double dflt, double& v) {
        auto it = kv.find(key);
        if (it == kv.end()) { v = dflt; return true; }
        char* end = nullptr;
        v = std::strtod(it->second.c_str(), &end);
        if (it->second.empty() || *end != '\0') {
            std::fprintf(stderr, "bad value %s=%s\n", key, it->second.c_str());
            return false;
        }
        return true;
    };

    imex1d::Params H;
    double T = 0.0, xlo = 0.0, xhi = 1.0, cfl = 0.4;
    int N = Nphys;
    vector<double> rho, u, p;
    auto grid = [&](int i) { return xlo + (i + 0.5) * (xhi - xlo) / N; };
    auto riemann = [&](double rL, double uL, double pL, double rR, double uR, double pR, double x0) {
        rho.resize(N); u.resize(N); p.resize(N);
        for (int i = 0; i < N; ++i) {
            const bool L = grid(i) < x0;
            rho[i] = L ? rL : rR; u[i] = L ? uL : uR; p[i] = L ? pL : pR;
        }
    };
    H.eps = 1.0; H.bc = imex1d::BC::transmissive;
    if (test == "sod")              { riemann(1, 0, 1, 0.125, 0, 0.1, 0.5); T = 0.25; }
    else if (test == "lax")         { riemann(0.445, 0.698, 3.528, 0.5, 0, 0.571, 0.5); T = 0.14; }
    else if (test == "toro3")       { riemann(1, 0, 1000, 1, 0, 0.01, 0.5); T = 0.012; }
    else if (test == "toro4")       { riemann(1, 0, 0.01, 1, 0, 100, 0.5); T = 0.035; }
    else if (test == "toro5")       { riemann(5.99924, 19.5975, 460.894, 5.99242, -6.19633, 46.0950, 0.5); T = 0.035; }
    else if (test == "toromod")     { riemann(1, 0.75, 1, 0.125, 0, 0.1, 0.3); T = 0.2; }
    else if (test == "dblrare")     { riemann(1, -2, 0.4, 1, 2, 0.4, 0.5); T = 0.15; }
    else if (test == "rptworare")   { riemann(1, -1, 0.4, 1, 1, 0.4, 0.5); T = 0.15; }
    else if (test == "rptwoshocks") { riemann(1, 2, 0.1, 1, -2, 0.1, 0.5); T = 0.8; }
    else if (test == "rpcontact")   { riemann(1000, 1, 1e5, 0.01, 1, 1e5, 0.25); T = 0.5; }
    else if (test == "rp") {   // Riemann problem with given states (learned/SPEC.md, section 11)
        double rL, uL, pL, rR, uR, pR, x0;
        if (!(num("rL", 1.0, rL) && num("uL", 0.0, uL) && num("pL", 1.0, pL) && num("rR", 0.125, rR)
              && num("uR", 0.0, uR) && num("pR", 0.1, pR) && num("x0", 0.5, x0)))
            return 2;
        if (!(rL > 0.0 && rR > 0.0 && pL > 0.0 && pR > 0.0 && std::isfinite(rL) && std::isfinite(rR) && std::isfinite(pL)
              && std::isfinite(pR) && std::isfinite(uL) && std::isfinite(uR) && std::isfinite(x0))) {
            std::fprintf(stderr, "rp: rho and p must be finite and > 0, u and x0 finite\n");
            return 2;
        }
        const std::string bc = get("bc", "transmissive");
        if (bc == "periodic") H.bc = imex1d::BC::periodic;
        else if (bc != "transmissive") { std::fprintf(stderr, "rp: bc must be transmissive or periodic\n"); return 2; }
        riemann(rL, uL, pL, rR, uR, pR, x0); T = 0.2;
    }
    else if (test == "smooth") {
        xlo = -1; xhi = 1; T = 2.0; H.bc = imex1d::BC::periodic; cfl = 0.95;
        rho.resize(N); u.assign(N, 1.0); p.assign(N, 1.0);
        for (int i = 0; i < N; ++i) { const double s = std::sin(M_PI * grid(i)); rho[i] = 2.0 + s * s * s * s; }
    }
    else if (test.rfind("contact", 0) == 0) {
        double p0 = 1.0;
        if (test == "contact1e3") p0 = 1e3; else if (test == "contact1e5") p0 = 1e5;
        riemann(1, 1, p0, 0.1, 1, p0, 0.5); T = 0.4;
    }
    else if (test == "colliding") {
        const double M = 1.0 / 11.0, u0b = 2.0 * std::sqrt(1.4), PREF = 0.955 * u0b * u0b;
        xlo = -22; xhi = 22; T = 0.378; H.eps = 1.4 * M * M; H.bc = imex1d::BC::periodic;
        rho.resize(N); u.resize(N); p.resize(N);
        for (int i = 0; i < N; ++i) {
            const double x = grid(i), ct = 1.0 - std::cos(2.0 * M_PI * x / 22.0);
            const double sg = (x > 0) - (x < 0);
            rho[i] = 0.955 + 0.5 * M * 2.0 * ct; u[i] = -0.5 * u0b * sg * ct; p[i] = PREF + 0.5 * M * PREF * 2.8 * ct;
        }
    }
    else if (test == "noise") {
        H.bc = imex1d::BC::periodic; T = 60.0; cfl = 0.9;
        rho.resize(N); u.resize(N); p.resize(N);
        std::mt19937 gen(7);
        std::uniform_real_distribution<double> U(-1.0, 1.0);
        for (int i = 0; i < N; ++i) { rho[i] = 1.0 + 1e-6 * U(gen); u[i] = 1.0 + 1e-6 * U(gen); p[i] = 1.0 / 1.4 + 1e-6 * U(gen); }
    }
    else if (test == "wave") {
        H.bc = imex1d::BC::periodic; T = 1.0;
        const double k = std::atof(get("k", "1").c_str()), amp = std::atof(get("amp", "1e-3").c_str());
        const std::string var = get("var", "rho");
        if (var != "rho" && var != "u" && var != "p") { std::fprintf(stderr, "wave: var must be rho, u or p\n"); return 2; }
        if (kv.count("M")) {
            const double Mach = std::atof(kv["M"].c_str());
            if (!(Mach > 0.0)) { std::fprintf(stderr, "wave: M must be > 0\n"); return 2; }
            H.eps = imex1d::GAMMA * Mach * Mach;
        }
        const double u0 = std::atof(get("u0", "1").c_str());
        rho.assign(N, 1.0); u.assign(N, u0); p.assign(N, 1.0);
        vector<double>& w = (var == "rho") ? rho : (var == "u" ? u : p);
        const double base = (var == "u") ? u0 : 1.0;
        for (int i = 0; i < N; ++i) w[i] = base + amp * std::cos(2.0 * M_PI * k * grid(i));
    }
    else if (test == "blast") {
        N = 2 * Nphys; xlo = 0; xhi = 2; T = 0.038; H.bc = imex1d::BC::periodic;
        rho.assign(N, 1.0); u.assign(N, 0.0); p.resize(N);
        for (int i = 0; i < N; ++i) {
            double x = grid(i);
            if (x >= 1.0) x = 2.0 - x;
            p[i] = x < 0.1 ? 1000.0 : (x > 0.9 ? 100.0 : 0.01);
        }
    }
    else { std::fprintf(stderr, "unknown test %s\n", test.c_str()); return 1; }

    if (kv.count("T")) T = std::atof(kv["T"].c_str());
    if (kv.count("cfl")) cfl = std::atof(kv["cfl"].c_str());
    H.dx = (xhi - xlo) / N;
    H.cfl = cfl;
    H.closure = (get("closure", "dk") == "mk") ? imex1d::Closure::mk : imex1d::Closure::dk;
    if (kv.count("picard")) H.picard = std::atoi(kv["picard"].c_str());
    if (kv.count("gtol")) H.gmres_tol = std::atof(kv["gtol"].c_str());
    if (kv.count("grestart")) H.gmres_restart = std::atoi(kv["grestart"].c_str());
    if (kv.count("gmaxit")) H.gmres_maxit = std::atoi(kv["gmaxit"].c_str());

    // conserved totals
    const double dx = H.dx, eps = H.eps;
    auto totals = [&](const vector<double>& r, const vector<double>& q, const vector<double>& E, double out[3]) {
        out[0] = out[1] = out[2] = 0.0;
        for (int i = 0; i < N; ++i) { out[0] += r[i] * dx; out[1] += q[i] * dx; out[2] += E[i] * dx; }
    };
    vector<double> q0(N), E0(N);
    for (int i = 0; i < N; ++i) { q0[i] = rho[i] * u[i]; E0[i] = p[i] / (imex1d::GAMMA - 1.0) + 0.5 * eps * rho[i] * u[i] * u[i]; }
    double tot0[3], tot1[3];
    totals(rho, q0, E0, tot0);

    int steps = 0;
    vector<double> ro(N), uo(N), po(N), qo(N), Eo(N);
    // limited frac, viol_lo, viol_hi, mean a, p clips, fct viol, below-host frac, mean s2_eff, viol_joint
    double diag[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (method == "hllc1") {
        vector<double> r = rho, q = q0, E = E0;
        auto bc = H.bc == imex1d::BC::periodic ? godunov_hllc::BC::periodic : godunov_hllc::BC::transmissive;
        steps = godunov_hllc::run(r, q, E, T, dx, eps, cfl, bc);
        for (int i = 0; i < N; ++i) {
            ro[i] = r[i]; qo[i] = q[i]; Eo[i] = E[i];
            uo[i] = q[i] / std::max(r[i], 1e-12); po[i] = godunov_hllc::pres(r[i], q[i], E[i], eps);
        }
    } else if (method == "host" || method == "mec") {
        H.mec = (method == "mec");
        imex1d::State S = imex1d::init(rho, u, p, eps);
        steps = imex1d::run(S, H, T);
        for (int i = 0; i < N; ++i) {
            ro[i] = S.rho[i]; qo[i] = S.q[i]; Eo[i] = S.E[i];
            uo[i] = S.q[i] / std::max(S.rho[i], 1e-12); po[i] = S.p[i];
        }
    } else if (method == "host2" || method == "mec2") {   // upstream second-order host (imex2.hpp), unchanged
        H.mec = (method == "mec2");
        imex1d::State S = imex1d::init(rho, u, p, eps);
        steps = imex1d::run2(S, H, T);
        for (int i = 0; i < N; ++i) {
            ro[i] = S.rho[i]; qo[i] = S.q[i]; Eo[i] = S.E[i];
            uo[i] = S.q[i] / std::max(S.rho[i], 1e-12); po[i] = S.p[i];
        }
    } else if (method == "ldo2") {   // the operator on the second-order host (ldo2_1d.hpp, learned/SPEC2.md)
        ldo2::Params P; P.base.host = H; P.base.host.mec = false;
        const std::string sl = get("slope", "minmod");
        if (sl == "minmod") P.slope = ldo2::Slope::minmod;
        else if (sl == "flux") P.slope = ldo2::Slope::flux;
        else { std::fprintf(stderr, "unknown slope %s (minmod|flux)\n", sl.c_str()); return 2; }
        const bool flux = P.slope == ldo2::Slope::flux;
        const std::string d = get("dose", flux ? "opt" : "host");
        if (d == "host") P.dose = ldo2::Dose::host;
        else if (d == "mec") P.dose = ldo2::Dose::mec;
        else if (d == "const") P.dose = ldo2::Dose::constant;
        else if (d == "opt") P.dose = ldo2::Dose::opt;
        else if (d == "net") P.dose = ldo2::Dose::net;
        else { std::fprintf(stderr, "unknown dose %s (host|mec|const|opt|net)\n", d.c_str()); return 2; }
        auto flag = [&](const char* key, bool dflt, bool& v) {
            const std::string s = get(key, dflt ? "1" : "0");
            if (s != "0" && s != "1") { std::fprintf(stderr, "bad value %s=%s (0|1)\n", key, s.c_str()); return false; }
            v = (s == "1");
            return true;
        };
        if (!(flag("box", true, P.box) && flag("fct", flux, P.fct) && flag("ce", false, P.base.cons_energy)
              && flag("jacobi", false, P.base.jacobi) && flag("warm", false, P.base.warm)
              && flag("pos", false, P.base.positivity) && flag("prelax", false, P.base.pos_relax)))
            return 2;
        double startup = P.startup, pnewton = P.base.pos_newton;
        if (!(num("m", P.m_const, P.m_const) && num("mu", P.mu_const, P.mu_const) && num("s2", P.s2_const, P.s2_const)
              && num("mfac", P.m_fac, P.m_fac) && num("optc", P.opt_c, P.opt_c)
              && num("fctrelax", P.fct ? 0.25 : 0.0, P.fct_relax)
              && num("fctratio", P.fct_relax_ratio, P.fct_relax_ratio)
              && num("relfloor", P.fct_relax > 0.0 ? 0.5 : 0.0, P.fct_relax_floor)
              && num("startup", startup, startup)
              && num("peps", P.base.p_eps, P.base.p_eps) && num("ptheta", P.base.pos_theta, P.base.pos_theta)
              && num("pm0", P.base.pos_M0, P.base.pos_M0) && num("pnewton", pnewton, pnewton)))
            return 2;
        if (!(startup >= 0.0 && startup <= 1e9 && startup == std::floor(startup))) {
            std::fprintf(stderr, "ldo2: startup must be an integer >= 0\n"); return 2; }
        if (!(pnewton >= 1.0 && pnewton <= 1e9 && pnewton == std::floor(pnewton))) {
            std::fprintf(stderr, "ldo2: pnewton must be an integer >= 1\n"); return 2; }
        P.startup = (int)startup;
        P.base.pos_newton = (int)pnewton;
        if (!(num("gate8", 0.0, P.gate8) && num("gate8lo", 0.0, P.gate8lo))) return 2;   // SPEC2 section 10
        if (kv.count("gate8win")) {
            double w = 0.0;
            if (!num("gate8win", 0.0, w)) return 2;
            if (!(w >= 0.0 && w <= 1e6 && w == std::floor(w))) {
                std::fprintf(stderr, "ldo2: gate8win must be an integer >= 0\n"); return 2; }
            P.gate8win = (int)w;
        }
        if (!num("gate8flat", 0.0, P.gate8flat)) return 2;   // SPEC2 section 10 (the flatness floor)
        if (kv.count("gate8flatw")) {
            double w = 0.0;
            if (!num("gate8flatw", 0.0, w)) return 2;
            if (!(w >= 1.0 && w <= 1e6 && w == std::floor(w))) {
                std::fprintf(stderr, "ldo2: gate8flatw must be an integer >= 1\n"); return 2; }
            P.gate8flatw = (int)w;
        }
        if (kv.count("gate8flatmono")) {
            double w = 0.0;
            if (!num("gate8flatmono", 0.0, w)) return 2;
            if (!(w == 0.0 || w == 1.0)) { std::fprintf(stderr, "ldo2: gate8flatmono must be 0 or 1\n"); return 2; }
            P.gate8flatmono = (int)w;
        }
        if (kv.count("pfs")) {   // SPEC2 section 11
            double w = 0.0;
            if (!num("pfs", -1.0, w)) return 2;
            if (!(w >= -1.0 && w <= 1e6 && w == std::floor(w))) {
                std::fprintf(stderr, "ldo2: pfs must be an integer >= -1\n"); return 2; }
            P.pfs = (int)w;
        }
        if (!num("pfsk", P.pfsk, P.pfsk)) return 2;
        ldo1d::Net net;
        if (P.dose == ldo2::Dose::net) {
            if (!kv.count("weights")) { std::fprintf(stderr, "dose=net needs weights=<file>\n"); return 2; }
            try {
                net.load(kv["weights"]);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "%s\n", e.what());
                return 1;
            }
            P.net = &net;
        } else if (kv.count("weights")) {
            std::fprintf(stderr, "weights= is a key of dose=net\n"); return 2;
        }
        try {
            ldo2::check_config(P);
            if (!(P.base.host.cfl > 0.0 && P.base.host.cfl <= 1.0))
                throw std::invalid_argument("ldo2: cfl must be in (0, 1]");
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
        imex1d::State S = imex1d::init(rho, u, p, eps);
        ldo2::Ctx cx;
        cx.want_dump = kv.count("dump") > 0 || kv.count("dumpstate") > 0;
        FILE* ftr = nullptr;
        bool trace_ok = true;
        if (kv.count("trace")) {
            ftr = std::fopen(kv["trace"].c_str(), "wb");
            if (!ftr) { std::fprintf(stderr, "cannot open %s\n", kv["trace"].c_str()); return 1; }
            cx.on_step = [&](const imex1d::State& St, double t, double dt) {
                const double head[3] = {double(cx.steps), t, dt};
                trace_ok = trace_ok && std::fwrite(head, sizeof(double), 3, ftr) == 3;
                for (const vector<double>* v : {&St.rho, &St.q, &St.E, &St.p})
                    trace_ok = trace_ok && std::fwrite(v->data(), sizeof(double), N, ftr) == (size_t)N;
            };
        }
        steps = ldo2::run(S, P, T, cx);
        if (ftr && (std::fclose(ftr) != 0 || !trace_ok)) {
            std::fprintf(stderr, "cannot write %s\n", kv["trace"].c_str());
            return 1;
        }
        for (int i = 0; i < N; ++i) {
            ro[i] = S.rho[i]; qo[i] = S.q[i]; Eo[i] = S.E[i];
            uo[i] = S.q[i] / std::max(S.rho[i], 1e-12); po[i] = S.p[i];
        }
        // header diagnostics: limited fraction, mean m_h, p-floor clips, FCT violation, mean s2 (the others 0)
        const double nfc = cx.st.faces ? double(cx.st.faces) : 1.0;
        diag[0] = cx.st.limited / nfc; diag[3] = cx.st.sum_m / nfc; diag[4] = double(cx.c1.st.clip_p);
        diag[5] = cx.st.fct_viol; diag[7] = cx.st.sum_s2 / nfc;
        std::printf("ldo2: mean m_h=%.4f mu_l=%.4f s2=%.4f alpha=%.4f, limited %.4f, min alpha %.3f, fct_viol %.1e, "
                    "clamped %.4f, invalid %ld, max nu %.3f, rho clamps %ld, relaxed cells %ld\n",
                    cx.st.sum_m / nfc, cx.st.sum_mu / nfc, cx.st.sum_s2 / nfc, cx.st.sum_alpha / nfc,
                    cx.st.limited / nfc, cx.st.min_alpha, cx.st.fct_viol, cx.st.clamped / nfc, cx.st.invalid,
                    cx.st.max_nu, cx.st.rho_clamp, cx.st.relax_cells);
        if (P.gate8 > 0.0)
            std::printf("gate: mean g8=%.4f, closed %.4f\n", cx.st.sum_g8 / nfc, cx.st.gate_closed / nfc);
        if (P.pfs >= 0)
            std::printf("pfs: cells %ld, faces %ld\n", cx.st.pfs_cells, cx.st.pfs_faces);
        if (cx.c1.st.solves)
            std::printf("pressure solves: %ld, capped %ld, worst relative residual %.1e, p-floor clips %ld\n",
                        cx.c1.st.solves, cx.c1.st.capped, cx.c1.st.max_relres, cx.c1.st.clip_p);
        if (P.base.positivity)
            std::printf("positivity: pos_floored_solve=%ld pos_floored_final=%ld pos_nonconv=%ld pos_min_p=%.17g "
                        "pos_M_max=%.17g pos_relax_cells=%ld\n", cx.c1.st.pos_floored_solve,
                        cx.c1.st.pos_floored_final, cx.c1.st.pos_nonconv, cx.c1.st.pos_min_p, cx.c1.st.pos_M_max,
                        cx.c1.st.pos_relax_cells);
        for (const char* key : {"dump", "dumpstate"}) {
            if (!kv.count(key)) continue;
            const std::string& fn = kv[key];
            const vector<double>& v = std::strcmp(key, "dump") == 0 ? cx.dump : cx.dump_state;
            FILE* fd = std::fopen(fn.c_str(), "wb");
            if (!fd) { std::fprintf(stderr, "cannot open %s\n", fn.c_str()); return 1; }
            if (v.empty()) std::fprintf(stderr, "warning: no step was taken, %s is empty\n", fn.c_str());
            const size_t n = v.size();
            const bool ok = n == 0 || std::fwrite(v.data(), sizeof(double), n, fd) == n;
            if (std::fclose(fd) != 0 || !ok) { std::fprintf(stderr, "cannot write %s\n", fn.c_str()); return 1; }
            if (std::strcmp(key, "dump") == 0)
                std::printf("dump: %s, %zu records of %d fields\n", fn.c_str(), n / (size_t)cx.dump_fields,
                            cx.dump_fields);
        }
    } else if (method == "ldo") {
        ldo1d::Params P; P.host = H; P.host.mec = false;
        const std::string d = get("dose", "host");
        if (d == "host") P.dose = ldo1d::Dose::host;
        else if (d == "lw") P.dose = ldo1d::Dose::lw;
        else if (d == "lxf") P.dose = ldo1d::Dose::lxf;
        else if (d == "const") P.dose = ldo1d::Dose::constant;
        else if (d == "ev") P.dose = ldo1d::Dose::ev;
        else if (d == "net") P.dose = ldo1d::Dose::net;
        else { std::fprintf(stderr, "unknown dose %s\n", d.c_str()); return 1; }
        P.a_const = std::atof(get("a", "0").c_str());
        P.c_ev = std::atof(get("cev", "1").c_str());
        P.ev_amax = std::atof(get("evmax", "0").c_str());
        P.fct = get("fct", "1") != "0";
        P.cons_energy = get("ce", "0") != "0";
        P.jacobi = get("jacobi", "0") != "0";
        P.warm = get("warm", "0") != "0";
        P.picard2_cap = get("p2cap", "1") != "0";
        if (kv.count("startup")) P.startup = std::atoi(kv["startup"].c_str());
        ldo1d::Net net;
        if (P.dose == ldo1d::Dose::net) {
            if (!kv.count("weights")) { std::fprintf(stderr, "dose=net needs weights=<file>\n"); return 2; }
            try {
                net.load(kv["weights"]);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "%s\n", e.what());
                return 1;
            }
            if (!ldo1d::valid_inputs(net.n_in) || net.n_out != 2) {
                std::fprintf(stderr, "%s: the network must have 8, 9, 10 or 12 inputs and 2 outputs (has %d and %d)\n",
                             kv["weights"].c_str(), net.n_in, net.n_out);
                return 1;
            }
            P.net = &net;
        }
        if (kv.count("s2")) {
            const std::string& v = kv["s2"];
            char* end = nullptr;
            const double s2 = std::strtod(v.c_str(), &end);
            if (v.empty() || *end != '\0' || !std::isfinite(s2)) {
                std::fprintf(stderr, "bad value s2=%s\n", v.c_str());
                return 2;
            }
            if (P.dose == ldo1d::Dose::net) std::fprintf(stderr, "warning: s2= is ignored for dose=net\n");
            else P.s2_const = s2;
        }
        if (kv.count("mguard")) P.mach_guard = get("mguard", "0") != "0" ? 1 : 0;
        // round-2 output mapping (learned/SPEC.md, section 12)
        P.map2 = get("map2", "0") != "0";
        P.map3 = get("map3", "0") != "0";   // round 4 (section 14)
        P.map4 = get("map4", "0") != "0";   // round 4 (section 15)
        if (kv.count("gate8") && !num("gate8", 0.0, P.gate8)) return 2;
        if (kv.count("gate8lo") && !num("gate8lo", 0.0, P.gate8lo)) return 2;   // round 7 (section 19)
        if (kv.count("gate8win")) {                                              // round 7 (section 19)
            double w = 0.0;
            if (!num("gate8win", 0.0, w)) return 2;
            if (!(w >= 0.0 && w <= 1e6 && w == std::floor(w))) {
                std::fprintf(stderr, "ldo1d: gate8win must be an integer >= 0\n"); return 2; }
            P.gate8win = (int)w;
        }
        P.floornu = get("floornu", "0") != "0";   // round 4 (section 16)
        if (kv.count("floorw")) {
            double w = 0.0;
            if (!num("floorw", 0.0, w)) return 2;
            if (!(w >= 0.0 && w <= 1e6 && w == std::floor(w))) {
                std::fprintf(stderr, "ldo1d: floorw must be an integer >= 0\n"); return 2; }
            P.floorw = (int)w;
        }
        P.floordu = get("floordu", "0") != "0";   // round 4 (section 16)
        if (kv.count("s2f")) {   // NaN is Params' "off" value, so check_config cannot refuse s2f=nan: refused here
            if (!num("s2f", 0.0, P.s2_frontier)) return 2;
            if (std::isnan(P.s2_frontier)) { std::fprintf(stderr, "ldo1d: s2f must be finite\n"); return 2; }
        }
        // round 8 (section 20): the dose from the first step, and the one-step control
        P.startup_dose = get("sdose", "0") != "0";
        P.s2opt = get("s2opt", "0") != "0";
        P.gate_opt = get("gateopt", "0") != "0";
        if (kv.count("optwin")) {
            double w = 0.0;
            if (!num("optwin", 0.0, w)) return 2;
            if (!(w >= 0.0 && w <= 1e6 && w == std::floor(w))) {
                std::fprintf(stderr, "ldo1d: optwin must be an integer >= 0\n"); return 2; }
            P.opt_win = (int)w;
        }
        // pressure positivity (learned/SPEC.md, section 11)
        P.positivity = get("pos", "0") != "0";
        P.pos_relax = get("prelax", "0") != "0";
        double pnewton = P.pos_newton;
        if (!(num("peps", P.p_eps, P.p_eps) && num("ptheta", P.pos_theta, P.pos_theta) && num("pm0", P.pos_M0, P.pos_M0)
              && num("pnewton", pnewton, pnewton)))
            return 2;
        if (!(pnewton >= 1.0 && pnewton <= 1e9 && pnewton == std::floor(pnewton))) {
            std::fprintf(stderr, "ldo1d: pos_newton must be an integer >= 1\n");
            return 2;
        }
        P.pos_newton = (int)pnewton;
        // FCT bounds at smooth extrema (learned/SPEC.md, section 13)
        if (!(num("fctrelax", P.fct_relax, P.fct_relax) && num("fctratio", P.fct_relax_ratio, P.fct_relax_ratio)))
            return 2;
        try {   // refused configurations (learned/SPEC.md, sections 4, 8, 11, 12 and 13)
            ldo1d::check_config(P);
            if (!(P.host.cfl > 0.0 && P.host.cfl <= 1.0))
                throw std::invalid_argument("ldo1d: cfl must be in (0, 1] (the band [nu^2, 1] is empty for nu > 1)");
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
        imex1d::State S = imex1d::init(rho, u, p, eps);
        ldo1d::Ctx cx;
        cx.want_dump = kv.count("dump") > 0;
        FILE* ftr = nullptr;
        bool trace_ok = true;
        if (kv.count("trace")) {
            ftr = std::fopen(kv["trace"].c_str(), "wb");
            if (!ftr) { std::fprintf(stderr, "cannot open %s\n", kv["trace"].c_str()); return 1; }
            cx.on_step = [&](const imex1d::State& St, double t, double dt) {
                const double head[3] = {double(cx.steps), t, dt};
                trace_ok = trace_ok && std::fwrite(head, sizeof(double), 3, ftr) == 3;
                for (const vector<double>* v : {&St.rho, &St.q, &St.E, &St.p})
                    trace_ok = trace_ok && std::fwrite(v->data(), sizeof(double), N, ftr) == (size_t)N;
            };
        }
        steps = ldo1d::run(S, P, T, cx);
        if (ftr && (std::fclose(ftr) != 0 || !trace_ok)) {
            std::fprintf(stderr, "cannot write %s\n", kv["trace"].c_str());
            return 1;
        }
        for (int i = 0; i < N; ++i) {
            ro[i] = S.rho[i]; qo[i] = S.q[i]; Eo[i] = S.E[i];
            uo[i] = S.q[i] / std::max(S.rho[i], 1e-12); po[i] = S.p[i];
        }
        diag[0] = cx.st.below_host ? double(cx.st.limited) / cx.st.below_host : 0.0;
        diag[1] = cx.st.viol_lo; diag[2] = cx.st.viol_hi;
        diag[3] = cx.st.faces ? cx.st.sum_a / cx.st.faces : 0.0;
        diag[4] = double(cx.st.clip_p);
        diag[5] = cx.st.fct_viol;
        diag[6] = cx.st.faces ? double(cx.st.below_host) / cx.st.faces : 0.0;
        diag[7] = cx.st.sum_absA > 0.0 ? cx.st.sum_s2w / cx.st.sum_absA : 0.0;
        diag[8] = cx.st.viol_joint;
        if (cx.st.solves)
            std::printf("pressure solves: %ld, capped %ld, worst relative residual %.1e, p-floor clips %ld\n",
                        cx.st.solves, cx.st.capped, cx.st.max_relres, cx.st.clip_p);
        if (ldo1d::stability_domain(P).ok)
            std::printf("stability domain: Mach guard %s, max face Mach number %.4g, faces outside %ld, max nu excess "
                        "%.1e, guarded steps %ld\n", ldo1d::guard_on(P) ? "on" : "off", cx.st.max_mach,
                        cx.st.dom_faces, cx.st.dom_excess, cx.st.guard_steps);
        else
            std::printf("stability domain: not validated for this configuration (Mach guard off), max face Mach number "
                        "%.4g\n", cx.st.max_mach);
        if (P.positivity)
            std::printf("positivity: p_eps=%.17g theta=%.17g M0=%.17g pnewton=%d pos_floored_solve=%ld "
                        "pos_floored_final=%ld pos_newton=%ld pos_newton_max=%ld pos_nonconv=%ld pos_min_p=%.17g "
                        "pos_margin=%.17g pos_M_max=%.17g pos_relax=%d pos_relax_cells=%ld pos_relax_energy=%.17g\n",
                        P.p_eps, P.pos_theta, P.pos_M0, P.pos_newton,
                        cx.st.pos_floored_solve, cx.st.pos_floored_final, cx.st.pos_newton, cx.st.pos_newton_max,
                        cx.st.pos_nonconv, cx.st.pos_min_p, cx.st.pos_margin, cx.st.pos_M_max, P.pos_relax ? 1 : 0,
                        cx.st.pos_relax_cells, cx.st.pos_relax_energy);
        if (P.fct_relax > 0.0)
            std::printf("fct relaxation: kappa=%.17g relax_cells=%ld relax_excess=%.17g\n", P.fct_relax,
                        cx.st.relax_cells, cx.st.relax_excess);
        if (cx.want_dump) {
            const std::string& fn = kv["dump"];
            FILE* fd = std::fopen(fn.c_str(), "wb");
            if (!fd) { std::fprintf(stderr, "cannot open %s\n", fn.c_str()); return 1; }
            if (cx.dump.empty()) std::fprintf(stderr, "warning: no step was taken, %s is empty\n", fn.c_str());
            const size_t n = cx.dump.size();
            const bool ok = n == 0 || std::fwrite(cx.dump.data(), sizeof(double), n, fd) == n;
            if (std::fclose(fd) != 0 || !ok) { std::fprintf(stderr, "cannot write %s\n", fn.c_str()); return 1; }
        }
    } else { std::fprintf(stderr, "unknown method %s\n", method.c_str()); return 1; }
    totals(ro, qo, Eo, tot1);

    const std::string out = get("out", "ldo1d_" + test + "_" + method + "_N" + std::to_string(Nphys) + ".bin");
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", out.c_str()); return 1; }
    // header (20 doubles): N xlo xhi eps steps | mass mom energy at t=0 | at t=T |
    //   limited-fraction viol_lo viol_hi mean_a p_clips fct_viol below_host_fraction mean_s2_eff viol_joint
    const double hdr[20] = {(double)N, xlo, xhi, eps, (double)steps, tot0[0], tot0[1], tot0[2],
                            tot1[0], tot1[1], tot1[2], diag[0], diag[1], diag[2], diag[3], diag[4],
                            diag[5], diag[6], diag[7], diag[8]};
    std::fwrite(hdr, sizeof(double), 20, f);
    std::fwrite(ro.data(), sizeof(double), N, f);
    std::fwrite(uo.data(), sizeof(double), N, f);
    std::fwrite(po.data(), sizeof(double), N, f);
    std::fclose(f);
    std::printf("%s N=%d %s: steps=%d limited=%.3f viol_lo=%.2e viol_hi=%.2e mean_a=%+.3f mean_s2=%+.3f "
                "viol_joint=%.2e dE/E=%+.2e -> %s\n",
                test.c_str(), Nphys, method.c_str(), steps, diag[0], diag[1], diag[2], diag[3], diag[7], diag[8],
                (tot1[2] - tot0[2]) / tot0[2], out.c_str());
    return 0;
}
