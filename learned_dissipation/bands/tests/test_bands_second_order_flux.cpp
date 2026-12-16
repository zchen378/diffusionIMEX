// Test of bands_second_order_flux.hpp (the box of the flux-form operator on the second-order host, learned/SPEC2.md)
// against the Python tables (learned_dissipation/bands/tables/second_order_flux_*.json).
//
// Build and run from the repository root:
//   g++ -std=c++17 -O2 -Wall -Wextra learned_dissipation/bands/tests/test_bands_second_order_flux.cpp -o /tmp/test_b2f
//   /tmp/test_b2f learned_dissipation/bands
//
// Checks
//   1. every tabulated node (nu and box) equals the Python value bit for bit, and nu_max the Python value;
//   2. box(nu) equals the Python reference lookup (tables/second_order_flux_lookup_checks.json);
//   3. the construction rule at every node: m_lo >= 1.05 x the coupled edge stored in the table (round-up to 6
//      significant digits), m_lo >= nu^3/3 (the long-wave limit, learned/SPEC2.md section 2), m_hi and mu_hi equal to
//      those of the coupled box of bands_second_order.hpp (SSP2(3,3,2));
//   4. independent brute force in C++ of the EXPLICIT part: random nu and random points of the interpolated box
//      (corners and interior) with s2 in {1, 2} or uniform in [1, 2] satisfy max_phi |P(z(phi))| <= 1 + 1e-12 for centred
//      slopes (the coupled step is checked by flux_box_second_order.py).
#include "../bands_second_order_flux.hpp"
#include "../bands_second_order.hpp"

#include <cctype>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------ minimal JSON reader
struct J {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    double num = 0.0;
    bool b = false;
    std::string s;
    std::vector<J> a;
    std::map<std::string, J> o;
    const J& operator[](const std::string& key) const {
        auto it = o.find(key);
        if (it == o.end()) { std::fprintf(stderr, "missing key %s\n", key.c_str()); std::exit(2); }
        return it->second;
    }
    const J& operator[](size_t i) const { return a.at(i); }
};

struct Parser {
    const std::string& t;
    size_t p = 0;
    explicit Parser(const std::string& text) : t(text) {}
    void ws() { while (p < t.size() && std::isspace(static_cast<unsigned char>(t[p]))) ++p; }
    bool lit(const char* w) {
        const size_t n = std::char_traits<char>::length(w);
        if (t.compare(p, n, w) == 0) { p += n; return true; }
        return false;
    }
    J value() {
        ws();
        J v;
        if (p >= t.size()) { std::fprintf(stderr, "unexpected end of JSON\n"); std::exit(2); }
        const char c = t[p];
        if (c == '{') {
            v.k = J::Obj; ++p; ws();
            if (t[p] == '}') { ++p; return v; }
            for (;;) {
                ws(); J key = value(); ws();
                if (t[p] != ':') { std::fprintf(stderr, "bad JSON object\n"); std::exit(2); }
                ++p; v.o[key.s] = value(); ws();
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == '}') { ++p; return v; }
                std::fprintf(stderr, "bad JSON object\n"); std::exit(2);
            }
        }
        if (c == '[') {
            v.k = J::Arr; ++p; ws();
            if (t[p] == ']') { ++p; return v; }
            for (;;) {
                v.a.push_back(value()); ws();
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == ']') { ++p; return v; }
                std::fprintf(stderr, "bad JSON array\n"); std::exit(2);
            }
        }
        if (c == '"') {
            v.k = J::Str; ++p;
            while (t[p] != '"') {
                if (t[p] == '\\') { ++p; v.s += (t[p] == 'n' ? '\n' : t[p]); ++p; continue; }
                v.s += t[p++];
            }
            ++p; return v;
        }
        if (lit("true")) { v.k = J::Bool; v.b = true; return v; }
        if (lit("false")) { v.k = J::Bool; v.b = false; return v; }
        if (lit("null")) { v.k = J::Null; return v; }
        if (lit("NaN")) { v.k = J::Num; v.num = std::nan(""); return v; }
        if (lit("Infinity")) { v.k = J::Num; v.num = HUGE_VAL; return v; }
        if (lit("-Infinity")) { v.k = J::Num; v.num = -HUGE_VAL; return v; }
        const char* begin = t.c_str() + p;
        char* end = nullptr;
        v.k = J::Num; v.num = std::strtod(begin, &end);
        if (end == begin) { std::fprintf(stderr, "bad JSON token near %zu\n", p); std::exit(2); }
        p += static_cast<size_t>(end - begin);
        return v;
    }
};

J load(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::stringstream ss; ss << f.rdbuf();
    const std::string text = ss.str();
    Parser P(text);
    return P.value();
}

// ------------------------------------------------------------------------------------ explicit stability (independent)
using cd = std::complex<double>;
double max_abs_G(double nu, double mh, double ml, double s2, const std::vector<double>& phis) {
    double w = 0.0;
    for (double ph : phis) {   // SSP2(3,3,2), centred slopes (bands/SECOND_ORDER.md, section 1)
        const double S = std::sin(0.5 * ph) * std::sin(0.5 * ph), s = std::sin(ph);
        const cd z(-2.0 * nu * mh * S * S - 2.0 * ml * S, -nu * s * (1.0 + S) + nu / 3.0 * s2 * s * S);
        w = std::fmax(w, std::abs(1.0 + z + 0.5 * z * z + z * z * z / 12.0));
    }
    return w;
}

const double kPi = 3.14159265358979323846;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("  FAIL: %s\n", what); }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace ldo::bands2f;
    const std::string dir = argc > 1 ? argv[1] : "learned_dissipation/bands";
    const J tb = load(dir + "/tables/second_order_flux_box.json");
    const J lk = load(dir + "/tables/second_order_flux_lookup_checks.json");
    const J& nd = tb["nodes"];

    // 1. node values, nu_max; 3. construction rule
    const size_t n = nd["nu"].a.size();
    check(static_cast<int>(n) == detail::N_NODES, "node count");
    int rule_bad = 0;
    for (size_t k = 0; k < n; ++k) {
        check(detail::NU[k] == nd["nu"][k].num, "node nu (bitwise)");
        const Box b = node_box(static_cast<int>(k));
        const bool v = nd["valid"][k].b;
        check(b.valid == v, "node validity");
        if (!v) continue;
        check(b.m_lo == nd["m_lo"][k].num && b.m_hi == nd["m_hi"][k].num && b.mu_hi == nd["mu_hi"][k].num,
              "node value (bitwise)");
        const double nu = detail::NU[k], edge = nd["edge"][k].num;
        const ldo::bands2::Box c = ldo::bands2::node_box(ldo::bands2::Integrator::SSP332, ldo::bands2::Model::Coupled,
                                                         static_cast<int>(k));
        const bool ok = b.m_lo >= 1.05 * edge * (1.0 - 1e-12) && b.m_lo >= nu * nu * nu / 3.0
                        && c.valid && b.m_hi == c.m_hi && b.mu_hi == c.mu_hi && b.m_lo < b.m_hi;
        if (!ok) {
            ++rule_bad;
            std::printf("    rule violated at nu = %.2f: m_lo %.17g edge %.17g m_hi %.17g (coupled %.17g) mu_hi %.17g "
                        "(coupled %.17g)\n", nu, b.m_lo, edge, b.m_hi, c.m_hi, b.mu_hi, c.mu_hi);
        }
    }
    check(std::fabs(nu_max() - nd["nu_max"].num) < 1e-12, "nu_max");
    check(rule_bad == 0, "construction rule");
    std::printf("1/3. %zu node values and nu_max = %.2f compared with the Python table; construction rule violated at %d "
                "nodes\n", n, nu_max(), rule_bad);

    // 2. lookups
    int nl = 0, nbad = 0;
    for (const J& c : lk["checks"].a) {
        const Box b = box(c["nu"].num);
        bool ok = (b.valid == c["valid"].b);
        if (ok && b.valid) ok = b.m_lo == c["m_lo"].num && b.m_hi == c["m_hi"].num && b.mu_hi == c["mu_hi"].num;
        if (!ok) {
            ++nbad;
            if (nbad < 10) std::printf("    lookup mismatch nu=%.17g: C++ (%d %.17g %.17g %.17g)\n", c["nu"].num, b.valid,
                                       b.m_lo, b.m_hi, b.mu_hi);
        }
        ++nl;
    }
    check(nbad == 0, "lookups equal to the Python reference");
    std::printf("2.   %d lookups compared with the Python reference: %d mismatches\n", nl, nbad);

    // 4. brute force of the explicit part
    std::vector<double> phis;
    for (int i = 0; i < 200; ++i) phis.push_back(1e-6 * std::pow(0.05 / 1e-6, i / 199.0));
    for (int i = 1; i < 3000; ++i) phis.push_back(0.05 + (kPi - 0.1) * i / 3000.0);
    for (int i = 0; i < 200; ++i) phis.push_back(kPi - 1e-6 * std::pow(0.05 / 1e-6, i / 199.0));
    phis.push_back(kPi);
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    double worst = -1.0;
    int ns = 0;
    for (int trial = 0; trial < 1500; ++trial) {
        const double nu = nu_max() * U(rng);
        const Box b = box(nu);
        if (!b.valid) continue;
        const double pts[5][2] = {{b.m_lo, 0.0}, {b.m_hi, 0.0}, {b.m_lo, b.mu_hi}, {b.m_hi, b.mu_hi},
                                  {b.m_lo + (b.m_hi - b.m_lo) * U(rng), b.mu_hi * U(rng)}};
        const double s2 = trial % 3 == 0 ? S2_LO : (trial % 3 == 1 ? S2_HI : S2_LO + (S2_HI - S2_LO) * U(rng));
        for (const auto& pt : pts) {
            worst = std::fmax(worst, max_abs_G(nu, pt[0], pt[1], s2, phis) - 1.0);
            ++ns;
        }
    }
    check(worst <= 1e-12, "explicit part of the flux box stable (C++ brute force)");
    std::printf("4.   %d points of the interpolated box (s2 in [1, 2], centred slopes): max max|G| - 1 = %+.3e\n", ns,
                worst);
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
