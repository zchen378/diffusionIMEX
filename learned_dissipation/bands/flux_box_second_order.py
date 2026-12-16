"""Coupled-safe box of the FLUX-FORM operator on the second-order host (SSP2(3,3,2)) for the dispersion range
s2 in [1, 2] (learned/SPEC2.md).

The flux form F = 1/2 (g_i + g_{i+1}) - (1/4 - s2/12) B2(g) - 1/2 smax m_h J - 1/2 (dx/dt) mu_l (q_{i+1} - q_i) is, for
f = a q, the centred-slope MUSCL flux with the corrections of SECOND_ORDER.md, so its linear stability is the
centred-slope case of coupled_second_order.py. The box of bands_second_order.hpp (Model::Coupled) was verified for
s2 in [0, 1]; the flux-form operator uses s2 in [1, 2] (s2 = 1: fourth-order central flux; s2 = 1 + nu^2: the
one-step-optimal value). In that range the lower edge of m_h is lower (dispersion enlarges the explicit region,
SECOND_ORDER.md section 0 item 3), so this script tabulates, per node nu_k = k/100:

  m_lo  = (1 + MARGIN_C) times the coupled lower edge of m_h at mu_l = 0, the largest over s2 in S2_GRID (bisection
          between nu^3/6 and the Model::Coupled m_lo; rounded up to 6 significant figures);
  m_hi, mu_hi = those of Model::Coupled at the node (unchanged);

verifies each node box on dense boundary points (corners, edge thirds, centre) for s2 in S2_GRID, all M in
coupled_second_order.MS (1e-6..1), centred slopes, shrinking it as coupled_second_order does if a point fails.

Between the nodes the box is interpolated LINEARLY (lookup_lerp): on [nu_k, nu_k+1], with w = (nu - nu_k) / (nu_k+1 -
nu_k), each of m_lo, m_hi, mu_hi is v_k + w (v_k+1 - v_k). The bounds are then continuous in nu, and so is the dose of
the operator (the opt dose m_h = m_lo(nu) in particular); the conservative rule of bands_second_order.hpp (larger lower
bound, smaller upper bounds of the two nodes) is piecewise constant, and its jumps at the nodes made the operator
discontinuous in nu (a round-off change of nu moved m_h by up to the step between two nodes; on Sod, N = 200, a 1-ulp
change of cfl changed the final state by 9e-4 with that rule and by 1.3e-14 with box=0). The linear interpolant is
not conservative by construction, so the script verifies the interpolated box on dense boundary points at w in
INTERVAL_W of every interval (shrinking the two nodes of a failing interval) and runs a random brute force (random nu,
corner or interior point of the interpolated box, random M log-uniform in [1e-6, 1], random s2 in [1, 2], LAPACK
eigenvalues on the fine phi grid).

Writes tables/second_order_flux_box.json, bands_second_order_flux.hpp and the lookup test vectors
tables/second_order_flux_lookup_checks.json (used by tests/test_bands_second_order_flux.cpp and learned/twin2.py).
Run from the repository root (about 40 min on 4 cores):  python learned_dissipation/bands/flux_box_second_order.py
    --reuse-nodes   take the node boxes from tables/second_order_flux_box.json (skip their computation) and redo the
                    interval checks, the random brute force, the stagnation check and the outputs
"""
import json
import os
import sys
from math import ceil, floor, log10
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coupled_second_order as CO  # noqa: E402

TAB = os.path.join(HERE, 'tables')
INTEG = 'ssp332'
S2_LO, S2_HI = 1.0, 2.0
S2_GRID = (1.0, 1.25, 1.5, 1.75, 2.0)
SLOPES = ('c',)
INTERVAL_W = (0.125, 0.25, 0.5, 0.75, 0.875)   # interior points of every interval where the interpolated box is checked


def say(*a):
    print(*a, flush=True)


def rup(x, sig=6):
    if x <= 0:
        return 0.0
    e = int(floor(log10(x))) - sig + 1
    return float(ceil(x / 10.0 ** e - 1e-9) * 10.0 ** e)


def rdn(x, sig=6):
    if x <= 0:
        return 0.0
    e = int(floor(log10(x))) - sig + 1
    return float(floor(x / 10.0 ** e + 1e-9) * 10.0 ** e)


def _worst(nu, m, mu, s2_list=S2_GRID, early=True, Ms=CO.MS):
    return CO.worst(INTEG, nu if nu > 0 else 1e-4, m, mu, s2_list=s2_list, slopes=SLOPES, Ms=Ms, early=early)


def _stable(nu, m, mu):
    return _worst(nu, m, mu)[0] <= CO.TOL


def _check(nu, bx):
    """failing dense boundary points of the box at nu (empty: verified)."""
    bad = []
    for name, m, mu in CO._box_points(bx, dense=True):
        w = _worst(nu, m, mu, early=False)
        if w[0] > CO.TOL:
            bad.append((name, m, mu, w[0], w[1]))
    return bad


def _node_job(args):
    k, nu, cb = args
    if cb is None:
        return k, dict(valid=False, reason='coupled box invalid at this node')
    if nu == 0.0:
        edge, m_lo = 0.0, cb['m_lo']            # m_h has no effect at nu = 0
    else:
        lo, hi = nu ** 3 / 6.0, cb['m_lo']
        if not _stable(nu, hi, 0.0):              # the s2 in [0, 1] edge does not hold for s2 in [1, 2]: search upwards
            lo, hi = hi, cb['m_hi']
            if not _stable(nu, hi, 0.0):
                return k, dict(valid=False, reason='no coupled-stable m_h at mu_l = 0 for s2 in [1, 2]')
        if _stable(nu, lo, 0.0):
            edge = lo
        else:
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if _stable(nu, mid, 0.0):
                    hi = mid
                else:
                    lo = mid
            edge = hi
        m_lo = rup((1.0 + CO.MARGIN_C) * edge)
    bx = dict(m_lo=m_lo, m_hi=cb['m_hi'], mu_hi=cb['mu_hi'])
    for attempt in range(4):
        bad = _check(nu, bx)
        if not bad:
            return k, dict(valid=True, edge=float(edge), attempts=attempt, **bx)
        names = set(p[0] for p in bad)
        if names & {'lower-left', 'left', 'bottom', 'lower-right', 'centre'}:
            bx['m_lo'] = rup(min(bx['m_lo'] * 1.05, 0.5 * (bx['m_lo'] + bx['m_hi'])))
        if names & {'upper-right', 'upper-left', 'top', 'right', 'centre'}:
            bx['mu_hi'] = rdn(0.95 * bx['mu_hi'])
            bx['m_hi'] = rdn(bx['m_lo'] + 0.95 * (bx['m_hi'] - bx['m_lo']))
    return k, dict(valid=False, reason='verification failed after shrinking')


def _interval_job(args):
    k, nu, bx = args
    return k, nu, _check(nu, bx)


def lookup_lerp(nodes, nu):
    """The box at nu (None if invalid): the bracket of coupled_second_order.lookup (left node = largest node <= nu;
    an exact node whose right neighbour is invalid takes the left interval), then linear interpolation of m_lo, m_hi,
    mu_hi between the two nodes, v_k + w (v_k+1 - v_k) with w = (nu - nu_k) / (nu_k+1 - nu_k) (the expression of
    bands2f::box, evaluated in the same order)."""
    nus = nodes['nu']
    n = len(nus)
    if not (0.0 <= nu <= nus[-1]):
        return None
    k = min(max(int(np.floor(nu / CO.DNU + 1e-12)), 0), n - 2)
    while k > 0 and nu < nus[k]:
        k -= 1
    while k < n - 2 and nu >= nus[k + 1]:
        k += 1
    if k > 0 and nu == nus[k] and not nodes['valid'][k + 1]:
        k -= 1
    if not (nodes['valid'][k] and nodes['valid'][k + 1]):
        return None
    w = (nu - nus[k]) / (nus[k + 1] - nus[k])
    bx = {key: nodes[key][k] + w * (nodes[key][k + 1] - nodes[key][k]) for key in ('m_lo', 'm_hi', 'mu_hi')}
    if not (bx['m_lo'] < bx['m_hi'] and bx['mu_hi'] > 0.0):
        return None
    return bx


def _random_job(args):
    seed, n, nodes = args
    rng = np.random.default_rng(seed)
    worst_v, worst_arg, cnt = -np.inf, None, 0
    for _ in range(n):
        nu = rng.uniform(0.0, nodes['nu_max'])
        bx = lookup_lerp(nodes, nu)
        if bx is None:
            continue
        c = rng.integers(0, 5)
        m = [bx['m_lo'], bx['m_hi'], bx['m_lo'], bx['m_hi'], rng.uniform(bx['m_lo'], bx['m_hi'])][c]
        mu = [0.0, 0.0, bx['mu_hi'], bx['mu_hi'], rng.uniform(0.0, bx['mu_hi'])][c]
        M = 10 ** rng.uniform(-6, 0)
        s2 = float(rng.choice([S2_LO, S2_HI, rng.uniform(S2_LO, S2_HI)]))
        v = CO.excess(CO.PH_FINE, max(nu, 1e-4), M, m, mu, s2, 'c', INTEG, lapack=True).max()
        cnt += 1
        if v > worst_v:
            worst_v, worst_arg = float(v), (float(nu), float(m), float(mu), float(M), s2)
    return worst_v, worst_arg, cnt


def _stag_job(args):
    nu, m, mu = args
    return CO.worst(INTEG, nu, m, mu, s2_list=(S2_LO, S2_HI), slopes=SLOPES, Ms=CO.MS_STAG, early=False)


def lookup_checks(nodes, n=400):
    rng = np.random.default_rng(78)
    nus = np.concatenate([rng.uniform(0, 1, n), np.round(np.arange(0, 101) * CO.DNU, 10),
                          [1e-9, 0.005, 0.999, 1.0, 1.0000001, -0.1]])
    out = []
    for nu in nus:
        bx = lookup_lerp(nodes, float(nu)) if nu >= 0 else None
        out.append(dict(nu=float(nu), valid=bx is not None, m_lo=bx['m_lo'] if bx else 0.0,
                        m_hi=bx['m_hi'] if bx else 0.0, mu_hi=bx['mu_hi'] if bx else 0.0))
    return out


def write_header(nodes, path):
    def arr(name, vals, fmt='%.17g'):
        body = ', '.join((fmt % v) if np.isfinite(v) else '0.0' for v in vals)
        return f"inline constexpr double {name}[N_NODES] = {{{body}}};\n"

    def barr(name, vals):
        return f"inline constexpr bool {name}[N_NODES] = {{{', '.join('true' if v else 'false' for v in vals)}}};\n"
    n = len(nodes['nu'])
    s = ["// bands_second_order_flux.hpp -- GENERATED by learned_dissipation/bands/flux_box_second_order.py; do not edit.\n",
         "// Coupled-safe box of the FLUX-FORM operator on the second-order host, IMEX SSP2(3,3,2) (learned/SPEC2.md):\n",
         "//   F = 1/2 (g_i + g_{i+1}) - (1/4 - s2/12) B2(g) - 1/2 smax m_h J - 1/2 (dx/dt) mu_l (q_{i+1} - q_i),\n",
         "// for the dispersion range s2 in [S2_LO, S2_HI] = [1, 2]. m_lo is (1 + 5%) times the coupled lower edge of m_h\n",
         "// at mu_l = 0 (largest over s2 in {1, 1.25, 1.5, 1.75, 2}); m_hi and mu_hi are those of bands_second_order.hpp\n",
         "// (Model::Coupled). Verified numerically for the linearised coupled IMEX step (implicit pressure stages, Picard\n",
         "// converged), local Mach number M in [1e-6, 1], centred slopes (the flux form), s2 on the grid above: node boxes\n",
         "// on dense boundary points, the interpolated box on dense boundary points at w = 1/8, 1/4, 1/2, 3/4, 7/8 of\n",
         "// every interval, a random brute force with s2 uniform in [1, 2]. Interpolation: LINEAR between the nodes\n",
         "// (continuous in nu, so that the dose of the operator is): on [nu_k, nu_k+1], v = v_k + w (v_k+1 - v_k) with\n",
         "// w = (nu - nu_k) / (nu_k+1 - nu_k) for each of m_lo, m_hi, mu_hi.\n",
         "// valid == false outside the tabulated CFL range [0, nu_max].\n",
         "#ifndef LDO_BANDS_SECOND_ORDER_FLUX_HPP\n#define LDO_BANDS_SECOND_ORDER_FLUX_HPP\n\n#include <cmath>\n\n",
         "namespace ldo {\nnamespace bands2f {\n\n",
         "inline constexpr double S2_LO = 1.0, S2_HI = 2.0;   // dispersion range of the box\n\n",
         "struct Box {\n    double m_lo = 1.0, m_hi = 1.0, mu_hi = 0.0;\n    bool valid = false;\n};\n\n",
         "namespace detail {\n",
         f"inline constexpr int N_NODES = {n};\ninline constexpr double DNU = {CO.DNU!r};\n",
         arr("NU", nodes['nu']), arr("MLO", nodes['m_lo']), arr("MHI", nodes['m_hi']), arr("MUHI", nodes['mu_hi']),
         barr("VALID", nodes['valid']),
         "}  // namespace detail\n",
         """
// Node value (exact tabulated box at nu = NU[k] = k/100).
inline Box node_box(int k) {
    Box b;
    if (k < 0 || k >= detail::N_NODES || !detail::VALID[k]) return b;
    b.m_lo = detail::MLO[k]; b.m_hi = detail::MHI[k]; b.mu_hi = detail::MUHI[k]; b.valid = true;
    return b;
}

// Linear interpolation in nu (nu = |u| dt/dx >= 0) between the two nodes of the bracket (verified, see above).
inline Box box(double nu) {
    Box b;
    if (!(nu >= 0.0) || nu > detail::NU[detail::N_NODES - 1]) return b;
    int k = static_cast<int>(std::floor(nu / detail::DNU + 1e-12));
    if (k < 0) k = 0;
    if (k > detail::N_NODES - 2) k = detail::N_NODES - 2;
    while (k > 0 && nu < detail::NU[k]) --k;
    while (k < detail::N_NODES - 2 && nu >= detail::NU[k + 1]) ++k;   // bracket: left node = largest node <= nu
    if (k > 0 && nu == detail::NU[k] && !detail::VALID[k + 1]) --k;  // exact node, invalid right neighbour
    if (!detail::VALID[k] || !detail::VALID[k + 1]) return b;
    const double w = (nu - detail::NU[k]) / (detail::NU[k + 1] - detail::NU[k]);
    b.m_lo = detail::MLO[k] + w * (detail::MLO[k + 1] - detail::MLO[k]);
    b.m_hi = detail::MHI[k] + w * (detail::MHI[k + 1] - detail::MHI[k]);
    b.mu_hi = detail::MUHI[k] + w * (detail::MUHI[k + 1] - detail::MUHI[k]);
    b.valid = b.m_lo < b.m_hi && b.mu_hi > 0.0;
    return b;
}

// Largest tabulated nu up to which the box is valid without gaps (contiguous from nu = 0).
inline double nu_max() {
    int k = 0;
    while (k + 1 < detail::N_NODES && detail::VALID[k + 1]) ++k;
    return detail::NU[k];
}

}  // namespace bands2f
}  // namespace ldo

#endif  // LDO_BANDS_SECOND_ORDER_FLUX_HPP
"""]
    with open(path, 'w') as f:
        f.write(''.join(s))


def main():
    reuse = '--reuse-nodes' in sys.argv[1:]
    tab = json.load(open(os.path.join(TAB, 'second_order_box_coupled.json')))
    cn = tab['nodes'][INTEG]
    jobs = [(k, float(nu), (dict(m_lo=cn['m_lo'][k], m_hi=cn['m_hi'][k], mu_hi=cn['mu_hi'][k]) if cn['valid'][k]
                            else None)) for k, nu in enumerate(cn['nu'])]
    say(f"=== flux-form box, s2 in [{S2_LO}, {S2_HI}] (grid {S2_GRID}), centred slopes, {len(CO.MS)} M in [1e-6, 1],"
        f" margin {100 * CO.MARGIN_C:.0f}% ===")
    with Pool(4) as pool:
        if reuse:
            old = json.load(open(os.path.join(TAB, 'second_order_flux_box.json')))['nodes']
            nodes = {key: list(old[key]) for key in ('nu', 'm_lo', 'm_hi', 'mu_hi', 'valid', 'edge', 'note')}
            if nodes['nu'] != [float(j[1]) for j in jobs]:
                raise RuntimeError("--reuse-nodes: the node grid of second_order_flux_box.json differs")
            say(f"  nodes: {sum(nodes['valid'])} of {len(nodes['nu'])} valid (reused from second_order_flux_box.json)")
        else:
            res = dict(pool.map(_node_job, jobs, chunksize=1))
            nodes = dict(nu=[], m_lo=[], m_hi=[], mu_hi=[], valid=[], edge=[], note=[])
            for k, nu, _ in jobs:
                r = res[k]
                v = bool(r.get('valid'))
                nodes['nu'].append(nu)
                for key in ('m_lo', 'm_hi', 'mu_hi'):
                    nodes[key].append(r[key] if v else float('nan'))
                nodes['valid'].append(v)
                nodes['edge'].append(r.get('edge', float('nan')))
                nodes['note'].append('' if v else r.get('reason', ''))
            say(f"  nodes: {sum(nodes['valid'])} of {len(nodes['nu'])} valid; shrunk at "
                f"{[jobs[k][1] for k in res if res[k].get('attempts', 0)]}")
        shrunk = []
        for rnd in range(4):
            ints = []
            for k in range(len(nodes['nu']) - 1):
                if not (nodes['valid'][k] and nodes['valid'][k + 1]):
                    continue
                for w in INTERVAL_W:
                    nu = nodes['nu'][k] + w * (nodes['nu'][k + 1] - nodes['nu'][k])
                    bx = lookup_lerp(nodes, nu)
                    if bx is not None:
                        ints.append((k, nu, bx))
            bads = list(pool.map(_interval_job, ints, chunksize=4))
            failed = sorted(set(k for k, nu, b in bads if b))
            say(f"  interval check round {rnd}: {len(ints)} interpolated boxes (w in {INTERVAL_W}) on "
                f"{len(set(k for k, _, _ in ints))} intervals, {len(failed)} intervals failing"
                + (f": {[(round(nu, 4), b[0][0], b[0][3]) for k, nu, b in bads if b][:6]}" if failed else ""))
            if not failed:
                break
            shrunk += failed
            for k in failed:
                for kk in (k, k + 1):
                    nodes['m_lo'][kk] = rup(nodes['m_lo'][kk] * 1.05)
                    nodes['m_hi'][kk] = rdn(nodes['m_lo'][kk] + 0.95 * (nodes['m_hi'][kk] - nodes['m_lo'][kk]))
                    nodes['mu_hi'][kk] = rdn(0.95 * nodes['mu_hi'][kk])
                    if not nodes['m_lo'][kk] < nodes['m_hi'][kk]:
                        nodes['valid'][kk] = False
                    elif _check(nodes['nu'][kk], dict(m_lo=nodes['m_lo'][kk], m_hi=nodes['m_hi'][kk],
                                                      mu_hi=nodes['mu_hi'][kk])):
                        nodes['valid'][kk] = False
        else:
            raise RuntimeError("interval checks still failing after 4 rounds")
        nodes['note'] = [n if not (k in shrunk or k - 1 in shrunk) else (n + ' shrunk for the interpolation').strip()
                         for k, n in enumerate(nodes['note'])]
        k = 0
        while k + 1 < len(nodes['nu']) and nodes['valid'][k + 1]:
            k += 1
        nodes['nu_max'] = nodes['nu'][k]
        say(f"  valid (contiguous from 0) up to nu = {nodes['nu_max']:.2f}")
        out = list(pool.map(_random_job, [(2000 + 17 * i, 250, nodes) for i in range(16)]))
        wv = max(o[0] for o in out)
        rnd_res = dict(samples=sum(o[2] for o in out), max_excess=wv, at=max(out, key=lambda o: o[0])[1])
        say(f"  random brute force: {rnd_res['samples']} samples, max |lambda|^2 - 1 = {wv:+.2e} "
            f"({'PASS' if wv <= CO.TOL else 'FAIL'}) at (nu, m_h, mu_l, M, s2) = {rnd_res['at']}")
        sj = []
        for nu in (1e-4, 1e-3, 5e-3):
            bx = lookup_lerp(nodes, nu)
            for m, mu in ((bx['m_lo'], bx['mu_hi']), (bx['m_hi'], bx['mu_hi']), (bx['m_lo'], 0.5 * bx['mu_hi'])):
                sj.append((nu, m, mu))
        st = list(pool.map(_stag_job, sj))
        w = max(st, key=lambda r: r[0])
        stag = dict(max_excess=w[0], at=w[1])
        say(f"  stagnation (nu in {{1e-4, 1e-3, 5e-3}}, M in [1e-10, 1], s2 in {{1, 2}}): max |lambda|^2 - 1 = "
            f"{w[0]:+.2e} ({'stable' if w[0] <= CO.TOL else 'UNSTABLE'}) at (M, slope, s2, phi) = {w[1]}")
    say("     nu    m_lo         edge/(nu^3/3)  m_lo/(nu^3/3)  m_hi       mu_hi   | coupled m_lo (s2 in [0, 1])")
    for i, nu in enumerate(nodes['nu']):
        if abs(nu * 10 - round(nu * 10)) < 1e-9 or nu in (0.01, 0.05, 0.95, 0.99):
            lw = nu ** 3 / 3 if nu > 0 else float('nan')
            say(f"    {nu:4.2f}  {nodes['m_lo'][i]:<11.6g}  {nodes['edge'][i] / lw:<13.4f}  {nodes['m_lo'][i] / lw:<13.4f}"
                f"  {nodes['m_hi'][i]:<9.6g}  {nodes['mu_hi'][i]:<7.6g} | {cn['m_lo'][i]:<10.6g} {nodes['note'][i]}")
    meta = dict(model="linearised coupled IMEX step, SSP2(3,3,2), centred slopes (flux form)", integrator=INTEG,
                s2_range=[S2_LO, S2_HI], s2_grid=list(S2_GRID), M_grid=[float(m) for m in CO.MS],
                phi_grid_points=len(CO.PH), phi_fine_points=len(CO.PH_FINE), tolerance=CO.TOL, margin=CO.MARGIN_C,
                rule="m_lo = (1 + margin) x coupled lower edge of m_h at mu_l = 0 (largest over the s2 grid); "
                     "m_hi, mu_hi from tables/second_order_box_coupled.json",
                interpolation="linear between the nodes: v_k + w (v_k+1 - v_k), w = (nu - nu_k) / (nu_k+1 - nu_k)",
                interval_check_w=list(INTERVAL_W))
    with open(os.path.join(TAB, 'second_order_flux_box.json'), 'w') as f:
        json.dump(dict(meta=meta, nodes=nodes, random_check=rnd_res, stagnation=stag), f, indent=1)
    with open(os.path.join(TAB, 'second_order_flux_lookup_checks.json'), 'w') as f:
        json.dump(dict(note="Python reference of the linearly interpolated lookup (lookup_lerp)",
                       checks=lookup_checks(nodes)), f, indent=0)
    write_header(nodes, os.path.join(HERE, 'bands_second_order_flux.hpp'))
    say("wrote tables/second_order_flux_box.json, tables/second_order_flux_lookup_checks.json, "
        "bands_second_order_flux.hpp")


if __name__ == "__main__":
    main()
