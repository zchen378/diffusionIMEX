"""Differentiable JAX twin of the operator on the second-order host (learned/SPEC2.md).

A float64 re-implementation of `host1d/ldo2_1d.hpp` (flux form, doses const|opt|net inside the box of
`bands/bands_second_order_flux.hpp`, stage-wise FCT on density with relaxed bounds and the relative floor, IMEX
SSP2(3,3,2) stages, the time loop of `ldo2::run`) for the pressure update of the first-order operator with the
conservative energy update (ce=1, picard=3; with or without pressure positivity and the floor relaxation).  The
pressure update, the features, the network and the gradient tools are those of `twin.py` (learned/SPEC.md); this
module adds only what differs on the second-order host.

API (all arrays float64)

    state, setup = twin.init_test(name, N, ...)          the test setups of main_ldo1d (unchanged)
    opts = Opts2(dose="opt")                             mirrors ldo2::Params for slope=flux (defaults: the base
                                                         configuration of SPEC2: fct=1 fctrelax=0.25 fctratio=0.5
                                                         relfloor=0.5 pfs=2, ce=1 picard=3 pos=1 prelax=1)
    state, steps, info = run(state, setup, opts, params=None, diag=False)
        the C++ time loop (a jitted step per call, Python loop); info: t and the Stats of ldo2 (faces, limited,
        clamped, invalid, sums of m_h, mu_l, s2, alpha, fct_viol, min_alpha, max_nu, rho_clamp, relax_cells,
        pfs_cells, pfs_faces) and with
        diag=True 'dump': the (N+1, 6 + n_feat) records of the last stage of the last step (SPEC2 section 6)
    state = step(state, dt, consts, grid, opts, params=None, steps=0)      one ldo2::step (traceable)
    state, t, k = rollout(params, state0, consts, grid, opts, n_steps, remat=True, tbptt=None)
        training rollout as twin.rollout: lax.scan, steps with t >= T - 1e-13 masked, dt under stop_gradient,
        jax.checkpoint per step, truncated backpropagation; make_rollout() caches the jitted version (batched=True:
        vmap over (state0, consts)).

Network dose (SPEC2 section 3): z = mlp(x) with 3 outputs; m_h = clamp(m_lo + z0, m_lo, m_hi), mu_l = clamp(nu z1,
0, mu_hi) (z1: the fraction of the Rusanov diffusion), s2 = clamp(1 + opt_c nu^2 + z2, 1, 2), (1, 0, 1) where the
box is invalid.  Opts2.clamp_grad = 'pass' gives
the three clamps the straight-through-inside derivative of twin.clamp_pass (training only; forward identical).
A network whose last layer is zero with output biases (-0.5, -0.5, 0) is the opt dose (with mu_const = 0).
Resolution gate (SPEC2 section 10; Opts2.gate8, gate8win, gate8lo; gate_scale): the outputs z are scaled by a gate
from x8 (or its window mean), z = 0 where it is closed, so that the dose there is the opt dose; no derivative through
the gate.  run()'s info also has sum_g8 and gate_closed.  With Opts2.gate8flat > 0 the gate reads gate_resolution
(x8 with the flatness floor) in place of the network's input x8; with Opts2.gate8flatmono = 1 the floor of a face is
gate_flat_kappa (none where the density is monotone over the x9 window).
Positivity fail-safe (SPEC2 section 11; Opts2.pfs, pfsk; pfs_faces): with the FCT, alpha = 0 (the first-order flux) on
the faces within pfs faces of a cell whose stage pressure pres() is at most pfsk p_eps, for every dose.

Agreement with the C++: the same operations in the same order (op by op without FMA contraction bitwise; under jit
XLA may contract a*b+c into an FMA, 1-ulp differences), the pressure solves exact where the C++ uses GMRES to its
tolerance (gtol=1e-14 in the golden test); see twin.py for the consequences over whole runs (FCT-active runs agree
only to the C++'s own sensitivity).
"""
import dataclasses
import functools
import json
import math
import os
import warnings
from typing import Any

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

import twin as T1  # noqa: E402
from twin import (State, Consts, Grid, Setup, GAMMA, GM1, RHO_MIN, P_MIN, SMALL, T_TOL,  # noqa: E402,F401
                  init_test, primitives, totals, load_cpp_output, clamp_pass, mlp,
                  features, pres, pres_state, global_norm, clip_by_global_norm, stack_states, stack_consts, reached)

RK_S = 3
RK_AE = ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0))                 # imex2.hpp, explicit tableau
RK_AI = ((0.25, 0.0, 0.0), (0.0, 0.25, 0.0), (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))   # implicit tableau
N_OUT = 3
KDUMP = 6            # dump record: f, nu, m_h, mu_l, s2, alpha, then the features
S2_LO, S2_HI = 1.0, 2.0
DOSES = ("const", "opt", "net")
PFS_MAX = 16         # ldo2::kPfsMax, the largest window of the positivity fail-safe
GATE_FLAT_MAX = 64   # ldo2::kGateFlatMax, the largest half-width gate8flatw of the flatness floor's range

# ------------------------------------------------------------------------------------------------------------
# the box (bands/bands_second_order_flux.hpp; tables/second_order_flux_box.json)
# ------------------------------------------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "..", "bands", "tables", "second_order_flux_box.json")) as _f:
    _NODES = json.load(_f)["nodes"]
_NU = np.asarray(_NODES["nu"], dtype=np.float64)
_VALID = np.asarray(_NODES["valid"], dtype=bool)
_MLO = np.where(_VALID, np.nan_to_num(np.asarray(_NODES["m_lo"], dtype=np.float64)), 0.0)
_MHI = np.where(_VALID, np.nan_to_num(np.asarray(_NODES["m_hi"], dtype=np.float64)), 0.0)
_MUHI = np.where(_VALID, np.nan_to_num(np.asarray(_NODES["mu_hi"], dtype=np.float64)), 0.0)
DNU = 0.01
NU_MAX = float(_NODES["nu_max"])


def box_lookup(nu):
    """ldo::bands2f::box per face: (m_lo, m_hi, mu_hi, valid), the linear interpolation between the two nodes of the
    bracket (nu = k/100), v_k + w (v_k+1 - v_k) with w = (nu - nu_k) / (nu_k+1 - nu_k), in the C++ order of
    operations; valid false outside [0, nu_max]."""
    n = _NU.size
    NU, MLO, MHI, MUHI, VALID = (jnp.asarray(a) for a in (_NU, _MLO, _MHI, _MUHI, _VALID))
    nu_s = jnp.where(jnp.isfinite(nu), nu, -1.0)
    k = jnp.clip(jnp.floor(nu_s / DNU + 1e-12), 0, n - 2).astype(jnp.int32)
    for _ in range(2):   # the bracket loops of the C++ (at most one move each in practice)
        k = jnp.where((k > 0) & (nu_s < NU[k]), k - 1, k)
    for _ in range(2):
        k = jnp.where((k < n - 2) & (nu_s >= NU[jnp.minimum(k + 1, n - 1)]), k + 1, k)
    k = jnp.where((k > 0) & (nu_s == NU[k]) & ~VALID[jnp.minimum(k + 1, n - 1)], k - 1, k)
    w = (nu_s - NU[k]) / (NU[k + 1] - NU[k])
    m_lo = MLO[k] + w * (MLO[k + 1] - MLO[k])
    m_hi = MHI[k] + w * (MHI[k + 1] - MHI[k])
    mu_hi = MUHI[k] + w * (MUHI[k + 1] - MUHI[k])
    valid = (nu_s >= 0.0) & (nu_s <= NU[-1]) & VALID[k] & VALID[k + 1] & (m_lo < m_hi) & (mu_hi > 0.0)
    return m_lo, m_hi, mu_hi, valid


# ------------------------------------------------------------------------------------------------------------
# options
# ------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Opts2:
    """Mirror of ldo2::Params for slope=flux (SPEC2), with the pressure keys of the first-order operator."""
    dose: str = "opt"             # const | opt | net
    m_const: float = 1.0          # dose=const: m_h, mu (mu_l = nu mu), s2
    mu_const: float = 0.0         # also the mu of dose=opt
    s2_const: float = 1.0
    m_fac: float = 1.0            # dose=opt: m_h = m_fac nu^3/3
    opt_c: float = 1.0            # dose=opt: s2 = 1 + opt_c nu^2; dose=net: the centre of s2
    box: bool = True
    gate8: float = 0.0            # dose=net with x8 (SPEC2 section 10): the outputs scaled by min(1, x8g / gate8)
    gate8win: int = 0             # with gate8 > 0: x8g is the mean of x8 over the faces within gate8win faces
    gate8lo: float = 0.0          # with gate8 > 0: the dead zone, clamp((x8g - gate8lo) / (gate8 - gate8lo), 0, 1)
    gate8flat: float = 0.0        # with gate8 > 0: the flatness floor kappa of the gate's x8 (SPEC2 section 10)
    gate8flatw: int = 16          # with gate8flat > 0: the range is over the cells f-gate8flatw .. f+gate8flatw-1
    gate8flatmono: int = 0        # with gate8flat > 0: 1 scales the floor by 1 - ramp(x9) (gate_flat_kappa)
    fct: bool = True
    fct_relax: float = 0.25       # kappa
    fct_relax_ratio: float = 0.5  # sigma
    fct_relax_floor: float = 0.5  # theta (SPEC2 section 4)
    pfs: int = 2                  # the positivity fail-safe's window (SPEC2 section 11; -1: off)
    pfsk: float = 10.0            # with pfs >= 0: its threshold in units of p_eps
    startup: int = 5
    acoustic_dt: bool = False
    # pressure update (twin.Opts fields; ce=1, picard=3 always)
    positivity: bool = True
    pos_relax: bool = True
    p_eps: float = 1e-7
    pos_theta: float = 0.9
    pos_M0: float = 1e6 / GM1
    pos_newton: int = 50
    solver: str = "auto"
    defect: bool = True
    # gradients (forward values identical in every mode; see twin.Opts)
    fct_grad: str = "reg"
    fct_grad_delta: float = 1e-6
    feat_grad: str = "exact"
    clamp_grad: str = "exact"     # exact | pass (twin.clamp_pass on the three clamps of the network dose)

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Refuse what ldo2::check_config refuses for slope=flux with ce=1 picard=3."""
        if self.dose not in DOSES:
            raise ValueError(f"dose {self.dose!r}: one of {DOSES}")
        if self.dose == "net" and not self.box:
            raise ValueError("the network dose is always inside the box (box=True)")
        if not (math.isfinite(float(self.gate8)) and float(self.gate8) >= 0.0):
            raise ValueError(f"gate8 must be finite and >= 0 (got {self.gate8!r})")
        if float(self.gate8) > 0.0 and self.dose != "net":
            raise ValueError("gate8 scales the outputs of dose=net (a network with x8: 9, 10 or 12 inputs)")
        if isinstance(self.gate8win, bool) or not isinstance(self.gate8win, int) or self.gate8win < 0:
            raise ValueError(f"gate8win must be an integer >= 0 (got {self.gate8win!r})")
        if self.gate8win > 0 and not float(self.gate8) > 0.0:
            raise ValueError("gate8win is the window of the gate (gate8 > 0)")
        if not (math.isfinite(float(self.gate8lo)) and float(self.gate8lo) >= 0.0):
            raise ValueError(f"gate8lo must be finite and >= 0 (got {self.gate8lo!r})")
        if float(self.gate8lo) > 0.0 and not (float(self.gate8) > 0.0 and float(self.gate8lo) < float(self.gate8)):
            raise ValueError("gate8lo is the dead zone of the gate: 0 <= gate8lo < gate8 (gate8 > 0)")
        if not (math.isfinite(float(self.gate8flat)) and float(self.gate8flat) >= 0.0):
            raise ValueError(f"gate8flat must be finite and >= 0 (got {self.gate8flat!r})")
        if float(self.gate8flat) > 0.0 and not float(self.gate8) > 0.0:
            raise ValueError("gate8flat is the flatness floor of the gate (gate8 > 0)")
        if (isinstance(self.gate8flatw, bool) or not isinstance(self.gate8flatw, int)
                or not 1 <= self.gate8flatw <= GATE_FLAT_MAX):
            raise ValueError(f"gate8flatw must be in [1, {GATE_FLAT_MAX}] (got {self.gate8flatw!r})")
        if self.gate8flatw != 16 and not float(self.gate8flat) > 0.0:
            raise ValueError("gate8flatw is the range window of gate8flat (gate8flat > 0)")
        if isinstance(self.gate8flatmono, bool) or self.gate8flatmono not in (0, 1):
            raise ValueError(f"gate8flatmono must be 0 or 1 (got {self.gate8flatmono!r})")
        if self.gate8flatmono == 1 and not float(self.gate8flat) > 0.0:
            raise ValueError("gate8flatmono scales the flatness floor (gate8flat > 0)")
        if not (self.fct_relax >= 0.0 and math.isfinite(self.fct_relax)):
            raise ValueError("fct_relax must be finite and >= 0")
        if self.fct_relax > 0.0 and not self.fct:
            raise ValueError("fct_relax relaxes the FCT bounds; it needs fct=True")
        if not (0.0 <= self.fct_relax_ratio <= 1.0):
            raise ValueError("fct_relax_ratio must be in [0, 1]")
        if not (0.0 <= self.fct_relax_floor <= 1.0):
            raise ValueError("fct_relax_floor must be in [0, 1]")
        if self.fct_relax_floor > 0.0 and self.fct_relax == 0.0:
            raise ValueError("fct_relax_floor bounds the relaxation; it needs fct_relax > 0")
        if isinstance(self.pfs, bool) or not isinstance(self.pfs, int) or not -1 <= self.pfs <= PFS_MAX:
            raise ValueError(f"pfs must be -1 (off) or a window in [0, {PFS_MAX}] (got {self.pfs!r})")
        if self.pfs >= 0 and not self.fct:
            raise ValueError("pfs sets FCT factors; it needs fct=True")
        if not (math.isfinite(float(self.pfsk)) and float(self.pfsk) > 0.0):
            raise ValueError(f"pfsk must be finite and > 0 (got {self.pfsk!r})")
        if float(self.pfsk) != 10.0 and self.pfs < 0:
            raise ValueError("pfsk is the threshold of pfs (pfs >= 0)")
        for v in (self.m_const, self.mu_const, self.s2_const, self.m_fac, self.opt_c):
            if not math.isfinite(v):
                raise ValueError("dose parameters must be finite")
        if int(self.startup) < 0:
            raise ValueError("startup must be >= 0")
        if self.pos_relax and not self.positivity:
            raise ValueError("pos_relax needs positivity")
        if self.clamp_grad not in ("exact", "pass"):
            raise ValueError(f"unknown clamp_grad {self.clamp_grad!r}")
        if self.feat_grad not in ("exact", "frozen"):
            raise ValueError(f"unknown feat_grad {self.feat_grad!r}")
        if self.fct_grad not in ("exact", "frozen", "reg"):
            raise ValueError(f"unknown fct_grad {self.fct_grad!r}")
        self.press   # twin.Opts.validate on the pressure keys

    @property
    def press(self):
        """The twin.Opts of the pressure update (ce=1, picard=3, the positivity keys; the guard is not used)."""
        return _press_opts(self.positivity, self.pos_relax, self.p_eps, self.pos_theta, self.pos_M0,
                           int(self.pos_newton), self.solver, self.defect)


@functools.lru_cache(maxsize=None)
def _press_opts(positivity, pos_relax, p_eps, pos_theta, pos_M0, pos_newton, solver, defect):
    return T1.Opts(dose="host", cons_energy=True, picard=3, positivity=positivity, pos_relax=pos_relax, p_eps=p_eps,
                   pos_theta=pos_theta, pos_M0=pos_M0, pos_newton=pos_newton, solver=solver, defect=defect,
                   mach_guard=False)


BASE = Opts2()   # the base configuration of SPEC2 (dose=opt)


def opts_from_keys(keys):
    """main_ldo1d ldo2 keys (slope=flux, the defaults of the driver) -> Opts2; the common keys (cfl=, T=, ...) are
    returned as overrides for twin.init_test.  Only the keys of the flux form with ce=1 picard=3 are accepted."""
    kv = dict(k.split("=", 1) for k in keys)
    if kv.pop("slope", "flux") != "flux":
        raise ValueError("the twin implements slope=flux only")
    for k, need in (("ce", "1"), ("picard", "3")):
        if kv.pop(k, need) != need:
            raise ValueError(f"the twin implements {k}={need} only")
    kv.pop("warm", None)
    if kv.pop("jacobi", "0") != "0":
        raise ValueError("jacobi=1 is not recommended on the second-order host (SPEC2 section 5)")
    f = {}
    num = {"m": "m_const", "mu": "mu_const", "s2": "s2_const", "mfac": "m_fac", "optc": "opt_c",
           "fctrelax": "fct_relax", "fctratio": "fct_relax_ratio", "relfloor": "fct_relax_floor", "peps": "p_eps",
           "ptheta": "pos_theta", "pm0": "pos_M0"}
    flags = {"box": "box", "fct": "fct", "pos": "positivity", "prelax": "pos_relax"}
    fct = kv.get("fct", "1") == "1"
    f["fct"] = fct
    f["fct_relax"] = float(kv.pop("fctrelax", 0.25 if fct else 0.0))
    f["fct_relax_floor"] = float(kv.pop("relfloor", 0.5 if f["fct_relax"] > 0.0 else 0.0))
    f["positivity"] = kv.get("pos", "0") == "1"
    f["pos_relax"] = kv.get("prelax", "0") == "1"
    f["pfs"] = -1                                      # the driver's default (SPEC2 section 11)
    for k in list(kv):
        if k in num:
            f[num[k]] = float(kv.pop(k))
        elif k in flags:
            f[flags[k]] = kv.pop(k) == "1"
        elif k == "dose":
            f["dose"] = kv.pop(k)
        elif k == "startup":
            f["startup"] = int(kv.pop(k))
        elif k == "pnewton":
            f["pos_newton"] = int(kv.pop(k))
        elif k in ("gate8", "gate8lo", "gate8flat"):    # SPEC2 section 10
            f[k] = T1._strtod(k, kv.pop(k))
        elif k == "gate8win":
            v = T1._strtod(k, kv.pop(k))
            if not (v >= 0.0 and v <= 1e6 and v == math.floor(v)):
                raise ValueError(f"gate8win must be an integer >= 0 (got {v!r})")
            f[k] = int(v)
        elif k == "gate8flatw":
            v = T1._strtod(k, kv.pop(k))
            if not (v >= 1.0 and v <= 1e6 and v == math.floor(v)):
                raise ValueError(f"gate8flatw must be an integer >= 1 (got {v!r})")
            f[k] = int(v)
        elif k == "gate8flatmono":
            v = T1._strtod(k, kv.pop(k))
            if v not in (0.0, 1.0):
                raise ValueError(f"gate8flatmono must be 0 or 1 (got {v!r})")
            f[k] = int(v)
        elif k == "pfs":                                # SPEC2 section 11
            v = T1._strtod(k, kv.pop(k))
            if not (v >= -1.0 and v <= 1e6 and v == math.floor(v)):
                raise ValueError(f"pfs must be an integer >= -1 (got {v!r})")
            f[k] = int(v)
        elif k == "pfsk":
            f[k] = T1._strtod(k, kv.pop(k))
    weights = kv.pop("weights", None)
    over = {}
    for k in ("cfl", "T"):
        if k in kv:
            over[k] = float(kv.pop(k))
    for k in ("gtol", "grestart", "gmaxit", "out", "dump", "dumpstate", "trace"):
        kv.pop(k, None)
    if kv:
        over.update(kv)   # test keys (rp, wave) for init_test
    return Opts2(**f), over, weights


def as_params(layers):
    """[(W, b), ...] (numpy, from netio) -> pytree of jnp float64 arrays (shapes checked: check_net, 3 outputs)."""
    params = [(jnp.asarray(W, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)) for W, b in layers]
    check_net(params)
    return params


def load_net(path):
    """A network file of netio (main_ldo1d weights=) with 3 outputs."""
    import netio
    return as_params(netio.load(path))


def check_net(params):
    """The network of the net dose: 8, 9, 10 or 12 inputs, 3 outputs, dense layers (ldo2::check_config)."""
    if not params:
        raise ValueError("network without layers")
    n_prev = None
    for l, (W, b) in enumerate(params):
        if W.ndim != 2 or b.ndim != 1 or W.shape[1] != b.shape[0]:
            raise ValueError(f"layer {l}: W {W.shape} and b {b.shape} do not form a dense layer")
        if l == 0 and W.shape[0] not in T1.N_FEATURES:
            raise ValueError(f"layer 0: {W.shape[0]} inputs, expected 8, 9, 10 or 12")
        if l > 0 and W.shape[0] != n_prev:
            raise ValueError(f"layer {l}: {W.shape[0]} inputs, expected {n_prev}")
        n_prev = W.shape[1]
    if n_prev != N_OUT:
        raise ValueError(f"the network must have {N_OUT} outputs (has {n_prev})")


# ------------------------------------------------------------------------------------------------------------
# operator
# ------------------------------------------------------------------------------------------------------------
def _plain_clamp(z, lo, hi):
    return jnp.minimum(hi, jnp.maximum(lo, z))


def gate_scale(x8, N, bc, opts):
    """SPEC2 section 10: the gate's scale per face (length N + 1) from the resolution feature x8 of the faces:
    min(1, x8g / gate8), or with the dead zone clamp((x8g - gate8lo) / (gate8 - gate8lo), 0, 1), where x8g is x8 or,
    with gate8win = W > 0, its window mean (twin.gate_window_mean, as ldo2::gate_window_mean). No derivative (as the
    gate of twin.py). None without the gate (gate8 = 0)."""
    if not float(opts.gate8) > 0.0:
        return None
    x8g = lax.stop_gradient(x8)
    if int(opts.gate8win) > 0:
        x8g = T1.gate_window_mean(x8g, N, bc, int(opts.gate8win))
    if float(opts.gate8lo) > 0.0:
        return jnp.minimum(1.0, jnp.maximum(0.0, (x8g - float(opts.gate8lo))
                                            / (float(opts.gate8) - float(opts.gate8lo))))
    return jnp.minimum(1.0, x8g / float(opts.gate8))


@functools.lru_cache(maxsize=None)
def _flat_window(N, bc, K):
    """Static index array of gate_resolution: the cells -K .. N+K-1 through the Ext map (periodic: modulo N;
    transmissive: clipped to 0..N-1), so that the window of face f is the 2K entries f .. f+2K-1."""
    j = np.arange(-K, N + K)
    if bc == "periodic":
        return np.mod(j, N)
    if bc == "transmissive":
        return np.clip(j, 0, N - 1)
    raise ValueError(f"unknown bc {bc!r}")


def gate_resolution(rc, ix, N, bc, kappa, K):
    """ldo2::gate_resolution (SPEC2 section 10, the flatness floor): the gate's x8 per face (length N + 1), the parts
    of R4 (twin.resolution_parts) with (kappa r)^2 added to the denominator, r = max - min of rc over the cells
    f-K .. f+K-1 (through Ext), then the floor and the logarithm of twin.resolution.  No derivative, as x8."""
    v = lax.stop_gradient(rc)
    num, den = T1.resolution_parts(v, ix)
    ve = v[_flat_window(N, bc, K)]
    hi = lax.reduce_window(ve, -jnp.inf, lax.max, (2 * K,), (1,), "VALID")
    lo = lax.reduce_window(ve, jnp.inf, lax.min, (2 * K,), (1,), "VALID")
    fl = kappa * (hi - lo)
    den = den + fl * fl
    R4 = 0.25 * jnp.sqrt(num / den)
    x8 = jnp.where(R4 > T1.X8_FLOOR,
                   jnp.minimum(1.0, 1.0 + jnp.log2(jnp.maximum(R4, T1.X8_FLOOR)) / T1.X8_OCTAVES), 0.0)
    return lax.stop_gradient(x8)


def gate_flat_kappa(rc, ix, opts):
    """The flatness floor of the gate per face (SPEC2 section 10): Opts2.gate8flat, or with gate8flatmono = 1
    ldo2::gate_flat_mono, kappa (1 - ramp(x9)) with x9 = twin.monotonicity of rc and ramp(x9) = clamp(X10_SLOPE
    (x9 - X10_LO), 0, 1), the rising edge of twin.front_mask: no floor where the density is monotone over the x9
    window.  No derivative, as x8."""
    kappa = float(opts.gate8flat)
    if int(opts.gate8flatmono) != 1:
        return kappa
    x9 = T1.monotonicity(lax.stop_gradient(rc), ix)
    ramp = jnp.minimum(1.0, jnp.maximum(0.0, T1.X10_SLOPE * (x9 - T1.X10_LO)))
    return lax.stop_gradient(kappa * (1.0 - ramp))


def pfs_faces(flag, N, bc, W):
    """SPEC2 section 11: the faces within W faces of a flagged cell, as ldo2::advective_div (face f: the cells
    f-1-W..f+W; periodic: modulo N, face N is face 0; transmissive: the cells of the domain).  flag: (N,) bool."""
    f = np.arange(N + 1)
    zf = jnp.zeros(N + 1, dtype=bool)
    for o in range(-W - 1, W + 1):
        j = f + o
        if bc == "periodic":
            zf = zf | flag[np.mod(j, N)]
        else:
            zf = zf | (flag[np.clip(j, 0, N - 1)] & (j >= 0) & (j <= N - 1))
    return zf


def face_dose(nu, x, params, opts, dv, g8=None):
    """(m_h, mu_l, s2, clamped, invalid) per face (SPEC2 section 3).  dv = (m_const, mu_const, s2_const, m_fac,
    opt_c) as dynamic scalars; g8: the gate's scale per face (SPEC2 section 10; None: no gate)."""
    m_const, mu_const, s2_const, m_fac, opt_c = dv
    m_lo, m_hi, mu_hi, valid = box_lookup(nu)
    one, zero = jnp.ones_like(nu), jnp.zeros_like(nu)
    if opts.dose == "net":
        z = mlp(x, params)
        if g8 is not None:   # the outputs scaled by the gate; a closed gate (g8 = 0) uses none of them
            z = jnp.where(g8[:, None] > 0.0, g8[:, None] * z, 0.0)
        cl = clamp_pass if opts.clamp_grad == "pass" else _plain_clamp
        m = cl(m_lo + z[:, 0], m_lo, m_hi)
        mu = cl(nu * z[:, 1], zero, mu_hi)
        s2 = cl(1.0 + opt_c * nu * nu + z[:, 2], S2_LO * one, S2_HI * one)
        clamped = jnp.zeros(nu.shape, dtype=bool)
    else:
        if opts.dose == "const":
            m, mu, s2 = m_const * one, nu * mu_const, s2_const * one
        else:
            m, mu, s2 = m_fac * nu * nu * nu / 3.0, nu * mu_const, 1.0 + opt_c * nu * nu
        if not opts.box:
            return m, mu, s2, jnp.zeros(nu.shape, dtype=bool), jnp.zeros(nu.shape, dtype=bool)
        m0, mu0, s0 = m, mu, s2
        m = _plain_clamp(m, m_lo, m_hi)
        mu = _plain_clamp(mu, zero, mu_hi)
        s2 = _plain_clamp(s2, S2_LO, S2_HI)
        clamped = valid & ((m != m0) | (mu != mu0) | (s2 != s0))
    m = jnp.where(valid, m, 1.0)
    mu = jnp.where(valid, mu, 0.0)
    s2 = jnp.where(valid, s2, S2_LO)
    return m, mu, s2, clamped, ~valid


def advective_div(rho, q, E, lam, lamf, eps, dx, grid, opts, params, dv, want=None):
    """ldo2::advective_div, slope=flux: (D_rho, D_q, D_E) of the explicit stage state (rho floored at RHO_MIN),
    lam = dt/dx of the full step, lamf = (dt/2)/dx of the FCT substep.  want: None | 'stats' | 'diag'."""
    N = grid.N
    ix = T1._indices(N, grid.bc)
    c0, c1, c2, c3 = ix["c0"], ix["c1"], ix["c2"], ix["c3"]
    r = rho
    rc = jnp.maximum(r, RHO_MIN)
    uc = q / rc
    kc = 0.5 * eps * q * q / rc
    gm = q * uc
    ge = kc * uc
    smax = jnp.maximum(jnp.maximum(jnp.abs(uc[c1]), jnp.abs(uc[c2])), SMALL)
    nu = smax * lam
    x = None
    if opts.dose == "net" or want == "diag":
        n_feat = int(params[0][0].shape[0]) if (opts.dose == "net" and params is not None) else 0
        if n_feat:
            pc = pres(rc, q, E, eps)   # max(imex1d::pres, P_MIN) of the stage state (SPEC2 section 3)
            x = features(rc, uc, pc, lam, ix, n_feat)
            if opts.feat_grad == "frozen":
                x = lax.stop_gradient(x)
    g8 = None
    if opts.dose == "net" and float(opts.gate8) > 0.0:   # SPEC2 section 10
        if x is None or x.shape[1] < 9:
            raise ValueError("gate8 needs a network with x8, its argument (9, 10 or 12 inputs)")
        x8 = (gate_resolution(rc, ix, N, grid.bc, gate_flat_kappa(rc, ix, opts), int(opts.gate8flatw))
              if float(opts.gate8flat) > 0.0 else x[:, 8])
        g8 = gate_scale(x8, N, grid.bc, opts)
    m, mu, s2, clamped, invalid = face_dose(nu, x, params, opts, dv, g8)
    cb = 0.25 - s2 / 12.0
    cd = 0.5 * smax * m * (-0.25)
    cm = 0.5 * mu / lam

    def flux(g, w):
        return (0.5 * (g[c1] + g[c2]) - cb * (0.5 * (g[c3] - g[c2] - g[c1] + g[c0]))
                - cd * (w[c3] - 3.0 * w[c2] + 3.0 * w[c1] - w[c0]) - cm * (w[c2] - w[c1]))

    fr, fm, fe = flux(q, r), flux(gm, q), flux(ge, E)
    info = {}
    if opts.fct:
        u0, u1 = uc[c1], uc[c2]
        k0, k1 = kc[c1], kc[c2]
        Fr = 0.5 * (q[c1] + q[c2]) - 0.5 * smax * (r[c2] - r[c1])
        Fm = 0.5 * (q[c1] * u0 + q[c2] * u1) - 0.5 * smax * (q[c2] - q[c1])
        FE = 0.5 * (k0 * u0 + k1 * u1) - 0.5 * smax * (E[c2] - E[c1])
        Ar, Am, AE = fr - Fr, fm - Fm, fe - FE
        im1, ip1 = ix["im1"], ix["ip1"]
        rhoL = r - lamf * (Fr[1:] - Fr[:-1])
        mx = jnp.maximum(jnp.maximum(jnp.maximum(r[im1], r), jnp.maximum(r[ip1], rhoL[im1])),
                         jnp.maximum(rhoL, rhoL[ip1]))
        mn = jnp.minimum(jnp.minimum(jnp.minimum(r[im1], r), jnp.minimum(r[ip1], rhoL[im1])),
                         jnp.minimum(rhoL, rhoL[ip1]))
        relaxed = jnp.zeros(N, dtype=bool)
        if opts.fct_relax > 0.0:   # SPEC.md section 13 on the stage density, then the relative floor (SPEC2 section 4)
            mn0 = mn
            d2 = r[im1] - 2.0 * r + r[ip1]
            dm, dp = d2[im1], d2[ip1]
            neg = (dm < 0.0) & (d2 < 0.0) & (dp < 0.0)
            pos = (dm > 0.0) & (d2 > 0.0) & (dp > 0.0)
            c = jnp.where(pos, jnp.minimum(jnp.minimum(dm, d2), dp),
                          jnp.where(neg, jnp.maximum(jnp.maximum(dm, d2), dp), 0.0))
            big = jnp.maximum(jnp.maximum(jnp.abs(dm), jnp.abs(d2)), jnp.abs(dp))
            c = jnp.where(jnp.abs(c) < opts.fct_relax_ratio * big, 0.0, c)
            if grid.bc != "periodic":
                inner = np.zeros(N, dtype=bool)
                inner[2:N - 2] = True
                c = jnp.where(inner, c, 0.0)
            lmx = (r >= r[im1]) & (r >= r[ip1])
            lmn = (r <= r[im1]) & (r <= r[ip1])
            hit_x = (c < 0.0) & (lmx[im1] | lmx | lmx[ip1])
            hit_n = (c > 0.0) & (lmn[im1] | lmn | lmn[ip1])
            mx = jnp.where(hit_x, mx - opts.fct_relax * c, mx)
            mn = jnp.where(hit_n, mn - opts.fct_relax * c, mn)
            mn = jnp.maximum(mn, opts.fct_relax_floor * mn0)
            relaxed = hit_x | hit_n
        mn = jnp.maximum(mn, RHO_MIN)
        inL = lamf * Ar[:-1]
        inR = -lamf * Ar[1:]
        pp = jnp.maximum(0.0, inL) + jnp.maximum(0.0, inR)
        pm = jnp.minimum(0.0, inL) + jnp.minimum(0.0, inR)
        qp, qm = mx - rhoL, mn - rhoL
        pp_ok, pm_ok = pp > 0.0, pm < 0.0
        pp_s, pm_s = jnp.where(pp_ok, pp, 1.0), jnp.where(pm_ok, pm, -1.0)
        if opts.fct_grad == "reg":
            pad = opts.fct_grad_delta * lax.stop_gradient(mx)
            ratp = T1._ratio_reg(jnp.maximum(0.0, qp), pp_s, pad)
            ratm = T1._ratio_reg(jnp.minimum(0.0, qm), pm_s, pad)
        else:
            ratp = jnp.maximum(0.0, qp) / pp_s
            ratm = jnp.minimum(0.0, qm) / pm_s
        Rp = jnp.where(pp_ok, jnp.minimum(1.0, ratp), 1.0)
        Rm = jnp.where(pm_ok, jnp.minimum(1.0, ratm), 1.0)
        al = jnp.where(Ar >= 0.0, jnp.minimum(Rp[c2], Rm[c1]), jnp.minimum(Rp[c1], Rm[c2]))
        skip = (Ar == 0.0) & (Am == 0.0) & (AE == 0.0)
        alpha = jnp.where(skip, 1.0, al)
        if opts.fct_grad == "frozen":
            alpha = lax.stop_gradient(alpha)
        if opts.pfs >= 0:   # SPEC2 section 11: the first-order flux near cells at the pressure threshold
            flag = pres(r, q, E, eps) <= float(opts.pfsk) * float(opts.p_eps)
            zf = pfs_faces(flag, N, grid.bc, int(opts.pfs))
            alpha = jnp.where(zf, 0.0, alpha)
        Fr, Fm, FE = Fr + alpha * Ar, Fm + alpha * Am, FE + alpha * AE
        if want is not None:
            rn = r - lamf * (Fr[1:] - Fr[:-1])
            sc = jnp.maximum(1.0, jnp.abs(mx))
            info["fct_viol"] = jnp.max(jnp.maximum(rn - mx, mn - rn) / sc)
            info["relax_cells"] = jnp.sum(relaxed)
            if opts.pfs >= 0:
                info["pfs_cells"] = jnp.sum(flag)
                info["pfs_faces"] = jnp.sum(zf)
    else:
        Fr, Fm, FE = fr, fm, fe
        alpha = jnp.ones_like(fr)
    if want is not None:
        info.update(nu=nu, m=m, mu=mu, s2=s2, alpha=alpha, clamped=jnp.sum(clamped), invalid=jnp.sum(invalid),
                    g8=jnp.ones_like(nu) if g8 is None else g8)
        if want == "diag":
            info["feats"] = x
    return (Fr[1:] - Fr[:-1]) / dx, (Fm[1:] - Fm[:-1]) / dx, (FE[1:] - FE[:-1]) / dx, info


def pressure_update(rho_new, fq, fE, p_in, dt_eff, eps, dx, grid, popts):
    """ldo2::stage_pressure with ce=1 (the pressure update of twin._step with the stage's time step dt_eff and the
    incoming pressure guess p_in; popts: the twin.Opts of Opts2.press).  Returns (q, E, p, info)."""
    ix = T1._indices(grid.N, grid.bc)
    im1, ip1 = ix["im1"], ix["ip1"]
    dtdx = dt_eff / dx
    hdtdx = 0.5 * dtdx
    sig_c = hdtdx * hdtdx / eps
    inv_rho = 1.0 / rho_new
    q_pic = fq
    p = jnp.maximum(p_in, P_MIN)
    h_last = jnp.zeros_like(p)
    pos = []
    for _ in range(popts.picard):
        h = jnp.maximum(GAMMA * p / (GM1 * rho_new), 0.0)
        h_last = h
        hp, hm = h[ip1], h[im1]
        k_const = 0.5 * eps * q_pic * q_pic * inv_rho
        b = fE - k_const - hdtdx * (hp * fq[ip1] - hm * fq[im1])
        diag = 1.0 / GM1 + sig_c * (hp + hm)
        cp, cm = -(sig_c * hp), -(sig_c * hm)
        if popts.positivity:
            p, M_K, d_pos = T1._pos_solve(diag, cp, cm, b, p, grid, popts)
            pos.append((M_K, d_pos))
        else:
            if popts.defect:
                res = b - (diag * p + cp * p[ix["ip2"]] + cm * p[ix["im2"]])
                p = p + T1.solve_pressure(diag, cp, cm, res, grid, popts.solver)
            else:
                p = T1.solve_pressure(diag, cp, cm, b, grid, popts.solver)
            p = jnp.maximum(p, P_MIN)
        q_pic = fq - hdtdx / eps * (p[ip1] - p[im1])
    k_new = 0.5 * eps * q_pic * q_pic * inv_rho
    En = fE - hdtdx * (h_last[ip1] * q_pic[ip1] - h_last[im1] * q_pic[im1])
    info = {}
    if popts.positivity:
        e = En - k_new
        if popts.pos_relax:
            q_pic, En, relax = T1._relax_floored(rho_new, inv_rho, q_pic, En, eps, dx, grid)
            k_rel = 0.5 * eps * q_pic * q_pic * inv_rho
            e = jnp.where(relax["cells"], En - k_rel, e)
            info["pos_relax_cells"] = relax["count"]
        pn = GM1 * e
        p_eps = popts.p_eps
        V_eps = p_eps / GM1
        M_K = pos[-1][0]
        M_f = lax.stop_gradient(jnp.maximum(M_K, jnp.maximum(V_eps - jnp.min(lax.stop_gradient(e)), 0.0)
                                            / ((1.0 - popts.pos_theta) * p_eps)))
        phys = pn >= p_eps
        p_new = jnp.where(phys, pn, p_eps + (e - V_eps) / M_f)
        E_new = En
        info["clip_p"] = jnp.zeros((), dtype=jnp.int64)
        info["pos_floored_final"] = jnp.sum(~phys)
        info["pos_nonconv"] = sum(jnp.asarray(~d["conv"], dtype=jnp.int64) for _, d in pos)
    else:
        pn = GM1 * (En - k_new)
        low = pn < P_MIN
        p_new = jnp.where(low, P_MIN, pn)
        E_new = jnp.where(low, k_new + P_MIN / GM1, En)
        info["clip_p"] = jnp.sum(low)
    return q_pic, E_new, p_new, info


def _dv(opts):
    return tuple(jnp.float64(v) for v in (opts.m_const, opts.mu_const, opts.s2_const, opts.m_fac, opts.opt_c))


def _static(opts):
    """opts with the dynamic dose scalars zeroed (one compile for every value)."""
    return dataclasses.replace(opts, m_const=0.0, mu_const=0.0, s2_const=0.0, m_fac=0.0, opt_c=0.0)


def _step(S, dt, consts, params, dv, grid, opts, want=None):
    eps, dx = consts.eps, consts.dx
    popts = opts.press
    lam = dt / dx
    lamf = (0.5 * dt) / dx
    Hr, Hq, HE = [], [], []
    p_guess = S.p
    infos = []
    rho_clamp = jnp.zeros((), dtype=jnp.int64)
    for s in range(RK_S):
        er, eq, eE = S.rho, S.q, S.E
        ir, iq, iE = S.rho, S.q, S.E
        for j in range(s):
            er = er + RK_AE[s][j] * dt * Hr[j]
            eq = eq + RK_AE[s][j] * dt * Hq[j]
            eE = eE + RK_AE[s][j] * dt * HE[j]
            ir = ir + RK_AI[s][j] * dt * Hr[j]
            iq = iq + RK_AI[s][j] * dt * Hq[j]
            iE = iE + RK_AI[s][j] * dt * HE[j]
        Qer, Qeq, QeE = jnp.maximum(er, RHO_MIN), eq, eE
        Qsr, Qsq, QsE = jnp.maximum(ir, RHO_MIN), iq, iE
        adt = RK_AI[s][s] * dt
        stage_want = want if (want is not None and (want != "diag" or s == RK_S - 1)) else ("stats" if want else None)
        Dr, Dq, DE, info = advective_div(Qer, Qeq, QeE, lam, lamf, eps, dx, grid, opts, params, dv, stage_want)
        rs = Qsr - adt * Dr
        rho_clamp = rho_clamp + jnp.sum(rs < RHO_MIN)
        rho_s = jnp.maximum(rs, RHO_MIN)
        fq = Qsq - adt * Dq
        fE = QsE - adt * DE
        q_s, E_s, p_s, pinfo = pressure_update(rho_s, fq, fE, p_guess, adt, eps, dx, grid, popts)
        Hr.append((rho_s - Qsr) / adt)
        Hq.append((q_s - Qsq) / adt)
        HE.append((E_s - QsE) / adt)
        p_guess = p_s
        if want is not None:
            info.update(pinfo)
            infos.append(info)
    S_new = State(rho_s, q_s, E_s, p_s)
    if want is None:
        return S_new, None
    st = dict(faces=sum(i["nu"].size for i in infos),
              limited=sum(jnp.sum(i["alpha"] < 1.0) for i in infos),
              clamped=sum(i["clamped"] for i in infos), invalid=sum(i["invalid"] for i in infos),
              sum_m=sum(jnp.sum(i["m"]) for i in infos), sum_mu=sum(jnp.sum(i["mu"]) for i in infos),
              sum_s2=sum(jnp.sum(i["s2"]) for i in infos), sum_alpha=sum(jnp.sum(i["alpha"]) for i in infos),
              sum_g8=sum(jnp.sum(i["g8"]) for i in infos), gate_closed=sum(jnp.sum(i["g8"] == 0.0) for i in infos),
              min_alpha=functools.reduce(jnp.minimum, [jnp.min(i["alpha"]) for i in infos]),
              max_nu=functools.reduce(jnp.maximum, [jnp.max(i["nu"]) for i in infos]),
              fct_viol=functools.reduce(jnp.maximum, [i.get("fct_viol", jnp.float64(0.0)) for i in infos]),
              relax_cells=sum(i.get("relax_cells", 0) for i in infos), rho_clamp=rho_clamp,
              pfs_cells=sum(i.get("pfs_cells", 0) for i in infos), pfs_faces=sum(i.get("pfs_faces", 0) for i in infos),
              clip_p=sum(i["clip_p"] for i in infos),
              pos_floored_final=sum(i.get("pos_floored_final", 0) for i in infos),
              pos_relax_cells=sum(i.get("pos_relax_cells", 0) for i in infos),
              pos_nonconv=sum(i.get("pos_nonconv", 0) for i in infos))
    if want == "diag":
        last = infos[-1]
        f = jnp.arange(grid.N + 1, dtype=jnp.float64)
        cols = [f, last["nu"], last["m"], last["mu"], last["s2"], last["alpha"]]
        if last["feats"] is not None:
            cols += [last["feats"][:, k] for k in range(last["feats"].shape[1])]
        st["dump"] = jnp.stack(cols, axis=-1)
    return S_new, st


def step(state, dt, consts, grid, opts, params=None):
    """One ldo2::step (traceable)."""
    return _step(state, dt, consts, params, _dv(opts), grid, opts, None)[0]


def _spd(S, eps, acoustic, popts):
    uu, cc = T1._cell_speeds(S, eps, popts)
    return jnp.maximum(SMALL, jnp.max(jnp.where(acoustic, uu + cc, uu)))


def _dt_cfl(S, consts, steps, opts):
    """cfl dx / spd of ldo2::run (acoustic speed for the first `startup` steps or with acoustic_dt; no Mach guard)."""
    acoustic = jnp.logical_or(opts.acoustic_dt, steps < opts.startup)
    return consts.cfl * consts.dx / _spd(S, consts.eps, acoustic, opts.press)


@functools.lru_cache(maxsize=None)
def _step_jit(grid, opts, want):
    def f(S, dt, consts, params, dv):
        return _step(S, dt, consts, params, dv, grid, opts, want)
    return jax.jit(f)


@functools.lru_cache(maxsize=None)
def _dt_jit(opts):
    return jax.jit(lambda S, consts, k: _dt_cfl(S, consts, k, opts))


def run(state, setup, opts, params=None, diag=False, max_steps=10 ** 7):
    """ldo2::run: (state, steps, info).  A Python loop over a jitted step (golden tests and probes)."""
    consts, grid = (setup.consts, setup.grid) if isinstance(setup, Setup) else setup
    T1._check_cfl(consts)
    if opts.dose == "net":
        if params is None:
            raise ValueError("dose='net' needs params")
        check_net(params)
    key = _static(opts)
    dv = _dv(opts)
    fstep = _step_jit(grid, key, "stats")
    fdiag = _step_jit(grid, key, "diag") if diag else None
    fdt = _dt_jit(key)
    S = State(*(jnp.asarray(a, dtype=jnp.float64) for a in state))
    T = float(consts.T)
    t, k = 0.0, 0
    tot = None
    dump = None
    while t < T - T_TOL and k < max_steps:
        dt = min(float(fdt(S, consts, k)), T - t)
        last = diag and (t + dt >= T - T_TOL)
        S, st = (fdiag if last else fstep)(S, jnp.float64(dt), consts, params, dv)
        if last:
            dump = np.asarray(st.pop("dump"))
        st = {n: float(v) for n, v in st.items()}
        if tot is None:
            tot = st
        else:
            for n, v in st.items():
                if n in ("min_alpha",):
                    tot[n] = min(tot[n], v)
                elif n in ("max_nu", "fct_viol"):
                    tot[n] = max(tot[n], v)
                else:
                    tot[n] += v
        t += dt
        k += 1
    info = dict(tot or {})
    info["t"] = t
    if diag:
        info["dump"] = dump
    return S, k, info


# ------------------------------------------------------------------------------------------------------------
# training rollout (as twin.rollout)
# ------------------------------------------------------------------------------------------------------------
def rollout(params, state0, consts, grid, opts, n_steps, remat=True, return_traj=False, unroll=1,
            dt_seq=None, return_dts=False, tbptt=None, dv=None):
    """lax.scan over n_steps steps of the run() loop; once t >= T - 1e-13 the steps are masked (identity).  See
    twin.rollout: the masked step uses the safe dummy dt = min(cfl dx / max(|u| + c), the CFL rule); dt is under
    stop_gradient; remat wraps each step in jax.checkpoint; tbptt=K cuts the gradient of the carried state every K
    active steps; dt_seq replays prescribed time steps.  Returns (state, t, steps) (+ traj, + dts)."""
    if dv is None:
        dv = _dv(opts)
    if opts.fct and opts.fct_grad != "reg":
        warnings.warn(f"rollout with fct_grad={opts.fct_grad!r}: a diagnostic mode", stacklevel=2)
    if tbptt is not None and int(tbptt) < 1:
        raise ValueError("tbptt must be a positive number of steps")

    def one(S, dt, params):
        return _step(S, dt, consts, params, dv, grid, opts, None)[0]

    if remat:
        one = jax.checkpoint(one)

    def body(carry, dt_given):
        S, t, k = carry
        active = (t < consts.T - T_TOL) if dt_given is None else (lax.stop_gradient(dt_given) > 0.0)
        if tbptt is not None:
            cut = active & (k > 0) & (k % int(tbptt) == 0)
            S = jax.tree_util.tree_map(lambda a: jnp.where(cut, lax.stop_gradient(a), a), S)
        dt_cfl = lax.stop_gradient(_dt_cfl(S, consts, k, opts))
        if dt_given is None:
            dt = jnp.minimum(dt_cfl, consts.T - t)
        else:
            dt = lax.stop_gradient(dt_given)
        dt_safe = lax.stop_gradient(jnp.minimum(consts.cfl * consts.dx / _spd(S, consts.eps, True, opts.press),
                                                dt_cfl))
        dt_use = lax.stop_gradient(jnp.where(active, dt, dt_safe))
        S_new = one(S, dt_use, params)
        S = jax.tree_util.tree_map(lambda a, b: jnp.where(active, a, b), S_new, S)
        t = jnp.where(active, t + dt, t)
        k = k + active.astype(k.dtype)
        out = (S if return_traj else None, jnp.where(active, dt, 0.0) if return_dts else None)
        return (S, t, k), out

    t0 = jnp.zeros_like(jnp.asarray(consts.T, dtype=jnp.float64))
    xs = None if dt_seq is None else jnp.asarray(dt_seq, dtype=jnp.float64)
    (S, t, k), (traj, dts) = lax.scan(body, (state0, t0, jnp.zeros(t0.shape, dtype=jnp.int64)), xs,
                                      length=n_steps, unroll=unroll)
    out = (S, t, k)
    if return_traj:
        out = out + (traj,)
    if return_dts:
        out = out + (dts,)
    return out


@functools.lru_cache(maxsize=None)
def _rollout_jit(grid, opts, n_steps, remat, batched, tbptt):
    key = _static(opts)
    dv = _dv(opts)

    def g(params, state0, consts):
        return rollout(params, state0, consts, grid, key, n_steps, remat=remat, tbptt=tbptt, dv=dv)

    if batched:
        g = jax.vmap(g, in_axes=(None, 0, 0))
    return jax.jit(g)


def make_rollout(grid, opts, n_steps, remat=True, batched=False, tbptt=None, check=True):
    """jit(rollout) for fixed (grid, opts, n_steps, remat, tbptt), cached; batched=True vmaps over (state0, consts).
    With check=True raises if a concrete result did not reach T."""
    f = _rollout_jit(grid, opts, int(n_steps), bool(remat), bool(batched), None if tbptt is None else int(tbptt))

    def call(params, state0, consts):
        params, state0, consts = T1._as_f64(params), T1._as_f64(state0), T1._as_f64(consts)
        T1._check_cfl(consts)
        out = f(params, state0, consts)
        if check and not isinstance(out[1], jax.core.Tracer):
            ok = reached(out[1], consts)
            if not np.all(ok):
                raise RuntimeError(f"rollout stopped before T in {int(np.sum(~ok))} of {ok.size} problems "
                                   f"(n_steps={n_steps} too small)")
        return out

    call.jitted = f
    return call


def init_params(n_in=12, hidden=(32, 32), seed=0, gain=0.5, out_bias=(-0.5, -0.5, 0.0)):
    """A network whose last layer is zero with output biases (-0.5, -0.5, 0): at initialisation exactly the opt dose
    with mu = 0 (SPEC2 section 3); hidden layers as netio's Glorot initialisation with the given gain."""
    import netio
    sizes = (n_in,) + tuple(hidden) + (N_OUT,)
    layers = netio.init_random(sizes, seed=seed, gain=gain)
    layers[-1] = (np.zeros_like(layers[-1][0]), np.asarray(out_bias, dtype=np.float64))
    return as_params(layers)


if __name__ == "__main__":   # smoke test: Sod with the base configuration
    S0, su = init_test("sod", 100)
    S1, n, inf = run(S0, su, BASE)
    r, u, p = primitives(S1)
    print(f"sod N=100 ldo2 base: steps={n} t={inf['t']:.6f} rho range [{float(r.min()):.4f}, {float(r.max()):.4f}] "
          f"limited={inf['limited'] / inf['faces']:.3f} fct_viol={inf['fct_viol']:.1e} mean m_h="
          f"{inf['sum_m'] / inf['faces']:.4f} mean s2={inf['sum_s2'] / inf['faces']:.4f}")
