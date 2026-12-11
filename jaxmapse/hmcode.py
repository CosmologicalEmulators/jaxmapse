"""JAX-native HMCode2020 nonlinear matter power implementation.

This module mirrors the embedded HMCode2020 port in Mapse.jl. Public arrays use
jaxmapse's redshift-first convention: for vector redshifts, input spectra have
shape ``(len(z), len(k_support))`` and outputs have shape ``(len(z), len(k))``.

Public wavenumbers are in Mpc⁻¹ and public spectra are in Mpc³. The h-unit
HMCode implementation is private. :func:`hmcode_pmm_jax` is the physical-unit,
pure-JAX kernel for fixed input shapes and static ``nM``/feedback choices.
"""

from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

# w0waCDMCosmology pytree registration lives in __init__.py to avoid
# duplicate registration on import.

RHO_CRITICAL = 2.77536627245708e11  # Msun/h / (Mpc/h)^3
DV0 = 18.0 * math.pi**2
DC0 = (3.0 / 20.0) * (12.0 * math.pi) ** (2.0 / 3.0)
ND_HMCODE = 2.853
ST_A = 0.2161599867112559
LOG_GRID_RTOL = 1.0e-10


class HMCodeCosmology(NamedTuple):
    """Cosmology container for the HMCode2020 implementation.

    Densities are present-day fractions. The object is a JAX pytree, so it can be
    passed to ``jax.jit``-compiled HMCode kernels.
    """

    Omega_m: float
    Omega_b: float
    h: float
    n_s: float
    sigma_8: float
    w0: float
    wa: float
    Omega_nu: float = 0.0
    Omega_k: float = 0.0


def _normalize_cosmo(cosmo) -> HMCodeCosmology:
    if isinstance(cosmo, HMCodeCosmology):
        return cosmo

    # Try reading as w0waCDMCosmology or dict
    if isinstance(cosmo, dict):
        h = cosmo.get("h")
        ns = cosmo.get("ns", cosmo.get("n_s"))
        omega_b = cosmo.get("omega_b")
        omega_c = cosmo.get("omega_c", cosmo.get("omega_cdm"))
        m_nu = cosmo.get("m_nu", cosmo.get("Mnu", 0.0))
        omega_k = cosmo.get("omega_k", 0.0)
        w0 = cosmo.get("w0", -1.0)
        wa = cosmo.get("wa", 0.0)
        sigma_8 = cosmo.get("sigma_8", 0.0)
    else:
        # Dataclass w0waCDMCosmology or similar object
        h = cosmo.h
        ns = getattr(cosmo, "ns", getattr(cosmo, "n_s", 0.9649))
        omega_b = cosmo.omega_b
        omega_c = getattr(cosmo, "omega_c", getattr(cosmo, "omega_cdm", 0.12))
        m_nu = getattr(cosmo, "m_nu", getattr(cosmo, "Mnu", 0.0))
        omega_k = getattr(cosmo, "omega_k", getattr(cosmo, "Omega_k", 0.0))
        w0 = getattr(cosmo, "w0", -1.0)
        wa = getattr(cosmo, "wa", 0.0)
        sigma_8 = getattr(cosmo, "sigma_8", 0.0)

    omega_nu = m_nu / 93.14
    omega_m = omega_b + omega_c + omega_nu
    Omega_m = omega_m / h**2
    Omega_b = omega_b / h**2
    Omega_nu = omega_nu / h**2
    Omega_k = omega_k / h**2

    return HMCodeCosmology(
        Omega_m=Omega_m,
        Omega_b=Omega_b,
        h=h,
        n_s=ns,
        sigma_8=sigma_8,
        w0=w0,
        wa=wa,
        Omega_nu=Omega_nu,
        Omega_k=Omega_k,
    )


class HMCodeParams(NamedTuple):
    R_nl: Array
    n_eff: Array
    sigma_v: Array
    Delta_v: Array
    delta_c: Array
    eta: Array
    A: Array
    f_damp: Array
    k_star: Array
    B: Array
    k_damp: Array


def _as_1d(x, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be scalar or one-dimensional.")
    return arr


def _validate_inputs(z, k_out, k_support, pk_mm, pk_cb):
    if len(k_support) < 2 or len(k_out) < 2:
        raise ValueError("HMCode requires at least two k values.")
    if np.any(k_support <= 0.0) or np.any(k_out <= 0.0):
        raise ValueError("HMCode k grids must be strictly positive.")
    if np.any(np.diff(k_support) <= 0.0) or np.any(np.diff(k_out) <= 0.0):
        raise ValueError("HMCode k grids must be sorted in ascending order.")
    dlnk = np.diff(np.log(k_support))
    if not np.allclose(dlnk, dlnk[0], rtol=LOG_GRID_RTOL, atol=0.0):
        raise ValueError(
            "HMCode k_support must be uniformly spaced in log(k) "
            f"(relative tolerance {LOG_GRID_RTOL:g})."
        )
    if k_out[0] < k_support[0] or k_out[-1] > k_support[-1]:
        raise ValueError("output k range must lie inside the support k range.")
    expected = (len(z), len(k_support))
    if pk_mm.shape != expected:
        raise ValueError(
            f"pk_mm_z must have shape (len(z), len(k_support))={expected}; "
            f"got {pk_mm.shape}."
        )
    if pk_cb is not None and pk_cb.shape != expected:
        raise ValueError(
            f"pk_cb_z must have shape (len(z), len(k_support))={expected}; "
            f"got {pk_cb.shape}."
        )
    if np.any(pk_mm <= 0.0) or (pk_cb is not None and np.any(pk_cb <= 0.0)):
        raise ValueError("HMCode linear spectra must be strictly positive.")


def _hmcode_mass_steps(nM):
    if nM is None:
        return 128
    if nM < 2:
        raise ValueError("HMCode nM must be at least 2.")
    return int(nM)


def _trapz(y, x):
    """Trapezoidal integral along the final axis."""
    return jnp.sum(0.5 * jnp.diff(x) * (y[..., 1:] + y[..., :-1]), axis=-1)


def _loglog_interp(logx, logy, x):
    return jnp.exp(jnp.interp(jnp.log(x), logx, logy))


def _interp_matrix_from_support_jax(k_support, pk_zk, k_out):
    logk = jnp.log(k_support)
    logpk = jnp.log(pk_zk)
    return jax.vmap(lambda row: _loglog_interp(logk, row, k_out))(logpk)


def _tophat_from_trig(x, sx, cx):
    return jnp.where(jnp.abs(x) < 1.0e-5, 1.0 - x**2 / 10.0, 3.0 * (sx - x * cx) / x**3)


@jax.custom_jvp
def _tophat_k(x):
    x = jnp.asarray(x)
    return _tophat_from_trig(x, jnp.sin(x), jnp.cos(x))


@_tophat_k.defjvp
def _tophat_k_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    x = jnp.asarray(x)
    sx, cx = jnp.sin(x), jnp.cos(x)
    # W' = 3 [(x^2 - 3) sin x + 3 x cos x] / x^4.  Below |x| = 0.2 this closed
    # form cancels (error ~ 1e-15 / x^3), so use the Taylor series
    # -x/5 + x^3/70 - x^5/2520 + x^7/166320, whose first omitted term
    # x^9/17297280 is ~1e-11 relative to the leading term at the switch.
    x2 = x * x
    dw_exact = 3.0 * ((x2 - 3.0) * sx + 3.0 * x * cx) / x**4
    dw_series = x * (-1 / 5 + x2 * (1 / 70 + x2 * (-1 / 2520 + x2 / 166320)))
    dw = jnp.where(jnp.abs(x) < 0.2, dw_series, dw_exact)
    return _tophat_from_trig(x, sx, cx), dw * dx


def _comoving_matter_density(omega_m):
    return RHO_CRITICAL * omega_m


def _lagrangian_radius(mass, omega_m):
    return (3.0 * mass / (4.0 * jnp.pi * _comoving_matter_density(omega_m))) ** (
        1.0 / 3.0
    )


def _scale_factor(z):
    return 1.0 / (1.0 + z)


def _redshift(a):
    return -1.0 + 1.0 / a


def _w(a, cosmo: HMCodeCosmology, lcdm=False):
    w0 = -1.0 if lcdm else cosmo.w0
    wa = 0.0 if lcdm else cosmo.wa
    return w0 + (1.0 - a) * wa


def _x_w(a, cosmo: HMCodeCosmology, lcdm=False):
    w0 = -1.0 if lcdm else cosmo.w0
    wa = 0.0 if lcdm else cosmo.wa
    return a ** (-3.0 * (1.0 + w0 + wa)) * jnp.exp(-3.0 * wa * (1.0 - a))


def _hubble2(a, cosmo: HMCodeCosmology, lcdm=False):
    om_w = 1.0 - cosmo.Omega_m if lcdm else 1.0 - cosmo.Omega_m - cosmo.Omega_k
    om = 1.0 if lcdm else 1.0 - cosmo.Omega_k
    return cosmo.Omega_m * a**-3 + om_w * _x_w(a, cosmo, lcdm) + (1.0 - om) * a**-2


def _omega_m_a(a, cosmo: HMCodeCosmology, lcdm=False):
    return cosmo.Omega_m * a**-3 / _hubble2(a, cosmo, lcdm)


def _ah(a, cosmo: HMCodeCosmology, lcdm=False):
    om_w = 1.0 - cosmo.Omega_m if lcdm else 1.0 - cosmo.Omega_m - cosmo.Omega_k
    return -0.5 * (
        cosmo.Omega_m * a**-3
        + (1.0 + 3.0 * _w(a, cosmo, lcdm)) * om_w * _x_w(a, cosmo, lcdm)
    )


def _growth_matrix(a, cosmo, lcdm):
    """Matrix A(a) of the linear growth ODE u' = A(a) u, with u = (D, dD/da)."""
    zero = jnp.zeros_like(a)
    row0 = jnp.stack([zero, jnp.ones_like(a)], -1)
    row1 = jnp.stack(
        [
            1.5 * _omega_m_a(a, cosmo, lcdm) / a**2,
            -(2.0 + _ah(a, cosmo, lcdm) / _hubble2(a, cosmo, lcdm)) / a,
        ],
        -1,
    )
    return jnp.stack([row0, row1], -2)


def _growth_tables_jax(cosmo: HMCodeCosmology, lcdm=False, na=2000):
    """Growth tables (a_grid, D, integral of D/a da) from RK4 on the growth ODE.

    The ODE is linear, so each RK4 step is a 2x2 matrix; the same scheme is
    written as step matrices that are combined with an associative scan.
    """
    a_init = 1.0e-4
    a_grid = jnp.linspace(a_init, 1.0, na)
    f_init = 1.0 - _omega_m_a(a_init, cosmo, lcdm)
    d0 = a_init ** (1.0 - 3.0 * f_init / 5.0)
    v0 = (1.0 - 3.0 * f_init / 5.0) * a_init ** (-3.0 * f_init / 5.0)
    u0 = jnp.array([d0, v0])

    a0, a1 = a_grid[:-1], a_grid[1:]
    h = (a1 - a0)[:, None, None]
    eye = jnp.eye(2)
    a_start = _growth_matrix(a0, cosmo, lcdm)
    a_mid = _growth_matrix(a0 + 0.5 * h[:, 0, 0], cosmo, lcdm)
    a_end = _growth_matrix(a1, cosmo, lcdm)
    k1 = a_start
    k2 = a_mid @ (eye + 0.5 * h * k1)
    k3 = a_mid @ (eye + 0.5 * h * k2)
    k4 = a_end @ (eye + h * k3)
    steps = eye + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    products = jax.lax.associative_scan(lambda first, second: second @ first, steps)
    states = products @ u0

    growth = jnp.concatenate([u0[None, :], states], axis=0)[:, 0]
    integrand = growth / a_grid
    increments = 0.5 * jnp.diff(a_grid) * (integrand[1:] + integrand[:-1])
    agrowth = jnp.concatenate(
        [jnp.array([growth[0]]), growth[0] + jnp.cumsum(increments)]
    )
    return a_grid, growth, agrowth


def _f_mead(x, y, p0, p1, p2, p3):
    return p0 + p1 * (1.0 - x) + p2 * (1.0 - x) ** 2 + p3 * (1.0 - y)


def _dc_mead(a, om_m, f_nu, g, G):
    p10, p11, p12, p13 = -0.0069, -0.0208, 0.0312, 0.0021
    p20, p21, p22, p23 = 0.0001, -0.0647, -0.0417, 0.0646
    dc = 1.0
    dc += _f_mead(g / a, G / a, p10, p11, p12, p13) * jnp.log10(om_m)
    dc += _f_mead(g / a, G / a, p20, p21, p22, p23)
    return dc * DC0 * (1.0 - 0.041 * f_nu)


def _dv_mead(a, om_m, f_nu, g, G):
    p30, p31, p32, p33 = -0.79, -10.17, 2.51, 6.51
    p40, p41, p42, p43 = -1.89, 0.38, 18.8, -15.87
    logom = jnp.log10(om_m)
    dv = 1.0
    dv += _f_mead(g / a, G / a, p30, p31, p32, p33) * logom
    dv += _f_mead(g / a, G / a, p40, p41, p42, p43) * logom**2
    return dv * DV0 * (1.0 + 0.763 * f_nu)


def _derivative_from_samples_jax(x, xs, fs):
    ix = jnp.argmin(jnp.abs(xs - x))
    i0 = jnp.clip(ix - 1, 0, xs.shape[0] - 3)
    idx = i0 + jnp.arange(3)
    x0, x1, x2 = jnp.take(xs, idx)
    f0, f1, f2 = jnp.take(fs, idx)
    return (
        f0 * (2.0 * x - x1 - x2) / ((x0 - x1) * (x0 - x2))
        + f1 * (2.0 * x - x0 - x2) / ((x1 - x0) * (x1 - x2))
        + f2 * (2.0 * x - x0 - x1) / ((x2 - x0) * (x2 - x1))
    )


def _tk_eh_nowiggle(k, h, wm, wb, t_cmb=2.725):
    rb = wb / wm
    s = 44.5 * jnp.log(9.83 / wm) / jnp.sqrt(1.0 + 10.0 * wb**0.75)
    alpha = 1.0 - 0.328 * jnp.log(431.0 * wm) * rb + 0.38 * jnp.log(22.3 * wm) * rb**2
    gamma = (wm / h) * (alpha + (1.0 - alpha) / (1.0 + (0.43 * k * s * h) ** 4))
    q = k * (t_cmb / 2.7) ** 2 / gamma
    L = jnp.log(2.0 * jnp.e + 1.8 * q)
    C = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L / (L + C * q**2)


def _reflect_indices(idx, n):
    period = 2 * n
    imod = jnp.mod(idx, period)
    return jnp.where(imod < n, imod, period - imod - 1)


def _gaussian_filter1d_reflect_jax(y, sigma, truncate=4.0):
    n = y.shape[0]
    offsets = jnp.arange(-(n - 1), n)
    mask = jnp.abs(offsets) <= truncate * sigma
    weights = jnp.exp(-0.5 * (offsets / sigma) ** 2) * mask
    weights = weights / jnp.sum(weights)
    base = jnp.arange(n)[:, None]
    idx = _reflect_indices(base + offsets[None, :], n).astype(jnp.int32)
    return jnp.sum(y[idx] * weights[None, :], axis=1)


def _pk_wiggle_jax(pk_lin, pk_nw, sigma):
    ratio = pk_lin / pk_nw
    smooth = _gaussian_filter1d_reflect_jax(ratio, sigma)
    return pk_lin - smooth * pk_nw


def _sigma_grid_jax(k_support, pk_cb_zk, r_grid):
    # CAMB continues its log-power lookup beyond the tabulated k range when
    # evaluating sigma(R).  Dropping that tail suppresses small-mass variance
    # and corrupts the high-redshift one-halo transition.  Estimate the local
    # asymptotic slope over the final ~0.3 dex and continue it on a fixed grid.
    log_step = jnp.log(k_support[-1] / k_support[-2])
    log_factors = jnp.linspace(log_step, jnp.log(1.0e4), 64)
    k_tail = k_support[-1] * jnp.exp(log_factors)
    logk_fit = jnp.log(k_support[-12:])
    centered_logk = logk_fit - jnp.mean(logk_fit)
    logp_fit = jnp.log(pk_cb_zk[:, -12:])
    high_k_slope = jnp.sum(
        (logp_fit - jnp.mean(logp_fit, axis=1, keepdims=True)) * centered_logk[None, :],
        axis=1,
    ) / jnp.sum(centered_logk**2)
    pk_tail = pk_cb_zk[:, -1:] * jnp.exp(high_k_slope[:, None] * log_factors)
    k_sigma = jnp.concatenate((k_support, k_tail))
    pk_sigma = jnp.concatenate((pk_cb_zk, pk_tail), axis=1)

    logk = jnp.log(k_sigma)
    W = _tophat_k(r_grid[:, None] * k_sigma[None, :])
    integrand = (
        k_sigma[None, None, :] ** 3
        * pk_sigma[:, None, :]
        * W[None, :, :] ** 2
        / (2.0 * jnp.pi**2)
    )
    sigma2 = _trapz(integrand, logk)
    return jnp.sqrt(jnp.maximum(sigma2, 0.0))


def _sigma_v_jax(k_support, pk_mm_zk):
    logk = jnp.log(k_support)
    integrand = pk_mm_zk * k_support[None, :]
    sigma2 = _trapz(integrand, logk) / (2.0 * jnp.pi**2)
    return jnp.sqrt(jnp.maximum(sigma2, 0.0)) / jnp.sqrt(3.0)


def _inverse_interp_decreasing(x_decreasing, y_increasing, x):
    # The inverse relation is only sampled on the supplied R grid.  Reduced
    # k-support can leave log(delta_c) outside that sampled sigma range; the
    # Julia implementation clamps to the corresponding R endpoint rather than
    # attempting a root solve with no bracket.
    x_clipped = jnp.clip(x, x_decreasing[-1], x_decreasing[0])
    return jnp.interp(x_clipped, x_decreasing[::-1], y_increasing[::-1])


def _compute_params_jax(
    z, a_grid, growth, agrowth, sigma_zm, r_grid, k_support, pk_mm_zk, cosmo
):
    f_nu = cosmo.Omega_nu / cosmo.Omega_m
    a = _scale_factor(z)
    om_mz = _omega_m_a(a, cosmo, False)
    g = jnp.interp(a, a_grid, growth)
    G = jnp.interp(a, a_grid, agrowth)
    dc = _dc_mead(a, om_mz, f_nu, g, G)
    dv = _dv_mead(a, om_mz, f_nu, g, G)

    logR = jnp.log(r_grid)
    logsigma = jnp.log(sigma_zm)
    logdc = jnp.log(dc)
    rnl = jax.vmap(lambda ls, ldc: jnp.exp(_inverse_interp_decreasing(ls, logR, ldc)))(
        logsigma, logdc
    )
    s8 = jax.vmap(lambda ls: jnp.exp(jnp.interp(jnp.log(8.0), logR, ls)))(logsigma)
    sigma_v = _sigma_v_jax(k_support, pk_mm_zk)
    neff = -3.0 - 2.0 * jax.vmap(_derivative_from_samples_jax, in_axes=(0, None, 0))(
        jnp.log(rnl), logR, logsigma
    )

    return HMCodeParams(
        R_nl=rnl,
        n_eff=neff,
        sigma_v=sigma_v,
        Delta_v=dv,
        delta_c=dc,
        eta=0.1281 * s8 ** (-0.3644),
        A=jnp.clip(1.875 * (1.603) ** neff, 0.5, 2.0),
        f_damp=jnp.clip(0.2696 * s8**0.9403, 1.0e-3, 0.99),
        k_star=0.05618 * s8 ** (-1.013),
        B=jnp.full_like(z, 5.196),
        k_damp=0.05699 * s8 ** (-1.089),
    )


def _params_notweaks(params: HMCodeParams):
    zeros = jnp.zeros_like(params.eta)
    ones = jnp.ones_like(params.eta)
    return HMCodeParams(
        R_nl=params.R_nl,
        n_eff=params.n_eff,
        sigma_v=params.sigma_v,
        Delta_v=params.Delta_v,
        delta_c=params.delta_c,
        eta=zeros,
        A=ones,
        f_damp=zeros,
        k_star=params.k_star,
        B=jnp.full_like(params.B, 4.0),
        k_damp=zeros,
    )


def _compute_weights_jax(M, nu_zm, amp):
    p_st, q_st = 0.3, 0.707
    g = ST_A * (1.0 + (q_st * nu_zm**2) ** (-p_st)) * jnp.exp(-q_st * nu_zm**2 / 2.0)
    wt0 = 0.5 * (nu_zm[:, 1:2] - nu_zm[:, 0:1])
    wtm = 0.5 * (nu_zm[:, 2:] - nu_zm[:, :-2])
    wt1 = 0.5 * (nu_zm[:, -1:] - nu_zm[:, -2:-1])
    wt = jnp.concatenate([wt0, wtm, wt1], axis=1)
    return (g / M[None, :]) * amp[None, :] ** 2 * wt


def _evalpoly(x, coeffs):
    y = jnp.asarray(coeffs[-1], dtype=x.dtype)
    for c in reversed(coeffs[:-1]):
        y = y * x + c
    return y


EULER_GAMMA = 0.5772156649015329
SI_SMALL = (
    1.0,
    -0.05555555555555555,
    0.0016666666666666668,
    -2.834467120181406e-5,
    3.0619243582206544e-7,
    -2.27746439867652e-9,
    1.2353110643708935e-11,
    -5.0981091545465446e-14,
    1.6537983849091297e-16,
    -4.326650129802279e-19,
    9.32044812542441e-22,
    -1.6818131176655147e-24,
    2.5787801137537893e-27,
    -3.401366616220572e-30,
    3.8999872022233505e-33,
    -3.922984005011348e-36,
    3.489798672961197e-39,
    -2.7650265596091116e-42,
    1.9636378862575867e-45,
    -1.257043527311165e-48,
    7.291002017420499e-52,
    -3.849327599400454e-55,
    1.8577001882628452e-58,
    -8.22686917863956e-62,
    3.3550504251358757e-65,
    -1.264109733422975e-68,
)
CI_INT_SMALL = (
    -0.25,
    0.010416666666666666,
    -0.0002314814814814815,
    3.1001984126984127e-6,
    -2.755731922398589e-8,
    1.7397297489890083e-10,
    -8.193389712664089e-13,
    2.9871733327421158e-15,
    -8.677337204770125e-18,
    2.0551588116560825e-20,
    -4.043996087477533e-23,
    6.715573212900493e-26,
    -9.53690870471076e-29,
    1.1713890132392279e-31,
    -1.2566625429386353e-34,
    1.1876221108921073e-37,
    -9.962228045650476e-41,
    7.467278517462879e-44,
    -5.031482118527058e-47,
    3.0640435978209645e-50,
    -1.6946206503074855e-53,
    8.549642911891504e-57,
    -3.9506856555684327e-60,
    1.6782241814065079e-63,
    -6.575898833266316e-67,
)
P_F_RAT1 = (
    0.99999999962173909991E0,
    0.36451060338631902917E3,
    0.44218548041288440874E5,
    0.22467569405961151887E7,
    0.49315316723035561922E8,
    0.43186795279670283193E9,
    0.11847992519956804350E10,
    0.45573267593795103181E9,
)
Q_F_RAT1 = (
    1.00000000000000000000E0,
    0.36651060273229347594E3,
    0.44927569814970692777E5,
    0.23285354882204041700E7,
    0.53117852017228262911E8,
    0.50335310667241870372E9,
    0.16575285015623175410E10,
    0.11746532837038341076E10,
)
R_G_RAT1 = (
    0.99999999920484901956E0,
    0.51385504875307321394E3,
    0.92293483452013810811E5,
    0.74071341863359841727E7,
    0.28142356162841356551E9,
    0.49280890357734623984E10,
    0.35524762685554302472E11,
    0.79194271662085049376E11,
    0.17942522624413898907E11,
)
S_G_RAT1 = (
    1.00000000000000000000E0,
    0.51985504708814870209E3,
    0.95292615508125947321E5,
    0.79215459679762667578E7,
    0.31977567790733781460E9,
    0.62273134702439012114E10,
    0.54570971054996441467E11,
    0.18241750166645704670E12,
    0.15407148148861454434E12,
)
P_F_ASYM_NUM = (
    0.19999999999999978257E1,
    0.22206119380434958727E4,
    0.84749007623988236808E6,
    0.13959267954823943232E9,
    0.10197205463267975592E11,
    0.30229865264524075951E12,
    0.27504053804288471142E13,
    0.21818989704686874983E13,
)
P_F_ASYM_DEN = (
    1.00000000000000000000E0,
    0.11223059690217167788E4,
    0.43685270974851313242E6,
    0.74654702140658116258E8,
    0.58580034751805687471E10,
    0.20157980379272098841E12,
    0.26229141857684496445E13,
    0.87852907334918467516E13,
)
R_G_ASYM_NUM = (
    0.59999999999999993089E1,
    0.96527746044997139158E4,
    0.56077626996568834185E7,
    0.15022667718927317198E10,
    0.19644271064733088465E12,
    0.12191368281163225043E14,
    0.31924389898645609533E15,
    0.25876053010027485934E16,
    0.12754978896268878403E16,
)
R_G_ASYM_DEN = (
    1.00000000000000000000E0,
    0.16287957674166143196E4,
    0.96636303195787870963E6,
    0.26839734750950667021E9,
    0.37388510548029219241E11,
    0.26028585666152144496E13,
    0.85134283716950697226E14,
    0.11304079361627952930E16,
    0.42519841479489798424E16,
)


def _sici_from_trig(x, sx, cx):
    t = x * x
    invt = 1.0 / t

    f_rat = (_evalpoly(invt, P_F_RAT1) / _evalpoly(invt, Q_F_RAT1)) / x
    g_rat = (_evalpoly(invt, R_G_RAT1) / _evalpoly(invt, S_G_RAT1)) * invt
    f_asym = (
        1.0 - _evalpoly(invt, P_F_ASYM_NUM) * invt / _evalpoly(invt, P_F_ASYM_DEN)
    ) / x
    g_asym = (
        1.0 - _evalpoly(invt, R_G_ASYM_NUM) * invt / _evalpoly(invt, R_G_ASYM_DEN)
    ) * invt

    f = jnp.where(t <= 144.0, f_rat, f_asym)
    g = jnp.where(t <= 144.0, g_rat, g_asym)

    si_large = jnp.pi / 2.0 - f * cx - g * sx
    ci_large = f * sx - g * cx

    si_small = x * _evalpoly(t, SI_SMALL)
    ci_small = EULER_GAMMA + jnp.log(x) + t * _evalpoly(t, CI_INT_SMALL)

    is_small = x <= 6.0
    si = jnp.where(is_small, si_small, si_large)
    ci = jnp.where(is_small, ci_small, ci_large)
    return si, ci


@jax.custom_jvp
def _sici_fast(x):
    return _sici_from_trig(x, jnp.sin(x), jnp.cos(x))


@_sici_fast.defjvp
def _sici_fast_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    sx, cx = jnp.sin(x), jnp.cos(x)
    # dSi/dx = sin(x) / x and dCi/dx = cos(x) / x.
    return _sici_from_trig(x, sx, cx), (sx / x * dx, cx / x * dx)


def _wnfw_fast_jax(x, c, ln1pc):
    x_plus = x * (1.0 + 1.0 / c)
    x_minus = x / c
    si_plus, ci_plus = _sici_fast(x_plus)
    si_minus, ci_minus = _sici_fast(x_minus)
    dsi = si_plus - si_minus
    dci = ci_plus - ci_minus
    sinc_xp = jnp.sin(x) / x_plus
    norm = ln1pc - c / (1.0 + c)
    return (dsi * jnp.sin(x_minus) + dci * jnp.cos(x_minus) - sinc_xp) / norm


def _feedback_parameters_jax(t_agn):
    theta = jnp.log10(t_agn / 10.0**7.8)
    return (
        3.44 - 0.496 * theta,
        -0.0671 - 0.0371 * theta,
        10.0 ** (13.87 + 1.81 * theta),
        -0.108 + 0.195 * theta,
        (2.01 - 0.3 * theta) * 1.0e-2,
        0.409 + 0.0224 * theta,
    )


def _assemble_pass_jax(
    k,
    z,
    cosmo,
    M,
    R,
    params,
    sigma_zm,
    nu_zm,
    pk_lin_zk,
    pk_wig_zk,
    a_grid,
    growth,
    growth_lcdm,
    tweaks=True,
    include_feedback=False,
    t_agn=10.0**7.8,
):
    rhom = _comoving_matter_density(cosmo.Omega_m)
    om_m, om_b, om_nu = cosmo.Omega_m, cosmo.Omega_b, cosmo.Omega_nu
    om_c = om_m - om_b - om_nu
    f_nu = om_nu / om_m
    feedback_profile = include_feedback and not tweaks
    amp_factor = 1.0 if feedback_profile else 1.0 - f_nu
    amp = M * amp_factor / rhom
    w1h_zm = _compute_weights_jax(M, nu_zm, amp)
    fb_B0, fb_Bz, fb_Mb0, fb_Mbz, fb_f0, fb_fz = _feedback_parameters_jax(t_agn)
    ac = _scale_factor(10.0)
    g_ac = jnp.interp(ac, a_grid, growth)
    g_lcdm_ac = jnp.interp(ac, a_grid, growth_lcdm)
    logR = jnp.log(R)
    log_rc = jnp.log(_lagrangian_radius(0.01 * M, om_m))

    def one_z(
        zz,
        sigma_m,
        nu_m,
        w1h_m,
        pk_lin,
        pk_wig,
        dc,
        dv,
        eta,
        alpha,
        kdamp,
        fdamp,
        kstar,
        sigv,
        B_base,
    ):
        a_obs = _scale_factor(zz)
        g_obs = jnp.interp(a_obs, a_grid, growth)
        dolag = (g_ac / g_lcdm_ac) * (jnp.interp(a_obs, a_grid, growth_lcdm) / g_obs)
        sig_rc = jnp.exp(jnp.interp(log_rc, logR, jnp.log(sigma_m)))
        g_target = g_obs * dc / sig_rc
        af = jnp.interp(g_target, growth, a_grid)
        zf = jnp.where(g_target >= g_obs, zz, _redshift(af))
        rv = R / dv ** (1.0 / 3.0)
        B = fb_B0 * 10.0 ** (zz * fb_Bz) if feedback_profile else B_base
        conc = B * (1.0 + zf) / (1.0 + zz) * dolag
        ln1pc = jnp.log1p(conc)
        rv_eff = rv * nu_m**eta

        W = jax.vmap(lambda rve, cc, ll: _wnfw_fast_jax(k * rve, cc, ll))(
            rv_eff, conc, ln1pc
        )
        if feedback_profile:
            Mb = fb_Mb0 * 10.0 ** (zz * fb_Mbz)
            fstar = jnp.minimum(fb_f0 * 10.0 ** (zz * fb_fz), om_b / om_m)
            fg = (om_b / om_m - fstar) * (M / Mb) ** 2 / (1.0 + (M / Mb) ** 2)
            W = (om_c / om_m + fg)[:, None] * W + fstar

        I1h = (W**2).T @ w1h_m * rhom
        safe_kstar = jnp.where(kstar > 0.0, kstar, 1.0)
        x4 = (k / safe_kstar) ** 4
        p1h_fac = jnp.where(kstar > 0.0, x4 / (1.0 + x4), 1.0)
        p1h = p1h_fac * I1h
        if tweaks:
            pk_dwl = pk_lin - (1.0 - jnp.exp(-((k * sigv) ** 2))) * pk_wig
            y = (k / kdamp) ** ND_HMCODE
            p2h = pk_dwl * (1.0 - fdamp * y / (1.0 + y))
            return (p2h**alpha + p1h**alpha) ** (1.0 / alpha)
        return pk_lin + p1h

    return jax.vmap(one_z)(
        z,
        sigma_zm,
        nu_zm,
        w1h_zm,
        pk_lin_zk,
        pk_wig_zk,
        params.delta_c,
        params.Delta_v,
        params.eta,
        params.A,
        params.k_damp,
        params.f_damp,
        params.k_star,
        params.sigma_v,
        params.B,
    )


@partial(jax.jit, static_argnames=("nM", "include_feedback"))
def _hmcode_pmm_jax_h(
    cosmo,
    z: Array,
    k: Array,
    k_support: Array,
    pk_mm_z: Array,
    pk_cb_z: Array,
    *,
    T_AGN: float = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
    include_feedback: bool = True,
) -> Array:
    """Private pure-JAX HMCode2020 kernel in h-units.

    This function assumes validated vector-redshift inputs with spectra shaped
    ``(len(z), len(k_support))``. ``nM`` and ``include_feedback`` are static JIT
    arguments.
    """
    cosmo = _normalize_cosmo(cosmo)
    z = jnp.asarray(z)
    k = jnp.asarray(k)
    k_support = jnp.asarray(k_support)
    pk_mm_z = jnp.asarray(pk_mm_z)
    pk_cb_z = jnp.asarray(pk_cb_z)

    M = jnp.exp(jnp.linspace(jnp.log(Mmin), jnp.log(Mmax), nM))
    R = _lagrangian_radius(M, cosmo.Omega_m)
    pk_mm_out = _interp_matrix_from_support_jax(k_support, pk_mm_z, k)
    sigma_zm = _sigma_grid_jax(k_support, pk_cb_z, R)
    a_grid, growth, agrowth = _growth_tables_jax(cosmo, lcdm=False)
    _, growth_lcdm, _ = _growth_tables_jax(cosmo, lcdm=True)
    params = _compute_params_jax(
        z, a_grid, growth, agrowth, sigma_zm, R, k_support, pk_mm_z, cosmo
    )
    nu_zm = params.delta_c[:, None] / sigma_zm

    omh2 = cosmo.Omega_m * cosmo.h**2
    obh2 = cosmo.Omega_b * cosmo.h**2

    tk_nw = _tk_eh_nowiggle(k, cosmo.h, omh2, obh2)
    pk_nw = k**cosmo.n_s * tk_nw**2
    dlnk = jnp.log(k[1] / k[0])
    sigma_wig = 0.25 / dlnk

    pk_wig = jax.vmap(lambda row: _pk_wiggle_jax(row, pk_nw, sigma_wig))(pk_mm_out)
    base = _assemble_pass_jax(
        k,
        z,
        cosmo,
        M,
        R,
        params,
        sigma_zm,
        nu_zm,
        pk_mm_out,
        pk_wig,
        a_grid,
        growth,
        growth_lcdm,
        tweaks=True,
        include_feedback=False,
        t_agn=T_AGN,
    )
    if include_feedback:
        params_not = _params_notweaks(params)
        den = _assemble_pass_jax(
            k,
            z,
            cosmo,
            M,
            R,
            params_not,
            sigma_zm,
            nu_zm,
            pk_mm_out,
            pk_wig,
            a_grid,
            growth,
            growth_lcdm,
            tweaks=False,
            include_feedback=False,
            t_agn=T_AGN,
        )
        num = _assemble_pass_jax(
            k,
            z,
            cosmo,
            M,
            R,
            params_not,
            sigma_zm,
            nu_zm,
            pk_mm_out,
            pk_wig,
            a_grid,
            growth,
            growth_lcdm,
            tweaks=False,
            include_feedback=True,
            t_agn=T_AGN,
        )
        base = base * (num / den)
    return base


def hmcode_pmm_jax(
    cosmo,
    z: Array,
    k: Array,
    k_support: Array,
    pk_mm_z: Array,
    pk_cb_z: Array,
    *,
    T_AGN: float = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
    include_feedback: bool = True,
) -> Array:
    """Pure-JAX HMCode2020 kernel with physical-unit inputs and output.

    ``k`` and ``k_support`` are in Mpc⁻¹. Linear and nonlinear spectra are in
    Mpc³. Shapes are fixed during compilation; ``nM`` and ``include_feedback``
    are static choices.
    """
    cosmo = _normalize_cosmo(cosmo)
    h = cosmo.h
    return (
        _hmcode_pmm_jax_h(
            cosmo,
            jnp.asarray(z),
            jnp.asarray(k) / h,
            jnp.asarray(k_support) / h,
            jnp.asarray(pk_mm_z) * h**3,
            jnp.asarray(pk_cb_z) * h**3,
            T_AGN=T_AGN,
            Mmin=Mmin,
            Mmax=Mmax,
            nM=nM,
            include_feedback=include_feedback,
        )
        / h**3
    )


def _hmcode_pmm_h(
    cosmo,
    z: Array,
    k: Array,
    pk_mm_z: Array,
    pk_cb_z: Optional[Array] = None,
    *,
    k_support: Optional[Array] = None,
    pk_cb_support_z: Optional[Array] = None,
    T_AGN: Optional[float] = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
) -> Array:
    """Private validated HMCode2020 boundary in h-units.

    For vector redshifts, spectra are shaped ``(len(z), len(k_support))`` and
    output is ``(len(z), len(k))``. If ``k_support`` is omitted, ``k`` is used as
    both support and output grid. ``pk_cb_z``/``pk_cb_support_z`` supplies the
    cold+baryon linear spectrum used for HMCode internal σ(R) quantities.

    ``k_support`` must be uniformly spaced in ``log(k)`` because HMCode's BAO
    smoothing uses a single log-grid spacing. ``k`` may be any strictly
    increasing output grid contained within the support range. Note that evaluating
    HMCode on a different output grid (``k != k_support``) inherently introduces a
    small numerical approximation (up to ~0.5%) due to internal log-log interpolation
    from the support grid to the output grid.
    """
    cosmo = _normalize_cosmo(cosmo)
    scalar_z = np.asarray(z).ndim == 0
    z_arr = _as_1d(z, "z")
    k_out = np.asarray(k, dtype=float)
    k_sup = k_out if k_support is None else np.asarray(k_support, dtype=float)
    pk_mm = np.asarray(pk_mm_z, dtype=float)
    if pk_mm.ndim == 1:
        pk_mm = pk_mm[None, :]
    if pk_cb_support_z is not None and pk_cb_z is not None:
        raise ValueError("Pass either pk_cb_z or pk_cb_support_z, not both.")
    pk_cb = pk_cb_support_z if pk_cb_support_z is not None else pk_cb_z
    pk_cb = pk_mm if pk_cb is None else np.asarray(pk_cb, dtype=float)
    if pk_cb.ndim == 1:
        pk_cb = pk_cb[None, :]
    _validate_inputs(z_arr, k_out, k_sup, pk_mm, pk_cb)
    nM_eff = _hmcode_mass_steps(nM)
    out = _hmcode_pmm_jax_h(
        cosmo,
        jnp.asarray(z_arr),
        jnp.asarray(k_out),
        jnp.asarray(k_sup),
        jnp.asarray(pk_mm),
        jnp.asarray(pk_cb),
        T_AGN=10.0**7.8 if T_AGN is None else float(T_AGN),
        Mmin=float(Mmin),
        Mmax=float(Mmax),
        nM=nM_eff,
        include_feedback=T_AGN is not None,
    )
    return out[0] if scalar_z else out


def hmcode_boost(
    cosmo: HMCodeCosmology,
    z: Array,
    k: Array,
    pk_mm_z: Array,
    pk_cb_z: Optional[Array] = None,
    **kwargs,
) -> Array:
    """Return HMCode nonlinear boost from physical-unit linear spectra."""
    scalar_z = np.asarray(z).ndim == 0
    k_support = kwargs.get("k_support")
    k_out = np.asarray(k, dtype=float)
    k_sup = k_out if k_support is None else np.asarray(k_support, dtype=float)
    pk_mm = np.asarray(pk_mm_z, dtype=float)
    if pk_mm.ndim == 1:
        pk_mm = pk_mm[None, :]
    pk_nl = hmcode_pmm(cosmo, z, k, pk_mm_z, pk_cb_z=pk_cb_z, **kwargs)
    pk_lin_out = _interp_matrix_from_support_jax(
        jnp.asarray(k_sup), jnp.asarray(pk_mm), jnp.asarray(k_out)
    )
    boost = pk_nl / (pk_lin_out[0] if scalar_z else pk_lin_out)
    return boost


def hmcode_pmm(
    cosmo: HMCodeCosmology,
    z: Array,
    k: Array,
    pk_mm_z: Array,
    pk_cb_z: Optional[Array] = None,
    *,
    k_support: Optional[Array] = None,
    pk_cb_support_z: Optional[Array] = None,
    T_AGN: Optional[float] = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
) -> Array:
    """Evaluate HMCode with physical-unit inputs and return physical ``P(k,z)``.

    Public unit contract: ``k`` and ``k_support`` are in Mpc⁻¹, while all
    spectra are in Mpc³. The internal HMCode kernel remains in h-units.
    """
    cosmo = _normalize_cosmo(cosmo)
    h = cosmo.h
    if pk_cb_support_z is not None and pk_cb_z is not None:
        raise ValueError("Pass either pk_cb_z or pk_cb_support_z, not both.")
    pk_cb = pk_cb_support_z if pk_cb_support_z is not None else pk_cb_z
    return (
        _hmcode_pmm_h(
            cosmo,
            z,
            np.asarray(k) / h,
            np.asarray(pk_mm_z) * h**3,
            None if pk_cb is None else np.asarray(pk_cb) * h**3,
            k_support=None if k_support is None else np.asarray(k_support) / h,
            T_AGN=T_AGN,
            Mmin=Mmin,
            Mmax=Mmax,
            nM=nM,
        )
        / h**3
    )


def hmcode_pmm_fast(
    cosmo: HMCodeCosmology,
    z_coarse: Array,
    z_fine: Array,
    k: Array,
    pk_mm_coarse: Array,
    pk_cb_coarse: Optional[Array] = None,
    *,
    k_support: Optional[Array] = None,
    pk_cb_support_coarse: Optional[Array] = None,
    T_AGN: Optional[float] = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
) -> Array:
    """Evaluate coarse-redshift HMCode with physical-unit inputs and output."""
    cosmo = _normalize_cosmo(cosmo)
    h = cosmo.h
    if pk_cb_support_coarse is not None and pk_cb_coarse is not None:
        raise ValueError("Pass either pk_cb_coarse or pk_cb_support_coarse, not both.")
    k_phys_support = jnp.asarray(k if k_support is None else k_support)
    pk_cb = pk_cb_support_coarse if pk_cb_support_coarse is not None else pk_cb_coarse
    pk_cb = pk_mm_coarse if pk_cb is None else pk_cb
    return (
        _hmcode_pmm_fast_h(
            cosmo,
            z_coarse,
            z_fine,
            jnp.asarray(k) / h,
            jnp.asarray(pk_mm_coarse) * h**3,
            pk_cb_coarse=jnp.asarray(pk_cb) * h**3,
            k_support=k_phys_support / h,
            T_AGN=T_AGN,
            Mmin=Mmin,
            Mmax=Mmax,
            nM=nM,
        )
        / h**3
    )


def _validate_concrete_z(z_coarse: Array, z_fine: Array):
    # Enforce minimum size on coarse grid (Akima needs >= 5 points)
    if len(z_coarse) < 5:
        raise ValueError(
            "z_coarse must have at least 5 points for Akima interpolation."
        )

    # Validate concrete (non-traced) values
    if not isinstance(z_coarse, jax.core.Tracer):
        z_c_np = np.asarray(z_coarse)
        if np.any(np.diff(z_c_np) <= 0.0):
            raise ValueError("z_coarse must be strictly increasing.")

    if not isinstance(z_fine, jax.core.Tracer):
        z_f_np = np.atleast_1d(np.asarray(z_fine))
        if len(z_f_np) > 1 and np.any(np.diff(z_f_np) <= 0.0):
            raise ValueError("z_fine must be strictly increasing.")
        # Check that fine grid lies within the coarse grid range
        z_c_np = np.asarray(z_coarse)
        if np.any(z_f_np < z_c_np[0]) or np.any(z_f_np > z_c_np[-1]):
            raise ValueError("z_fine must lie within the range of z_coarse.")


def _hmcode_pmm_fast_h(
    cosmo: HMCodeCosmology,
    z_coarse: Array,
    z_fine: Array,
    k: Array,
    pk_mm_coarse: Array,
    pk_cb_coarse: Optional[Array] = None,
    *,
    k_support: Optional[Array] = None,
    pk_cb_support_coarse: Optional[Array] = None,
    T_AGN: Optional[float] = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
) -> Array:
    """Compute HMCode2020 nonlinear Pmm using coarse grid and Akima interpolation.

    Evaluates HMCode on z_coarse using the provided pk_mm_coarse, then
    interpolates the resulting non-linear power spectrum to z_fine.

    Warning:
        This fast API is an approximation. Instead of evaluating the full non-linear
        HMCode equations on the high-fidelity `z_fine` grid, it solves HMCode on
        the coarse grid `z_coarse` and uses Akima splines to reconstruct the results.

        - Typical Errors: Redshift interpolation errors are generally small but largest
          at high k, high redshift, and in regions where the nonlinear boost factor
          evolves rapidly.
        - Recommended Coarse Grid Size:
            - `N_z_coarse = 10` is NOT precision-safe and can introduce percent-level artifacts.
            - `N_z_coarse = 50` is a reasonable speed/accuracy compromise.
            - `N_z_coarse = 100` is safer, typically guaranteeing sub-percent worst-case
              accuracy compared to full direct evaluation in studied regimes.
        - Validation: Users are advised to validate the accuracy of this fast
          path against the direct `hmcode_pmm` function for their specific redshift and
          k ranges.

    Preferred Production Pattern:
        Using this smart/coarse-grid API is the preferred production pattern:
        1. Choose `z_coarse` (typically 50-100 nodes linearly spaced).
        2. Evaluate linear transfer functions/emulators only on `z_coarse`.
        3. Run HMCode via this function on `z_coarse`.
        4. Akima interpolate the final non-linear spectrum to `z_fine`.
        This avoids running the linear/transfer emulators on the dense fine redshift grid.

    Interpolation Target Note:
        `hmcode_pmm_fast` interpolates the full nonlinear power spectrum $P(k,z)$,
        whereas `hmcode_boost_fast` interpolates the non-linear boost factor $B(k,z)$.
        Because these interpolation targets differ, they are not numerically equivalent.
        For workflows where linear theory is smooth and high accuracy on the nonlinear
        power spectrum is desired, interpolating $P(k,z)$ directly via `hmcode_pmm_fast`
        is generally recommended.
    """
    from jaxace.utils import akima_interpolation

    cosmo = _normalize_cosmo(cosmo)
    z_coarse = jnp.asarray(z_coarse)
    z_fine = jnp.asarray(z_fine)
    k = jnp.asarray(k)
    k_sup = k if k_support is None else jnp.asarray(k_support)

    pk_mm = jnp.asarray(pk_mm_coarse)
    if pk_mm.ndim == 1:
        pk_mm = pk_mm[None, :]

    if pk_cb_support_coarse is not None and pk_cb_coarse is not None:
        raise ValueError("Pass either pk_cb_coarse or pk_cb_support_coarse, not both.")
    pk_cb = pk_cb_support_coarse if pk_cb_support_coarse is not None else pk_cb_coarse
    pk_cb = pk_mm if pk_cb is None else jnp.asarray(pk_cb)
    if pk_cb.ndim == 1:
        pk_cb = pk_cb[None, :]

    _validate_concrete_z(z_coarse, z_fine)
    if not (
        isinstance(z_coarse, jax.core.Tracer)
        or isinstance(pk_mm, jax.core.Tracer)
        or isinstance(pk_cb, jax.core.Tracer)
    ):
        _validate_inputs(
            np.asarray(z_coarse),
            np.asarray(k),
            np.asarray(k_sup),
            np.asarray(pk_mm),
            np.asarray(pk_cb),
        )

    nM_eff = _hmcode_mass_steps(nM)

    Pk_nl_coarse = _hmcode_pmm_jax_h(
        cosmo,
        z_coarse,
        k,
        k_sup,
        pk_mm,
        pk_cb,
        T_AGN=10.0**7.8 if T_AGN is None else float(T_AGN),
        Mmin=float(Mmin),
        Mmax=float(Mmax),
        nM=nM_eff,
        include_feedback=T_AGN is not None,
    )

    return akima_interpolation(Pk_nl_coarse, z_coarse, z_fine)


def _piecewise_akima_interpolation(
    values: Array,
    z_coarse: Array,
    z_fine: Array,
    z_split: float,
    *,
    split_index: int,
) -> Array:
    """Interpolate with fixed-size independent Akima splines on two intervals."""
    from jaxace.utils import akima_interpolation

    n_right = len(z_coarse) - split_index + 1
    if split_index < 5 or n_right < 5:
        raise ValueError("Each two-spline segment requires at least five coarse nodes.")

    values = jnp.asarray(values)
    z_coarse = jnp.asarray(z_coarse)
    z_fine = jnp.atleast_1d(z_fine)
    z_split = jnp.asarray(z_split)

    z_left = z_coarse[:split_index]
    z_right = z_coarse[split_index - 1 :]
    values_left = values[:split_index]
    values_right = values[split_index - 1 :]

    prediction_left = akima_interpolation(
        values_left, z_left, jnp.minimum(z_fine, z_split)
    )
    prediction_right = akima_interpolation(
        values_right, z_right, jnp.maximum(z_fine, z_split)
    )
    use_left = z_fine <= z_split
    if prediction_left.ndim > 1:
        use_left = use_left[:, None]
    return jnp.where(use_left, prediction_left, prediction_right)


def _hmcode_boost_fast_h(
    cosmo: HMCodeCosmology,
    z_coarse: Array,
    z_fine: Array,
    k: Array,
    pk_mm_coarse: Array,
    pk_cb_coarse: Optional[Array] = None,
    *,
    k_support: Optional[Array] = None,
    pk_cb_support_coarse: Optional[Array] = None,
    T_AGN: Optional[float] = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
) -> Array:
    """Compute HMCode2020 nonlinear boost using coarse grid and Akima interpolation.

    Evaluates the boost on z_coarse using the provided pk_mm_coarse, then
    interpolates the resulting boost factor to z_fine.

    Warning:
        This fast API is an approximation. Instead of evaluating the full non-linear
        HMCode equations on the high-fidelity `z_fine` grid, it solves HMCode on
        the coarse grid `z_coarse` and uses Akima splines to reconstruct the results.

        - Typical Errors: Redshift interpolation errors are generally small but largest
          at high k, high redshift, and in regions where the nonlinear boost factor
          evolves rapidly.
        - Recommended Coarse Grid Size:
            - `N_z_coarse = 10` is NOT precision-safe and can introduce percent-level artifacts.
            - `N_z_coarse = 50` is a reasonable speed/accuracy compromise.
            - `N_z_coarse = 100` is safer, typically guaranteeing sub-percent worst-case
              accuracy compared to full direct evaluation in studied regimes.
        - Validation: Users are advised to validate the accuracy of this fast
          path against the direct `hmcode_boost` function for their specific redshift and
          k ranges.

    Preferred Production Pattern:
        Using this smart/coarse-grid API is the preferred production pattern:
        1. Choose `z_coarse` (typically 50-100 nodes linearly spaced).
        2. Evaluate linear transfer functions/emulators only on `z_coarse`.
        3. Run HMCode via this function on `z_coarse`.
        4. Akima interpolate the final non-linear spectrum/boost to `z_fine`.
        This avoids running the linear/transfer emulators on the dense fine redshift grid.

    Interpolation Target Note:
        `hmcode_pmm_fast` interpolates the full nonlinear power spectrum $P(k,z)$,
        whereas `hmcode_boost_fast` interpolates the non-linear boost factor $B(k,z)$.
        Because these interpolation targets differ, they are not numerically equivalent.
        For workflows where linear theory is smooth and high accuracy on the nonlinear
        power spectrum is desired, interpolating $P(k,z)$ directly via `hmcode_pmm_fast`
        is generally recommended.
    """
    from jaxace.utils import akima_interpolation

    cosmo = _normalize_cosmo(cosmo)
    z_coarse = jnp.asarray(z_coarse)
    z_fine = jnp.asarray(z_fine)
    k = jnp.asarray(k)
    k_sup = k if k_support is None else jnp.asarray(k_support)

    pk_mm = jnp.asarray(pk_mm_coarse)
    if pk_mm.ndim == 1:
        pk_mm = pk_mm[None, :]

    if pk_cb_support_coarse is not None and pk_cb_coarse is not None:
        raise ValueError("Pass either pk_cb_coarse or pk_cb_support_coarse, not both.")
    pk_cb = pk_cb_support_coarse if pk_cb_support_coarse is not None else pk_cb_coarse
    pk_cb = pk_mm if pk_cb is None else jnp.asarray(pk_cb)
    if pk_cb.ndim == 1:
        pk_cb = pk_cb[None, :]

    _validate_concrete_z(z_coarse, z_fine)
    if not (
        isinstance(z_coarse, jax.core.Tracer)
        or isinstance(pk_mm, jax.core.Tracer)
        or isinstance(pk_cb, jax.core.Tracer)
    ):
        _validate_inputs(
            np.asarray(z_coarse),
            np.asarray(k),
            np.asarray(k_sup),
            np.asarray(pk_mm),
            np.asarray(pk_cb),
        )

    nM_eff = _hmcode_mass_steps(nM)

    Pk_nl_coarse = _hmcode_pmm_jax_h(
        cosmo,
        z_coarse,
        k,
        k_sup,
        pk_mm,
        pk_cb,
        T_AGN=10.0**7.8 if T_AGN is None else float(T_AGN),
        Mmin=float(Mmin),
        Mmax=float(Mmax),
        nM=nM_eff,
        include_feedback=T_AGN is not None,
    )

    pk_lin_coarse = _interp_matrix_from_support_jax(k_sup, pk_mm, k)
    boost_coarse = Pk_nl_coarse / pk_lin_coarse

    return akima_interpolation(boost_coarse, z_coarse, z_fine)


def hmcode_boost_fast(
    cosmo: HMCodeCosmology,
    z_coarse: Array,
    z_fine: Array,
    k: Array,
    pk_mm_coarse: Array,
    pk_cb_coarse: Optional[Array] = None,
    *,
    k_support: Optional[Array] = None,
    pk_cb_support_coarse: Optional[Array] = None,
    T_AGN: Optional[float] = 10.0**7.8,
    Mmin: float = 1.0,
    Mmax: float = 1.0e18,
    nM: int = 128,
) -> Array:
    """Compute the fast HMCode boost from physical-unit linear spectra."""
    cosmo = _normalize_cosmo(cosmo)
    h = cosmo.h
    if pk_cb_support_coarse is not None and pk_cb_coarse is not None:
        raise ValueError("Pass either pk_cb_coarse or pk_cb_support_coarse, not both.")
    pk_cb = pk_cb_support_coarse if pk_cb_support_coarse is not None else pk_cb_coarse
    return _hmcode_boost_fast_h(
        cosmo,
        z_coarse,
        z_fine,
        jnp.asarray(k) / h,
        jnp.asarray(pk_mm_coarse) * h**3,
        pk_cb_coarse=None if pk_cb is None else jnp.asarray(pk_cb) * h**3,
        k_support=(None if k_support is None else jnp.asarray(k_support) / h),
        T_AGN=T_AGN,
        Mmin=Mmin,
        Mmax=Mmax,
        nM=nM,
    )
