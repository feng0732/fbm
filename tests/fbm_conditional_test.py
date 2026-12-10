"""Tests for endpoint-conditioned (conditional) fractional Brownian motion.

These tests verify the contract of the conditional sampling API added to
the ``fbm`` package:

* every conditional path honors the observed endpoint exactly (error 0,
  certainly below ``1e-12``);
* the intermediate conditional mean and covariance match the exact
  Gaussian conditioning of the fBm grid on ``B(length) == endpoint``;
* the construction works for every valid grid size, Hurst value in
  ``(0, 1)``, interval length and generator method;
* ``hurst == 0.5`` recovers the classical Brownian bridge;
* the unconditional sampling interface is unchanged.
"""
# flake8: noqa
import numpy as np
import pytest

from fbm import FBM
from fbm import fbm
from fbm import fbm_conditional
from fbm import conditional_fbm
from fbm import fbm_bridge


ENDPOINT_TOL = 1e-12
MC_SAMPLES = 2500
MEAN_Z_LIMIT = 6.0
COV_REL_LIMIT = 0.15


# ---------------------------------------------------------------------------
# Exact reference law of the fBm grid conditioned on its terminal value
# ---------------------------------------------------------------------------


def grid_times(n, length):
    return np.linspace(0.0, length, n + 1)


def fbm_covariance(t, hurst):
    """Covariance kernel R_H(s, t) of standard fBm (Var B(t) = t**(2H))."""
    t = np.asarray(t, dtype=float)
    exponent = 2.0 * hurst
    return 0.5 * (
        t[:, None] ** exponent
        + t[None, :] ** exponent
        - np.abs(t[:, None] - t[None, :]) ** exponent
    )


def reference_weights(n, hurst):
    """a_i = Cov(B(t_i), B(L)) / Var(B(L)), in normalized time."""
    u = np.linspace(0.0, 1.0, n + 1)
    exponent = 2.0 * hurst
    return 0.5 * (u ** exponent + 1.0 - (1.0 - u) ** exponent)


def reference_conditional_mean(n, hurst, length, endpoint):
    t = grid_times(n, length)
    R = fbm_covariance(t, hurst)
    return endpoint * R[:, -1] / R[-1, -1]


def reference_conditional_covariance(n, hurst, length):
    t = grid_times(n, length)
    R = fbm_covariance(t, hurst)
    return R - np.outer(R[:, -1], R[:, -1]) / R[-1, -1]


def assert_conditional_moments(paths, n, hurst, length, endpoint):
    """Check empirical mean/covariance of ``paths`` against the exact law."""
    paths = np.asarray(paths, dtype=float)
    assert paths.shape == (MC_SAMPLES, n + 1)

    mean_th = reference_conditional_mean(n, hurst, length, endpoint)
    cov_th = reference_conditional_covariance(n, hurst, length)

    mean_emp = paths.mean(axis=0)
    cov_emp = np.cov(paths.T, ddof=0)

    # The anchored start and the fixed endpoint are deterministic; the
    # empirical covariance rows for those coordinates vanish to roundoff
    # (np.cov's mean subtraction can leave ~1e-27 residuals for a constant).
    assert np.all(paths[:, 0] == 0.0)
    assert np.all(paths[:, -1] == endpoint)
    assert np.allclose(mean_emp[0], 0.0, atol=1e-12)
    assert abs(mean_emp[-1] - endpoint) < ENDPOINT_TOL
    assert np.max(np.abs(cov_emp[0])) < 1e-20
    assert np.max(np.abs(cov_emp[-1])) < 1e-20

    # Conditional mean: standardized Monte Carlo error at every interior time.
    se_mean = np.sqrt(np.diag(cov_th) / paths.shape[0])
    z_mean = np.abs(mean_emp - mean_th) / np.where(se_mean > 0.0, se_mean, 1.0)
    if n > 1:
        assert np.max(z_mean[1:-1]) < MEAN_Z_LIMIT, (
            "conditional mean mismatch, max |z| = %r" % np.max(z_mean[1:-1])
        )

    # Conditional covariance: relative Frobenius error on the interior block.
    if n > 1:
        interior = slice(1, n)
        rel_cov = (
            np.linalg.norm(cov_emp[interior, interior] - cov_th[interior, interior])
            / np.linalg.norm(cov_th[interior, interior])
        )
        assert rel_cov < COV_REL_LIMIT, "conditional covariance relative error = %r" % rel_cov

    # Midpoint marginal variance in particular must match.
    if n > 1:
        mid = n // 2
        se_var = cov_th[mid, mid] * np.sqrt(2.0 / paths.shape[0])
        assert abs(cov_emp[mid, mid] - cov_th[mid, mid]) < MEAN_Z_LIMIT * se_var


# ---------------------------------------------------------------------------
# Endpoint contract and shape across the standard parameter matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", [0.0, 1.0, -2.5])
def test_conditional_fbm_grid_and_endpoint(n_good, hurst_good, length_good,
                                          fbm_method_good, endpoint):
    f = FBM(n_good, hurst_good, length_good, fbm_method_good)
    path = f.conditional_fbm(endpoint)

    assert isinstance(path, np.ndarray)
    assert path.ndim == 1
    assert path.shape == (n_good + 1,)
    assert path.dtype.kind == "f"
    assert np.all(np.isfinite(path))
    assert path[0] == 0.0
    # The observation is honored exactly (requirement: error <= 1e-12).
    assert path[-1] == endpoint
    assert abs(path[-1] - endpoint) <= ENDPOINT_TOL


@pytest.mark.parametrize("n", [1, 2, 3, 7, 64, 257])
@pytest.mark.parametrize("hurst", [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
@pytest.mark.parametrize("length", [0.1, 0.5, 1.0, 2.0, 10.0])
@pytest.mark.parametrize("method", ["daviesharte", "hosking", "cholesky"])
@pytest.mark.parametrize("endpoint", [0.0, 0.37, -1.25])
def test_conditional_endpoint_guarantee_all_valid_parameters(
        n, hurst, length, method, endpoint):
    f = FBM(n, hurst, length, method)
    path = f.conditional_fbm(endpoint)
    assert path.shape == (n + 1,)
    assert path[0] == 0.0
    assert abs(path[-1] - endpoint) <= ENDPOINT_TOL
    assert path[-1] == endpoint
    assert np.all(np.isfinite(path))


def test_conditional_endpoint_with_large_and_tiny_values():
    f = FBM(32, 0.7, 1.0, method="cholesky")
    for endpoint in (1e6, -1e6, 1e-300, 1e300):
        path = f.conditional_fbm(endpoint)
        assert path[-1] == endpoint
        assert abs(path[-1] - endpoint) <= ENDPOINT_TOL


def test_conditional_endpoint_accepts_numpy_scalars():
    f = FBM(8, 0.5, 1.0)
    assert f.conditional_fbm(np.float64(1.25))[-1] == 1.25
    assert f.conditional_fbm(np.int64(2))[-1] == 2.0
    assert f.conditional_fbm(np.float32(0.5))[-1] == np.float32(0.5)


# ---------------------------------------------------------------------------
# Exact conditional distribution (mean + covariance)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hurst", [0.25, 0.5, 0.75, 0.9])
def test_conditional_moments_cholesky(hurst):
    n, length, endpoint = 16, 1.0, 0.8
    np.random.seed(20240607)
    f = FBM(n, hurst, length, method="cholesky")
    paths = np.array([f.conditional_fbm(endpoint) for _ in range(MC_SAMPLES)])
    assert_conditional_moments(paths, n, hurst, length, endpoint)


@pytest.mark.parametrize("method", ["daviesharte", "hosking"])
def test_conditional_moments_all_generators(method):
    n, hurst, length, endpoint = 12, 0.65, 1.5, -0.4
    np.random.seed(99)
    f = FBM(n, hurst, length, method=method)
    paths = np.array([f.conditional_fbm(endpoint) for _ in range(MC_SAMPLES)])
    assert_conditional_moments(paths, n, hurst, length, endpoint)


@pytest.mark.parametrize("length", [0.5, 2.0])
@pytest.mark.parametrize("endpoint", [0.0, 1.0])
def test_conditional_moments_scale_with_length(length, endpoint):
    n, hurst = 16, 0.7
    np.random.seed(7)
    f = FBM(n, hurst, length, method="cholesky")
    paths = np.array([f.conditional_fbm(endpoint) for _ in range(MC_SAMPLES)])
    assert_conditional_moments(paths, n, hurst, length, endpoint)


# ---------------------------------------------------------------------------
# Brownian case recovers the classical Brownian bridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 16, 64])
@pytest.mark.parametrize("length", [1.0, 2.0])
@pytest.mark.parametrize("endpoint", [0.0, 0.7, -1.0])
def test_brownian_bridge_recovery(n, length, endpoint):
    np.random.seed(123)
    f = FBM(n, 0.5, length, method="daviesharte")
    paths = np.array([f.conditional_fbm(endpoint) for _ in range(MC_SAMPLES)])

    t = grid_times(n, length)
    mean_th = endpoint * t / length
    bridge_cov = np.minimum.outer(t, t) - np.outer(t, t) / length

    mean_emp = paths.mean(axis=0)
    cov_emp = np.cov(paths.T, ddof=0)

    se = np.sqrt(np.diag(bridge_cov) / MC_SAMPLES)
    z_mean = np.abs(mean_emp - mean_th) / np.where(se > 0, se, 1.0)
    if n > 1:
        assert np.max(z_mean[1:-1]) < MEAN_Z_LIMIT

        rel_cov = np.linalg.norm(
            cov_emp[1:-1, 1:-1] - bridge_cov[1:-1, 1:-1]
        ) / np.linalg.norm(bridge_cov[1:-1, 1:-1])
        assert rel_cov < COV_REL_LIMIT


def test_brownian_bridge_weights_are_linear():
    f = FBM(16, 0.5, 1.0)
    weights = f._endpoint_weights()
    np.testing.assert_allclose(weights, np.linspace(0.0, 1.0, 17), atol=1e-15)


def test_conditioning_transform_matches_bridge_formula():
    """The internal transform must equal the explicit conditioning identity."""
    n, endpoint = 10, 0.6
    f = FBM(n, 0.5, 1.0, method="cholesky")
    np.random.seed(42)
    path = f.fbm()

    conditioned = f._condition_on_endpoint(path, endpoint)
    weights = np.linspace(0.0, 1.0, n + 1)
    expected = path + (endpoint - path[-1]) * weights
    expected[-1] = endpoint

    np.testing.assert_array_equal(conditioned, expected)
    assert conditioned[-1] == endpoint


def test_zero_endpoint_bridge_defaults():
    f = FBM(32, 0.5, 1.0)
    path = f.bridge()
    assert path.shape == (33,)
    assert path[0] == 0.0
    assert path[-1] == 0.0
    np.random.seed(5)
    paths = np.array([f.bridge() for _ in range(1500)])
    # Zero-endpoint Brownian bridge has zero mean.
    assert np.max(np.abs(paths.mean(axis=0)[1:-1])) < 0.08


# ---------------------------------------------------------------------------
# API surface: methods, aliases, module-level functions and keywords
# ---------------------------------------------------------------------------


def test_class_method_and_alias_share_implementation():
    # ``fbm_bridge`` is a class-level alias of ``bridge``.
    assert FBM.fbm_bridge is FBM.bridge

    f = FBM(8, 0.7)
    p1 = f.conditional_fbm(1.0)
    p2 = f.fbm_conditional(1.0)
    p3 = f.bridge(1.0)
    p4 = f.fbm_bridge(1.0)
    for p in (p1, p2, p3, p4):
        assert p.shape == (9,)
        assert p[-1] == 1.0
    # The two sampler names produce independent draws but the same contract.
    assert p1 is not p2


@pytest.mark.parametrize("keyword", ["endpoint", "end", "end_point", "end_value",
                                    "terminal", "target", "value", "y"])
def test_endpoint_keyword_aliases(keyword):
    f = FBM(8, 0.6, method="cholesky")
    path = f.conditional_fbm(**{keyword: 0.42})
    assert path[-1] == 0.42


def test_fbm_method_gains_optional_endpoint():
    f = FBM(8, 0.5, 1.0)
    unconditional = f.fbm()
    assert unconditional.shape == (9,)
    conditioned = f.fbm(endpoint=1.5)
    assert conditioned.shape == (9,)
    assert conditioned[-1] == 1.5
    assert f.fbm(2.0)[-1] == 2.0
    assert f.fbm(end=0.25)[-1] == 0.25


def test_module_level_conditional_functions():
    p1 = fbm_conditional(32, 0.7, 1.0)
    p2 = conditional_fbm(32, 0.7, 1.0)
    assert p1.shape == p2.shape == (33,)
    assert p1[-1] == p2[-1] == 1.0

    p3 = fbm_bridge(16, 0.5)
    assert p3.shape == (17,)
    assert p3[-1] == 0.0
    p4 = fbm_bridge(16, 0.5, endpoint=2.0)
    assert p4[-1] == 2.0

    p5 = fbm_conditional(8, 0.5, end=0.5)
    assert p5[-1] == 0.5

    # The one-off fbm() keeps its old positional signature and can also
    # take an endpoint as the fifth positional argument.
    p6 = fbm(8, 0.5, 1, "cholesky")
    assert p6.shape == (9,)
    p7 = fbm(8, 0.5, 1, "cholesky", 0.75)
    assert p7[-1] == 0.75
    p8 = fbm(8, 0.5, endpoint=-1.0)
    assert p8[-1] == -1.0


def test_conditional_requires_endpoint():
    f = FBM(8, 0.5)
    with pytest.raises(TypeError):
        f.conditional_fbm()
    with pytest.raises(TypeError):
        fbm_conditional(8, 0.5)


@pytest.mark.parametrize("bad", [[1.0, 2.0], np.array([1.0, 2.0]), "not-a-number"])
def test_endpoint_validation_rejects_non_scalar(bad):
    f = FBM(8, 0.5)
    with pytest.raises((TypeError, ValueError)):
        f.conditional_fbm(bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_endpoint_validation_rejects_non_finite(bad):
    f = FBM(8, 0.5)
    with pytest.raises(ValueError):
        f.conditional_fbm(bad)


def test_unexpected_keyword_rejected():
    f = FBM(8, 0.5)
    with pytest.raises(TypeError):
        f.conditional_fbm(1.0, bogus=2)


# ---------------------------------------------------------------------------
# Generator fallback and unchanged unconditional behavior
# ---------------------------------------------------------------------------


def test_daviesharte_fallback_conditional_still_exact():
    f = FBM(5, 0.99, 1, method="daviesharte")
    with pytest.warns(Warning):
        path = f.conditional_fbm(0.5)
    assert path.shape == (6,)
    assert path[0] == 0.0
    assert path[-1] == 0.5
    assert np.all(np.isfinite(path))


def test_unconditional_endpoint_variance_unchanged():
    np.random.seed(2024)
    n, hurst, length = 32, 0.75, 1.0
    f = FBM(n, hurst, length, method="cholesky")
    endpoints = np.array([f.fbm()[-1] for _ in range(2000)])
    expected_var = length ** (2 * hurst)
    assert abs(endpoints.var(ddof=1) - expected_var) < 0.15 * expected_var
    # Unconditional calls do not pin the terminal value.
    assert np.std(endpoints) > 0.5


def test_unconditional_api_signature_and_exports():
    # The documented unconditional entry points remain available and behave.
    f = FBM(16, 0.6, 1.0, method="daviesharte")
    sample = f.fbm()
    assert isinstance(sample, np.ndarray) and len(sample) == 17
    noise = f.fgn()
    assert isinstance(noise, np.ndarray) and len(noise) == 16
    times = f.times()
    assert len(times) == 17 and times[0] == 0.0 and times[-1] == 1.0

    import fbm as fbm_package

    for name in ("FBM", "fbm", "fgn", "times", "fbm_conditional",
                 "conditional_fbm", "conditioned_fbm", "conditional",
                 "fbm_bridge"):
        assert hasattr(fbm_package, name)

    # Extra class-level aliases all enforce the endpoint contract.
    f = FBM(8, 0.6)
    assert FBM.conditioned_fbm is FBM.conditional_fbm
    assert FBM.conditional is FBM.conditional_fbm
    assert f.conditioned_fbm(0.3)[-1] == 0.3
    assert f.conditional(0.4)[-1] == 0.4
    assert fbm_package.conditioned_fbm(8, 0.6, 0.5)[-1] == 0.5
    assert fbm_package.conditional(8, 0.6, 0.6)[-1] == 0.6
