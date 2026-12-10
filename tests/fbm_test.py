"""Test the FBM class."""
# flake8: noqa
import pytest

import numpy as np

from fbm import FBM
from fbm import fbm
from fbm import fgn
from fbm import times


def test_FBM_init(n_good, hurst_good, length_good, fbm_method_good):
    f = FBM(n_good, hurst_good, length_good, fbm_method_good)
    print(str(f))
    print(repr(f))


def test_FBM_init_n_bad(n_bad, hurst_good, length_good, fbm_method_good):
    with pytest.raises((TypeError, ValueError)):
        f = FBM(n_bad, hurst_good, length_good, fbm_method_good)


def test_FBM_init_hurst_bad(n_good, hurst_bad, length_good, fbm_method_good):
    with pytest.raises((TypeError, ValueError)):
        f = FBM(n_good, hurst_bad, length_good, fbm_method_good)


def test_FBM_init_length_bad(n_good, hurst_good, length_bad, fbm_method_good):
    with pytest.raises((TypeError, ValueError)):
        f = FBM(n_good, hurst_good, length_bad, fbm_method_good)


def test_FBM_init_method_bad(n_good, hurst_good, length_good, method_bad):
    with pytest.raises((TypeError, ValueError)):
        f = FBM(n_good, hurst_good, length_good, method_bad)


def test_FBM_fbm(n_good, hurst_good, length_good, fbm_method_good):
    f = FBM(n_good, hurst_good, length_good, fbm_method_good)
    fbm_sample = f.fbm()
    assert isinstance(fbm_sample, np.ndarray)
    assert len(fbm_sample) == n_good + 1


def test_FBM_fgn(n_good, hurst_good, length_good, fbm_method_good):
    f = FBM(n_good, hurst_good, length_good, fbm_method_good)
    fgn_sample = f.fgn()
    assert isinstance(fgn_sample, np.ndarray)
    assert len(fgn_sample) == n_good


def test_FBM_times(n_good, hurst_good, length_good, fbm_method_good):
    f = FBM(n_good, hurst_good, length_good, fbm_method_good)
    ts = f.times()
    assert isinstance(ts, np.ndarray)
    assert len(ts) == n_good + 1


def test_FBM_method_fallback(n_fallback, hurst_fallback):
    f = FBM(5, 0.99, 1, method="daviesharte")
    with pytest.warns(Warning):
        sample = f.fbm()


def test_fbm(n_good, hurst_good, length_good, fbm_method_good):
    fbm_sample = fbm(n_good, hurst_good, length_good, fbm_method_good)
    assert isinstance(fbm_sample, np.ndarray)
    assert len(fbm_sample) == n_good + 1


def test_fgn(n_good, hurst_good, length_good, fbm_method_good):
    fgn_sample = fgn(n_good, hurst_good, length_good, fbm_method_good)
    assert isinstance(fgn_sample, np.ndarray)
    assert len(fgn_sample) == n_good


def test_times(n_good, length_good):
    ts = times(n_good, length_good)
    assert isinstance(ts, np.ndarray)
    assert len(ts) == n_good + 1


# Reference values computed with 60-digit precision from the defining
# second difference 0.5 * ((k-1)^2H - 2k^2H + (k+1)^2H).
LONG_LAG_AUTOCOV = {
    (0.25, 100000): -3.95284707533400101e-09,
    (0.25, 10000000): -3.95284707521048636e-12,
    (0.25, 100000000): -1.24999999999999997e-13,
    (0.75, 100000): 1.18585412257055382e-03,
    (0.75, 10000000): 1.18585412256314295e-04,
    (0.75, 100000000): 3.75000000000000035e-05,
}


def test_FBM_autocovariance_long_lag_accuracy():
    """Long-range autocovariance must not suffer cancellation."""
    for (hurst, lag), ref in LONG_LAG_AUTOCOV.items():
        f = FBM(4, hurst)
        got = f._autocovariance(lag)
        assert abs(got - ref) / abs(ref) < 1e-7


def test_FBM_autocovariance_long_lag_sign():
    """Correlation sign: persistent H > 1/2 positive, anti-persistent negative."""
    for lag in (100000, 1000000, 100000000):
        assert FBM(4, 0.75)._autocovariance(lag) > 0
        assert FBM(4, 0.25)._autocovariance(lag) < 0


def test_FBM_autocovariance_white_noise_limit():
    """H = 1/2 gives exactly zero autocovariance at any nonzero lag."""
    f = FBM(4, 0.5)
    assert f._autocovariance(0) == 1.0
    for lag in (1, 2, 100, 100000, 100000000):
        assert f._autocovariance(lag) == 0.0
