fbm
===

**Support of this package has been discontinued in favor of the more robust** `stochastic <https://github.com/crflynn/stochastic>`__ **package, which includes fractional Brownian motion and multifractional Brownian motion implementations among many other stochastic processes for simulation.**

|travis| |codecov| |pypi| |pyversions|

.. |travis| image:: https://img.shields.io/travis/crflynn/fbm.svg
    :target: https://travis-ci.org/crflynn/fbm

.. |codecov| image:: https://codecov.io/gh/crflynn/fbm/branch/master/graphs/badge.svg
    :target: https://codecov.io/gh/crflynn/fbm

.. |pypi| image:: https://img.shields.io/pypi/v/fbm.svg
    :target: https://pypi.python.org/pypi/fbm

.. |pyversions| image:: https://img.shields.io/pypi/pyversions/fbm.svg
    :target: https://pypi.python.org/pypi/fbm

* Exact methods for simulating fractional Brownian motion (fBm) or fractional
  Gaussian noise (fGn) in python.
* *Approximate* simulation of multifractional Brownian motion (mBm) or
  multifractional Gaussian noise (mGn).

Installation
------------

The fbm package is available on PyPI and can be installed via pip:

.. code-block::

    pip install fbm

fractional Brownian motion
--------------------------

Fractional Brownian motion can be generated via either Hosking's method, the
Cholesky method, or the Davies-Harte method. All three methods are
theoretically exact in generating a discretely sampled fBm/fGn.

Usage:

.. code-block:: python

    from fbm import FBM


    f = FBM(n=1024, hurst=0.75, length=1, method='daviesharte')
    # or
    f = FBM(1024, 0.75)

    # Generate a fBm realization
    fbm_sample = f.fbm()

    # Generate a fGn realization
    fgn_sample = f.fgn()

    # Get the times associated with the fBm
    t_values = f.times()

where ``n`` is the number of equispaced increments desired for a fBm with Hurst
parameter ``hurst`` on the interval [0, ``length``]. Method can be
either ``'hosking'``, ``'cholesky'``, or ``'daviesharte'``. The ``fbm()``
method returns a length ``n+1`` array of discrete values for the fBm (includes
0). The ``fgn()`` method returns a length ``n`` array of fBm
increments, or fGn. The ``times()`` method returns a length ``n+1`` array of
times corresponding to the fBm realizations.

The ``n`` and ``hurst`` parameters are required. The ``length`` parameter
defaults to 1 and ``method`` defaults to ``'daviesharte'``.

For simulating multiple realizations use the FBM class provided as above. Some
intermediate values are cached for repeated simulation.

For one-off samples of fBm or fGn there are separate functions available:

.. code-block:: python

    from fbm import fbm, fgn, times


    # Generate a fBm realization
    fbm_sample = fbm(n=1024, hurst=0.75, length=1, method='daviesharte')

    # Generate a fGn realization
    fgn_sample = fgn(n=1024, hurst=0.75, length=1, method='daviesharte')

    # Get the times associated with the fBm
    t_values = times(n=1024, length=1)


conditional fractional Brownian motion
--------------------------------------

In addition to unconditional realizations, ``FBM`` can sample paths that are
conditioned on an observed terminal value ``B_H(length) = endpoint``. The
returned path lives on the same grid as ``fbm()``, starts at 0 and ends at
``endpoint`` exactly (the terminal entry is set to the observation, so the
endpoint error is zero and in particular below ``1e-12``). All interior
points retain the uncertainty of the original process conditional on that
endpoint: their conditional mean is
``endpoint * R_H(t, length) / length**(2H)`` and their mutual covariance is
the Gaussian Schur complement of the fBm covariance kernel. The
conditioning is applied as a regression transform to an exact unconditional
draw, so the result is exact for every valid ``n`` and Hurst value and
works with all three generators (including the Davies-Harte to Hosking
fallback). For ``hurst == 0.5`` the result is the ordinary Brownian bridge
ending at ``endpoint`` (with ``endpoint=0`` the standard bridge).

Usage via the class:

.. code-block:: python

    from fbm import FBM


    f = FBM(n=1024, hurst=0.75, length=1, method='daviesharte')

    # Path conditioned on B_H(1) == 1.5; path[-1] == 1.5 exactly.
    conditioned = f.conditional_fbm(endpoint=1.5)

    # Aliases and convenience entry points:
    conditioned = f.fbm_conditional(1.5)
    bridge = f.bridge()          # fBm bridge anchored at zero at both ends
    bridge = f.bridge(endpoint=1.5)
    conditioned = f.fbm(endpoint=1.5)   # optional endpoint on fbm()

The endpoint can be passed positionally or with the keyword names
``endpoint``, ``end``, ``end_point``, ``end_value``, ``terminal``,
``target``, ``value`` and ``y``. Calling ``f.fbm()`` with no endpoint is
unchanged and still returns an unconditional realization.

For one-off conditional samples there is a separate function:

.. code-block:: python

    from fbm import fbm_conditional, conditional_fbm, fbm_bridge


    # Third positional argument is the observed endpoint.
    conditioned = fbm_conditional(n=1024, hurst=0.75, endpoint=1.5, length=1)

    # ``conditional_fbm`` is an alias of ``fbm_conditional``.
    conditioned = conditional_fbm(1024, 0.75, 1.5)

    # Zero-endpoint (or arbitrary-endpoint) fBm bridge.
    bridge = fbm_bridge(n=1024, hurst=0.75)
    bridge = fbm_bridge(n=1024, hurst=0.5, endpoint=0.0)  # Brownian bridge

For simulating many conditional realizations with fixed parameters, reuse the
same ``FBM`` instance so its cached covariance / eigenvalues are reused:

.. code-block:: python

    f = FBM(n=256, hurst=0.6, length=1)
    paths = [f.conditional_fbm(endpoint=0.0) for _ in range(1000)]


For fastest performance use the Davies and Harte method. Note that the
Davies and Harte method can fail if the Hurst parameter ``hurst`` is close to
1 and there are a small amount of increments ``n``. If this occurs, a warning
is printed to the console and it will fallback to using Hosking's method to
generate the realization. See page 412 of the following paper for a more
detailed explanation:

* Wood, Andrew TA, and Grace Chan. "Simulation of stationary Gaussian processes
  in [0, 1] d." Journal of computational and graphical statistics 3, no. 4
  (1994): 409-432.


**Hosking's method:**

* Hosking, Jonathan RM. "Modeling persistence in hydrological time series
  using fractional differencing." Water resources research 20, no. 12 (1984):
  1898-1908.

**Cholesky method:**

* Asmussen, Søren. Stochastic simulation with a view towards stochastic
  processes. University of Aarhus. Centre for Mathematical Physics and
  Stochastics (MaPhySto)[MPS], 1998.

**Davies Harte method:**

* Davies, Robert B., and D. S. Harte. "Tests for Hurst effect." Biometrika 74,
  no. 1 (1987): 95-101.


multifractional Brownian motion
-------------------------------

This package supports *approximate* generation of multifractional
Brownian motion. The current method uses the Riemann–Liouville fractional
integral representation of mBm.

Usage:

.. code-block:: python

    import math
    from fbm import MBM


    # Example Hurst function with respect to time.
    def h(t):
        return 0.25 * math.sin(20*t) + 0.5

    m = MBM(n=1024, hurst=h, length=1, method='riemannliouville')
    # or
    m = MBM(1024, h)

    # Generate a mBm realization
    mbm_sample = m.mbm()

    # Generate a mGn realization
    mgn_sample = m.mgn()

    # Get the times associated with the mBm
    t_values = m.times()


The ``hurst`` argument here should be a callable that accepts one argument
and returns a float in (0, 1).

For one-off samples of mBm or mGn there are separate functions available:

.. code-block:: python

    from fbm import mbm, mgn, times


    # Define a hurst function
    def h(t):
        return 0.75 - 0.5 * t

    # Generate a mbm realization
    mbm_sample = mbm(n=1024, hurst=h, length=1, method='riemannliouville')

    # Generate a fGn realization
    mgn_sample = mgn(n=1024, hurst=h, length=1, method='riemannliouville')

    # Get the times associated with the mBm
    t_values = times(n=1024, length=1)


**Riemann-Liouville representation method:**

*Approximate* method originally proposed for fBm in

* Rambaldi, Sandro, and Ombretta Pinazza. "An accurate fractional Brownian
  motion generator." Physica A: Statistical Mechanics and its Applications 208,
  no. 1 (1994): 21-30.

Adapted to approximate mBm in

* Muniandy, S. V., and S. C. Lim. "Modeling of locally self-similar processes
  using multifractional Brownian motion of Riemann-Liouville type." Physical
  Review E 63, no. 4 (2001): 046104.
