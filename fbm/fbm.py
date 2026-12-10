"""Generate realizations of fractional Brownian motion."""
import warnings

import numpy as np


# Sentinel used to distinguish "argument not supplied" from an explicit
# ``None`` (which is not a valid endpoint observation).
_UNSET = object()

# Accepted keyword names for the observed terminal value, in addition to the
# canonical ``endpoint`` keyword.
_ENDPOINT_ALIASES = (
    "end_point",
    "end",
    "end_value",
    "terminal",
    "target",
    "value",
    "y",
)


class FBM(object):
    """The FBM class.

    After instantiating with n = number of increments, hurst parameter, length
    of realization (default = 1) and method of generation
    (default daviesharte), call fbm() for fBm, fgn()
    for fGn, or times() to get corresponding time values.
    """

    def __init__(self, n, hurst, length=1, method="daviesharte"):
        """Instantiate the FBM."""
        self._methods = {"daviesharte": self._daviesharte, "cholesky": self._cholesky, "hosking": self._hosking}
        self.n = n
        self.hurst = hurst
        self.length = length
        self.method = method
        self._fgn = self._methods[self.method]
        # Some reusable values to speed up Monte Carlo.
        self._cov = None
        self._eigenvals = None
        self._C = None
        # Flag if some params get changed
        self._changed = False

    def __str__(self):
        """Str method."""
        return (
            "fBm ("
            + str(self.method)
            + ") on [0, "
            + str(self.length)
            + "] with Hurst value "
            + str(self.hurst)
            + " and "
            + str(self.n)
            + " increments"
        )

    def __repr__(self):
        """Repr method."""
        return (
            "FBM(n="
            + str(self.n)
            + ", hurst="
            + str(self.hurst)
            + ", length="
            + str(self.length)
            + ', method="'
            + str(self.method)
            + '")'
        )

    @property
    def n(self):
        """Get the number of increments."""
        return self._n

    @n.setter
    def n(self, value):
        if not isinstance(value, int) or value <= 0:
            raise TypeError("Number of increments must be a positive int.")
        self._n = value
        self._changed = True

    @property
    def hurst(self):
        """Hurst parameter."""
        return self._hurst

    @hurst.setter
    def hurst(self, value):
        if not isinstance(value, float) or value <= 0 or value >= 1:
            raise ValueError("Hurst parameter must be in interval (0, 1).")
        self._hurst = value
        self._changed = True

    @property
    def length(self):
        """Get the length of process."""
        return self._length

    @length.setter
    def length(self, value):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError("Length of fbm must be greater than 0.")
        self._length = value
        self._changed = True

    @property
    def method(self):
        """Get the algorithm used to generate."""
        return self._method

    @method.setter
    def method(self, value):
        if value not in self._methods:
            raise ValueError("Method must be 'daviesharte', 'hosking' or 'cholesky'.")
        self._method = value
        self._fgn = self._methods[self.method]
        self._changed = True

    def fbm(self, endpoint=_UNSET, **kwargs):
        """Sample the fractional Brownian motion.

        Called with no arguments this returns an unconditional fBm
        realization, exactly as in previous versions. Pass a scalar
        ``endpoint`` (or one of the alias keywords accepted by
        :meth:`conditional_fbm`) to instead draw a path from the fBm law
        conditioned on ``B(length) == endpoint``.
        """
        path = np.insert(self.fgn().cumsum(), [0], 0)
        if endpoint is _UNSET and not kwargs:
            return path
        endpoint = self._resolve_endpoint(endpoint, kwargs)
        return self._condition_on_endpoint(path, endpoint)

    def conditional_fbm(self, endpoint=_UNSET, **kwargs):
        """Sample fBm conditioned on an observed terminal value.

        Returns a length ``n + 1`` array on the same grid as :meth:`fbm`,
        with ``path[0] == 0.0`` and ``path[-1] == endpoint`` (the terminal
        entry is set to the observation exactly, so the endpoint error is
        zero to floating-point precision and in particular below ``1e-12``).

        The interior points follow the law of the original fractional
        Brownian motion ``B_H`` on ``[0, length]`` conditioned on
        ``B_H(length) = endpoint``. With the fBm covariance kernel

        .. math::

            R_H(s, t) = \\frac{1}{2}\\left(s^{2H} + t^{2H} - |s - t|^{2H}\\right),

        the conditional mean at grid time ``t_i`` is
        ``endpoint * R_H(t_i, length) / length**(2H)`` and the conditional
        covariance is the Schur complement
        ``R_H(t_i, t_j) - R_H(t_i, length) * R_H(t_j, length) / length**(2H)``.

        The conditioning is applied as a Gaussian regression transform to an
        exact unconditional draw of the discretized fBm produced by the
        configured generator (Davies-Harte, Hosking or Cholesky), so the
        conditional grid distribution is exact for every valid ``n`` and
        Hurst value in ``(0, 1)``. For ``hurst == 0.5`` the regression
        weights are ``t_i / length = i / n`` and the result is the ordinary
        Brownian bridge ending at ``endpoint`` (a zero endpoint gives the
        standard Brownian bridge).

        The endpoint may be given positionally or by keyword; besides
        ``endpoint`` the keywords ``end``, ``end_point``, ``end_value``,
        ``terminal``, ``target``, ``value`` and ``y`` are accepted.
        """
        endpoint = self._resolve_endpoint(endpoint, kwargs)
        return self._condition_on_endpoint(self.fbm(), endpoint)

    def fbm_conditional(self, endpoint=_UNSET, **kwargs):
        """Alias for :meth:`conditional_fbm`."""
        return self.conditional_fbm(endpoint, **kwargs)

    # Additional descriptive aliases for the conditional sampler.
    conditioned_fbm = conditional_fbm
    conditional = conditional_fbm

    def bridge(self, endpoint=_UNSET, **kwargs):
        """Sample an fBm bridge, i.e. fBm conditioned on ``B(length)``.

        With no arguments the bridge is anchored at zero at both ends. Any
        scalar terminal observation may be supplied, exactly as for
        :meth:`conditional_fbm` (including the alias keyword names).
        """
        if endpoint is _UNSET and not kwargs:
            endpoint = 0.0
        return self.conditional_fbm(endpoint, **kwargs)

    # Descriptive alias for the bridge entry point.
    fbm_bridge = bridge

    def _endpoint_weights(self):
        """Regression weights ``a_i = Cov(B(t_i), B(L)) / Var(B(L))``.

        Computing the kernel in normalized time ``u_i = t_i / L`` makes the
        weights independent of the interval length and avoids overflow for
        very large ``length``::

            a_i = 0.5 * (u_i**(2H) + 1 - (1 - u_i)**(2H))

        For ``H = 1/2`` this is exactly ``u_i = i / n``, the linear drift of
        the classical Brownian bridge.
        """
        u = np.linspace(0.0, 1.0, self.n + 1)
        if self.hurst == 0.5:
            return u
        exponent = 2.0 * self.hurst
        return 0.5 * (np.power(u, exponent) + 1.0 - np.power(1.0 - u, exponent))

    @staticmethod
    def _coerce_endpoint(endpoint):
        """Validate an endpoint observation and convert it to a finite float."""
        if isinstance(endpoint, bool):
            value = float(endpoint)
        elif isinstance(endpoint, (int, float, np.number)):
            value = float(endpoint)
        else:
            array = np.asarray(endpoint)
            if array.ndim != 0:
                raise ValueError(
                    "Endpoint observation must be a scalar, got an array "
                    "with shape " + str(array.shape) + "."
                )
            value = float(array)
        if not np.isfinite(value):
            raise ValueError("Endpoint observation must be finite.")
        return value

    def _resolve_endpoint(self, endpoint, kwargs):
        """Normalize the endpoint argument and accepted alias keywords."""
        if endpoint is not _UNSET:
            if kwargs:
                raise TypeError(
                    "Unexpected keyword argument(s) "
                    + ", ".join(sorted(kwargs))
                    + "; the endpoint was already supplied."
                )
            return self._coerce_endpoint(endpoint)

        for name in _ENDPOINT_ALIASES:
            if name in kwargs:
                value = kwargs.pop(name)
                if kwargs:
                    raise TypeError(
                        "Multiple endpoint observations given via "
                        + ", ".join(sorted([name] + list(kwargs)))
                        + "."
                    )
                return self._coerce_endpoint(value)

        if kwargs:
            raise TypeError(
                "Unexpected keyword argument(s): " + ", ".join(sorted(kwargs))
            )
        raise TypeError(
            "Conditional fBm sampling requires an endpoint observation; "
            "pass it as the first argument or as ``endpoint=...``."
        )

    def _condition_on_endpoint(self, path, endpoint):
        """Condition an unconditional grid path on its terminal value.

        For a centered Gaussian vector ``X`` whose last coordinate is the
        observed endpoint, the Gaussian conditioning (regression) identity

        .. math::

            X^{cond} = X + (y - X_n) \\frac{\\mathrm{Cov}(X, X_n)}
                                             {\\mathrm{Var}(X_n)}

        produces a draw from ``X | X_n = y``. The final coordinate is then
        overwritten with ``y`` so the constraint is honored exactly.
        """
        weights = self._endpoint_weights()
        conditioned = path + (endpoint - path[-1]) * weights
        conditioned[-1] = endpoint
        return conditioned

    def fgn(self):
        """Sample the fractional Gaussian noise."""
        scale = (1.0 * self.length / self.n) ** self.hurst
        gn = np.random.normal(0.0, 1.0, self.n)

        # If hurst == 1/2 then just return Gaussian noise
        if self.hurst == 0.5:
            return gn * scale
        else:
            fgn = self._fgn(gn)

        # Scale to interval [0, L]
        return fgn * scale

    def times(self):
        """Get times associated with the fbm/fgn samples."""
        return np.linspace(0, self.length, self.n + 1)

    def _autocovariance(self, k):
        """Autocovariance for fgn."""
        return 0.5 * (abs(k - 1) ** (2 * self.hurst) - 2 * abs(k) ** (2 * self.hurst) + abs(k + 1) ** (2 * self.hurst))

    def _daviesharte(self, gn):
        """Generate a fgn realization using Davies-Harte method.

        Uses Davies and Harte method (exact method) from:
        Davies, Robert B., and D. S. Harte. "Tests for Hurst effect."
        Biometrika 74, no. 1 (1987): 95-101.

        Can fail if n is small and hurst close to 1. Falls back to Hosking
        method in that case. See:

        Wood, Andrew TA, and Grace Chan. "Simulation of stationary Gaussian
        processes in [0, 1] d." Journal of computational and graphical
        statistics 3, no. 4 (1994): 409-432.
        """
        # Monte carlo consideration
        if self._eigenvals is None or self._changed:
            # Generate the first row of the circulant matrix
            row_component = [self._autocovariance(i) for i in range(1, self.n)]
            reverse_component = list(reversed(row_component))
            row = [self._autocovariance(0)] + row_component + [0] + reverse_component

            # Get the eigenvalues of the circulant matrix
            # Discard the imaginary part (should all be zero in theory so
            # imaginary part will be very small)
            self._eigenvals = np.fft.fft(row).real
            self._changed = False

        # If any of the eigenvalues are negative, then the circulant matrix
        # is not positive definite, meaning we cannot use this method. This
        # occurs for situations where n is low and H is close to 1.
        # Fall back to using the Hosking method. See the following for a more
        # detailed explanation:
        #
        # Wood, Andrew TA, and Grace Chan. "Simulation of stationary Gaussian
        #     processes in [0, 1] d." Journal of computational and graphical
        #     statistics 3, no. 4 (1994): 409-432.
        if np.any([ev < 0 for ev in self._eigenvals]):
            warnings.warn(
                "Combination of increments n and Hurst value H "
                "invalid for Davies-Harte method. Reverting to Hosking method."
                " Occurs when n is small and Hurst is close to 1. "
            )
            # Set method to hosking for future samples.
            self.method = "hosking"
            # Don"t need to store eigenvals anymore.
            self._eigenvals = None
            return self._hosking(gn)

        # Generate second sequence of i.i.d. standard normals
        gn2 = np.random.normal(0.0, 1.0, self.n)

        # Resulting sequence from matrix multiplication of positive definite
        # sqrt(C) matrix with fgn sample can be simulated in this way.
        w = np.zeros(2 * self.n, dtype=complex)
        for i in range(2 * self.n):
            if i == 0:
                w[i] = np.sqrt(self._eigenvals[i] / (2 * self.n)) * gn[i]
            elif i < self.n:
                w[i] = np.sqrt(self._eigenvals[i] / (4 * self.n)) * (gn[i] + 1j * gn2[i])
            elif i == self.n:
                w[i] = np.sqrt(self._eigenvals[i] / (2 * self.n)) * gn2[0]
            else:
                w[i] = np.sqrt(self._eigenvals[i] / (4 * self.n)) * (gn[2 * self.n - i] - 1j * gn2[2 * self.n - i])

        # Resulting z is fft of sequence w. Discard small imaginary part (z
        # should be real in theory).
        z = np.fft.fft(w)
        fgn = z[: self.n].real
        return fgn

    def _cholesky(self, gn):
        """Generate a fgn realization using the Cholesky method.

        Uses Cholesky decomposition method (exact method) from:
        Asmussen, S. (1998). Stochastic simulation with a view towards
        stochastic processes. University of Aarhus. Centre for Mathematical
        Physics and Stochastics (MaPhySto)[MPS].
        """
        # Monte carlo consideration
        if self._C is None or self._changed:
            # Generate covariance matrix
            G = np.zeros([self.n, self.n])
            for i in range(self.n):
                for j in range(i + 1):
                    G[i, j] = self._autocovariance(i - j)

            # Cholesky decomposition
            self._C = np.linalg.cholesky(G)
            self._changed = False

        # Generate fgn
        fgn = np.dot(self._C, np.array(gn).transpose())
        fgn = np.squeeze(fgn)
        return fgn

    def _hosking(self, gn):
        """Generate a fGn realization using Hosking's method.

        Method of generation is Hosking's method (exact method) from his paper:
        Hosking, J. R. (1984). Modeling persistence in hydrological time series
        using fractional differencing. Water resources research, 20(12),
        1898-1908.
        """
        fgn = np.zeros(self.n)
        phi = np.zeros(self.n)
        psi = np.zeros(self.n)
        # Monte carlo consideration
        if self._cov is None or self._changed:
            self._cov = np.array([self._autocovariance(i) for i in range(self.n)])
            self._changed = False

        # First increment from stationary distribution
        fgn[0] = gn[0]
        v = 1
        phi[0] = 0

        # Generate fgn realization with n increments of size 1
        for i in range(1, self.n):
            phi[i - 1] = self._cov[i]
            for j in range(i - 1):
                psi[j] = phi[j]
                phi[i - 1] -= psi[j] * self._cov[i - j - 1]
            phi[i - 1] /= v
            for j in range(i - 1):
                phi[j] = psi[j] - phi[i - 1] * psi[i - j - 2]
            v *= 1 - phi[i - 1] * phi[i - 1]
            for j in range(i):
                fgn[i] += phi[j] * fgn[i - j - 1]
            fgn[i] += np.sqrt(v) * gn[i]

        return fgn


def fbm(n, hurst, length=1, method="daviesharte", endpoint=_UNSET):
    """One off sample of fBm.

    With no ``endpoint`` argument an unconditional realization is returned.
    If a scalar ``endpoint`` is supplied the path is sampled from the fBm
    law conditioned on ``B(length) == endpoint``; see :func:`fbm_conditional`
    for details.
    """
    f = FBM(n, hurst, length, method)
    if endpoint is _UNSET:
        return f.fbm()
    return f.conditional_fbm(endpoint)


def fbm_conditional(n, hurst, endpoint=_UNSET, length=1, method="daviesharte", **kwargs):
    """One off sample of fBm conditioned on an observed endpoint.

    Returns a length ``n + 1`` path on the grid
    ``times(n, length) = linspace(0, length, n + 1)`` with
    ``path[0] == 0`` and ``path[-1] == endpoint`` exactly. The interior
    points have the conditional fBm distribution given
    ``B_H(length) = endpoint`` (correct conditional mean and covariance for
    every valid ``n`` and Hurst value); for ``hurst == 0.5`` this is the
    ordinary Brownian bridge to ``endpoint``.

    The endpoint is the third positional argument. The alias keywords
    ``end``, ``end_point``, ``end_value``, ``terminal``, ``target``,
    ``value`` and ``y`` are also accepted.
    """
    f = FBM(n, hurst, length, method)
    return f.conditional_fbm(endpoint, **kwargs)


def conditional_fbm(n, hurst, endpoint=_UNSET, length=1, method="daviesharte", **kwargs):
    """Alias for :func:`fbm_conditional`."""
    return fbm_conditional(n, hurst, endpoint, length, method, **kwargs)


def conditioned_fbm(n, hurst, endpoint=_UNSET, length=1, method="daviesharte", **kwargs):
    """Alias for :func:`fbm_conditional`."""
    return fbm_conditional(n, hurst, endpoint, length, method, **kwargs)


# Shortest alias for the one-off conditional sampler.
conditional = conditional_fbm


def fbm_bridge(n, hurst, endpoint=0.0, length=1, method="daviesharte"):
    """One off sample of an fBm bridge (conditional fBm to ``endpoint``).

    With the default ``endpoint=0`` this is the fBm bridge anchored at both
    ends; for ``hurst == 0.5`` it is the standard Brownian bridge.
    """
    return fbm_conditional(n, hurst, endpoint, length, method)


def fgn(n, hurst, length=1, method="daviesharte"):
    """One off sample of fGn."""
    f = FBM(n, hurst, length, method)
    return f.fgn()


def times(n, length=1):
    """Generate the times associated with increments n and length."""
    return np.linspace(0, length, n + 1)
