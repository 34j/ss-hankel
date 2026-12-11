import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any, Literal, NotRequired, TypedDict

import array_api_random as xpr
import attrs
import numpy as np
from array_api_compat import array_namespace
from array_api_compat.common import device

Method = Literal["hankel", "beyn"]


def _get_random_matrix(
    size: tuple[int, int],
    stream: xpr.RngStream,
    xp: Any,
    rdtype: Any,
    dev: Any,
) -> Any:
    """Get a well-conditioned random complex matrix."""
    while True:
        u = xpr.uniform(stream(), (2, *size), xp=xp, device=dev, dtype=rdtype)
        m = u[0] + 1j * u[1]
        s = xp.linalg.svdvals(m)
        if float(s[-1] / s[0]) > 1e-4:
            return m


@attrs.frozen(kw_only=True)
class SSHCircleResult:
    eigval: Any
    """The eigenvalues of shape ``(*batch_shape, m_max)``, padded with ``NaN``."""
    eigvec: Any
    """The eigenvectors of shape ``(*batch_shape, n, m_max)``, padded with ``NaN``."""
    eigval_valid: Any
    """Boolean mask of shape ``(*batch_shape, m_max)`` indicating valid eigenpairs."""
    neigval: Any
    """Integer array of shape ``(*batch_shape,)`` with estimated eigenvalue counts."""
    s: Any
    """Singular values of shape ``(*batch_shape, K * L)``."""
    s_valid: Any
    """Boolean array of shape ``(*batch_shape, K * L)``."""

    # input parameters
    n: int
    """The size of the matrix."""
    circle_center: Any
    """The center of the circle of shape ``(*batch_shape,)``."""
    circle_radius: Any
    """The radius of the circle of shape ``(*batch_shape,)``."""

    def __iter__(self) -> Iterator[Any]:
        yield self.eigval
        yield self.eigvec


class SSHKwargs(TypedDict):
    num_vectors: NotRequired[int | None]
    """Number of linearly independent vectors (L), by default None."""
    max_order: NotRequired[int | None]
    """Maximum order of the moments μ_k and s_k, by default None."""
    circle_n_points: NotRequired[int]
    """Number of integration points on the circle, by default 16"""
    circle_center: NotRequired[Any]
    """The center of the circle of shape [...], by default None (0)"""
    circle_radius: NotRequired[Any]
    """The radius of the circle of shape [...], by default None (1)"""
    rtol: NotRequired[float | Literal["auto"]]
    """The relative threshold to treat eigenvalues as zero, by default "auto"
    If "auto", the threshold is determined by
    searching the largest gap of singular values"""
    atol: NotRequired[float]
    """The absolute threshold to treat eigenvalues as zero, by default 1e-6"""
    max_neigval: NotRequired[int | None]
    """The maximum number of eigenvalues to proceed calculation, by default None"""
    method: NotRequired[Method]
    """Subspace extraction method ("hankel" or "beyn"), by default "hankel"."""
    rng: NotRequired[Any]
    """Random seed, backend generator, or JAX key (passed to array-api-random), by default None."""


class MaxOrderTooSmallWarning(RuntimeWarning):
    pass


class NEigvalExceedMaxWarning(RuntimeWarning):
    pass


class EigvalsOutsidePathWarning(RuntimeWarning):
    pass


def ss_h_circle(
    f: Callable[[Any], Any],
    /,
    *,
    num_vectors: int | None = None,
    max_order: int | None = None,
    circle_n_points: int = 16,
    circle_center: Any = None,
    circle_radius: Any = None,
    rtol: float | Literal["auto"] = "auto",
    atol: float = 1e-6,
    max_neigval: int | None = None,
    method: Method = "hankel",
    rng: Any = None,
) -> SSHCircleResult:
    """
    Sakurai-Sugiura / Beyn contour integral eigensolver for circular contours.

    Parameters
    ----------
    f : Callable[[Any], Any]
        An analytic function ``F(z)``.
        Array of shape ``(circle_n_points, *circle_shape)`` is passed
        and should return an array of shape ``(circle_n_points, *batch_shape, n, n)``.
    num_vectors : int, optional
        Number of linearly independent vectors (L), by default None.
    max_order : int, optional
        Maximum order of the moments μ_k and s_k, by default None.
        The size of the moment subspace is ``num_vectors * max_order``.
    circle_n_points : int, optional
        Number of integration points on the circle, by default 16.
    circle_center : Array, optional
        The center of the circle of shape ``(*circle_shape,)``, by default None (0).
    circle_radius : Array, optional
        The radius of the circle of shape ``(*circle_shape,)``, by default None (1).
    rtol : float | Literal["auto"], optional
        The relative threshold to keep singular values, by default "auto".
        If "auto", the threshold is determined by searching the largest gap
        of log singular values.
    atol : float, optional
        The absolute threshold to keep singular values, by default 1e-6.
    max_neigval : int | None, optional
        The maximum number of eigenvalues to compute per batch item, by default None.
    method : Literal["hankel", "beyn"], optional
        Subspace reduction method ("hankel" or "beyn"), by default "hankel".
    rng : Any, optional
        Random seed, backend generator, or JAX key (passed to ``array-api-random``),
        by default None.

    Returns
    -------
    SSHCircleResult
        The eigenvalues, eigenvectors, validity masks, and singular values.

    Warnings
    --------
    MaxOrderTooSmallWarning
        The moment capacity ``max_order * num_vectors`` is too small.
    EigvalsOutsidePathWarning
        Some eigenvalues are outside the path.
    NEigvalExceedMaxWarning
        The number of eigenvalues is larger than ``max_neigval``.

    References
    ----------
    Asakura, J., Sakurai, T., Tadano, H., Ikegami, T., & Kimura, K. (2009).
    A numerical method for nonlinear eigenvalue problems using contour integrals.
    JSIAM Letters, 1, 52–55.
    https://doi.org/10.14495/jsiaml.1.52

    Beyn, W.-J. (2012).
    An integral method for solving nonlinear eigenvalue problems.
    Linear Algebra and its Applications, 436(10), 3839–3863.
    https://doi.org/10.1016/j.laa.2011.03.030

    Kravanja, P., & Van Barel, M. (1999).
    A Derivative-Free Algorithm for Computing Zeros of Analytic Functions.
    Computing (Vienna/New York), 63, 69–91.
    https://doi.org/10.1007/s006070050051

    Xiao, J., Meng, S., Zhang, C., & Zheng, C. (2016).
    Resolvent sampling based Rayleigh-Ritz method
    for large-scale nonlinear eigenvalue problems.
    Computer Methods in Applied Mechanics and Engineering, 310, 33–57.
    https://doi.org/10.1016/j.cma.2016.06.018

    """
    L = num_vectors or 1
    K = max_order or 2
    N = circle_n_points
    d = K * L
    if L < 1:
        raise ValueError(f"num_vectors={L} should be greater than 0")
    if K < 1:
        raise ValueError(f"max_order={K} should be greater than 0")
    if N < 1:
        raise ValueError(f"circle_n_points={N} should be greater than 0")
    if method not in ("hankel", "beyn"):
        raise ValueError(f"{method=} should be 'hankel' or 'beyn'")
    if rtol == "auto" and d <= 1:
        raise ValueError(f"To set rtol to 'auto', {K=} * {L=} should be greater than 1")

    stream = xpr.RngStream(rng)
    if circle_center is None and circle_radius is None:
        circle_center, circle_radius = np.asarray(0.0), np.asarray(1.0)
    ns_args: list[Any] = [x for x in (circle_center, circle_radius) if x is not None]
    xp: Any = array_namespace(*ns_args)
    dev = device(ns_args[0])
    if circle_center is None:
        circle_center = xp.zeros_like(circle_radius)
    if circle_radius is None:
        circle_radius = xp.ones_like(circle_center)
    if not bool(xp.all(xp.isfinite(circle_center))):
        raise ValueError(f"circle_center should be finite, but got {circle_center}")
    if not bool(xp.all(xp.isfinite(circle_radius))):
        raise ValueError(f"circle_radius should be finite, but got {circle_radius}")

    circle_center, circle_radius = xp.broadcast_arrays(circle_center, circle_radius)
    circle_shape, circle_ndim = circle_center.shape, circle_center.ndim
    dtype = xp.result_type(circle_center, circle_radius, 1j)
    rdtype = xp.real(xp.empty((0,), dtype=dtype, device=dev)).dtype
    theta = (2 * math.pi / N) * xp.arange(N, dtype=rdtype, device=dev)
    x = circle_center[None, ...] + circle_radius[None, ...] * xp.reshape(
        xp.exp(1j * theta), (N,) + (1,) * circle_ndim
    )

    fvals = f(x)
    if fvals.ndim < 3 or fvals.shape[0] != N:
        raise ValueError(
            f"f should return array of shape [{circle_n_points=}, ..., n, n], but got {fvals.shape}"
        )
    if fvals.shape[-1] != fvals.shape[-2]:
        raise ValueError(f"f should return batched square matrices, but got {fvals.shape}")
    if circle_ndim != fvals.ndim - 3:
        raise ValueError(
            f"{circle_center.shape=}, {circle_radius.shape=}, {fvals.shape[1:-2]=} "
            "should have the same ndim and be broadcastable"
        )
    try:
        batch_shape = xp.broadcast_shapes(circle_shape, fvals.shape[1:-2])
    except ValueError as e:
        raise ValueError(
            f"{circle_center.shape=}, {circle_radius.shape=}, {fvals.shape[1:-2]=} "
            "should be the same length and broadcastable"
        ) from e

    circle_center = xp.broadcast_to(circle_center, batch_shape)
    circle_radius = xp.broadcast_to(circle_radius, batch_shape)
    fvals = xp.broadcast_to(fvals, (N, *batch_shape, *fvals.shape[-2:]))
    n: int = fvals.shape[-1]
    if L > n:
        raise ValueError(f"num_vectors {L} should be <= matrix size {fvals.shape[-2:]=}")
    if not bool(xp.all(xp.isfinite(fvals))):
        raise ValueError("f should return finite values")

    dtype = xp.result_type(fvals, circle_center, circle_radius, 1j)
    rdtype = xp.real(xp.empty((0,), dtype=dtype, device=dev)).dtype
    B = math.prod(batch_shape)
    fvals_b = xp.permute_dims(
        xp.reshape(xp.astype(fvals, dtype, copy=False), (N, B, n, n)), (1, 0, 2, 3)
    )
    c_b, r_b = xp.reshape(circle_center, (B,)), xp.reshape(circle_radius, (B,))

    V = _get_random_matrix((n, L), stream, xp, rdtype, dev)
    X = xp.linalg.solve(fvals_b, xp.broadcast_to(V, (B, N, n, L)))
    W = (
        xp.exp(
            1j
            * xp.arange(1, 2 * K + 1, dtype=rdtype, device=dev)[:, None]
            * xp.astype(theta, rdtype, copy=False)[None, :]
        )
        / N
    )
    S = xp.reshape(W @ xp.reshape(X, (B, N, n * L)), (B, 2 * K, n, L))

    M = (
        xp.conj(xp.matrix_transpose(_get_random_matrix((n, L), stream, xp, rdtype, dev))) @ S
        if method == "hankel"
        else S
    )
    k = xp.arange(K, dtype=xp.int64, device=dev)
    idx = xp.reshape(k[:, None] + k[None, :], (K * K,))
    r = M.shape[2]
    B0 = xp.reshape(
        xp.permute_dims(xp.reshape(xp.take(M, idx, axis=1), (B, K, K, r, L)), (0, 1, 3, 2, 4)),
        (B, K * r, d),
    )
    B1 = xp.reshape(
        xp.permute_dims(xp.reshape(xp.take(M, idx + 1, axis=1), (B, K, K, r, L)), (0, 1, 3, 2, 4)),
        (B, K * r, d),
    )

    P, s, Qh = xp.linalg.svd(B0, full_matrices=False)
    if rtol == "auto":
        log_s = xp.log(xp.clip(s, min=float(xp.finfo(rdtype).smallest_normal)))
        s_valid = xp.arange(d, device=dev)[None, :] < (
            xp.argmin(xp.diff(log_s, axis=-1), axis=-1, keepdims=True) + 1
        )
    else:
        s_valid = s > rtol * s[:, :1]
    s_valid = s_valid & (s > atol) & (s > 0)
    neigvals = xp.sum(xp.astype(s_valid, xp.int64), axis=-1)
    if bool(xp.any(neigvals >= d)):
        warnings.warn(
            f"Max order capacity {d} is too small against number of eigenvalues {neigvals}",
            MaxOrderTooSmallWarning,
            stacklevel=2,
        )
    if max_neigval is not None and bool(xp.any(neigvals > max_neigval)):
        warnings.warn(
            f"Number of eigenvalues {neigvals} exceeds {max_neigval}",
            NEigvalExceedMaxWarning,
            stacklevel=2,
        )
    active = xp.where(neigvals > max_neigval, 0, neigvals) if max_neigval is not None else neigvals

    m_max = int(xp.max(active)) if B > 0 else 0
    if m_max == 0:
        ev = xp.empty((B, 0), dtype=dtype, device=dev)
        vec = xp.empty((B, n, 0), dtype=dtype, device=dev)
        ev_valid = xp.empty((B, 0), dtype=xp.bool, device=dev)
    else:
        P0, s0, Q0 = P[:, :, :m_max], s[:, :m_max], xp.conj(xp.matrix_transpose(Qh[:, :m_max, :]))
        mask = xp.arange(m_max, device=dev)[None, :] < active[:, None]
        safe_s = xp.where(mask, s0, 1.0)
        inv_sqrt_s = xp.where(mask, 1.0 / xp.sqrt(safe_s), 0.0)
        A = (
            inv_sqrt_s[:, :, None]
            * (xp.conj(xp.matrix_transpose(P0)) @ B1 @ Q0)
            * inv_sqrt_s[:, None, :]
        )
        alpha = xp.linalg.matrix_norm(A) + 2.0
        A_pad = A + xp.where(mask, 0.0, alpha[:, None])[:, :, None] * xp.eye(
            m_max, dtype=dtype, device=dev
        )

        ev_pad, Y_pad = xp.linalg.eig(A_pad)
        order = xp.argsort(
            -xp.sum(xp.abs(Y_pad) ** 2 * xp.astype(mask, rdtype)[:, :, None], axis=-2), axis=-1
        )
        ev = r_b[:, None] * xp.take_along_axis(ev_pad, order, axis=-1) + c_b[:, None]
        if bool(xp.any(mask & (xp.abs(ev - c_b[:, None]) > xp.abs(r_b[:, None]) + atol))):
            warnings.warn(
                "Some eigenvalues are outside the path.", EigvalsOutsidePathWarning, stacklevel=2
            )

        nan_c = xp.asarray(complex(math.nan, math.nan), dtype=dtype, device=dev)
        ev_valid = mask
        ev = xp.where(ev_valid, ev, nan_c)
        Y = xp.where(mask[:, :, None], xp.take_along_axis(Y_pad, order[:, None, :], axis=-1), 0.0)
        if method == "hankel":
            vec = xp.reshape(xp.permute_dims(S[:, :K], (0, 2, 1, 3)), (B, n, d)) @ (
                Q0 @ (inv_sqrt_s[:, :, None] * Y)
            )
        else:
            vec = P0[:, :n] @ (xp.where(mask, xp.sqrt(safe_s), 0.0)[:, :, None] * Y)
        norms = xp.linalg.vector_norm(vec, axis=-2, keepdims=True)
        vec = xp.where(ev_valid[:, None, :], vec / xp.where(norms > 0, norms, 1.0), nan_c)

    return SSHCircleResult(
        eigval=xp.reshape(ev, (*batch_shape, m_max)),
        eigvec=xp.reshape(vec, (*batch_shape, n, m_max)),
        eigval_valid=xp.reshape(ev_valid, (*batch_shape, m_max)),
        neigval=xp.reshape(neigvals, batch_shape),
        s=xp.reshape(s, (*batch_shape, d)),
        s_valid=xp.reshape(s_valid, (*batch_shape, d)),
        n=n,
        circle_center=circle_center,
        circle_radius=circle_radius,
    )
