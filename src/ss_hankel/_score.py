from typing import Any

from array_api_compat import array_namespace


def score(feigval: Any, eigvec: Any, /, ord: Any = None) -> Any:
    """
    Compute the accuracy of the solution of the eigenvalue problem.

    |F(λ)v|/|F(λ)||v|

    Parameters
    ----------
    feigval : ArrayLike
        The function evaluated at the eigenvalues (..., n_eig, n, n).
    eigvec : ArrayLike
        The eigenvectors of shape (..., n, n_eig).
    ord : Any, optional
        Order of the norm to be passed to vector_norm / matrix_norm, by default None.

    Returns
    -------
    Any
        The score of the solution.

    """
    if not (
        feigval.ndim >= 3
        and eigvec.ndim >= 2
        and feigval.shape[-2] == feigval.shape[-1] == eigvec.shape[-2]
        and feigval.shape[-3] == eigvec.shape[-1]
        and feigval.shape[:-3] == eigvec.shape[:-2]
    ):
        raise ValueError(
            "feigval should be of shape (..., n_eig, n, n)"
            " and eigvec should be of shape (..., n, n_eig), "
            f"but got {feigval.shape=} and {eigvec.shape=}"
        )

    xp = array_namespace(feigval, eigvec)
    eigvec_t = xp.matrix_transpose(eigvec)
    vec_ord = 2 if ord is None else ord
    mat_norm = (
        xp.linalg.matrix_norm(feigval) if ord is None else xp.linalg.matrix_norm(feigval, ord=ord)
    )
    return (
        xp.linalg.vector_norm(xp.matmul(feigval, eigvec_t[..., None])[..., 0], ord=vec_ord, axis=-1)
        / xp.linalg.vector_norm(eigvec_t, ord=vec_ord, axis=-1)
        / mat_norm
    )
