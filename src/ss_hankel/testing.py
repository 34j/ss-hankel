from typing import Any

import numpy as np
from array_api_compat import array_namespace
from numpy.typing import NDArray


def asakura_example_1(z: Any) -> Any:
    """
    Example 1 from Asakura 2009.

    Parameters
    ----------
    z : ArrayLike
        The input array of shape (...).

    Returns
    -------
    Any
        Matrix of shape (..., 3, 3).

    """
    xp = array_namespace(z)
    exp_z = xp.exp(z)
    cos_z = xp.cos(z)
    sin_z = xp.sin(z)
    return xp.stack(
        [
            xp.stack(
                [
                    2 * exp_z + cos_z - 14,
                    (z**2 - 1) * sin_z + (2 * exp_z + 14) * cos_z,
                    2 * exp_z - 14,
                ],
                axis=-1,
            ),
            xp.stack(
                [
                    (z + 3) * (exp_z - 7),
                    sin_z + (z + 3) * (exp_z - 7) * cos_z,
                    (z + 3) * (exp_z - 7),
                ],
                axis=-1,
            ),
            xp.stack([exp_z - 7, (exp_z - 7) * cos_z, exp_z - 7], axis=-1),
        ],
        axis=-2,
    )


def asakura_example_1_eigvals() -> NDArray[Any]:
    """
    The eigenvalues of example 1 from Asakura 2009.

    Returns
    -------
    NDArray[Any]
        Eigenvalues of shape (6,).

    """
    return np.asarray(
        [
            -np.pi,
            -np.pi / 2,
            0,
            np.pi / 2,
            np.log(7),
            np.pi,
        ],
    )
