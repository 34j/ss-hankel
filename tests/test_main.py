from typing import Any

import numpy as np
import pytest
from array_api_compat.common import to_device
from numpy.testing import assert_allclose, assert_array_less

from ss_hankel import (
    EigvalsOutsidePathWarning,
    MaxOrderTooSmallWarning,
    Method,
    SSHKwargs,
    score,
    ss_h_circle,
)
from ss_hankel.testing import asakura_example_1, asakura_example_1_eigvals


def _to_numpy(arr: Any) -> np.ndarray:
    return np.asarray(to_device(arr, "cpu"))


@pytest.mark.parametrize("method", ["hankel", "beyn"])
def test_main(xp: Any, method: Method) -> None:
    kwargs = SSHKwargs(
        num_vectors=2,
        max_order=8,
        circle_n_points=256,
        circle_radius=xp.asarray([3.3, 0.01], dtype=xp.float64),
        circle_center=xp.asarray([0.0, 2.8], dtype=xp.float64),
        method=method,
        rng=0,
    )
    eig = ss_h_circle(asakura_example_1, **kwargs)
    eigval, eigvec = eig

    assert eigval.shape == (2, 6)
    assert eigvec.shape == (2, 3, 6)
    assert eig.eigval_valid.shape == (2, 6)
    assert eig.neigval.shape == (2,)
    assert eig.s.shape == (2, 2 * 8)
    assert eig.s_valid.shape == (2, 2 * 8)

    assert int(_to_numpy(eig.neigval)[0]) == 6
    assert bool(xp.all(eig.eigval_valid[0]))
    ev0 = _to_numpy(eigval[0])
    assert_allclose(ev0[np.argsort(np.real(ev0))], asakura_example_1_eigvals(), atol=1e-10)
    assert_array_less(_to_numpy(score(asakura_example_1(eigval), eigvec))[0], 1e-8, strict=False)

    assert int(_to_numpy(eig.neigval)[1]) == 0
    assert not bool(xp.any(eig.eigval_valid[1]))
    assert bool(xp.all(xp.isnan(eigval[1])))
    assert bool(xp.all(xp.isnan(eigvec[1])))


def test_score_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="feigval should be"):
        score(np.zeros((1, 1, 2, 2)), np.zeros((2, 1)))


@pytest.mark.parametrize("method", ["hankel", "beyn"])
def test_tol_too_small(method: Method) -> None:
    with (
        pytest.warns(EigvalsOutsidePathWarning),
        pytest.warns(MaxOrderTooSmallWarning),
    ):
        ss_h_circle(
            asakura_example_1,
            num_vectors=2,
            max_order=8,
            circle_n_points=256,
            circle_radius=np.asarray(3.3),
            circle_center=np.asarray(0.0),
            method=method,
            rng=0,
            rtol=1e-20,
            atol=1e-20,
        )
