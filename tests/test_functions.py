import numpy as np
import pytest

from cobaya import functions
from cobaya.functions import random_SO_N


def _householder_SO_N(dim, random_state):
    # Direct (slow) implementation, as in scipy before it switched to using QR
    H = np.eye(dim)
    D = np.ones(dim)
    for n in range(dim - 1):
        x = random_state.standard_normal(size=dim - n)
        D[n] = 1 if x[0] >= 0 else -1
        x[0] += D[n] * np.linalg.norm(x)
        H[:, n:] -= 2 * np.outer(H[:, n:] @ x, x) / (x @ x)
    D[-1] = (-1) ** (dim - 1) * D[:-1].prod()
    return D[:, np.newaxis] * H


@pytest.mark.parametrize("dim", (2, 3, 4, 7, 30, 101))
def test_random_SO_N_is_rotation(dim):
    R = random_SO_N(dim, random_state=np.random.default_rng(dim))
    assert R.shape == (dim, dim)
    assert np.allclose(R @ R.T, np.eye(dim), rtol=0, atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1)


@pytest.mark.skipif(functions.numba is None, reason="requires numba")
@pytest.mark.parametrize("dim", (1, 2, 3, 4, 7, 30, 101))
def test_random_SO_N_matches_direct(dim):
    random_state = np.random.default_rng(dim)
    random_state_direct = np.random.default_rng(dim)
    # repeat to check that the same random numbers are consumed
    for _ in range(3):
        R = random_SO_N(dim, random_state=random_state)
        direct = _householder_SO_N(dim, random_state_direct)
        assert np.allclose(R, direct, rtol=0, atol=1e-12)


@pytest.mark.skipif(functions.numba is None, reason="requires numba")
def test_random_SO_N_small_int_type():
    R = random_SO_N(np.int8(100), random_state=np.random.default_rng(1))
    assert np.array_equal(R, random_SO_N(100, random_state=np.random.default_rng(1)))
