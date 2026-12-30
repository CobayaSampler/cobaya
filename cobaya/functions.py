import logging

import numpy as np
import scipy

try:
    import numba
except (ImportError, SystemError):
    # SystemError caused usually by incompatible numpy version

    numba = None
    logging.debug("Numba not available, install it for better performance.")

    from scipy.stats import special_ortho_group

    random_SO_N = special_ortho_group.rvs

else:
    logging.getLogger("numba").setLevel(logging.ERROR)

    def random_SO_N(dim, *, random_state=None):
        """
        Draw random samples from SO(N).
        Same distribution as the scipy function, but several times faster for the
        dimensions typically used here. For a given random state the result is the same as
        for scipy < 1.16 (later versions use a different algorithm).
        Parameters
        ----------
        dim : integer
            Dimension of rotation space (N).
        random_state: generator
        Returns
        -------
        rvs : Random size N-dimensional matrices, dimension (dim, dim)

        """
        if random_state is None:
            random_state = np.random.default_rng()
        dim = int(dim)  # avoid overflow in the size for small numpy integer types
        xx = random_state.standard_normal(size=(dim + 2) * (dim - 1) // 2)
        return _rvs(dim, xx)

    @numba.njit("float64[:,::1](int64,float64[::1])", fastmath=True)
    def _rvs(dim, xx):
        # H = D P_0 P_1 ... P_{dim-2}, where D is a diagonal matrix of signs and the
        # Householder reflection P_n = I - x_n x_n^T only acts on indices >= n.
        # Accumulating from the last reflection backwards, step n only changes H[n:, n:],
        # whose first row and column are those of the identity before the step.
        H = np.empty((dim, dim))
        D = np.empty(dim)
        work = np.empty(dim)
        H[dim - 1, dim - 1] = 1.0
        det = 1.0
        ix = xx.size
        for n in range(dim - 2, -1, -1):
            m = dim - n - 1
            ix -= m + 1
            x0 = xx[ix]
            x = xx[ix + 1 : ix + 1 + m]
            tail2 = 0.0
            for i in range(m):
                tail2 += x[i] ** 2
            D[n] = 1.0 if x0 >= 0 else -1.0
            det *= -D[n]
            x0 += D[n] * np.sqrt(x0**2 + tail2)
            norm = np.sqrt(2 / (x0**2 + tail2))
            x0 *= norm
            # w = x^T H[n+1:, n+1:], looping by rows so memory access is contiguous
            w = work[:m]
            w[:] = 0.0
            for i in range(m):
                x[i] *= norm
                row = H[n + 1 + i, n + 1 :]
                for j in range(m):
                    w[j] += x[i] * row[j]
            H[n, n] = 1 - x0**2
            for j in range(m):
                H[n, n + 1 + j] = -x0 * w[j]
            for i in range(m):
                H[n + 1 + i, n] = -x[i] * x0
                row = H[n + 1 + i, n + 1 :]
                for j in range(m):
                    row[j] -= x[i] * w[j]
        D[dim - 1] = det
        for i in range(dim):
            for j in range(dim):
                H[i, j] *= D[i]
        return H


def chi_squared(c_inv, delta):
    """
    Compute chi squared, i.e. delta.T @ c_inv @ delta

    :param c_inv: symmetric positive definite inverse covariance matrix
    :param delta: 1D array
    :return: delta.T @ c_inv @ delta
    """
    if len(delta) < 1500:
        return c_inv.dot(delta).dot(delta)
    else:
        # use symmetry
        return scipy.linalg.blas.dsymv(
            alpha=1.0, a=c_inv if np.isfortran(c_inv) else c_inv.T, x=delta, lower=0
        ).dot(delta)


def inverse_cholesky(cov):
    """
    Get inverse of Cholesky decomposition

    :param cov: symmetric positive definite matrix
    :return: L^{-1} where cov = L L^T
    """
    cholesky = np.linalg.cholesky(cov)
    return scipy.linalg.lapack.dtrtri(cholesky, lower=True)[0]
