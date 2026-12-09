"""
Tests for the nautilus sampler: posteriors and evidences against analytic results,
non-uniform and external priors, resuming, prior-only runs and MPI parallelisation,
load-balanced or not.
"""

import os
import warnings
from time import process_time, sleep, time

import numpy as np
import pytest
from flaky import flaky
from scipy import stats

from cobaya import Likelihood, mpi, run
from cobaya.log import LoggedError, get_logger
from cobaya.model import get_model
from cobaya.sampler import get_sampler
from cobaya.samplers.nautilus.nautilus import BalancedPool
from cobaya.tools import KL_norm, load_DataFrame
from cobaya.yaml import yaml_load_file

from .common_sampler import KL_tolerance, generate_random_info
from .conftest import install_test_wrapper

pytestmark = pytest.mark.mpi

# Small live set and target sample size, for speed
fast_settings = {"n_live": 500, "n_eff": 5000}
logZ_tolerance = 0.1


def shared_output(tmpdir, name):
    return os.path.join(mpi.share_mpi(str(tmpdir)), name)


@flaky(max_runs=3, min_passes=1)
@mpi.sync_errors
def test_nautilus(tmpdir, packages_path, skip_not_installed):
    """Gaussian posterior and its evidence, with output."""
    dimension = 3
    ranges = np.array([[-1, 1]] * dimension)
    info = generate_random_info(1, ranges, random_state=np.random.default_rng(1))
    info["sampler"] = {"nautilus": dict(fast_settings)}
    info["output"] = shared_output(tmpdir, "gaussian")
    info["packages_path"] = packages_path
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    gaussian = info["likelihood"]["gaussian_mixture"]
    sample = products["sample"]
    KL = KL_norm(
        m1=gaussian["means"][0],
        S1=gaussian["covs"][0],
        m2=sample.mean(),
        S2=sample.cov(),
    )
    assert KL <= KL_tolerance
    # Normalised likelihood: the evidence is the inverse of the prior volume
    assert abs(products["logZ"] + dimension * np.log(2)) < logZ_tolerance
    assert products["success"]
    assert products["n_eff"] >= fast_settings["n_eff"]
    assert np.isclose(products["logZstd"], 1 / np.sqrt(products["n_eff"]))
    # Normalised Gaussian likelihood well inside the prior: analytic information
    cov = np.array(gaussian["covs"][0])
    mean_loglike = -0.5 * dimension * np.log(2 * np.pi * np.e) - 0.5 * np.log(
        np.linalg.det(cov)
    )
    assert abs(products["D_KL"] - (mean_loglike + dimension * np.log(2))) < 0.1
    assert abs(products["d_BMD"] - dimension) < 0.4
    assert 0 < products["D_KL_std"] < 0.1 and 0 < products["d_BMD_std"] < 0.2
    assert np.isclose(products["f_acc"], 1) and products["f_acc_std"] == 0
    assert np.isclose(products["logZ_accepted"], products["logZ"])
    assert products["explored"] and not products["exploration_discarded"]
    assert products["f_live"] < 0.01
    assert 0 < products["eta"] <= 1
    assert products["n_like_new"] == products["n_like"]
    assert products["run_time"] > 0 and products["evaluation_rate"] > 0
    assert products["mpi_processes"] == mpi.size()
    assert len(products["shells"]["n"]) == products["n_bounds"]
    assert sum(products["shells"]["n"]) >= len(sample)
    if mpi.is_main_process():
        for extension in [".1.txt", ".logZ", ".progress", ".nautilus.hdf5"]:
            assert os.path.exists(info["output"] + extension)
        evidence = yaml_load_file(info["output"] + ".logZ")
        assert set(evidence) == set(products) - {"sample"}
        assert np.isclose(evidence["logZstd"], products["logZstd"])
        assert evidence["shells"]["n"] == products["shells"]["n"]
        progress = load_DataFrame(info["output"] + ".progress")
        assert list(progress.columns) == [
            "N",
            "timestamp",
            "n_bounds",
            "explored",
            "logZ",
            "n_eff",
        ]
        assert progress["N"].iloc[-1] == products["n_like"]


@flaky(max_runs=3, min_passes=1)
@mpi.sync_errors
def test_nautilus_multimodal(packages_path, skip_not_installed):
    """Bimodal posterior: each mode gets its weight, and the evidence is correct."""
    dimension, n_modes = 2, 2
    ranges = np.array([[-1, 1]] * dimension)
    info = generate_random_info(n_modes, ranges, random_state=np.random.default_rng(2))
    info["sampler"] = {"nautilus": dict(fast_settings)}
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    means = np.array(info["likelihood"]["gaussian_mixture"]["means"])
    sample = products["sample"]
    points = sample[["a__0", "a__1"]].to_numpy(dtype=np.float64)
    nearest = np.argmin(
        np.linalg.norm(points[:, None, :] - means[None, :, :], axis=-1), axis=1
    )
    weights = sample["weight"].to_numpy(dtype=np.float64)
    for i in range(n_modes):
        assert abs(weights[nearest == i].sum() / weights.sum() - 1 / n_modes) < 0.1
    assert abs(products["logZ"] + dimension * np.log(2)) < logZ_tolerance


@flaky(max_runs=3, min_passes=1)
@mpi.sync_errors
def test_nautilus_gaussian_priors(packages_path, skip_not_installed):
    """
    Gaussian priors and likelihood: analytic posterior and evidence, derived
    parameters and the stored log-priors and log-likelihoods.
    """
    mean_like, std_like = np.array([1, -1]), 0.5
    info = {
        "params": {
            "a": {"prior": {"dist": "norm", "loc": 0, "scale": 1}},
            "b": {"prior": {"dist": "norm", "loc": 0, "scale": 1}},
            "c": {"derived": "lambda a, b: a + b"},
        },
        "likelihood": {
            "gauss": "lambda a, b: stats.norm.logpdf(a, 1, 0.5) "
            "+ stats.norm.logpdf(b, -1, 0.5)"
        },
        "sampler": {"nautilus": dict(fast_settings)},
        "packages_path": packages_path,
    }
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    sample = products["sample"]
    var_post = 1 / (1 + 1 / std_like**2)
    mean_post = var_post * mean_like / std_like**2
    assert np.allclose(sample.mean(), mean_post, atol=0.03)
    assert np.allclose(np.diag(sample.cov()), var_post, rtol=0.1)
    logZ = np.sum(stats.norm.logpdf(mean_like, 0, np.sqrt(1 + std_like**2)))
    assert abs(products["logZ"] - logZ) < logZ_tolerance
    # Gaussian posterior and prior: KL divergence, and variance of the log-likelihood
    D_KL = np.sum(0.5 * (var_post + mean_post**2 - 1 - np.log(var_post)))
    assert abs(products["D_KL"] - D_KL) < 0.1
    offset = mean_post - mean_like
    var_loglike = (2 * var_post**2 + 4 * offset**2 * var_post) / (4 * std_like**4)
    assert abs(products["d_BMD"] - 2 * np.sum(var_loglike)) < 0.2
    a, b = (sample[p].to_numpy(dtype=np.float64) for p in ["a", "b"])
    assert np.allclose(sample["c"].to_numpy(dtype=np.float64), a + b)
    loglike = stats.norm.logpdf(a, 1, 0.5) + stats.norm.logpdf(b, -1, 0.5)
    assert np.allclose(sample["chi2__gauss"].to_numpy(dtype=np.float64), -2 * loglike)
    logprior = stats.norm.logpdf(a) + stats.norm.logpdf(b)
    assert np.allclose(sample["minuslogprior"].to_numpy(dtype=np.float64), -logprior)


@flaky(max_runs=3, min_passes=1)
@mpi.sync_errors
def test_nautilus_unphysical(packages_path, skip_not_installed):
    """
    External prior with a rejected region (a_0 < a_1): rejected points are dropped,
    and the evidence is that of the unnormalised cut prior,
    int(pi*L) = 1/(2*bound)**2 * 0.5 for a normalised 2D Gaussian likelihood
    (see ``test_polychord_unphysical``). Half of the prior is accepted, and the evidence
    of the renormalised accepted prior is 1/(2*bound)**2.
    """
    bound = 10
    info = {
        "likelihood": {
            "gaussian": "lambda a_0, a_1: "
            "stats.multivariate_normal.logpdf([a_0, a_1], mean=[0,0])"
        },
        "prior": {"prior0": "lambda a_0, a_1: np.log(a_0 > a_1)"},
        "params": {
            "a_0": {"prior": {"min": -bound, "max": bound}},
            "a_1": {"prior": {"min": -bound, "max": bound}},
        },
        "sampler": {"nautilus": dict(fast_settings)},
        "packages_path": packages_path,
    }
    with warnings.catch_warnings():  # suppress warning log(0)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    sample = products["sample"]
    assert np.all(sample["a_0"].to_numpy() > sample["a_1"].to_numpy())
    assert abs(products["logZ"] - np.log(0.5 / (2 * bound) ** 2)) < logZ_tolerance
    assert abs(products["f_acc"] - 0.5) < max(0.02, 3 * products["f_acc_std"])
    assert products["f_acc_std"] < 0.02
    assert abs(products["logZ_accepted"] - np.log(1 / (2 * bound) ** 2)) < logZ_tolerance
    assert np.isclose(
        products["logZ_accepted"], products["logZ"] - np.log(products["f_acc"])
    )


@mpi.sync_errors
def test_nautilus_resume(tmpdir, packages_path, skip_not_installed):
    """
    A run stopped by ``n_like_max`` resumes from its checkpoint, and resuming a
    finished run evaluates no new points.

    nautilus checks ``n_like_max`` between batches, so the run stops within one batch
    of it; ``n_batch`` is a multiple of any small number of MPI processes.
    """
    n_like_max, n_batch = 1000, 120
    info = {
        "likelihood": {"gauss": "lambda a, b: stats.norm.logpdf([a, b], 0, 0.2).sum()"},
        "params": {
            "a": {"prior": {"min": -1, "max": 1}},
            "b": {"prior": {"min": -1, "max": 1}},
        },
        "sampler": {
            "nautilus": dict(
                fast_settings, n_like_max=n_like_max, n_batch=n_batch, seed=1
            )
        },
        "output": shared_output(tmpdir, "resume"),
        "packages_path": packages_path,
    }
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    assert not products["success"]
    n_like_stopped = products["n_like"]
    assert n_like_max <= n_like_stopped < n_like_max + n_batch
    info["resume"] = True
    info["sampler"]["nautilus"]["n_like_max"] = np.inf
    _, sampler = run(info)
    products = sampler.products(combined=True)
    assert products["success"]
    n_like_finished = products["n_like"]
    assert n_like_finished > n_like_stopped
    if mpi.is_main_process():
        stored = np.loadtxt(info["output"] + ".1.txt")
        assert len(stored) == len(products["sample"])
    _, sampler = run(info)
    products = sampler.products(combined=True)
    assert products["n_like"] == n_like_finished
    assert products["n_like_new"] == 0 and products["evaluation_rate"] == 0


@mpi.sync_errors
def test_nautilus_prior_only(packages_path, skip_not_installed):
    """
    Prior-only runs sample the prior directly: with a constant likelihood the bound
    never shrinks, and all points have equal weight.
    """
    info = {
        "likelihood": {"gauss": "lambda a, b: stats.norm.logpdf([a, b], 0, 0.2).sum()"},
        "params": {
            "a": {"prior": {"min": -1, "max": 1}},
            "b": {"prior": {"dist": "norm", "loc": 1, "scale": 0.5}},
        },
        "sampler": {"nautilus": {"n_live": 200, "f_live": 0.1, "n_eff": 2000}},
        "packages_path": packages_path,
    }
    _, sampler = install_test_wrapper(skip_not_installed, run, info, prior_only=True)
    products = sampler.products(combined=True)
    sample = products["sample"]
    weights = sample["weight"].to_numpy(dtype=np.float64)
    assert np.allclose(weights, weights[0])
    assert np.allclose(sample.mean(), [0, 1], atol=0.05)
    assert np.allclose(np.diag(sample.cov()), [1 / 3, 0.25], rtol=0.1)
    assert np.allclose(products["logZ"], 0, atol=1e-8)
    assert np.all(sample["chi2"].to_numpy(dtype=np.float64) == 0)
    assert np.isclose(products["f_acc"], 1)
    assert abs(products["D_KL"]) < 1e-8 and abs(products["d_BMD"]) < 1e-8


@mpi.sync_errors
def test_nautilus_prior_only_rejections(packages_path, skip_not_installed):
    """
    Prior-only run with an external prior that rejects half of the prior (a < b): the
    sample is uniform in the accepted half, the evidence is the accepted fraction, and
    the evidence of the renormalised accepted prior is 1.
    """
    info = {
        "likelihood": {"gauss": "lambda a, b: stats.norm.logpdf([a, b], 0, 0.2).sum()"},
        "prior": {"cut": "lambda a, b: np.log(a > b)"},
        "params": {
            "a": {"prior": {"min": -1, "max": 1}},
            "b": {"prior": {"min": -1, "max": 1}},
        },
        "sampler": {"nautilus": {"n_live": 200, "f_live": 0.1, "n_eff": 2000}},
        "packages_path": packages_path,
    }
    with warnings.catch_warnings():  # suppress warning log(0)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        _, sampler = install_test_wrapper(skip_not_installed, run, info, prior_only=True)
    products = sampler.products(combined=True)
    sample = products["sample"]
    assert np.all(sample["a"].to_numpy() > sample["b"].to_numpy())
    assert np.allclose(sample.mean(), [1 / 3, -1 / 3], atol=0.05)
    assert abs(products["f_acc"] - 0.5) < max(0.03, 3 * products["f_acc_std"])
    assert abs(products["logZ"] - np.log(0.5)) < logZ_tolerance
    assert abs(products["logZ_accepted"]) < logZ_tolerance


class CountingGaussian(Likelihood):
    """2D Gaussian likelihood that counts its evaluations in each process."""

    params = {"a": None, "b": None}
    n_evaluations = 0

    def logp(self, **params_values):
        CountingGaussian.n_evaluations += 1
        return stats.norm.logpdf([params_values["a"], params_values["b"]], 0, 0.2).sum()


@pytest.mark.mpionly
@mpi.sync_errors
def test_nautilus_mpi(packages_path, skip_not_installed):
    """Every MPI process evaluates its share of each batch."""
    CountingGaussian.n_evaluations = 0
    info = {
        "likelihood": {"gauss": CountingGaussian},
        "params": {
            "a": {"prior": {"min": -1, "max": 1}},
            "b": {"prior": {"min": -1, "max": 1}},
        },
        "sampler": {"nautilus": dict(fast_settings)},
        "packages_path": packages_path,
    }
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    evaluations = mpi.allgather(CountingGaussian.n_evaluations)
    assert sum(evaluations) == products["n_like"]
    assert min(evaluations) >= products["n_like"] // mpi.size() - 100
    assert abs(products["logZ"] + 2 * np.log(2)) < logZ_tolerance


def square_slowly(value):
    """Returns the square of a value after a delay that depends on it."""
    if value < 0:
        raise ValueError("negative value")
    sleep(0.05 * (value % 4))
    return value**2


@pytest.mark.mpionly
@mpi.sync_errors
def test_nautilus_balanced_pool():
    """
    The load-balanced pool returns the results in order and runs generic tasks; a
    failing task raises an error without stopping the pool; and the main process stays
    idle while it waits for the workers.
    """
    pool = BalancedPool(square_slowly, get_logger("test_nautilus_balanced_pool"))
    if not mpi.is_main_process():
        pool.work()
        return
    try:
        values = list(range(5 * pool.size))
        start, start_cpu = time(), process_time()
        assert pool.map(None, values) == [value**2 for value in values]
        assert process_time() - start_cpu < 0.2 * (time() - start)
        assert pool.sampler_pool(3).map(abs, [-1, 2, -3]) == [1, 2, 3]
        with pytest.raises(LoggedError, match="negative value"):
            pool.map(None, [1, -1, 2])
        assert pool.map(None, [3]) == [9]
    finally:
        pool.close()


@pytest.mark.mpionly
@mpi.sync_errors
def test_nautilus_load_balance(packages_path, skip_not_installed):
    """
    With ``load_balance`` the main process evaluates no points, and for the same
    ``n_batch`` and seed the run is identical to one without it.
    """
    info = {
        "likelihood": {"gauss": CountingGaussian},
        "params": {
            "a": {"prior": {"min": -1, "max": 1}},
            "b": {"prior": {"min": -1, "max": 1}},
        },
        "sampler": {"nautilus": dict(fast_settings, n_batch=100, seed=1)},
        "packages_path": packages_path,
    }
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    static = sampler.products(combined=True)
    CountingGaussian.n_evaluations = 0
    info["sampler"]["nautilus"]["load_balance"] = True
    _, sampler = run(info)
    balanced = sampler.products(combined=True)
    evaluations = mpi.allgather(CountingGaussian.n_evaluations)
    assert evaluations[0] == 0
    assert sum(evaluations) == balanced["n_like"] == static["n_like"]
    assert balanced["logZ"] == static["logZ"]
    assert np.array_equal(
        balanced["sample"].data.to_numpy(dtype=np.float64),
        static["sample"].data.to_numpy(dtype=np.float64),
    )


@pytest.mark.mpionly
@mpi.sync_errors
def test_nautilus_parallel_bounds(packages_path, skip_not_installed):
    """
    With ``parallel_bounds`` the Gaussian posterior and its evidence are recovered, and
    the run is reproducible for a given seed.
    """
    dimension = 3
    ranges = np.array([[-1, 1]] * dimension)
    info = generate_random_info(1, ranges, random_state=np.random.default_rng(1))
    info["sampler"] = {
        "nautilus": dict(fast_settings, seed=2, load_balance=True, parallel_bounds=True)
    }
    info["packages_path"] = packages_path
    _, sampler = install_test_wrapper(skip_not_installed, run, info)
    products = sampler.products(combined=True)
    gaussian = info["likelihood"]["gaussian_mixture"]
    sample = products["sample"]
    KL = KL_norm(
        m1=gaussian["means"][0],
        S1=gaussian["covs"][0],
        m2=sample.mean(),
        S2=sample.cov(),
    )
    assert KL <= KL_tolerance
    assert abs(products["logZ"] + dimension * np.log(2)) < logZ_tolerance
    _, sampler = run(info)
    repeated = sampler.products(combined=True)
    assert repeated["logZ"] == products["logZ"]
    assert np.array_equal(
        repeated["sample"].data.to_numpy(dtype=np.float64),
        sample.data.to_numpy(dtype=np.float64),
    )


@mpi.sync_errors
def test_nautilus_prior_transform_arrays():
    """
    The prior transform maps an array of points of the unit hypercube as it maps each
    of them (the posterior sample is mapped all at once).
    """
    info = {
        "likelihood": {"one": None},
        "params": {
            "a": {"prior": {"min": -1, "max": 2}},
            "b": {"prior": {"dist": "norm", "loc": 0.0, "scale": 1.0}},
            "c": {"prior": {"dist": "logistic", "loc": 1.0, "scale": 0.5}},
            "d": {"prior": {"min": 0, "max": 1}},
        },
    }
    sampler = get_sampler({"nautilus": {}}, get_model(info))
    units = np.random.default_rng(1).random((50, 4))
    points = sampler.prior_transform(units)
    assert points.shape == units.shape
    assert np.array_equal(points, [sampler.prior_transform(unit) for unit in units])


def test_nautilus_parallel_bounds_needs_load_balance():
    """``parallel_bounds`` without ``load_balance`` is rejected."""
    info = {
        "likelihood": {"gauss": "lambda a, b: stats.norm.logpdf([a, b], 0, 0.2).sum()"},
        "params": {
            "a": {"prior": {"min": -1, "max": 1}},
            "b": {"prior": {"min": -1, "max": 1}},
        },
        "sampler": {"nautilus": {"parallel_bounds": True}},
    }
    with pytest.raises(LoggedError, match="needs 'load_balance"):
        run(info)
