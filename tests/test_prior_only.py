"""
Tests the prior-only mode: likelihoods are computed, but only the prior is sampled.
"""

import numpy as np

from cobaya.model import get_model
from cobaya.run import run


def peaked_loglike(x):
    if x > 0.8:
        return -np.inf
    return -0.5 * ((x - 0.3) / 0.01) ** 2


info = {
    "params": {"x": {"prior": {"min": 0, "max": 1}, "ref": 0.5, "proposal": 0.2}},
    "likelihood": {"peak": peaked_loglike},
}


def test_prior_only_model():
    model = get_model(info)
    assert model.logposterior({"x": 0.5}).loglike < 0
    model = get_model(info, prior_only=True)
    logposterior = model.logposterior({"x": 0.5})
    assert np.allclose(logposterior.loglikes, [0])
    assert np.isclose(logposterior.logpost, logposterior.logprior)
    assert model.logposterior({"x": 0.9}).logpost == -np.inf


def test_prior_only_mcmc():
    info_run = dict(info, sampler={"mcmc": {"max_samples": 4000, "seed": 1}})
    _, sampler = run(info_run, prior_only=True)
    sample = sampler.products()["sample"]
    x = sample["x"].to_numpy(dtype=np.float64)
    weights = sample["weight"].to_numpy(dtype=np.float64)
    mean = np.average(x, weights=weights)
    std = np.sqrt(np.average((x - mean) ** 2, weights=weights))
    # Uniform on [0, 0.8], the region where the likelihood is finite
    assert np.max(x) <= 0.8
    assert abs(mean - 0.4) < 0.05
    assert abs(std - 0.8 / np.sqrt(12)) < 0.04
    assert np.all(sample["chi2__peak"].to_numpy(dtype=np.float64) == 0)
