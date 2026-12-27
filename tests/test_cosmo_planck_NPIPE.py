from copy import deepcopy

import pytest

from .common_cosmo import body_of_test
from .test_cosmo_planck_2018 import planck_2018_precision

info_likelihood = {
    "planck_2018_lowl.TT": None,
    "planck_2018_lowl.EE": None,
    "planck_NPIPE_highl_CamSpec.TTTEEE": None,
    "planckpr4lensing": {
        "package_install": {
            "github_repository": "carronj/planck_PR4_lensing",
            "min_version": "1.0.2",
        },
    },
}

cosmo_params = {
    "logA": 3.04920413,
    "ns": 0.96399503,
    "theta_MC_100": 1.04240171,
    "H0": 67.39679063149518,
    "omegabh2": 0.02235048,
    "omegach2": 0.12121379,
    "tau": 0.05,
}

# Close to the best fit for the cosmology above: the chi2 of a bad fit would be very sensitive
# to small changes in the theory spectra
nuisance_params = {
    "A_planck": 1.0056,  # calPlanck
    "amp_143": 16.96,
    "amp_217": 10.78,
    "amp_143x217": 7.65,
    "n_143": 1.08,
    "n_217": 1.70,
    "n_143x217": 1.96,
    "calTE": 0.9951,
    "calEE": 0.9955,
}

# CAMB versions 2.0.0 to 2.1.0 give 10599.4 to 10600.0 for CamSpec (differences of C_l below 1e-3)
chi2_planck_NPIPE = {
    "planck_2018_lowl.TT": 23.59,
    "planck_2018_lowl.EE": 395.70,
    "planck_NPIPE_highl_CamSpec.TTTEEE": 10599.70,
    "planckpr4lensing": 9.30,
    "tolerance": 0.40,
}

# Fixing some precision and modelling parameters to guarantee test is future-proof.

# We keep the 2017 sBBN tables, because is the only one both in CLASS and CAMB atm.
# But we update HMCode

planck_NPIPE_precision = deepcopy(planck_2018_precision)
planck_NPIPE_precision["camb"].update({"halofit_version": "mead2020"})
planck_NPIPE_precision["classy"].update({"hmcode_version": "2020"})


def test_planck_NPIPE_p_CamSpec_camb(packages_path, skip_not_installed):
    best_fit = deepcopy(cosmo_params)
    best_fit.pop("H0")
    best_fit.update(nuisance_params)
    chi2 = chi2_planck_NPIPE.copy()
    info_theory = {"camb": {"extra_args": planck_NPIPE_precision["camb"]}}
    body_of_test(
        packages_path,
        best_fit,
        info_likelihood,
        info_theory,
        chi2,
        skip_not_installed=skip_not_installed,
    )


# TODO: Skipped. Same as 2018 CamSpec tests, there is a DeltaChi2 ~ 7 of unknown origin.
@pytest.mark.skip
def test_planck_NPIPE_p_CamSpec_classy(packages_path, skip_not_installed):
    best_fit = deepcopy(cosmo_params)
    best_fit.pop("theta_MC_100")
    best_fit.update(nuisance_params)
    chi2 = chi2_planck_NPIPE.copy()
    info_theory = {"classy": {"extra_args": planck_NPIPE_precision["classy"]}}
    body_of_test(
        packages_path,
        best_fit,
        info_likelihood,
        info_theory,
        chi2,
        None,
        skip_not_installed=skip_not_installed,
    )
