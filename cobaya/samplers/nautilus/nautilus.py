"""
.. module:: samplers.nautilus

:Synopsis: Interface for the nautilus importance nested sampler
:Author: Johannes U. Lange (for nautilus),
         Marco Raveri (for the cobaya wrapper only)
"""

import datetime
import os
import re
import traceback
from collections.abc import Callable
from time import sleep, time
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured

from cobaya import mpi
from cobaya.collection import SampleCollection
from cobaya.component import ComponentNotInstalledError, load_external_module
from cobaya.conventions import Extension, derived_par_name_separator
from cobaya.install import pip_install
from cobaya.log import LoggedError, get_logger
from cobaya.sampler import Sampler
from cobaya.yaml import yaml_dump_file

# Avoid importing GetDist if not necessary
if TYPE_CHECKING:
    from getdist import MCSamples


class LikelihoodPool:
    """
    Pool through which nautilus evaluates each batch of points.

    The main process runs nautilus and calls :meth:`map`, which splits the batch among
    all MPI processes; the other processes evaluate their share in :meth:`work` until
    :meth:`close` is called. Without MPI, the batch is evaluated in place.

    Every process evaluates its own copy of the log-likelihood, ``function``, so the
    function that nautilus passes to :meth:`map` is not sent between processes.
    ``after_batch``, if set, is called on the main process after each batch.
    """

    def __init__(self, function: Callable):
        self.function = function
        self.size = mpi.size()
        self.after_batch: Callable | None = None

    def map(self, _function: Callable, points) -> list:
        points = list(points)
        if self.size > 1:
            comm = mpi.get_mpi_comm()
            chunk = comm.scatter([points[i :: self.size] for i in range(self.size)])
            gathered = comm.gather([self.function(point) for point in chunk])
            results: list = [None] * len(points)
            for i, chunk_results in enumerate(gathered):
                results[i :: self.size] = chunk_results
        else:
            results = [self.function(point) for point in points]
        if self.after_batch is not None:
            self.after_batch()
        return results

    def work(self):
        """Evaluates batch shares sent by the main process until the pool is closed."""
        comm = mpi.get_mpi_comm()
        while (chunk := comm.scatter(None)) is not None:
            comm.gather([self.function(point) for point in chunk])

    def close(self):
        """Releases the processes waiting in :meth:`work`."""
        if self.size > 1:
            mpi.get_mpi_comm().scatter([None] * self.size)


def accepted_fraction(sampler: Any, log_l: np.ndarray) -> tuple[float, float]:
    """
    Returns the fraction of the prior volume (of the unit hypercube) in which points
    are not rejected, i.e. have finite log-likelihood, and its error.

    Each nautilus shell is sampled uniformly, so the fraction is the sum of the shell
    volumes times their fractions of accepted points, divided by the total volume (so
    that it is exactly 1 if no point is rejected). The error is the binomial one of
    those fractions; that of the shell volumes is neglected.

    ``log_l`` are the log-likelihoods returned by nautilus' ``posterior``, which are
    ordered by shell, with ``sampler.shell_n`` points in each.
    """
    if not len(log_l):
        return np.nan, np.nan
    shell_n = sampler.shell_n
    shells_log_l = np.split(log_l, np.cumsum(shell_n)[:-1])
    accepted = np.array(
        [np.mean(np.isfinite(shell)) if len(shell) else 0.0 for shell in shells_log_l]
    )
    volume = np.exp(sampler.shell_log_v)
    volume /= np.sum(volume)
    fraction = np.sum(volume * accepted)
    variance = np.sum(volume**2 * accepted * (1 - accepted) / np.maximum(shell_n, 1))
    return float(fraction), float(np.sqrt(variance))


def information(
    log_w: np.ndarray, log_l: np.ndarray, log_z: float, n_eff: float
) -> tuple[float, float, float, float]:
    r"""
    Returns the Kullback-Leibler divergence from prior to posterior,
    :math:`D_\mathrm{KL} = \langle\log L\rangle_\mathcal{P} - \log Z`, and the
    Bayesian model dimensionality :math:`d = 2\,\mathrm{Var}_\mathcal{P}(\log L)`
    (Handley & Lemos 2019), each followed by its error.

    The errors are large-``n_eff`` estimates: that of :math:`D_\mathrm{KL}` adds those of
    the posterior mean of :math:`\log L` and of :math:`\log Z` in quadrature, and that
    of :math:`d` is the standard error of a variance.

    ``log_w`` are nautilus' normalized posterior log-weights and ``log_l`` the
    corresponding log-likelihoods.
    """
    keep = np.isfinite(log_w) & np.isfinite(log_l)
    if not np.any(keep) or not n_eff > 0:
        return np.nan, np.nan, np.nan, np.nan
    weights = np.exp(log_w[keep])
    weights /= np.sum(weights)
    log_l = log_l[keep]
    mean = weights @ log_l
    variance = weights @ (log_l - mean) ** 2
    fourth_moment = weights @ (log_l - mean) ** 4
    return (
        float(mean - log_z),
        float(np.sqrt((variance + 1) / n_eff)),
        float(2 * variance),
        float(2 * np.sqrt(max(fourth_moment - variance**2, 0) / n_eff)),
    )


# MPI tags of the messages of the load-balanced pool
_TASK_TAG = 101
_RESULT_TAG = 102
# Seconds between checks for a message while waiting (blocking MPI calls would spin)
_POLL_INTERVAL = 1e-3


def _wait_for_message(comm: Any, source: int, tag: int, status: Any):
    """Waits until a message can be received, sleeping between checks."""
    while not comm.Iprobe(source=source, tag=tag, status=status):
        sleep(_POLL_INTERVAL)


class BalancedPool:
    """
    Load-balanced pool through which nautilus evaluates each batch of points.

    The main process only dispatches: it sends each of the other processes (the workers)
    one point at a time, and the next point as soon as a worker returns a result, so that
    workers drawing fast points evaluate more of them. Results are returned in the order
    of the points, so nautilus proceeds exactly as with :class:`LikelihoodPool` for the
    same ``n_batch``. Waiting processes sleep between checks for messages instead of
    blocking in MPI, which keeps a core busy, so the main process can share a core with a
    worker: run one more MPI process than workers.

    Every worker evaluates its own copy of the log-likelihood, ``function``. Other tasks,
    made of a picklable callable and its argument, run on the workers through
    :meth:`sampler_pool`. ``after_batch``, if set, is called on the main process after
    each batch of points.
    """

    def __init__(self, function: Callable, logger: Any):
        self.function = function
        self.log = logger
        self.size = mpi.size() - 1
        self.after_batch: Callable | None = None

    def map(self, _function: Callable, points) -> list:
        results = self.run_tasks([(None, point) for point in points])
        if self.after_batch is not None:
            self.after_batch()
        return results

    def sampler_pool(self, size: int) -> "SamplerPool":
        """Returns a pool for nautilus' own calculations, split into ``size`` jobs."""
        return SamplerPool(self, size)

    def run_tasks(self, tasks: list) -> list:
        """
        Runs ``(callable, argument)`` tasks on the workers, each as soon as a worker is
        free, and returns their results in order. A ``None`` callable evaluates the
        log-likelihood. If a task fails, no further tasks are sent, the running ones are
        collected, and the error is raised.
        """
        comm = mpi.get_mpi_comm()
        status = mpi.get_mpi().Status()
        results: list = [None] * len(tasks)
        n_sent = n_received = 0
        failure = None
        for worker in range(1, min(self.size, len(tasks)) + 1):
            comm.send((n_sent, tasks[n_sent]), dest=worker, tag=_TASK_TAG)
            n_sent += 1
        while n_received < n_sent:
            _wait_for_message(comm, mpi.get_mpi().ANY_SOURCE, _RESULT_TAG, status)
            worker = status.Get_source()
            index, task_failure, result = comm.recv(source=worker, tag=_RESULT_TAG)
            n_received += 1
            results[index] = result
            failure = failure or task_failure
            if failure is None and n_sent < len(tasks):
                comm.send((n_sent, tasks[n_sent]), dest=worker, tag=_TASK_TAG)
                n_sent += 1
        if failure is not None:
            raise LoggedError(self.log, "A task failed in a worker process:\n%s", failure)
        return results

    def work(self):
        """Runs the tasks sent by the main process until the pool is closed."""
        comm = mpi.get_mpi_comm()
        status = mpi.get_mpi().Status()
        while True:
            _wait_for_message(comm, 0, _TASK_TAG, status)
            message = comm.recv(source=0, tag=_TASK_TAG)
            if message is None:
                return
            index, (function, argument) = message
            try:
                if function is None:
                    result = self.function(argument)
                else:
                    result = function(argument)
                task_failure = None
            except Exception:
                result, task_failure = None, traceback.format_exc()
            comm.send((index, task_failure, result), dest=0, tag=_RESULT_TAG)

    def close(self):
        """Releases the processes waiting in :meth:`work`."""
        comm = mpi.get_mpi_comm()
        for worker in range(1, self.size + 1):
            comm.send(None, dest=worker, tag=_TASK_TAG)


class SamplerPool:
    """
    Pool for nautilus' own calculations (training the neural networks of each new bound
    and drawing points from the bounds), run on the workers of a :class:`BalancedPool`.

    nautilus splits the drawing of points into ``size`` jobs, each with its own random
    generator, so ``size`` is fixed, independently of the number of workers, to keep runs
    reproducible for a given seed.
    """

    def __init__(self, pool: BalancedPool, size: int):
        self.pool = pool
        self.size = size

    def map(self, function: Callable, iterable) -> list:
        return self.pool.run_tasks([(function, item) for item in iterable])


class nautilus(Sampler):
    r"""
    nautilus importance nested sampler \cite{Lange:2023ydq}, which bounds the
    likelihood contours with neural-network emulators of the likelihood.
    """

    sampler_type: str = "nested"

    _min_nautilus_version = "1.0.6"
    _pip_name = "nautilus-sampler"
    _checkpoint_extension = ".nautilus.hdf5"
    _construction_options = [
        "n_live",
        "n_update",
        "enlarge_per_dim",
        "n_points_min",
        "split_threshold",
        "n_networks",
        "n_batch",
        "n_like_new_bound",
    ]
    _run_options = [
        "f_live",
        "n_shell",
        "n_eff",
        "n_like_max",
        "discard_exploration",
        "timeout",
        "verbose",
    ]
    _at_resume_prefer_new = (
        Sampler._at_resume_prefer_new
        + _run_options
        + ["progress_every", "load_balance", "parallel_bounds"]
    )

    # variables from yaml
    path: str | None
    n_live: int
    n_update: int | None
    enlarge_per_dim: float
    n_points_min: int | None
    split_threshold: float
    n_networks: int
    neural_network_kwargs: dict | None
    n_batch: int | None
    n_like_new_bound: int | None
    seed: int | None
    f_live: float
    n_shell: int
    n_eff: float
    n_like_max: float
    discard_exploration: bool
    timeout: float
    progress_every: float
    verbose: bool
    load_balance: bool
    parallel_bounds: bool

    def initialize(self):
        """Imports nautilus and prepares the prior transformation and the outputs."""
        if self.parallel_bounds and not self.load_balance:
            raise LoggedError(self.log, "'parallel_bounds' needs 'load_balance: True'.")
        if self.load_balance and not mpi.more_than_one_process():
            self.mpi_info("'load_balance' has no effect without MPI.")
        # HDF5 locks its files with flock, which some cluster file systems lack:
        # follow Cobaya's own file locking setting for nautilus' checkpoint
        if os.getenv("COBAYA_USE_FILE_LOCKING", "t").lower() not in ("true", "1", "t"):
            os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
        try:
            self.nautilus_module: Any = load_external_module(
                "nautilus",
                path=self.path,
                min_version=self._min_nautilus_version,
                logger=self.log,
                not_installed_level="debug",
            )
        except ComponentNotInstalledError as excpt:
            raise ComponentNotInstalledError(
                self.log,
                (
                    f"Could not find nautilus: {excpt}. "
                    "To install it, run `cobaya-install nautilus`"
                ),
            ) from excpt
        sampled_params = list(self.model.parameterization.sampled_params())
        self.n_sampled = len(sampled_params)
        if self.n_sampled < 2:
            raise LoggedError(
                self.log,
                "nautilus needs at least 2 sampled parameters, but got %d.",
                self.n_sampled,
            )
        derived_params = list(self.model.parameterization.derived_params())
        self.n_derived = len(derived_params)
        self.n_priors = len(self.model.prior)
        self.n_likes = len(self.model.likelihood)
        # Derived quantities travel with each point as nautilus "blobs"
        self.blob_names = (
            derived_params
            + ["logprior" + derived_par_name_separator + p for p in self.model.prior]
            + ["loglike" + derived_par_name_separator + p for p in self.model.likelihood]
        )
        # Uniform priors are mapped from the unit hypercube directly;
        # the rest through their inverse cumulative distribution
        pdfs = self.model.prior.pdf
        self._uniform = np.array(
            [i for i, pdf in enumerate(pdfs) if pdf.dist.name == "uniform"], dtype=int
        )
        self._uniform_lower = np.array([pdfs[i].support()[0] for i in self._uniform])
        self._uniform_width = np.array(
            [pdfs[i].support()[1] - pdfs[i].support()[0] for i in self._uniform]
        )
        self._other = [
            (i, pdf) for i, pdf in enumerate(pdfs) if pdf.dist.name != "uniform"
        ]
        if self.output:
            self.checkpoint_file = self.get_checkpoint_file(self.output)
            self.mpi_info(
                "Storing the nautilus checkpoint in '%s'.", self.checkpoint_file
            )
        else:
            self.checkpoint_file = None
        self.collection: SampleCollection | None = None
        self.summary: dict = {}
        self._last_progress = -np.inf

    def prior_transform(self, unit: np.ndarray) -> np.ndarray:
        """
        Maps a point of the unit hypercube (or an array of them, along the last axis)
        to the sampled parameters, so that a uniform sample of the hypercube becomes a
        sample of the 1d priors.
        """
        point = np.empty(unit.shape)
        point[..., self._uniform] = (
            self._uniform_lower + unit[..., self._uniform] * self._uniform_width
        )
        for i, pdf in self._other:
            point[..., i] = pdf.ppf(unit[..., i])
        return point

    def posterior(self, sampler: Any) -> tuple:
        """
        Returns nautilus' posterior sample with its blobs, mapping all points through
        :meth:`prior_transform` at once.

        A sampler that is not vectorized maps the points one by one, which takes about
        2 ms per point with tens of non-uniform priors: hours for the ~10^6 points of
        a run stopped during exploration, whose sample includes every point.
        """
        vectorized = sampler.vectorized
        sampler.vectorized = True
        try:
            return sampler.posterior(return_blobs=True)
        finally:
            sampler.vectorized = vectorized

    def loglike(self, point: np.ndarray) -> tuple:
        """
        Returns the log-likelihood that nautilus samples -- the sum of the
        log-likelihoods and the external log-priors, since the 1d priors are already
        accounted for by :meth:`prior_transform` -- followed by the blobs: the derived
        parameters, the log-priors and the log-likelihoods.
        """
        nan_blobs = (np.nan,) * len(self.blob_names)
        if not np.all(np.isfinite(point)):
            return (-np.inf, *nan_blobs)
        result = self.model.logposterior(point)
        if not np.isfinite(result.logpost):
            return (-np.inf, *nan_blobs)
        return (
            float(result.logpost - result.logpriors[0]),
            *np.asarray(result.derived, dtype=float),
            *np.asarray(result.logpriors, dtype=float),
            *np.asarray(result.loglikes, dtype=float),
        )

    def run(self):
        """
        Runs nautilus on the main process, with the likelihood evaluations spread
        over all processes (or over the workers, with ``load_balance``), and processes
        its output.
        """
        pool: LikelihoodPool | BalancedPool
        if self.load_balance and mpi.more_than_one_process():
            pool = BalancedPool(self.loglike, self.log)
        else:
            pool = LikelihoodPool(self.loglike)
        if not mpi.is_main_process():
            pool.work()
            return
        sampler_pool = None
        if self.parallel_bounds and isinstance(pool, BalancedPool):
            sampler_pool = pool.sampler_pool(self.n_networks)
        resuming = bool(self.output) and self.output.is_resuming()
        sampler = self.nautilus_module.Sampler(
            self.prior_transform,
            self.loglike,
            n_dim=self.n_sampled,
            neural_network_kwargs=self.neural_network_kwargs or {},
            pool=(pool, sampler_pool),
            seed=self.seed,
            blobs_dtype=[(name, np.float64) for name in self.blob_names],
            filepath=self.checkpoint_file,
            resume=resuming,
            **{option: getattr(self, option) for option in self._construction_options},
        )
        pool.after_batch = lambda: self.report_progress(sampler)
        self.log.info("Calling nautilus...")
        n_like_start = sampler.n_like
        start = time()
        try:
            success = sampler.run(
                **{option: getattr(self, option) for option in self._run_options}
            )
        finally:
            pool.close()
        run_time = time() - start
        self.report_progress(sampler, force=True)
        if not success:
            self.log.warning(
                "nautilus stopped before meeting its stopping criteria "
                "('n_like_max' or 'timeout' reached). The sample and evidence are "
                "provisional; resume the run to continue."
            )
        self.process_results(sampler, success, run_time, sampler.n_like - n_like_start)

    def report_progress(self, sampler: Any, force: bool = False):
        """
        Logs the state of the run and appends it to the ``.progress`` file, at most
        once every ``progress_every`` seconds unless ``force=True``.

        It may be called while nautilus is adding a batch of points, so it only uses
        the per-shell summaries, which nautilus updates together.
        """
        now = time()
        if not force and now - self._last_progress < self.progress_every:
            return
        self._last_progress = now
        explored = bool(sampler.explored)
        log_z = sampler.log_z if sampler.log_z is not None else np.nan
        self.log.info(
            "%s: %d evaluations, %d bounds, log(Z) = %g, N_eff = %.1f",
            "Sampling" if explored else "Exploring",
            sampler.n_like,
            len(sampler.bounds),
            log_z,
            sampler.n_eff,
        )
        if not self.output:
            return
        progress_file = self.progress_filename()
        widths = {"N": 12, "timestamp": 26, "n_bounds": 8, "explored": 8}
        lines = []
        if not os.path.exists(progress_file):
            columns = ["N", "timestamp", "n_bounds", "explored", "logZ", "n_eff"]
            header = " ".join(f"{c:>{widths.get(c, 15)}}" for c in columns)
            lines.append("#" + header[1:])
        lines.append(
            f"{sampler.n_like:>12d} "
            f"{datetime.datetime.fromtimestamp(now).isoformat():>26} "
            f"{len(sampler.bounds):>8d} {int(explored):>8d} "
            f"{log_z:>15.8g} {sampler.n_eff:>15.8g}"
        )
        with open(progress_file, "a", encoding="utf-8") as progress:
            progress.write("\n".join(lines) + "\n")

    def process_results(
        self, sampler: Any, success: bool, run_time: float, n_like_new: int
    ):
        """
        Stores nautilus' weighted posterior sample as a collection (written to the
        output if requested), and the evidence, information and run statistics of
        :meth:`summarize` (written to ``[prefix].logZ``).
        """
        self.collection = SampleCollection(
            self.model, self.output, name="1", sample_type="nested"
        )
        log_w, log_l = np.zeros(0), np.zeros(0)
        if sampler.n_like:
            points, log_w, log_l, blobs = self.posterior(sampler)
            weights = np.exp(log_w - np.max(log_w))
            keep = weights > 0
            blobs = structured_to_unstructured(blobs)[keep]
            i_priors = self.n_derived
            i_likes = self.n_derived + self.n_priors
            for point, weight, blob in zip(points[keep], weights[keep], blobs):
                self.collection.add(
                    point,
                    derived=blob[:i_priors],
                    weight=weight,
                    logpriors=blob[i_priors:i_likes],
                    loglikes=blob[i_likes:],
                )
            self.collection.out_update()
        self.summary = self.summarize(
            sampler, log_w, log_l, success, run_time, n_like_new
        )
        if self.output:
            yaml_dump_file(
                os.path.join(self.output.folder, self.output.prefix + Extension.evidence),
                self.summary,
                comment="log-evidence, information and run statistics",
                error_if_exists=False,
            )
        self.log.info(
            "Finished! %d likelihood evaluations; log(Z) = %g +/- %g; "
            "effective sample size %.1f.",
            self.summary["n_like"],
            self.summary["logZ"],
            self.summary["logZstd"],
            self.summary["n_eff"],
        )

    def summarize(
        self,
        sampler: Any,
        log_w: np.ndarray,
        log_l: np.ndarray,
        success: bool,
        run_time: float,
        n_like_new: int,
    ) -> dict:
        """
        Returns the evidence, information and run statistics of the nautilus run.

        ``log_w`` and ``log_l`` are the normalized log-weights and the log-likelihoods
        of nautilus' posterior points, rejected ones included (empty if there are
        none). ``run_time`` and ``n_like_new`` are the duration of, and the number of
        likelihood evaluations in, the last call to nautilus.
        """
        n_eff = float(sampler.n_eff)
        log_z = float(sampler.log_z) if sampler.log_z is not None else np.nan
        # Statistical error of log(Z) (Lange 2023), valid for n_eff >~ 10
        log_z_std = 1 / np.sqrt(n_eff) if n_eff > 0 else np.nan
        f_acc, f_acc_std = accepted_fraction(sampler, log_l)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_z_accepted = log_z - np.log(f_acc)
            log_z_accepted_std = np.sqrt(log_z_std**2 + (f_acc_std / f_acc) ** 2)
            D_KL, D_KL_std, d_BMD, d_BMD_std = information(log_w, log_l, log_z, n_eff)
            has_points = len(log_l) > 0
            # nautilus' f_live, which it stops computing once explored
            f_live = (
                np.sum(np.exp(log_w[np.argsort(log_l)][-self.n_live :]))
                if has_points
                else np.nan
            )
            eta = sampler.eta if has_points else np.nan
        return {
            "logZ": log_z,
            "logZstd": float(log_z_std),
            "logZ_accepted": float(log_z_accepted),
            "logZ_accepted_std": float(log_z_accepted_std),
            "f_acc": f_acc,
            "f_acc_std": f_acc_std,
            "D_KL": D_KL,
            "D_KL_std": D_KL_std,
            "d_BMD": d_BMD,
            "d_BMD_std": d_BMD_std,
            "success": bool(success),
            "explored": bool(sampler.explored),
            "exploration_discarded": bool(
                sampler.explored and sampler.discard_exploration
            ),
            "f_live": float(f_live),
            "n_bounds": len(sampler.bounds),
            "n_eff": n_eff,
            "eta": float(eta),
            "n_like": int(sampler.n_like),
            "n_like_new": int(n_like_new),
            "run_time": float(run_time),
            "evaluation_rate": n_like_new / run_time if run_time > 0 else np.nan,
            "mpi_processes": mpi.size(),
            "shells": {
                "n": sampler.shell_n.tolist(),
                "n_sample": sampler.shell_n_sample.tolist(),
                "n_eff": sampler.shell_n_eff.tolist(),
                "log_l_min": sampler.shell_log_l_min.tolist(),
                "log_l": sampler.shell_log_l.tolist(),
                "log_v": sampler.shell_log_v.tolist(),
            },
        }

    def samples(
        self,
        combined: bool = False,
        skip_samples: float = 0,
        to_getdist: bool = False,
    ) -> Union[SampleCollection, "MCSamples", None]:
        """
        Returns the weighted posterior sample.

        Parameters
        ----------
        combined: bool, default: False
            If ``True`` returns the same, single posterior for all processes. Otherwise,
            it is only returned for the root process (this behaviour is kept for
            compatibility with the equivalent function for MCMC).
        skip_samples: int or float, default: 0
            No effect (skipping samples of a nested sampling sample would bias it).
            Raises a warning if greater than 0.
        to_getdist: bool, default: False
            If ``True``, returns a single :class:`getdist.MCSamples` instance for all
            MPI processes (``combined`` is ignored).

        Returns
        -------
        SampleCollection, getdist.MCSamples
           The posterior sample.
        """
        if skip_samples:
            self.mpi_warning(
                "Samples should not be skipped in nested sampling. "
                "Ignoring 'skip_samples' keyword."
            )
        collection: SampleCollection | MCSamples | None = self.collection
        if to_getdist and mpi.is_main_process():
            collection = self.collection.to_getdist()
        if combined or to_getdist:
            return mpi.share_mpi(collection)
        return collection  # None for MPI ranks > 0

    def products(
        self,
        combined: bool = False,
        skip_samples: float = 0,
        to_getdist: bool = False,
    ) -> dict:
        """
        Returns the products of the sampling process.

        Parameters
        ----------
        combined: bool, default: False
            If ``True`` returns the same products for all processes. Otherwise, they
            are only returned for the root process (this behaviour is kept for
            compatibility with the equivalent function for MCMC).
        skip_samples: int or float, default: 0
            No effect (skipping samples of a nested sampling sample would bias it).
            Raises a warning if greater than 0.
        to_getdist: bool, default: False
            If ``True``, returns the sample as :class:`getdist.MCSamples`, for all MPI
            processes (``combined`` is ignored).

        Returns
        -------
        dict
            A dictionary containing the weighted posterior sample under ``"sample"``,
            and the evidence, information and run statistics written to
            ``[prefix].logZ`` (see :meth:`summarize` and the sampler documentation),
            e.g. the log-evidence and its error under ``logZ`` and ``logZstd``, and
            whether the stopping criteria were met under ``success``.

        Notes
        -----
        If either ``combined`` or ``to_getdist`` are ``True``, the same products dict is
        returned for all processes. Otherwise, an empty dict is returned for processes
        of rank larger than 0.
        """
        sample = self.samples(skip_samples=skip_samples, to_getdist=to_getdist)
        products = {}
        if mpi.is_main_process():
            products = {"sample": sample, **self.summary}
        if combined or to_getdist:
            return mpi.share_mpi(products)
        return products

    @classmethod
    def get_checkpoint_file(cls, output) -> str:
        return os.path.join(output.folder, output.prefix + cls._checkpoint_extension)

    @classmethod
    def output_files_regexps(cls, output, info=None, minimal=False):
        # nautilus' checkpoint
        regexps_tuples = [
            (re.compile(re.escape(output.prefix + cls._checkpoint_extension)), None)
        ]
        if minimal:
            return regexps_tuples
        return regexps_tuples + [
            # Main sample
            (output.collection_regexp(name=None), None),
            # Evidence
            (re.compile(re.escape(output.prefix + Extension.evidence)), None),
            # Progress
            (re.compile(re.escape(output.prefix + Extension.progress)), None),
        ]

    @classmethod
    def get_version(cls):
        return None

    @classmethod
    def is_installed(cls, reload=False, **kwargs):
        if not kwargs.get("code", True):
            return True
        try:
            return bool(
                load_external_module(
                    "nautilus",
                    path="global",
                    min_version=cls._min_nautilus_version,
                    reload=reload,
                    logger=get_logger(cls.__name__),
                    not_installed_level="debug",
                )
            )
        except ComponentNotInstalledError:
            return False

    @classmethod
    def install(cls, path=None, code=True, no_progress_bars=False, **_kwargs):
        log = get_logger(cls.__name__)
        if not code:
            log.info("Code not requested. Nothing to do.")
            return True
        log.info("Installing nautilus with pip...")
        if pip_install(f"{cls._pip_name}>={cls._min_nautilus_version}", logger=log):
            log.error("Could not install nautilus.")
            return False
        return True
