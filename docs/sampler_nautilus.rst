``nautilus`` sampler
====================

.. |br| raw:: html

   <br />

.. note::
   **If you use this sampler, please cite it as:**
   |br|
   `J.U. Lange, "nautilus: boosting Bayesian importance nested sampling with deep
   learning" (arXiv:2306.16923) <https://arxiv.org/abs/2306.16923>`_

``nautilus`` is an *importance nested sampler*: like other nested samplers it shrinks
bounds around regions of increasing likelihood, but it builds those bounds from neural
network emulators of the likelihood, and it uses every likelihood evaluation, not only the
dead points, for the posterior sample and the evidence. This makes it efficient for
moderate-dimensional problems with expensive likelihoods, multi-modal posteriors included.

``nautilus`` is an *external* sampler (Cobaya only provides a wrapper for it). It is a
pure-Python package, installed from PyPI with ``cobaya-install nautilus`` or
``python -m pip install nautilus-sampler``.

Usage
-----

To use ``nautilus``, mention it in the ``sampler`` block:

.. code-block:: yaml

   sampler:
     nautilus:
       # nautilus options ...

Just copy the options that you wish to modify from the defaults file below:

.. literalinclude:: ../cobaya/samplers/nautilus/nautilus.yaml
   :language: yaml

The options are those of ``nautilus.Sampler`` and its ``run`` method; see the
`nautilus documentation <https://nautilus-sampler.readthedocs.io>`_ for details. The
construction options cannot be changed when resuming a run, but the stopping criteria can.

``nautilus`` needs at least two sampled parameters, and it does not exploit speed
hierarchies (there is no ``blocking`` or ``oversample_power``).

Priors
^^^^^^

``nautilus`` samples the unit hypercube. Each sampled parameter is mapped from it by the
inverse cumulative distribution function of its 1d prior, so non-uniform and unbounded
1d priors are sampled exactly, with no need for a ``confidence_for_unbounded`` cut.

Priors defined in the ``prior`` block (see :ref:`prior_external`) are added to the
log-likelihood that ``nautilus`` sees, and points they reject (null prior), or that a
likelihood rejects, count as zero-likelihood points of the prior volume.

Output and evidence
^^^^^^^^^^^^^^^^^^^

The main output is the weighted posterior sample, which contains every point evaluated
with non-zero posterior weight, saved in the standard sample format as
``[prefix].1.txt``, together with the ``input.yaml`` and ``updated.yaml`` files (see
:doc:`output`).

The evidence, information and run statistics are saved in ``[prefix].logZ``, and they are
returned by the ``products`` method under the same keys (next to the sample, under
``sample``):

- ``logZ``, ``logZstd``: the log-evidence and its statistical error,
  :math:`1/\sqrt{n_\mathrm{eff}}` (see the nautilus paper), valid for
  :math:`n_\mathrm{eff} \gtrsim 10`.
- ``f_acc``, ``f_acc_std``: the fraction of the prior volume where points are accepted
  (neither an external prior nor a likelihood rejects them), estimated from the fraction
  of accepted points in each of ``nautilus``' shells, and its (binomial) error.
- ``logZ_accepted``, ``logZ_accepted_std``: the log-evidence for the prior restricted to
  the accepted region and renormalized, ``logZ - log(f_acc)``, and its error.
- ``D_KL``, ``D_KL_std``: the Kullback-Leibler divergence from prior to posterior,
  :math:`\langle\log L\rangle_\mathcal{P} - \log Z`, and its error.
- ``d_BMD``, ``d_BMD_std``: the Bayesian model dimensionality
  :math:`2\,\mathrm{Var}_\mathcal{P}(\log L)` (Handley & Lemos 2019, arXiv:1903.06682), the
  number of parameters constrained by the data, and its error.
- ``success``: whether the stopping criteria were met (``False`` if the run was stopped by
  ``n_like_max`` or ``timeout``).
- ``explored``, ``exploration_discarded``: whether the exploration stage is over, and
  whether its points were discarded (``discard_exploration``).
- ``f_live``: the fraction of the evidence in the ``n_live`` highest-likelihood points
  (``nautilus``' exploration stopping criterion), for the final sample.
- ``n_bounds``, ``n_eff``, ``eta``: the number of bounds, the effective sample size, and
  ``nautilus``' estimate of the asymptotic sampling efficiency
  :math:`n_\mathrm{eff}/n_\mathrm{like}`.
- ``n_like``, ``n_like_new``, ``run_time``, ``evaluation_rate``, ``mpi_processes``: the
  total number of likelihood evaluations, and those of the last call to ``nautilus``, its
  duration in seconds, the evaluations per second, and the number of MPI processes.
- ``shells``: ``nautilus``' per-shell diagnostics: the number of points (``n``) and of
  points drawn (``n_sample``), the effective sample size (``n_eff``), the log-likelihood
  threshold of the bound (``log_l_min``), the mean likelihood (as ``log_l``), and the
  log-volume (``log_v``).

The errors of ``D_KL`` and ``d_BMD`` are large-:math:`n_\mathrm{eff}` estimates. In these
quantities, :math:`L` is the likelihood that ``nautilus`` sees, which includes the external
priors (see below).

With only internal priors, the full prior is normalized and the evidence can be used
directly, e.g. in a Bayes ratio. With external priors, normalize the evidence by the prior
volume as described for PolyChord in :ref:`polychord_bayes_ratios`: as there, regions of
null prior count as part of the prior volume. If you would rather regard the regions that
external priors or likelihoods reject as outside the prior, use ``logZ_accepted``.

By default the posterior includes the points of the exploration stage, which may bias the
posterior and evidence slightly; set ``discard_exploration: True`` for unbiased estimates.

Progress and resuming
^^^^^^^^^^^^^^^^^^^^^

At most every ``progress_every`` seconds, the state of the run is printed and appended to
``[prefix].progress``: the number of likelihood evaluations ``N``, a timestamp, the number
of bounds, whether the exploration stage is over, and the current log-evidence and
effective sample size.

``nautilus`` checkpoints its state to ``[prefix].nautilus.hdf5`` (which requires
``h5py``). A run resumed with ``resume: True`` continues from it, and a run that already
meets the stopping criteria evaluates no new points. A run stopped by ``n_like_max`` or
``timeout`` writes a provisional sample and evidence, and logs a warning; resume it to
continue. ``timeout`` is useful to stop a run cleanly before the end of a batch job.

If the output is on a file system without ``flock`` support, and Cobaya's file locking is
disabled with ``COBAYA_USE_FILE_LOCKING=False``, HDF5's file locking is disabled too
(``HDF5_USE_FILE_LOCKING=FALSE``), unless that variable was set already.

Prior-only runs
^^^^^^^^^^^^^^^

In a prior-only run (``prior_only: True`` or ``--prior-only``, see :doc:`input`), the
likelihood is constant wherever points are accepted, so ``nautilus`` only shrinks its
bound around the accepted region, and draws its points directly from the prior there.
Then ``logZ`` is ``log(f_acc)``, and ``logZ_accepted`` is zero (up to the error of
``nautilus``' volume estimates). The exploration stage takes about ``n_live / f_live``
accepted likelihood evaluations, so a smaller ``n_live`` and a larger ``f_live`` (e.g.
``n_live: 1000`` and ``f_live: 0.1`` for 10000 points) are enough.

Parallelization
---------------

Run with MPI to spread the likelihood evaluations: the main process runs ``nautilus``, and
each batch of ``n_batch`` points is split evenly among all processes, the main one
included. Choose ``n_batch`` as a multiple of the number of processes; by default it is the
smallest such multiple that is at least 100.

``nautilus``' own calculations (building bounds and training the neural networks) run on
the main process alone, so for fast likelihoods additional processes may not speed up the
run.

Each batch waits for its slowest process, so when the cost of the likelihood varies
across the prior, part of the processes stay idle. With ``load_balance: True`` the main
process only dispatches: it sends the other processes one point at a time, and the next
one as soon as a process returns its result. Processes waiting for a message sleep
between checks instead of blocking in MPI, which keeps a core busy, so the main process
can share a core with an evaluating one: run one more MPI process than the number of
cores you want to evaluate the likelihood on. ``n_batch`` then refers to the evaluating
processes (by default, the smallest multiple of their number that is at least 100); a
larger ``n_batch`` leaves less time idle at the end of each batch. For the same ``n_batch``
and ``seed``, the run is identical to one without ``load_balance``.

With ``parallel_bounds: True`` (which needs ``load_balance``), ``nautilus``' own
calculations run on the evaluating processes too: the ``n_networks`` neural networks of
each new bound are trained in parallel, and drawing points from the bounds is split into
``n_networks`` jobs, each with its own random generator. Each network keeps its own seed,
so training does not depend on the parallelization, but drawing points in jobs changes
the random draws: the run is reproducible for a given ``seed``, ``n_batch`` and
``n_networks``, for any number of processes, but not identical to a run without
``parallel_bounds``.

Troubleshooting
---------------

If you are getting an error whose cause is not immediately obvious, try substituting
``nautilus`` by :doc:`the dummy sampler <sampler_evaluate>` ``evaluate``.

To print ``nautilus``' own status table on top of Cobaya's progress reports, set
``verbose: True``.
