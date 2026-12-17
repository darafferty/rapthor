.. _upgrading:

Upgrading from version 2
========================

Version 3 does the same processing as version 2, but runs it in a different
way. In version 2, each operation was a CWL workflow that was run by Toil. In
version 3, each operation is run by Rapthor itself, using Prefect to keep
track of the work and Dask to run it (see :ref:`architecture`).

The following are unchanged:

* the command used to start, resume and reset a run (see :ref:`running`);
* the format of the parset and of the strategy file;
* the layout of the working directory and the names of the images, solutions
  and sky models (see :ref:`products`).

We recommend that you do not resume a run that was started with version 2:
either let it finish with version 2, or start a new run with version 3 in a
new working directory.

This page lists what to check in an existing parset or strategy file.


Changes to the parset
---------------------

The following options of the ``[cluster]`` section have been removed. If one
of them is present, Rapthor logs a warning and ignores it:

``cwl_runner``
    No longer needed. Remove it.

``dir_local``
    Replaced by :term:`local_scratch_dir`.

The :term:`selfcal_data_fraction` option of the ``[global]`` section has also been
removed. If it is present, Rapthor logs a warning and ignores it. Self-calibration
now uses at least :term:`min_selfcal_data_minutes` of each
observation (30 minutes by default, 25% of a 2-hour observation), or 20%, the
previous default, if that is longer.

The following options have changed:

:term:`use_container`
    No longer supported. Rapthor cannot run its operations inside a container
    while running itself outside one, and a run in which this option is
    ``True`` stops with an error. Run Rapthor itself inside the container
    instead (see :ref:`using_containers`).

:term:`batch_system`
    With ``slurm`` or ``slurm_static``, Rapthor no longer submits Slurm jobs.
    Instead, it uses a Dask scheduler and workers that you start inside your
    own Slurm job (see :ref:`running_on_cluster`). The ``TOIL_SLURM_ARGS``
    environment variable has no effect.

:term:`local_scratch_dir` and :term:`global_scratch_dir`
    Used as before: the local scratch directory holds the temporary files of
    each command, and the global scratch directory holds intermediate files
    that are shared between the nodes.

:term:`debug_workflow`
    Now has the same effect as :term:`keep_temporary_files`.

A number of options have been added to the ``[cluster]`` section. None of them
needs to be set for a run on a single machine. The most useful are:

* :term:`local_dask_workers`, to run several tasks at the same time on a
  single machine;
* :term:`dask_scheduler`, to use a Dask cluster that you started yourself;
* :term:`prefect_api_url`, to keep the history of your runs and follow them in
  the Prefect dashboard;
* :term:`prefect_run_tags`, to label a run in the dashboard.


Changes to the strategy
-----------------------

The solves done during calibration are set with :term:`calibration_strategy`,
which lists the solves to do, in order, for the direction-dependent ("dd") and
direction-independent ("di") parts of the calibration:

.. code-block:: python

    strategy_steps[i]["calibration_strategy"] = {
        "dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        "di": ["full_jones"],
    }

The ``do_slowgain_solve`` and ``do_fulljones_solve`` parameters are deprecated.
When ``calibration_strategy`` is absent, ``None`` or ``{}``, Rapthor translates
any legacy flags present in that cycle into an explicit strategy and logs a
deprecation warning naming the replacement. A missing companion flag is treated
as ``False``. An explicitly ``False`` flag still triggers translation; it is
not equivalent to omitting both flags.

A nonempty ``calibration_strategy`` dictionary cannot be combined with either
legacy flag, even if the flag is ``False``. See :ref:`legacy_calibration_flags`
for the mapping from flags to solves.


.. _migration_behavior_differences:

Processing and output differences
---------------------------------

The following differences from the version 2 CWL workflows are intentional:

Calibration carried between cycles
    After a new calibration step, imaging uses the active cycle's solutions.
    In particular, a DD-only cycle does not silently apply a DI full-Jones
    solution from an earlier cycle. Explicit image-only cycles can reuse
    compatible previous solutions.

    Earlier solutions can still seed the same solve in the same calibration
    mode. DD seeds need not have the same direction names or count: DP3 uses
    the nearest h5parm direction for each new direction. Seeding the optimizer
    does not apply those solutions as corrections to the data. DP3 builds
    without commit 31211497 ignore the seeds when baseline-dependent averaging
    is used in the calibration, which is the default (see
    :term:`bda_timebase <bda_timebase (calibration)>`). The DD solves are not
    seeded with :term:`use_wsclean_predict`, because DP3 does not know the
    directions of the model that WSClean predicts.

    Related documentation: :ref:`calibration_strategy_details`.

Final cycle of the ``selfcal`` strategy
    The last selfcal cycle now images with the 8 MHz output channel width of
    the other selfcal cycles, and only the final cycle uses 4 MHz. Because the
    final cycle now differs from the last selfcal cycle, it is run even when it
    uses the same data, as for a short observation. In version 2, the two
    cycles shared their parameters, so both imaged at 4 MHz and the final cycle
    was skipped when :term:`final_data_fraction` equalled the selfcal data
    fraction.

    Related documentation: :ref:`custom_strategy` describes the final cycle.

Omitted calibration strategy
    A calibrating cycle with neither :term:`calibration_strategy` nor legacy
    solve flags uses the full DD sequence, including slow gains, and no DI
    solves. ``None`` and ``{}`` count as an unspecified strategy. The default is
    resolved independently for each calibrating cycle.

    The CWL version instead resolved an unspecified strategy from its legacy
    flag values. With both flags ``False``, it ran phase-only DD solves. To
    request that behavior explicitly, set
    ``calibration_strategy = {"dd": ["fast_phase", "medium_phase"], "di": []}``.

    Image-only cycles with neither a strategy nor legacy flags preserve the
    previous sequence, so that imaging can apply the previous solutions. An
    explicit strategy or translated legacy flags override it. The CWL version
    instead rebuilt the sequence from the legacy flags in these cycles too.

    Related documentation: :term:`calibration_strategy`.

Slow-gain amplitudes
    The combined ``field-solutions.h5`` retains the slow-gain amplitudes when
    those solves were requested. The old CWL combination path could report
    success while leaving only phase solutions in the combined product.

    Related documentation: :ref:`calibrate` lists the individual and combined
    solution products.

Phase-only direction-dependent cycles
    When the ``fast_phase`` and ``medium_phase`` solves are done without
    ``slow_gains``, ``field-solutions.h5`` holds their combined phases, so the
    medium-fast corrections are applied. Version 2 did both solves but applied
    only the fast phases. Results therefore differ in these cycles, which
    include the early cycles of the ``selfcal`` strategy when the initial sky
    model is supplied or downloaded.

    Related documentation: :ref:`calibrate` lists the individual and combined
    solution products.

Chunking of the data
    Self-calibration no longer uses a fraction of each observation
    (``selfcal_data_fraction``, 20% by default), but a minimum time set by
    :term:`min_selfcal_data_minutes` (30 minutes by default), or 20% of the
    observation if that is longer, or all of an observation that is shorter.
    When only part of an observation is used, it is taken in time ranges spread
    evenly over the observation. Each range is the fewest whole solution
    intervals that last at least 10 minutes, so that short solves do not cut
    the data into many short pieces. The number of ranges is the time to use
    divided by the length of a range, rounded to the nearest whole number, but
    at least one; it does not depend on the number of nodes. A
    :term:`final_data_fraction` below 1 is rounded in the same way.

    All selfcal cycles use the same data, chosen with the longest solution
    interval of any of them. Each cycle then chunks the data in time using the
    longest solution interval of its own solves: when there are fewer ranges
    than nodes, it splits each range into as many chunks of whole solution
    intervals as fit on the nodes at once, which can be shorter than 10
    minutes. A cycle whose chunks differ from those of the cycle before it cuts
    them from the data of that cycle, so outliers that an earlier cycle peeled
    are not peeled again.

    Version 2 chunked the data once for all selfcal cycles, using the longest
    fast-phase, slow-gain or full-Jones interval of any of them, in ranges of
    that interval that summed to the requested fraction, and did not split them
    further on more nodes. For observations of a few hours or less, self
    calibration can therefore use more data than in version 2, and short
    observations are used whole.

    The chunks also hold whole numbers of the longest solution interval of the
    cycle, counted in samples as DP3 counts them, so that only the end of an
    observation, or of each time range chosen with a longer interval of
    another selfcal cycle, holds a partial longest interval. When a node
    would otherwise be idle, a partial interval gets a chunk of its own.
    Shorter solution intervals can still be cut at the chunk edges. Version 2
    split the data into chunks with equal numbers of samples, so the last
    solution interval of most chunks was partial, with fewer samples.
    Solutions near the chunk boundaries therefore differ from version 2 in
    runs on several nodes.

    Related documentation: :term:`min_selfcal_data_minutes` and :term:`max_nodes`.

WSClean prediction channels
    With :term:`use_wsclean_predict`, prediction covers every channel. The old
    path could omit the last channel of each frequency chunk.

    Related documentation: :term:`wsclean_predict_bw` controls prediction
    frequency grouping.

Baseline-dependent averaging with image-based prediction
    With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
    calibration solves use baseline-dependent averaging, as with the normal
    prediction: DP3 averages the predicted model with the data, after the beam
    and the corrections are applied. Earlier versions switched it off with a
    warning. With :term:`use_wsclean_predict`, the latest CWL version wrote a
    copy of the data with baseline-dependent averaging, which WSClean predicted
    into, but then left out the direction-independent corrections without a
    warning. The solves keep their seed solutions only with a DP3 build that
    has commit 31211497 (see :term:`bda_timebase <bda_timebase (calibration)>`).

    Related documentation: :term:`bda_timebase <bda_timebase (calibration)>`.

Model images of several sectors
    When several sectors are imaged, ``field-MFS-model-pb.fits`` and
    ``field-MFS-filtered-model.fits`` are now drawn by WSClean from the
    true-sky and apparent-sky sky models of the sectors. With
    :term:`filter_skymodel` = ``True``, the model image therefore shows only the
    components used for calibration in the next cycle, and the filtered model
    image is no longer restored with a one-pixel beam. Version 2 regridded the
    sector model images with interpolation, which blanked most of these mostly
    zero images and lost the flux of isolated components. Set
    :term:`model_mosaic_method` = ``sparse_fits`` to mosaic the sector images
    without interpolation. Runs with a single sector are unchanged. In a cycle
    that also images Stokes Q, U and V, no filtered model image is made.

    Related documentation: :ref:`model_mosaics`.

Output records
    File and directory entries in the operation's JSON output records contain
    ``class`` and ``path``. They omit the checksums and file-size metadata
    produced by CWL; scripts reading these records should use the path to
    inspect the product. This changes the metadata, not the scientific product
    itself.

    Related documentation: :ref:`products` lists record locations and restart
    files.

Compressed model images
    When images are compressed (see :term:`compress_selfcal_images`), the
    model images made by WSClean and the mosaics of model images are
    compressed without loss, so that their pixel values are kept exactly. The
    CWL version compressed them like the other images, which reduces the
    precision of the pixel values.

    Related documentation: :ref:`image` lists the model images.

Task counts and timing
    Prefect exposes more processing steps as separate tasks and records their
    runtime metrics. Task counts therefore cannot be compared directly with
    CWL task counts. Compare elapsed time for the full run and its operations,
    using repeated runs to account for runtime variation.

    Related documentation: :ref:`architecture_tasks` lists the task boundaries;
    :ref:`monitoring_rapthor` describes logs and resource metrics.


Other changes
-------------

The ``plotrapthor`` command has been removed. Plots of the calibration
solutions are made during each cycle as before (see :ref:`calibrate`). To plot
a solution table yourself, use:

.. code-block:: console

    $ python -m rapthor.execution.calibrate.plotting_cli field-solutions.h5 phase


Following a run
---------------

The Toil job store and its log files are gone. In their place:

* the output of every command is written to
  ``dir_working/logs/<operation>/<task>.log``, and every command that was run
  is listed in ``dir_working/logs/commands.jsonl``;
* the progress of a run can be followed in the Prefect and Dask dashboards.

See :ref:`monitoring_rapthor` for details.
