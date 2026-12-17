.. _changelog:

Changelog
=========

Version 3.1 (unreleased)
------------------------

This release includes the following changes:

    - With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
      calibration solves now use baseline-dependent averaging (see
      :term:`bda_timebase <bda_timebase (calibration)>`), which makes them
      faster and lowers their memory use. DP3 averages the predicted model with
      the data, after the beam and the corrections are applied. It was switched
      off, with a warning, because DP3 6.6 ignores the seed solutions of BDA
      solves, which DP3 commit 31211497 fixes.
    - The baseline-dependent averaging of the calibration (see
      :term:`bda_timebase <bda_timebase (calibration)>`) now also fits the
      solution intervals of medium-phase and direction-dependent full-Jones
      solves. Earlier versions used only the fast-phase and slow-gain
      intervals, so DP3 stopped when a medium-phase solve had the shortest
      interval.
    - The visibilities can now be averaged before the direction-dependent
      calibration solves, which speeds up calibration and reduces memory usage 
      (see :term:`average_visibilities <average_visibilities (calibration)>`).
      Averaging is limited by the time and bandwidth smearing at the calibrator
      source farthest from the phase center (see :term:`max_peak_smearing
      <max_peak_smearing (calibration)>`) and by the solution intervals. It is
      enabled by default. The DP3 memory check before each calibration cycle
      takes the averaging into account.
    - The time and frequency averaging steps for imaging (see
      :term:`average_visibilities <average_visibilities (imaging)>`) are now
      rounded down, so that the smearing stays within :term:`max_peak_smearing
      <max_peak_smearing (imaging)>`. Earlier versions rounded the steps to the
      nearest whole number of time slots and channels, and never averaged to
      less than 0.1% of the observing frequency (150 kHz at 150 MHz), so the
      data could be smeared more than requested. Imaging may therefore now
      average less than before.
    - The maximum time interval of the baseline-dependent averaging for imaging
      (see :term:`bda_timebase <bda_timebase (imaging)>`) is now passed to DP3
      in seconds. Earlier versions passed the number of time slots, which DP3
      took as seconds, so the short baselines were averaged over fewer time
      slots than intended.
    - The amount of data processed by each calibration, prediction and imaging
      operation is recorded in ``logs/data.jsonl`` and given in the main log,
      for benchmarking (see :ref:`monitoring_rapthor`).
    - Imaging no longer fails when averaging leaves 2 or 3 channels, as it can
      when the direction-dependent solutions are applied before imaging
      (:term:`dde_method` = ``single``). The number of WSClean output channels
      is now limited to the channels left after averaging, but is at least 2,
      for the MFS images. The minimum number of channels of the
      baseline-dependent averaging is limited to them as well. Earlier versions
      asked for at least 4 output channels and for one channel per solution
      interval, which WSClean and DP3 refuse when there are fewer channels.
    - Self calibration can now use only one of every N channels, set by the
      experimental parset option :term:`selfcal_channel_step` in the
      ``[global]`` section (default 1, all channels), which lowers the memory
      use of its direction-dependent calibration and its imaging and usually
      makes them faster. Both divide the frequency base of their
      baseline-dependent averaging by N. The final cycle uses all channels.
      It needs a DP3 with ``msin.chanstep`` and the ``chanstep`` of the
      ``filter`` step, which Rapthor checks before it starts.
    - The direction-dependent solves of cycles that use all channels can now be
      split into channel sets, set by the experimental parset option
      :term:`calibration_channel_sets` in the ``[calibration]`` section
      (default 1, no split). Each set is solved as a separate task, which uses
      less memory and runs on a node that the time chunks leave idle, and the
      solutions of the sets are then merged. A cycle is split only as far as
      its time chunks leave nodes idle, or as its solves need to fit in the
      memory of a node. The sets are interleaved (the default, which needs the
      same DP3 as :term:`selfcal_channel_step`) or consecutive blocks of
      channels that read a margin where they meet, set by the parset options
      :term:`calibration_channel_split` and
      :term:`calibration_channel_block_margin` in the ``[calibration]``
      section; blocks need no special DP3.
    - Several calibration solves can now run at the same time on each node,
      sharing its threads, set by the experimental parset option
      :term:`calibration_solves_per_node` in the ``[cluster]`` section
      (default 1). Fewer run at once when they would not fit in the memory of
      the node by the DP3 memory estimate.
    - The smoothing of the slow-gain solutions now references the phases of
      every station to the reference station. Earlier versions left the phases
      of the stations after the reference station unreferenced, which changed
      their phases relative to the other stations whenever the phase of the
      reference station was not zero.
    - The selfcal summary in ``logs/diagnostics.txt`` now describes the result
      of selfcal after a final cycle. Earlier versions reported that no selfcal
      was done whenever a final cycle followed it. The summary also no longer
      reports convergence when selfcal stopped at its last cycle without
      converging, and gives the cycle in which selfcal stopped when the final
      cycle is repeated.
    - The processing of the sky models at the start of each cycle is now a
      Prefect task, ``process_skymodels_X``, so it is shown in the Prefect
      dashboard and its run time is recorded in ``dir_working/logs/tasks.jsonl``.
    - Runs that use Prefect's temporary local API/server no longer log
      "Service 'EventsWorker' failed" errors.
    - With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
      model images now cover the outlier sources whenever they are included in
      the calibration, such as in the first final cycle. Earlier versions
      made the model images only as large as the imaging sectors after the
      first cycle, so the outlier sources were left out of the model.
    - Calibration, prediction and imaging now always read the input data from
      the column set by :term:`data_colname`, and read ``DATA`` only from the
      data that Rapthor wrote. Earlier versions read the ``DATA`` column of the
      input data after a direction-dependent prediction in the final cycles,
      and in later selfcal cycles when the outliers were not peeled but the
      prediction was needed for two or more imaging sectors, reweighting or
      peeling of bright sources. The full-Jones calibration read the ``DATA``
      column of the input data whenever the outliers were not peeled. Rapthor
      now also checks at the start that every input MS file has this column.
    - When the frequency bands of one epoch are concatenated and another epoch
      is a single MS file, that file is now also written by the Concatenate
      operation if the data are read from a column other than ``DATA`` or the
      full beam is used (see :term:`use_array_beam`). Earlier versions read its
      ``DATA`` column instead of :term:`data_colname`, and did not undo the
      array beam in it as in the concatenated data. A run whose concatenation
      an earlier version finished keeps its files.
    - Plots are now published to the Prefect server only when they are new or
      have changed. Earlier versions published every file in
      ``dir_working/plots`` after every operation, which could fill the Prefect
      server's disk on long runs.
    - FITS previews (:term:`prefect_publish_fits_previews`) are now published
      only by the task that makes the image. Earlier versions also made and
      published a second preview of every image in ``dir_working/images``
      after every operation.
    - Calibration solution plots and image diagnostics are now published only
      from ``dir_working/plots``, when the operation that made them finishes.
      Earlier versions also published them from the task that made them, so
      each was stored twice. As a result, the plots of an operation that fails
      are no longer published.
    - The image diagnostics of the flux-scale normalization are now saved in
      ``dir_working/plots/normalize_X``. Earlier versions deleted them.
    - Setting :term:`dd_interval_factor` above 1 no longer switches the solver
      to ``directioniterative``. Direction-dependent solution intervals are not
      supported yet, so the factor is reset to 1 and the requested
      :term:`solveralgorithm` is kept.
    - The full-Jones solutions supplied through
      :term:`input_fulljones_h5parm` are now also applied before imaging when
      the calibration strategy has no ``full_jones`` solve, before any other
      solutions, as before the calibration solves. Earlier versions left
      them out of the imaging, including in runs that only image. A run that
      only images can now be given just :term:`input_fulljones_h5parm`, without
      :term:`input_h5parm` (unless :term:`dde_mode` is ``hybrid``). The image
      for the flux-scale normalization also applies them when there are no
      scalar solutions, so the flux scale is measured on data corrected like
      the images it normalizes. A supplied
      file is now also applied when it is stored in the solutions directory of
      an earlier run, such as ``solutions/calibrate_di_3``: earlier versions took
      it for a product of that cycle of the current run and skipped it.
    - When the direction-dependent solutions are applied before imaging
      (:term:`dde_method` = ``single``), the full-Jones solutions are now
      applied before them also when the calibration strategy does the
      direction-dependent solves first. Earlier versions applied them last
      in that case, which gives wrong corrections when slow-gain solutions
      are applied, as these do not commute with full-Jones solutions.
    - The full-Jones solutions supplied through
      :term:`input_fulljones_h5parm` are now also applied to the data before
      the direction-independent solves, and before the direction-independent
      solutions when these are applied before the direction-dependent solves.
      Earlier versions did the direction-independent solves on data not
      corrected by them, so their gains could absorb part of the full-Jones
      solutions, which were then removed a second time.
    - With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
      pixel size of the model images is now set by the longest baseline of the
      data at its highest frequency, instead of by the :term:`cellsize_arcsec`
      of the imaging, so that WSClean draws both point and Gaussian sources
      correctly for all baselines. The images are coarser, and so faster to
      predict from, when the imaging cells are smaller than needed. They also
      keep 64 pixels beyond the farthest source, for the window in which WSClean
      draws each source; a margin of one pixel changed the model of a source
      near the edge by about 30%. A model image that would exceed 16384 pixels
      on a side gets pixels no smaller than a third of the imaging cells
      instead, with a warning that gives the longest baseline for which the
      model is then correct, and a warning is logged when a model image still
      exceeds that size. Rapthor stops with an error, rather than a
      "math domain error", if the sky model has sources so far from the phase
      centre that the model image would reach beyond the horizon.
    - With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
      model images are now always centred on the phase centre. After the first
      cycle they were centred on the middle of the imaging sectors, but DP3 and
      WSClean place a model image at the phase centre, so the model was wrong
      whenever the sectors were not centred on it, for example with
      :term:`grid_center_ra` and :term:`grid_center_dec` or with sectors
      defined by the user.
    - With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
      calibration facets now cover exactly the model image. They were 20%
      wider.
    - With :term:`use_image_based_predict` and :term:`use_array_beam` set to
      ``False``, DP3 now applies the full beam to the model predicted from the
      model images. Earlier versions applied only the array factor, so the
      direction-dependent solutions absorbed the element beam.
    - With :term:`use_wsclean_predict`, WSClean again applies the full beam to
      the model, divided by the beam already applied to the data, as in version
      2.2. Version 3.0 predicted the model without the beam, so the
      direction-dependent solutions absorbed it. The option
      :term:`wsclean_predict_beam_interval` of version 2.2, which sets how often
      the beam is updated, is restored. It must now be more than 0.
    - With :term:`use_wsclean_predict`, each calibration solve now starts from
      the model with the solutions of the earlier solves of the cycle applied,
      as with the other prediction methods. Earlier versions gave the later
      solves, such as the medium-phase and slow-gain solves, the model without
      those solutions, so they solved again for the corrections that the
      earlier solves had already found.
      The same applied to the direction-independent ``["fast_phase",
      "medium_phase", "slow_gains"]`` strategy, which is fixed as well.
    - With :term:`use_image_based_predict` or :term:`use_wsclean_predict`, the
      calibration no longer fails when a flux-scale normalization is applied and
      there is more than one calibration patch, and it no longer changes the
      normalization h5parm, which may be the :term:`input_normalization_h5parm`.
      Earlier versions gave the file itself one direction per calibration patch,
      which DP3 cannot use when it divides the data by the normalization, and
      which imaging and later cycles with a different number of patches could
      not use either. An :term:`input_normalization_h5parm` that was rewritten in
      this way should be replaced by the original file.
    - With :term:`use_wsclean_predict`, WSClean now predicts the model only for
      the time range of each calibration chunk, which DP3 copies from the input
      data. Earlier versions copied the whole Measurement Set for every chunk
      and predicted all of it. The model image of each frequency band is drawn
      once, instead of once for every chunk, and WSClean predicts the model of
      each calibration patch for all bands in one run, reusing the data that it
      reordered for the first patch. WSClean also now divides the model by the beam
      applied to the data in :term:`data_colname`, instead of the one applied to
      the ``DATA`` column.
    - With :term:`use_wsclean_predict`, WSClean now predicts the model from the
      model images at their own resolution. It resampled them to the resolution
      of the longest baseline when their cells were smaller than needed, which
      changed the model by up to 1%.
    - With :term:`use_wsclean_predict`, the calibration solutions now record the
      sky position of each calibration patch. DP3 has no position for a model
      that WSClean predicts, so earlier versions recorded the same position for
      every patch. The slow-gain normalization therefore did not scale its limit
      with the distance of each patch from the phase centre (see
      :term:`scale_normalization_delta`), and, in cycles with only one
      phase solve, imaging applied the solutions of one patch to every facet.
      With a single patch, its solutions recorded a placeholder position (RA 0,
      Dec 90).
    - With :term:`use_wsclean_predict`, the direction-dependent solves no longer
      start from the solutions of the previous cycle. DP3 does not know the
      positions of the model columns that WSClean predicts, so it started every
      direction from the solutions of the same one, which could make the solves
      of the other directions converge to wrong phases.
    - With :term:`use_image_based_predict`, a calibration sky model whose
      sources have different numbers of spectral indices is now predicted
      correctly. WSClean drew the higher spectral terms of the sources with
      fewer indices from values beyond the end of their lists, which made the
      model wrong by many orders of magnitude. Each source is now drawn with
      its list padded with zeros, and with an explicit ``LogarithmicSI`` value
      as DP3 reads it: WSClean read a blank value under a default of ``false``
      in the ``FORMAT`` line, or a value such as ``False``, as true. With
      :term:`use_wsclean_predict`, the model images are now drawn from the same
      copy, so such ordinary polynomial spectra are no longer drawn as
      logarithmic ones either.
    - With :term:`use_image_based_predict`, the spectra of the sources now
      follow the sky model across the whole band. The model images were drawn
      for 1 MHz around the reference frequency of the sky model, and the
      polynomial that WSClean fits to a logarithmic spectrum there was
      extrapolated to the other channels: for a spectral index of -0.8, the
      model was wrong by 2% at the edges of a 120-168 MHz band, and by about
      15% at 30 and 80 MHz. The model images are now drawn for the band of the
      data, with enough spectral terms to follow a logarithmic spectrum of
      index -0.8 to 0.1% (for example, 4 terms for 110-190 MHz and 6 for 30-80
      MHz, up to 8, with a warning if 8 terms do not suffice). Each term is one
      more model image to draw and predict from, so prediction from a sky model
      with logarithmic spectra takes longer and needs more memory: WSClean
      keeps every term in memory for each thread that draws them. When the
      terms of a model image would together exceed 1 GB, its pixels are made
      no smaller than a third of the imaging cells, as for a model image of
      more than 16384 pixels on a side. Rapthor now stops with an error before
      drawing model images that are still too large for WSClean to draw with
      more than one thread, and draws them with at least two threads, as
      WSClean 3.7 can hang with one. Sky
      models with ordinary polynomial spectra, such as those that Rapthor makes
      after the first cycle, keep their own number of terms. The model images
      of screen generation are now drawn at the centre of the band.
    - With the full beam (:term:`use_array_beam` = ``False``), the beam applied
      to the input data is now undone whether or not the data are
      concatenated, so that calibration and prediction do not model the beam
      on data that are already corrected for it. Earlier versions undid it
      only in concatenated data. This writes a copy of the data at the start
      of the run. A run whose other operations started without this step, such
      as a full-beam run started with an earlier version, stops with
      instructions to reset it, as its results come from the data as they were.
    - Self calibration now uses a minimum time of each observation, set by
      :term:`min_selfcal_data_minutes` (30 minutes by default), or 20% of the
      observation if that is longer, rather than a fraction. The
      ``selfcal_data_fraction`` option is ignored with a warning. A shorter
      observation is used in full. Otherwise, the time is taken in ranges
      spread evenly over the observation. Each range is the fewest whole
      solution intervals (of the longest solve of the selfcal cycles) that last
      at least 10 minutes, so that the data are not cut into many short pieces.
      The number of ranges is the time to use divided by the length of a range,
      rounded to the nearest whole number, but at least one. A
      :term:`final_data_fraction` below 1 is rounded in the same way.
    - The data are chunked in time for each selfcal cycle, using the longest
      solution interval of the solves done in that cycle (now including the
      medium-phase solve). Earlier versions used the longest fast-phase,
      slow-gain or full-Jones interval of all selfcal cycles, whether or not
      those solves were done. All selfcal cycles still use the same data,
      chosen with the longest interval of any selfcal cycle, so that their
      images can be compared, but cycles that solve only for phases can split
      them into more chunks and spread them over more nodes. A cycle that does
      not calibrate keeps the chunks of the cycle before it. When a cycle needs
      different chunks from the cycle before it, they are cut from the data of
      that cycle, so outliers that an earlier cycle peeled are not peeled
      again, and every number of nodes calibrates the same peeled data.
    - Chunks now hold whole numbers of the longest solution interval of the
      cycle, counted in samples as DP3 counts them, so that only the end of an
      observation, or of each time range chosen with a longer interval of
      another selfcal cycle, holds a partial longest interval with fewer
      samples. When a node would otherwise be idle, a partial interval gets a
      chunk of its own, which gives the same solutions, as DP3 solves it on its
      own either way. Shorter solution intervals can still be cut at the chunk
      edges: with 8-second samples, for example, a 15-sample medium-phase
      interval is not a whole number of 4-sample fast-phase intervals. Earlier
      versions split the data into chunks with equal numbers of samples, so the
      last solution interval of most chunks was partial.
    - The final cycle is now done when :term:`skip_final_major_iteration` (the
      default), :term:`save_image_cube` or :term:`save_residual_visibilities` is
      set, even if the last selfcal cycle used the same settings and data, as
      only the final cycle does the final WSClean major iteration and writes
      these products. Earlier versions skipped it, so the final image lacked
      that iteration and these products were not written, when the final
      strategy step matched the last selfcal step and
      :term:`final_data_fraction` equalled ``selfcal_data_fraction``.


Version 3.0 (unreleased)
------------------------

This release includes the following changes:

    - CWL, Toil, and cwltool are replaced with Python tasks that are
      orchestrated by Prefect and Dask. Rapthor no longer submits its own Slurm
      jobs.
    - Runs can be tracked and logs and artifacts can be viewed via a dashboard
      UI.
    - Outputs of every DP3, WSClean, or other command are written to their
      own log file in ``dir_working/logs``, and every command that was run
      is listed, with its run time and resource use, in
      ``dir_working/logs/commands.jsonl``.
    - The :term:`use_container` option is no longer supported. To use a
      container, run Rapthor itself inside it.
    - The ``cwl_runner`` and ``dir_local`` options have been removed. Use
      :term:`local_scratch_dir` instead of ``dir_local``.
    - The ``plotrapthor`` command has been removed. Solution tables can be
      plotted with ``python -m rapthor.execution.calibrate.plotting_cli``.
    - The solves done during calibration, and their order, are set with
      :term:`calibration_strategy`. The ``do_slowgain_solve`` and
      ``do_fulljones_solve`` strategy parameters are deprecated.
    - The new :term:`use_array_beam` option sets the beam that DP3 applies
      during prediction. By default, only the array factor is applied, as
      before. Set it to ``False`` to apply the full beam, which is more
      accurate but makes prediction about four times slower.
    - The number of cores used to filter the sky model with PyBDSF can now be
      set with :term:`filter_skymodel_ncores`. By default, :term:`max_threads`
      cores are used, as before.
    - The number of parallel gridding tasks of WSClean is now chosen for each
      imaging sector from the number of facets inside its image, the output
      channels per node and the number of threads that WSClean actually uses
      (see :term:`parallel_gridding_tasks`). When :term:`shared_facet_rw` is
      enabled, shared facet reads and writes are used unless they would more
      than halve the number of parallel gridding tasks. For data averaged in
      frequency with baseline-dependent averaging, sharing needs a WSClean
      build from 18 November 2026 or later.
    - Imaging with MPI (:term:`use_mpi`) makes better use of the nodes when
      facets are used: all facets of an output channel are sent to its node
      together, and a sector uses no more nodes than it has output channels.
    - An :term:`input_h5parm` with direction-independent solutions can now be
      used in image-only cycles. Its solutions are applied before imaging, and
      no input sky model is needed. When no calibration is done, the solution
      intervals, which set the baseline-dependent averaging, are read from
      this file.
    - When several sectors are imaged, the model images
      ``field-MFS-model-pb.fits`` and ``field-MFS-filtered-model.fits`` are now
      drawn by WSClean from the sky models of the sectors. The old method can
      still be selected with :term:`model_mosaic_method`.
    - When images are compressed (see :term:`compress_selfcal_images`), the
      model images are now compressed without loss.
    - In direction-dependent cycles with only the ``fast_phase`` and
      ``medium_phase`` solves, the combined phases of both solves are now
      applied.
    - ``field-solutions.h5`` now always holds the slow-gain amplitudes when
      the ``slow_gains`` solve is done.
    - The flux-scale normalization is now applied to the data before the
      calibration solves, with every kind of model prediction.
    - The prediction before a direction-independent solve can now apply
      a flux-scale normalization when no other solutions are applied.
    - Ensured that for :term:`dde_method` = ``single``, the direction-dependent
      phases are applied only once before imaging.
    - Ensured that for :term:`use_wsclean_predict`, the last channel of each
      group of channels is always predicted.
    - When the final cycle is repeated (see
      :term:`ntimes_to_repeat_final_cycle`), the outlier sources are subtracted
      only in the first final cycle.
    - Ensured that DP3 does not write data back into its input MS when
      direction-independent solutions are applied before the solves.
    - Ensured that for the ``selfcal`` strategy, the final cycle uses its own
      parameters independently of the last cycle of selfcal.
    - A calibrating cycle with neither :term:`calibration_strategy` nor legacy
      solve flags now uses the full default DD sequence independently of
      earlier cycles. Each calibrating cycle logs its resolved sequence in
      order and identifies whether it was defaulted. Image-only cycles
      preserve the previous strategy unless explicitly overridden.

See :ref:`upgrading` for notes on upgrading to this version.


Version 2.2 (2026/10/19)
------------------------

This minor release includes the following improvements:

    - Calibration strategies are now more configurable, including support for
      user-defined calibration strategy options.
    - Spectral cubes can now be generated for selected Stokes parameters.
      Deconvolution can optionally be disabled for full-Stokes imaging.
    - Clean masks can be reused between imaging runs, and images of filtered
      calibration sky models can be saved.
    - Imaging now supports frequency-dependent baseline-dependent averaging
      (BDA), with limits to prevent excessive averaging, and BDA can be used
      together with smearing corrections.
    - Astrometric corrections are now applied automatically when appropriate.
    - Rapthor can generate residual visibilities and save model data during
      imaging. Visibility averaging for imaging can optionally be disabled.
    - The final processing cycle can optionally be repeated, and the allowed
      pointing separation for input observations is now configurable.
    - Sky-model downloads and flux-scale normalization can be prepared before
      workflow execution. Reference sky models can be supplied for flux
      normalization, and internet access can be explicitly controlled.
      Local comparison sky models can also be supplied for photometry and
      astrometry diagnostics, and existing flux-normalization solutions can
      be supplied for imaging. Photometry and astrometry checks that require
      a sky model for comparison are skipped if that model is not available;
      other image diagnostics are still saved.
    - Pre-flight and pre-cycle memory checks and logging help identify
      out-of-memory risks before calibration jobs are started.
    - Workflow error handling, logging, restart behavior, and handling of
      temporary and output files have been improved.
    - A new convenience script ``run-rapthor.sh`` runs Rapthor and collects
      the relevant inputs and logs in a tarball once processing has finished.
    - Prediction and calibration workflows have received performance
      improvements, including better reuse of prediction ordering and parallel
      gridding support.
      The cluster option ``parallel_gridding_threads`` has been replaced by
      ``parallel_gridding_tasks``; custom parsets should use the new name.
      Experimental shared facet reads and writes can also be enabled.
    - WSClean-based prediction can now be used to generate model data for
      calibration.
    - Image workflow input generation now correctly provides parallel-gridding
      task counts for every imaging sector.
    - Observation chunking now balances full-data chunks across compute nodes
      while respecting minimum chunk durations, avoiding single-time-slot
      chunks that caused final-cycle imaging failures.
    - Image workflow outputs now correctly allow missing optional sky-model
      images, fixing CWL validation with newer cwltool versions.
    - Calibration workflows now use consistent names for DP3's BDA averaging
      step and its parameters.
    - The default container images and dependencies have been updated,
      including support for Ubuntu 24.04 and NumPy 2. The C++ dependencies are
      now pinned to fixed commit revisions. The most relevant changes in the
      external components used by Rapthor are:

        - WSClean now supports frequency-direction BDA, custom polarization
          selection in faceting, improved IDG facet imaging, and more efficient
          MPI facet I/O. It also includes improvements to smearing corrections,
          model rendering, and the EveryBeam interface.
        - DP3 adds further DDECal solver options, support for BDA model data,
          improved fast prediction, and fixes for BDA processing and calibration
          output. It also supports newer EveryBeam and NumPy versions.
        - IDG-Cal includes new solver and lower-memory options, performance
          improvements, and improved GPU reliability and resource handling.
        - Casacore and python-casacore include newer measures-data handling,
          storage-manager and metadata-compression improvements, and fixes for
          newer compilers and Python/NumPy environments.
        - AOFlagger improves handling of large data sets and spectral
          concatenation, and adds support for additional filterbank formats.
        - SageCal/libdirac is pinned to a revision compatible with Rapthor's
          GLib-free build.
        - The Python dependency stack now supports NumPy 2 and uses LSMTool
          1.9.0 or newer. The temporary cwltool version pin has been removed
          following the CWL output fixes.
        - Development and test dependencies are now defined in dedicated
          dependency groups, including formatting, parallel testing, coverage,
          and socket-isolation tooling.
    - Documentation and example strategy files have been updated to match
      current pipeline behavior and configuration options.
    - Many more improvements and bug fixes. See the git log for details.


Version 2.1 (2025/12/04)
------------------------

This minor release includes the following improvements:

    - Image quality has improved significantly. This is mainly due to the use
      of a more sophisticated calibration strategy.
    - Processing speed has improved further, with typical processing times
      reduced by a factor ~2 compared to v2.0.
    - Time and frequency smearing effects can now be corrected for during the
      prediction part of calibration and during imaging. It is disabled by
      default, as the smearing corrections are still experimental in WSClean,
      and need more testing.
    - The calibration operation can now use image-based prediction.
      Image-based prediction can be faster than the normal prediction,
      especially for large sky models. It is disabled by default, but can be
      useful in certain situations (e.g., when filtering of the calibration
      sky model is disabled).
    - Rapthor can now produce spectral image cubes for Stokes-I with a
      user-specified channel width.
    - IDGCal can now be used for calibration during the final cycle (note: this
      mode should be considered experimental).
    - Improvements in components used by Rapthor, like: AOFlagger, DP3,
      EveryBeam, WSClean, etc. For more details, please refer to their
      respective changelogs.
    - For WSClean, the most relevant changes are:
        - use of multi-frequency interface;
        - sub-pixel rendering;
        - smearing corrections;
        - better I/O in MPI mode thanks to shared facet reads/writes;
        - new options to tweak iteration strategy that lower the number of
          required major iterations;
        - support for time-BDA in facetting mode;
        - and lots of generic code improvements.
    - For DP3, the most relevant changes are:
        - meta data compression;
        - specify initial solutions in DDECal;
        - allow per-direction smoothness values as well as per-antenna
          smoothness and time-integration settings in DDECal;
        - better support of BDA data.
    - Many more improvements and bug fixes. See the git log for details.


Version 2.0 (2025/04/11)
------------------------

This release includes improvements to:

    - Speed across all elements of the processing, with large gains to
      calibration and imaging. The speed improvements are partly due to changes
      to Rapthor and partly to changes to the underlying tools that Rapthor uses
      (e.g., DP3 and WSClean). Users can expect overall processing times to be
      ~ 5 times shorter than for v1.1.
    - Imaging quality and self-calibration stability (e.g., through new
      and tweaked calibration and imaging parameters).
    - Speed of solver convergence by propagating solutions from the
      previous cycle.
    - Determination of astrometry errors in the images (note:
      correction of these errors is planned for a future update).
    - Handling of scratch directories (both local and global) and
      cleanup of temporary files.
    - Self-calibration convergence checks.
    - Support for using LINC's output data products directly as input
      to Rapthor.
    - Chunking of the data (done when the specified data fraction is
      less than one).
    - Smoothing of calibration solutions.
    - Support for multi-epoch observations.
    - Diagnostics (e.g., supplementary images and job statistics).

 and the addition of:

    - Option to generate an initial calibration model directly from the
      input data.
    - Option to use direction-dependent solution intervals and
      direction-dependent smoothness constraints during calibration.
    - Option to do a direction-independent full-Jones solve (with separate
      corrections for all four polarizations) in each cycle.
    - Option to do full-polarization (IQUV) imaging in the final cycle.
    - Generation of overview plots for the field, showing the coverage of
      the calibration model and images.
    - Automatic correction of offsets to the global flux scale.
    - Option to generate calibrated visibilities for one or more
      directions (useful for further processing outside of Rapthor).
    - Option to specify the name of the input data column (previously only
      'DATA' was allowed).
    - Option to download a LoTSS sky model for the initial calibration.
    - Option to specify the facet layout used in calibration and imaging.
    - Support for baseline-dependent averaging during calibration.


Version 1.1 (2023/07/27)
------------------------

This minor release includes the following improvements:

    - Speed up in imaging for data fractions < 1, by first concatenating in time the multiple MS files. This avoids the large penalty incurred when each measurement set is gridded individually by WSClean.
    - SageCal can be used for speeding up the DP3 predict step in the calibration workflow. Note that the use of SageCal prediction is still considered experimental!
    - Improvements in the determination of facet regions for large images.
    - Several improvements in the documentation.
    - Several bug fixes.


Version 1.0 (2023/06/08)
------------------------

This release provides the following functionality:

    - Automated self calibration of HBA observations of "average" fields (i.e., those without very bright or extended sources).
    - Parallelization over multiple nodes of compute clusters (using Slurm).
    - Containerization via Docker or Singularity.

Known limitations, to be addressed in future releases, include the following:

    - Automated self calibration of low declination fields does not yet work well.
    - The use of screens should be considered experimental.
    - The use of GPUs is not yet supported except in imaging when using screens. Work is ongoing to add support for GPUs for prediction.
    - Processing times can be very long for large datasets. Considerable effort is being devoted to speeding up the slowest parts of calibration and imaging.
    - Only Stokes I imaging is currently done.
