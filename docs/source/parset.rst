.. _rapthor_parset:

The Rapthor parset
==================

Before Rapthor can be run, a parset describing the reduction must be made. The parset is a
simple text file defining the parameters of a run in a number of sections. For example, a
minimal parset for a basic reduction on a single machine could look like the following
(see :ref:`tips` for tips on setting up an optimal parset):

.. code-block:: none

    [global]
    dir_working = /path/to/rapthor/working/dir
    input_ms = /path/to/input/dir/input.ms


The available options are described below under their respective sections.

.. note::

    An example parset with all values set to their defaults is available in the Rapthor
    repository in the `settings directory
    <https://git.astron.nl/RD/rapthor/-/blob/main/rapthor/settings/defaults.parset>`_.

    JSON-formatted parsets are also supported. A JSON version of the above example parset is
    available `here
    <https://git.astron.nl/RD/rapthor/-/blob/main/rapthor/settings/defaults.json>`_. Note
    that the file extension must be ".json" (case-insensitive) to be properly recognized.


.. _parset_global_options:

``[global]``
------------

.. glossary::

    dir_working
        Full path to working dir where rapthor will run (required). All output will be
        placed in this directory. E.g., ``dir_working = /data/rapthor``.

    input_ms
        Full path to the input MS files (required). Wildcards can be used (e.g.,
        ``input_ms = /path/to/data/*.ms``). The paths can also be given as a list (e.g.,
        ``input_ms = [/path/to/data1/*.ms, /path/to/data2/*.ms, /path/to/data3/obs3.ms]``).
        Note that Rapthor works on a copy of these files and does not modify the originals
        in any way.

        .. note::

            The MS files output by the `LINC
            <https://linc.readthedocs.io/>`_ pipeline can be directly used with Rapthor.
            See :doc:`preparation` for details.

    separation_tolerance_arcsec
        Sets the pointing separation tolerance (the maximum allowed separation between
        the pointings; default = 0.05 arcsec). This tolerance is used when more than
        one observation is included in :term:`input_ms` to ensure that the observation
        pointings are consistent with one another.

    data_colname
        Data column to be read from the input MS files (default = ``DATA``).
        Every input MS file must have this column: Rapthor checks this when it
        starts and stops with an error that lists the files without it.

    generate_initial_skymodel
        Generate an initial target sky model from the input data (default = ``True``).
        This option is ignored if a file is specified with the :term:`input_skymodel`
        option. When this option is activated, an image of the full field is made from the
        input data (without doing any calibration). The initial sky model is generated
        from the clean components as part of this imaging and will be located in
        the ``dir_working/skymodels/initial_image`` directory.

    generate_initial_skymodel_radius
        The radius out to which the sky model will be generated (default = None, which
        results in coverage out to a width of 2 * FWHM of the primary beam at the mean
        frequency and mean elevation of the observations).

    generate_initial_skymodel_data_fraction
        Fraction of data to use during the generation of the initial sky model (default =
        0.2). If less than one, the input data are divided by time into chunks that sum to
        the requested fraction, spaced out evenly over the full time range.
        Very small selections retain at least two time samples when available, as
        required for Dysco compression, even if this exceeds the requested fraction.

    download_initial_skymodel
        Download the initial sky model automatically instead of using a user-provided one
        (default = ``False``). This option is ignored if a file is specified with the
        :term:`input_skymodel` option or if generation of the initial model is activated
        with the :term:`generate_initial_skymodel` option. The downloaded sky model will
        be named ``dir_working/skymodels/initial_skymodel_{catalog}.txt``, where
        ``{catalog}`` is the name of the catalog server specified by the
        :term:`download_initial_skymodel_server` option.

    download_initial_skymodel_radius
        The radius in degrees out to which a sky model should be downloaded (default =
        5.0).

    download_initial_skymodel_server
        Place to download the initial sky model from (default = ``TGSS``). This can
        either be ``TGSS`` to use the TFIR GMRT Sky Survey, ``LOTSS`` to use the LOFAR
        Two-metre Sky Survey, or ``GSM`` to use the Global Sky Model.

    download_overwrite_skymodel
        Overwrite any existing sky model with a downloaded one (default = ``False``).

    input_skymodel
        Full path to the input sky model file, with true-sky fluxes (required if automatic
        generation or download is disabled). If you also have a sky model with apparent
        flux densities, specify it with the :term:`apparent_skymodel` option.

	See :doc:`preparation` for more info on preparing the sky model.

    apparent_skymodel
        Full path to the input sky model file, with apparent-sky fluxes (optional). Note
        that the source names must be identical to those in the :term:`input_skymodel`.

    regroup_input_skymodel
        Regroup input skymodel as needed to meet target flux (default = ``True``). If
        False, the existing patches are used for the calibration.

    strategy
        Name of processing strategy to use (default = ``selfcal``). A custom strategy can
        be used by giving instead the full path to the strategy file. See
        :ref:`rapthor_strategy` for details on the available predefined strategies and on
        making a custom strategy file.

    selfcal_data_fraction
        No longer used: if it is set, Rapthor logs a warning and ignores it. Use
        :term:`selfcal_data_minutes` instead.

    selfcal_data_minutes
        Time in minutes of each observation to use for self calibration (default = 30).
        At least 20% of each observation is used, the default data fraction of earlier
        versions (96 minutes of an 8-hour observation, for example), and all of an
        observation shorter than the requested time. When only part of an observation
        is used, it is used in time ranges spaced out evenly over the observation,
        preferring its high-elevation part. Each range is the fewest whole solution
        intervals of the longest solve of all selfcal cycles (see
        :term:`calibration_strategy`) that last at least 10 minutes, so that short
        solves do not cut the data into many short pieces: one 20-minute interval, for
        example, or nineteen 32-second ones. The number of ranges is the one that gives
        the time nearest to the one requested, but at least one: with 10-minute solves,
        for example, 96 minutes (20%) of an 8-hour observation are ten ranges, and 30
        minutes of a 2-hour observation are three. When the observation is shorter, or
        the ranges would cover it, all of it is used. The time used does not depend on
        the number of nodes (see :term:`max_nodes`), so that more nodes do not image
        more data, but calibrate the same data sooner (see below).

        All selfcal cycles use the same data, so that the convergence check compares
        images of the same data: the ranges are chosen with the longest solution
        interval of all selfcal cycles. When there are fewer ranges than solves that
        run at once on all the nodes (see :term:`calibration_solves_per_node`), each
        cycle splits each range into as many chunks of whole solution intervals of its
        own solves as can run at once, so cycles that solve only for phases,
        such as the first cycles of the default strategy, can use more chunks, which
        can be shorter than 10 minutes. When a cycle's chunks differ from those of the
        cycle before it, the data are chunked again: once the outliers are peeled, the
        new chunks are cut from the peeled data, so the outliers are not peeled again.
        A cycle that does not calibrate keeps the chunks of the cycle before it, whose
        solutions it applies.

    selfcal_channel_step
        Use one of every N channels for self calibration (default = 1, all channels).
        The channels are counted after any frequency averaging (see
        :term:`average_visibilities <average_visibilities (calibration)>` and
        :term:`average_visibilities <average_visibilities (imaging)>`). The middle
        channel of each group of N is used (for even N, the lower of the two middle
        ones), so that the kept channels cover the whole band and the solution
        intervals are centred close to those of all channels. The direction-dependent
        calibration solves and the imaging of the selfcal cycles, and the imaging for
        the initial sky model, use these channels, which lowers their memory use and
        usually makes them faster, at the cost of noisier solutions and images (by
        about the square root of N). When selfcal used fewer channels, the final cycle
        is always run, with all channels, unless selfcal diverged or failed.

        All observations use the same step, the largest one up to N that divides the
        solution intervals of every observation after averaging (for calibration) and
        the channels of every observation after averaging, leaving at least 4 of them
        (for imaging); a smaller step is logged as a warning. All channels are used by
        the direction-independent solves, which use model data predicted for all
        channels, by the flux-scale normalization, and when the channels are not evenly
        spaced. With screens or either image-based prediction method (see
        :term:`use_image_based_predict` and :term:`use_wsclean_predict`), the
        calibration uses all channels but the imaging is still thinned.

        The calibration and the imaging average thinned data with baseline-dependent
        averaging (see :term:`bda_timebase <bda_timebase (calibration)>`) in time
        only, as averaging in frequency would treat the thinned channels as if they
        were adjacent.

        This option is experimental: its effect on the quality of the solutions and
        images is still being measured, in particular at low signal-to-noise, for
        amplitude solves and with many directions. It needs a DP3 that can read and
        keep every Nth channel (``msin.chanstep`` and the ``chanstep`` of the
        ``filter`` step) and that solves thinned data averaged with BDA (see
        :ref:`faq_installation`). Rapthor checks the DP3 on the machine that starts
        the run, so the other nodes must use the same DP3. A run must be resumed with
        the channel step that it started with, as the products of its operations hold
        the channels of that step.

    final_data_fraction
        Fraction of the data to use in the final processing pass, i.e., after selfcal
        finishes (default = 1.0). When it is less than one, time ranges are used as in
        self calibration (see :term:`selfcal_data_minutes`), with the number of ranges
        nearest to the requested fraction, so that the fraction used can differ from
        the requested one.

    ntimes_to_repeat_final_cycle
        Number of times to repeat the final cycle, if done (default = 0). Setting this
        parameter to a value of one or more may improve the final results but will increase
        the processing time. The first final cycle starts from the input data and peels
        outliers if the first selfcal cycle did; each repeat uses the data of the cycle
        before it, so outliers are not peeled again.

    input_h5parm
        Full path to an H5parm file with scalar phase or diagonal slow-gain
        calibration solutions (default = None). This file is used if no
        calibration is to be done: once Rapthor calibrates, its own solutions
        replace this file. With an image-only DI strategy, Rapthor
        pre-applies this file during imaging preparation. With an image-only DD
        strategy, Rapthor applies this file during imaging and therefore needs
        matching sky-model patches or a facet layout.

        .. note::

            The time and frequency coverage must be sufficient to cover the duration
            and bandwidth of the input dataset.

        .. note::

            For DD use, the directions in the H5parm file must match the
            patches in the input sky model, or, if not, a facet layout file with
            matching directions must be supplied and
            :term:`regroup_input_skymodel` activated. DI use does not require
            an input sky model.

    input_fulljones_h5parm
        Full path to an H5parm file with direction-independent full-Jones
        solutions (default = None). This file is used if no full-Jones
        calibration is to be done: it is used in every cycle until a
        ``full_jones`` solve in the calibration strategy (see :doc:`strategy`)
        replaces it, including cycles that only image. The solutions are
        applied to the data before any other solutions, before the
        direction-independent and direction-dependent solves and before
        imaging, separately from the scalar phase or diagonal slow-gain
        products supplied through :term:`input_h5parm`. If
        the visibilities are averaged before calibration (see
        :term:`average_visibilities <average_visibilities (calibration)>`), the
        averaging is limited so that it fits the time and frequency spacing of
        the solutions in this file.

    input_normalization_h5parm
        Full path to an H5parm file with flux-scale normalization solutions (default =
        None). This file is used if no flux-scale normalization is to be done: it
        is used in every cycle until a cycle with :term:`do_normalize` replaces it.

    facet_layout
        Full path to a text file that defines the facet layout (default = None). This file
        must use the WSClean facet format, specified in the `WSClean documentation
        <https://wsclean.readthedocs.io/en/latest/ds9_facet_file.html>`_. Also note that
        the facet centroids (the `facet point of interest
        <https://wsclean.readthedocs.io/en/latest/ds9_facet_file.html#adding-a-facet-point
        -of-interest>`_) must be defined in the file as well. If a facet file is supplied,
        calibration patches and imaging facets will be set to those specified in the file,
        if possible, and the calibrator selection parameters specified in the strategy
        (e.g., :term:`target_flux`) will be ignored (and therefore the patch and facet
        layout will be held constant between cycles)

        .. note::

            In a given cycle, the calibration patches and imaging facets will match the
            input facet layout unless the layout would result in one or more empty
            calibration patches, in which case the empty patches are removed and the
            layout of the remaining patches is set using Voronoi tessellation.

    dde_mode
        Mode to use to derive and correct for direction-dependent effects: ``faceting`` or
        ``hybrid`` (default = ``faceting``). If ``faceting``, Voronoi faceting is used
        throughout the processing. If ``hybrid``, faceting is used only during the self
        calibration steps; in the final cycle (done after self calibration has been
        completed successfully), IDGCal is used during calibration to generate smooth 2-D
        screens that are then applied by WSClean in the final imaging step.

        .. note::

            The ``hybrid`` mode should be considered experimental.

            IDGCal solves the screens against the calibration sky model at the
            centre of the band of the data only, so the spectral indices of the
            sources are ignored, although the model images are still drawn with
            all their spectral terms, at a cost in memory and time.


.. _parset_calibration_options:

``[calibration]``
-----------------

.. glossary::

    use_included_skymodels
        Include a packaged sky model in calibration when it is within twice the primary
        beam FWHM of the field center (default = ``False``).

    use_image_based_predict
        Use image-based prediction (default = ``False``)? Image-based prediction can be
        faster than the normal prediction, especially for large sky models.

        The sky model is drawn into a model image whose pixels are small enough for
        the longest baseline of the data at its highest frequency, whatever the
        :term:`cellsize_arcsec` of the imaging, and which covers all sources (see
        `Sky model resampling
        <https://wsclean.readthedocs.io/en/latest/skymodel_resampling.html>`_ in the
        WSClean documentation). Its size therefore grows with the longest baseline
        and the extent of the sky model. If it would exceed 16384 pixels on a side,
        or its spectral terms together would exceed 1 GB (WSClean keeps all of them
        in memory for each thread that draws them), its pixels are made no smaller
        than a third of :term:`cellsize_arcsec` instead, to limit the memory that it
        needs, and Rapthor logs a warning that gives the longest baseline for which
        the model is then correct. Rapthor also logs a warning when the image is
        still that large.
        WSClean draws the image in the SIN projection, which shows only the sky in
        front of the phase center, so Rapthor stops with an error if the sky model has
        sources so far from the phase center that the image would reach beyond the
        horizon.

        Baseline-dependent averaging in the calibration (see :term:`bda_timebase
        <bda_timebase (calibration)>`) averages the predicted model with the data,
        after the beam and the corrections are applied.

        DP3 evaluates the beam once for each calibration patch, at the patch
        position, whereas prediction from the sky model evaluates it for each source
        unless :term:`onebeamperpatch` is enabled. The spectrum of each source is
        represented by a polynomial across the band of the data: an ordinary
        polynomial spectrum exactly, and a logarithmic spectrum with enough terms
        (up to 8) to follow a spectral index of -0.8 to within 0.1% across up to two
        octaves; steeper spectra are followed less closely, to about 0.9% for an
        index of -2 at 30-80 MHz and 1.6% across two octaves. Each term is one more
        model image, which WSClean keeps in memory for each thread that draws it and
        DP3 predicts from, so more terms need more memory and time.

        .. note::

            Time and frequency smearing cannot be included in the model when this
            option is used (see :term:`correct_time_frequency_smearing
            <correct_time_frequency_smearing (calibration)>`). If the averaging of
            the input data is such that time or frequency smearing is significant
            within the field of view of interest, then the use of this option is not
            recommended.

    use_wsclean_predict
        Use WSClean to predict calibration model columns before DD calibration solves
        (default = ``False``)? This is an alternative image-based prediction path for
        large sky models. It is mutually exclusive with :term:`use_image_based_predict`;
        if both are enabled, Rapthor keeps ``use_wsclean_predict`` and disables
        ``use_image_based_predict``. The model images have the same pixels and extent
        as for :term:`use_image_based_predict`, but one is drawn for each band of
        :term:`wsclean_predict_bw`, with one spectral term. Both paths draw from a copy
        of the calibration sky model that gives each source an explicit
        ``LogarithmicSI`` value, as DP3 reads it. Direction-independent solutions are
        still applied to the data before the solves, as is the flux-scale
        normalization.
        Baseline-dependent averaging in the calibration (see :term:`bda_timebase
        <bda_timebase (calibration)>`) averages the predicted model with the data,
        after the beam and the corrections are applied.
        WSClean applies the full beam, whatever the setting of :term:`use_array_beam`,
        divided by the beam already applied to the data. It evaluates the beam once for
        each calibration patch, at the patch position, whereas prediction from the sky
        model evaluates it for each source unless :term:`onebeamperpatch` is enabled. If
        :term:`correct_time_frequency_smearing
        <correct_time_frequency_smearing (calibration)>` is enabled, WSClean includes
        the time and frequency smearing of the data in the model, also evaluated at
        the patch position.
        WSClean predicts each band of :term:`wsclean_predict_bw` from the model at
        its centre frequency, so the model spectrum is flat within each band: for a
        spectral index of -0.8 and the default 2 MHz bands, the model is wrong by up
        to about 0.5% at the band edges at 150 MHz and about 2.7% at 30 MHz, and
        smaller bands reduce this error.

        The solves do not start from the solutions of the previous cycle, as they
        do with the other prediction methods. DP3 starts each direction from the
        earlier solution nearest to it on the sky, but it does not know the
        positions of the model columns that WSClean predicts, so it would start
        every direction from the same earlier solution. The solves may therefore
        need more iterations to converge.

        WSClean predicts into an uncompressed copy of the data of each calibration
        time chunk, which is kept in :term:`dir_working` and removed when the
        calibration has finished. Each copy also holds one model column per
        calibration patch, each as large as the data.

    wsclean_predict_bw
        Bandwidth in Hz for each model image drawn during WSClean-based prediction
        (default = ``2e6``). Wide-band data are split into channel groups no wider
        than this value, and a model image is drawn for each group. WSClean predicts
        the model of each calibration patch for all groups at once. The model
        spectrum is flat within each group (see :term:`use_wsclean_predict`), so
        smaller groups follow the source spectra more closely, at the cost of more
        model images.

    wsclean_predict_beam_interval
        Time interval in seconds at which WSClean updates the beam that it applies to
        the model during WSClean-based prediction (default = ``120``). It must be more
        than 0; an interval no longer than the integration time of the data updates the
        beam at every time sample (see :term:`use_wsclean_predict`).

    llssolver
        The linear least-squares solver to use (one of ``qr``, ``svd``, or ``lsmr``;
        default = ``qr``).

    maxiter
        Maximum number of iterations to perform during calibration (default = 150).

    propagatesolutions
        Propagate solutions to next time slot as initial guess (default = ``True``)?

    solveralgorithm
        The algorithm used for solving (one of ``directionsolve``, ``directioniterative``,
        ``lbfgs``, or ``hybrid``; default = ``directioniterative``). When using ``lbfgs``,
        the :term:`stepsize` should be set to a small value like 0.001. For IDGCal solves,
        the ``lbfgs`` algorithm is always used.

    onebeamperpatch
        Calculate the beam correction once per calibration patch (default = ``False``)? If
        ``False``, the beam correction is calculated separately for each source in the
        patch. Setting this to ``True`` can speed up calibration and prediction, but can
        also reduce the quality when the patches are large.

    use_array_beam
        Use the array-factor beam mode when DP3 predicts the calibration model (default =
        ``True``)? This applies to prediction from the sky model and from model images (see
        :term:`use_image_based_predict`). When disabled, DP3 uses the full beam mode. When
        only the array beam is used, a small beam error remains in the data, caused by not
        correcting for the differential element beam. DP3 predicts about four times faster
        with the array beam than with the full beam. Prediction with WSClean (see
        :term:`use_wsclean_predict`) always uses the full beam. With the full beam, the
        beam applied to the input data (for example by LINC) is undone at the start of
        the run, which writes a copy of the data (see :ref:`structure`).

    parallelbaselines
        Parallelize model calculation over baselines, instead of parallelizing over
        directions (default = ``False``).

    sagecalpredict
        Use SAGECal for model calculation during prediction and calibration (default =
        ``False``).

        Flux-scale normalization is not supported with this predictor. Keep
        ``sagecalpredict=False`` if your strategy enables :term:`do_normalize` or
        you supply :term:`input_normalization_h5parm`. Combining these settings can
        cause prediction to fail or produce an incorrect flux scale.

    fast_datause
        This parameter sets the visibilities mode used during the fast-phase solves  (one
        of ``single``, ``dual``, or ``full``; default = ``single``). If set to ``single``,
        the XX and YY visibilities are averaged together to a single (Stokes I)
        visibility. If set to ``dual``, only the XX and YY visibilities are used (YX and
        XY are not used). If set to ``full``, all visibilities are used. Activating the
        ``single`` or ``dual`` mode improves the speed of the solves and lowers the memory
        usage during solving.

        .. note::

            Currently, only :term:`solveralgorithm` = ``directioniterative`` is supported
            when using ``single`` or ``dual`` modes. If one of these modes is activated
            and a different solver is specified, the solver will be automatically switched
            to the ``directioniterative`` one.

    medium_datause
        This parameter sets the visibilities mode used during the medium-phase solves  (one
        of ``single``, ``dual``, or ``full``; default = ``single``). If set to ``single``,
        the XX and YY visibilities are averaged together to a single (Stokes I)
        visibility. If set to ``dual``, only the XX and YY visibilities are used (YX and
        XY are not used). If set to ``full``, all visibilities are used. Activating the
        ``single`` or ``dual`` mode improves the speed of the solves and lowers the memory
        usage during solving.

        .. note::

            Currently, only :term:`solveralgorithm` = ``directioniterative`` is supported
            when using ``single`` or ``dual`` modes. If one of these modes is activated
            and a different solver is specified, the solver will be automatically switched
            to the ``directioniterative`` one.

    slow_datause
        This parameter sets the the visibilities used during the slow-gain solves  (one
        of ``dual`` or ``full``; default = ``dual``). If set to ``dual``, only the XX and
        YY visibilities are used (YX and XY are not used). If set to ``full``, all
        visibilities are used. Activating the ``dual`` mode improves the speed of the
        solves and lowers the memory usage during solving.

        .. note::

            Currently, only :term:`solveralgorithm` = ``directioniterative`` is supported
            when using the ``dual`` mode. If this modes is activated
            and a different solver is specified, the solver will be automatically switched
            to the ``directioniterative`` one.

    stepsize
        Size of steps used during calibration (default = 0.02). When using
        :term:`solveralgorithm` = ``lbfgs``, the stepsize should be set to a small value
        like 0.001.

    stepsigma
        In order to stop solving iterations when no further improvement is seen, the mean
        of the step reduction is compared to the standard deviation multiplied by
        :term:`stepsigma` factor (default = 2.0). If mean of the step reduction is lower
        than this value (noise dominated), solver iterations are stopped since no possible
        improvement can be gained.

    tolerance
        Tolerance used to check convergence during calibration (default = 5e-3).

    fast_freqstep_hz
        Frequency step used during the fast calibration, in Hz (default = 1e6).

    fast_smoothnessconstraint
        Smoothness constraint bandwidth used during the fast calibration, in
        Hz (default = 3e6).

    fast_smoothnessreffrequency
        Smoothness constraint reference frequency used during the fast calibration, in
        Hz. If not specified this will automatically be set to 144 MHz for HBA or the
        midpoint of the frequency coverage for LBA.

    fast_smoothnessrefdistance
        Smoothness constraint reference distance used during the fast calibration, in
        m (default = 0).

    medium_freqstep_hz
        Frequency step used during the medium-fast calibration, in Hz (default = 1e6).

    medium_smoothnessconstraint
        Smoothness constraint bandwidth used during the medium-fast calibration, in
        Hz (default = 6e6).

    medium_smoothnessreffrequency
        Smoothness constraint reference frequency used during the medium-fast calibration, in
        Hz. If not specified this will automatically be set to 144 MHz for HBA or the
        midpoint of the frequency coverage for LBA.

    medium_smoothnessrefdistance
        Smoothness constraint reference distance used during the medium-fast calibration, in
        m (default = 0).

    slow_freqstep_hz
        Frequency step used during the slow calibration, in Hz (default = 1e6).

    slow_smoothnessconstraint
        Smoothness constraint bandwidth used during the slow calibration, in Hz
        (default = 3e6).

    fulljones_freqstep_hz
        Frequency step used during the full-Jones calibration, in Hz (default = 1e6).

    fulljones_smoothnessconstraint
        Smoothness constraint bandwidth used during the full-Jones calibration,
        in Hz (default = 0).

    dd_interval_factor
        Maximum factor by which the direction-dependent solution intervals can be
        increased, so that fainter calibrators get longer intervals (in the fast and slow
        solves only; default = 1). The value determines the maximum allowed adjustment
        factor by which the solution intervals are allowed to be increased for faint
        sources. For a given direction, the adjustment is calculated from the ratio of the
        apparent flux density of the calibrator to the target flux density of the cycle
        (set in the strategy) or, if a target flux density is not defined, to that of the
        faintest calibrator in the sky model. A value of 1 disables the use of
        direction-dependent solution intervals; a value greater than 1 enables
        direction-dependent solution intervals.

        .. note::

            Direction-dependent solution intervals are not currently supported;
            they will be re-enabled in a future update. A value greater than 1 is
            reset to 1 and does not change :term:`solveralgorithm`.

    dd_smoothness_factor
        Maximum factor by which the smoothnessconstraint can be increased, so that
        fainter calibrators get more smoothing (default = 3). The factors are calculated
        in the same way as the direction-dependent interval factors, set by
        :term:`dd_interval_factor`. A value of 1 disables the use of direction-dependent
        smoothness factors; a value greater than 1 enables direction-dependent smoothness
        factors.

    solverlbfgs_dof
        Degrees of freedom for the LBFGS solver (only used when :term:`solveralgorithm` =
        ``lbfgs``; default = 200.0).

    solverlbfgs_minibatches
        Number of minibatches for the LBFGS solver (only used when :term:`solveralgorithm`
        = ``lbfgs``; default = 1).

    solverlbfgs_iter
        Number of iterations per minibatch in the LBFGS solver (only used when
        :term:`solveralgorithm` = ``lbfgs``; default = 4).

    bda_timebase (calibration)
        Maximum baseline used in baseline-dependent time averaging (BDA) during the
        calibration, in m (default = 20000). A value of 0 will disable the averaging.
        Depending on the solution time step used during the calibration,
        activating this option may improve the speed of the solve and lower the memory
        usage during solving. The short baselines are averaged over no more than the
        shortest solution interval of the direction-dependent solves of the cycle,
        including any medium-phase or full-Jones solves, and keep at least one
        channel in each of their solution intervals in frequency.

        .. note::

            DP3 builds without commit 31211497 ("Support initial solutions in
            the BDA version of DDECal", December 2026), including DP3 6.6,
            ignore the initial solutions of a solve whenever BDA is used, which
            is the default. The solves then do not start from the solutions of
            the earlier cycles.

    bda_frequencybase (calibration)
        Maximum baseline used in baseline-dependent frequency averaging (BDA) during the
        calibration, in m (default = 5000). A value of 0 will disable the averaging.
        Depending on the solution time step used during the calibration,
        activating this option may improve the speed of the solve and lower the memory
        usage during solving.

    correct_time_frequency_smearing (calibration)
        Correct for time and frequency smearing during the prediction part of
        calibration (default = ``False``). Generally, if enabled and imaging is
        to be done, the identical parameter in the ``[imaging]`` section should
        also be enabled.

    average_visibilities (calibration)
        Average the input visibilities in time and frequency before the
        direction-dependent calibration solves (default = ``True``). Averaging
        makes the solves faster and lowers their memory use. Rapthor chooses the
        largest averaging for which:

        - the reduction in peak flux density due to time and bandwidth smearing
          at the calibrator farthest from the phase center is no more than
          :term:`max_peak_smearing <max_peak_smearing (calibration)>`. As for
          imaging, the resolution is taken to be three times
          :term:`cellsize_arcsec`, and the averaging is never more than 120 s or
          2 MHz. If the only calibrator lies at the phase center, these limits
          are the only ones that apply. The distance is measured to the center
          of each calibrator patch, so sources in the outermost patch can lie
          slightly farther out;
        - every solution interval is a whole number multiple of the averaged
          time slots and averaged channels, so an averaged time slot is never
          longer than the shortest solution interval and an averaged channel
          is never wider than the narrowest one. This applies to the solves done in the cycle
          (including the shorter intervals of brighter calibrators when
          direction-dependent solution intervals are used) and to the
          direction-independent and full-Jones solutions that are applied to the
          data before the direction-dependent solves. For full-Jones solutions
          supplied through :term:`input_fulljones_h5parm`, the averaged time
          slots and channels must also divide the time and frequency spacing of
          the solutions in the file. If that spacing is not a whole number of
          time slots or channels of the input data, the data are not averaged
          in that dimension;
        - the number of channels in the input data is a whole number multiple of
          the number of channels averaged together, and the averaging is no
          longer than the observation. If the channels of the input data are not
          evenly spaced or do not all have the same width, the data are not
          averaged in frequency.

        Solution intervals that share no common factor can therefore prevent
        averaging altogether. The averaging is done before any other step of the
        calibration, so image-based prediction (see :term:`use_image_based_predict`)
        and baseline-dependent averaging (see
        :term:`bda_timebase <bda_timebase (calibration)>`) work on the averaged
        data. If :term:`correct_time_frequency_smearing
        <correct_time_frequency_smearing (calibration)>` is enabled, the model
        visibilities predicted from the sky model include the smearing caused by
        the averaging. Prediction from model images with
        :term:`use_image_based_predict` does not include the smearing.

        .. note::

            The visibilities are not averaged:

            - when :term:`use_wsclean_predict` is enabled, since DP3 cannot
              average the model data predicted by WSClean (a warning is logged);
            - for direction-independent calibration, which solves against model
              visibilities that were predicted beforehand;
            - for the generation of screens (see :term:`dde_mode`), which does
              not use the DP3 calibration steps.

    max_peak_smearing (calibration)
        Maximum desired reduction in the peak flux density of the calibrator farthest
        from the phase center due to bandwidth smearing (at the mean observing frequency) and
        time smearing (default = 0.15 = 15% reduction in peak flux), when
        :term:`average_visibilities <average_visibilities (calibration)>` is
        enabled. Higher values result in shorter run times but more smearing of
        the calibrators away from the phase center. The value must be at least 0
        and less than 1.

    calibration_channel_sets
        Split the direction-dependent solves of each time chunk into this many
        channel sets (default = 1, no split). With S sets, set s holds channels s,
        s + S, s + 2S, ... (counted after the averaging of
        :term:`average_visibilities <average_visibilities (calibration)>`), so
        every set covers the whole band. Each set is solved by its own DP3 process,
        with the same chain of solves, its solutions are moved to the centres of the
        solution intervals of all channels, and the solutions of the sets are then
        averaged into one solution table per solve: the phases as unit vectors after
        referencing them to the same station, the amplitudes geometrically, both
        weighted by the solution weights. A merged solution is flagged where it is
        flagged in every set, where the sets share no solved station to reference
        their phases to, and where the phases of the sets cancel out. The tasks of
        the sets are numbered from 1 (``solve_chunk_N_set_1``) and their solution
        tables from 0 (``fast_phase_0_set0.h5parm``), as for the time chunks.

        The sets run as separate tasks, so they spread over nodes that the time
        chunks leave idle, and each process holds about 1/S of the data, so its
        memory use is about S times lower. As each node runs a fixed number of
        solves at a time (see :term:`calibration_solves_per_node`), a split gains
        time only where the time chunks leave room for more solves, so S is a
        maximum: each chunk is split into at most as many sets as there are solves
        at a time on all the nodes (see :term:`max_nodes`) per chunk, rounded down.
        With S = 4 and one solve per node, for example, the 3 time chunks of a
        selfcal cycle with 10-minute solves of 30 minutes of data (see
        :term:`selfcal_data_minutes`) are split into 2 sets on 6 nodes and into 4
        sets on 12 nodes, but a cycle with a chunk on every node is not split.

        A chunk is also split, within the same maximum, when the solves of all
        channels that a node runs at once would not fit in its memory by the DP3
        memory estimate (see :term:`mem_per_node_gb`): into enough sets that they
        do. With 2 solves per node of 300 GB each and 700 GB per node, for example,
        each chunk is split into 2 sets, so that the node runs its solves as 4 of
        150 GB at once rather than 2 at a time.

        Only cycles that use all channels are split: a thinned selfcal cycle (see
        :term:`selfcal_channel_step`) is not. The direction-independent solves, the
        generation of screens and either image-based prediction method (see
        :term:`use_image_based_predict` and :term:`use_wsclean_predict`) always use
        all channels together. The number of sets actually used is the largest one up
        to S that divides the solution intervals of the solves after averaging of
        every observation, so that all observations use the same sets; a smaller
        number is logged as a warning. Channels that are not evenly spaced are not
        split. Like thinned data, the data of the sets are averaged with BDA in time
        only.

        This option is experimental: each set corrects its model with its own
        earlier solves, so the merged solutions match a solve of all channels only
        approximately, and their quality is still being measured. It needs the same
        DP3 as :term:`selfcal_channel_step`, and a run must be resumed with the
        value that it started with (the number of sets of the cycles that have
        not run yet may still change with the number of nodes).

.. _parset_imaging_options:

``[imaging]``
-------------

.. glossary::

    cellsize_arcsec
        Pixel size in arcsec (default = 1.5).

    robust
        Briggs robust parameter (default = -0.65).

    min_uv_lambda
        Minimum uv distance in lambda to use in imaging (default = 80).

    max_uv_lambda
        Maximum uv distance in lambda to use in imaging (default = 1e6).

    mgain
        Cleaning gain for major iterations, passed to the imager (default = 0.8). This
        setting does not affect the first "initial_image" round.

    taper_arcsec
        Taper to apply when imaging, in arcsec (default = 0).

    local_rms_strength
        Strength to use for the local RMS thresholding (default = 0.8). The
        strength is applied by WSClean to the local RMS map using ``local_rms ^
        strength``.

    local_rms_window
        Size of the window (in number of PSFs) to use for the local RMS thresholding
        (default = 50).

    local_rms_method
        Method to use for the local RMS thresholding: ``rms`` or ``rms-with-min``
        (default = ``rms``).

    do_multiscale_clean
        Use multiscale cleaning (default = ``True``)?

    bda_timebase (imaging)
        Maximum baseline used in baseline-dependent time averaging (BDA) during
        imaging, in m (default = 20000). A value of 0 will disable time BDA.
        Activating this option may improve the speed of imaging.

    bda_frequencybase (imaging)
        Maximum baseline used in baseline-dependent frequency averaging (BDA) during
        imaging, in m (default = 5000). A value of 0 will disable frequency BDA.
        Activating this option may improve the speed of imaging.

    dde_method
        Method to use to correct for direction-dependent effects during imaging:
        ``single`` or ``full`` (default = ``full``). If ``single``, a single,
        direction-independent solution (i.e., constant across the image sector) will be
        applied for each sector. In this case, the solution applied is the one in the
        direction closest to each sector center. If ``full``, the full,
        direction-dependent solutions are applied (using either facets or screens).

    filter_skymodel
        Filter out sky model components that lie outside of islands detected by PyBDSF
        (default = ``True``). If ``True``, only clean components from WSClean whose
        centers lie inside of detected islands are kept in the sky model used for
        calibration in the next cycle. If ``False``, all clean components generated by
        WSClean are kept in the sky model.

        .. note::

            It is not recommneded to turn off filtering of the sky model unless the
            :term:`use_image_based_predict` or :term:`use_wsclean_predict` parameter is
            set, as the sky model without filtering can be very large (resulting in
            runtimes becoming very long unless image-based predict is used).

    source_finder
        Source finder used when filtering the sky model (default = ``bdsf``).

    save_visibilities
        Save visibilities used for imaging (default = ``False``). If ``True``, the imaging
        MS files will be saved, with the the direction-independent full-Jones solutions,
        if available, applied. Note, however, that the direction-dependent solutions will
        not be applied unless :term:`dde_method` = ``single``, in which case the solutions
        closest to the image centers are used.

    save_residual_visibilities
        Save residual visibilities for the final image (default = ``False``).
        If ``True``, WSClean keeps the model data required for the final image, and Rapthor
        writes residual Measurement Sets as DATA minus MODEL_DATA in
        ``visibilities/image_X/sector_Y``. Residual visibilities are not saved if the
        input observations have different stations, as they cannot then be concatenated
        in time.

    average_visibilities (imaging)
        Perform averaging of the input visibilities for imaging (default = ``True``),
        determined by the maximum allowed before smearing effects become important (see
        :term:`max_peak_smearing <max_peak_smearing (imaging)>`). The averaging
        steps are the largest whole numbers of time slots and channels for which
        the time and bandwidth smearing stay within the limit. The number of
        channels averaged together must also divide the number of channels in
        the input data.

        .. note::

            This works in conjunction with :term:`save_visibilities`, so that
            visibilities used in each imaging cycle can be saved without averaging
            (unless other averaging such as BDA is requested).

    save_image_cube
        Save frequency cube(s) for the given Stokes parameters (default = ``False``).
        If ``True``, a cube is constructed from the channel images made during the
        final imaging step, once self calibration has been completed. The width of the
        frequency channels in the cube is set by the :term:`channel_width_hz` parameter
        in the strategy file. The Stokes parameters for which cubes will be made should
        be specified with the :term:`image_cube_stokes_list` parameter.

    image_cube_stokes_list
        The list of Stokes parameters for which frequency cubes should be saved,
        specified as a comma-separated list (e.g., ``[Q, U]``; default = ``[I]``).

    save_supplementary_images
        Save the supplementary images during each imaging cycle (default = ``False``). For now,
        this is just the PyBDSF-generated masks used for filtering of the sky model (if
        :term:`filter_skymodel` = ``True``).

    save_filtered_model_image
        Save images of the filtered sky model made during each imaging cycle
        (default = ``False``). No image is made in a cycle that also images
        Stokes Q, U and V. See :ref:`model_mosaics`.

    model_mosaic_method
        Method used to generate model mosaics from multiple imaging sectors
        (default = ``wsclean``). With ``wsclean``, the model mosaic is drawn by
        WSClean from the sky models of the sectors. With ``sparse_fits``, the
        model images of the sectors are regridded instead; this method is
        intended mainly for testing. See :ref:`model_mosaics` for what each
        method produces, and for cycles that image Stokes Q, U and V.

    compress_selfcal_images
        Compress intermediate selfcal images to reduce storage space (default = ``True``). Uses default
        ``fpack`` compression parameters, see `fpack documentation <https://heasarc.gsfc.nasa.gov/fitsio/fpack/>`_
        for details on precision. Some tools may be unable to read compressed fits files and will
        require decompression to be run first. This can be done with the ``funpack`` tool .
        The model images made by WSClean and the mosaics of model images are, however,
        compressed without loss, so that their pixel values are kept exactly.

    compress_final_images
        Compress the final images to reduce storage space (default = ``False``).
        See :term:`compress_selfcal_images` option for compression details.

    idg_mode
        IDG (image domain gridder) mode to use in WSClean (default = ``cpu``). The mode
        can be ``cpu`` or ``hybrid``.

    mem_gb
        Maximum memory in GB (per node) to use for WSClean jobs (default = 0 = all
        available memory).

        .. note::

            If the :term:`mem_per_node_gb` parameter is set, then the maximum memory
            for WSClean jobs will be set to the smaller of ``mem_gb`` and
            ``mem_per_node_gb``.

    apply_diagonal_solutions
        Apply separate XX and YY corrections during facet-based imaging (default =
        ``True``). If ``False``, scalar solutions (the average of the XX and YY
        solutions) are applied instead. (Separate XX and YY corrections are always applied
        when using non-facet-based imaging methods.)

    make_quv_images
        Make Stokes QUV images in addition to the Stokes I image (default = ``False``).
        If ``True``, Stokes QUV images are made during the final imaging step, once self
        calibration has been completed.

    pol_combine_method
        The method used to combine the polarizations during deconvolution can also be
        specified. This method can be "link" to linked polarization cleaning or "join" to
        use joined polarization cleaning (default = link). When using linked cleaning,
        the Stokes I image is used for cleaning and its clean components are subtracted
        from all polarizations.

    disable_iquv_clean
        Disable clean for the full-Stokes imaging (default = ``False``). If ``True``,
        no cleaning is done during full-Stokes imaging.

        .. note::

            Clean can be disabled only for full-Stokes imaging (i.e., only when
            :term:`make_quv_images` = ``True``).

        .. warning::

            Disabling clean can speed up processing, but the resulting images
            (including Stokes I) may be of poor quality and/or have sources with
            incorrect flux densities.

    dd_psf_grid
        The number of direction-dependent PSFs which should be fit horizontally and
        vertically in the image (default = ``[0, 0]`` = scale with the image size, with
        approximately one PSF per square degree of imaged area). Set to ``[1, 1]`` to use
        a direction-independent PSF.

    use_mpi
        Use MPI to distribute WSClean jobs over multiple nodes (default = ``False``)? If
        ``True`` and more than one node can be allocated to each WSClean job (i.e.,
        ``max_nodes`` / ``num_images`` >= 2), then distributed imaging will be used (only
        available if :term:`batch_system` = ``slurm`` or ``slurm_static``). WSClean is
        started with ``mpirun``, with one process on each node. WSClean
        distributes the output channels over the nodes, so a sector uses no
        more nodes than it has output channels. With facets, all facets of
        an output channel are sent to its node together (WSClean's
        ``-compound-tasks``, or shared reads and writes if
        :term:`shared_facet_rw` is used), so that no node waits for work.

        .. note::

            When MPI is used, WSClean's temporary files are placed in
            :term:`global_scratch_dir` if it is set, and otherwise in
            :term:`dir_working`, because all the nodes must be able to see them.

        .. note::

            Whether MPI works depends on how MPI and Slurm are set up on the
            cluster. Check this mode with a short run before using it for a
            full reduction.

    shared_facet_rw
        Permit WSClean's ``-shared-facet-reads`` and ``-shared-facet-writes``
        during facet imaging (default = ``False``). With sharing, WSClean reads
        the data of an output channel once for all facets and grids the facets
        of one channel at a time. Without sharing, it reads and grids every
        facet of every output channel separately. When requested, Rapthor
        chooses both flags together for each sector, and uses sharing unless
        it would more than halve the number of parallel gridding tasks:

        * One facet: sharing is disabled.
        * Two or more facets: sharing is enabled when the number of parallel
          gridding tasks with sharing is at least half the number without
          sharing. Otherwise sharing is disabled.

        The number of parallel gridding tasks respects the requested
        :term:`parallel_gridding_tasks`, :term:`max_cores`, and WSClean's actual
        thread budget. The number of facets is the number of calibration
        facets that overlap with the image of the sector, since WSClean skips
        the other facets; DD-PSF regions do not count. Sectors with different
        numbers of facets or output channels may use different sharing modes.
        Setting this option to ``False`` disables sharing at every facet count
        and node count.

        For data averaged in frequency with baseline-dependent averaging
        (:term:`bda_frequencybase (imaging)`, on by default), sharing needs a
        WSClean build from 18 November 2026 or later. WSClean 3.8 and earlier
        stop with "Can't use bulk inversion with BDA yet". With those
        versions, set :term:`bda_frequencybase (imaging)` to 0 to use sharing.

        This resource-based comparison is an experimental heuristic, not a
        measured performance crossover. See the
        `WSClean facet documentation
        <https://wsclean.readthedocs.io/en/latest/facet_based_imaging.html#enabling-shared-reads>`_.

        .. warning::
            This option and its selection policy are experimental. Shared I/O
            can save repeated reads and writes, but gain/beam corrections and
            facet geometry can outweigh those savings.

    reweight
        Reweight the visibility data before imaging (default = ``False``). If ``True``,
        data with high residuals (compared to the predicted model visibilities) are
        down-weighted. This feature is experimental and should be used with caution.

    grid_width_ra_deg
        Size of area to image when using a grid (default = 1.7 * mean FWHM of the primary
        beam).

    grid_width_dec_deg
        Size of area to image when using a grid (default = 1.7 * mean FWHM of the primary
        beam).

    grid_center_ra
        Center of area to image when using a grid (default = phase center).

    grid_center_dec
        Center of area to image when using a grid (default = phase center).

    grid_nsectors_ra
        Number of sectors along the RA axis (default = 0). The number of sectors in Dec
        will be determined automatically to ensure the whole area specified with
        :term:`grid_center_ra`, :term:`grid_center_dec`, :term:`grid_width_ra_deg`, and
        :term:`grid_width_dec_deg` is imaged. Set to 0 to force a single sector for the
        full area. A grid of sectors can be useful for computers with limited memory but
        generally will give inferior results compared to an equivalent single sector.

    sector_center_ra_list
        List of image centers (default = ``[]``). Instead of a grid, imaging sectors can
        be defined individually by specifying their centers and widths.

    sector_center_dec_list
        List of image centers (default = ``[]``).

    sector_width_ra_deg_list
        List of image widths, in degrees (default = ``[]``).

    sector_width_dec_deg_list
        List of image  widths, in degrees (default = ``[]``).

    max_peak_smearing (imaging)
        Max desired peak flux density reduction at the middle of the image edges
        farthest from the image center due to bandwidth smearing (at the mean
        observing frequency) and time smearing (default = 0.15 = 15% reduction
        in peak flux). Higher values result in shorter run times but more
        smearing away from the image center. The averaging steps are rounded
        down, so the reduction does not exceed this value. The value must be at
        least 0 and less than 1. Note this option is not considered if
        :term:`average_visibilities <average_visibilities (imaging)>` = ``False``.

    correct_time_frequency_smearing (imaging)
        Correct for time and frequency smearing during imaging (default =
        ``False``). Generally, if enabled and calibration is to be done, the
        identical parameter in the ``[calibration]`` section should also be
        enabled.

    skip_final_major_iteration
        Skip the final WSClean major iteration for all but the last processing cycle
        (default = ``True``). If ``True``, the final iteration is skipped during
        imaging, which speeds up imaging but degrades the image slightly;
        however, the sky model is not affected by this setting. Therefore, it is
        safe to use this option for self calibration cycles.

        .. note::

            The final WSClean major iteration is never skipped in the final
            processing cycle regardless of this setting.

    skip_corner_sectors
        Skip corner sectors defined by the imaging grid (default = ``False``)? If ``True``
        and a grid is used (defined by the ``grid_*`` parameters above), the four corner
        sectors are not processed (if possible for the given grid).

    use_clean_mask
        Use a clean mask during cleaning (default = ``False``)? If ``True``, the clean mask
        generated by WSClean is used during cleaning. If ``False``, no clean mask is used
        in wsclean.

    photometry_skymodel
        Full path to the sky model file for photometry comparison when generating
        image diagnostics. If this is not set, a sky model will be downloaded from
        the TGSS and LOTSS catalogs. If this is not possible a backup sky model will be
        downloaded from the NVSS catalog. Default = ``None`` (sky model will be
        downloaded by default).

    astrometry_skymodel
        Full path to the sky model file for astrometry comparison when generating
        image diagnostics. If this is not set, a sky model will be downloaded from
        Pan-STARRS. Default = ``None`` (sky model will be downloaded by default).

    normalization_skymodels
        List of at least two sky model paths used for flux normalization when enabled
        by the strategy (see :term:`do_normalize`). The default is ``None``, which allows
        Rapthor to download suitable sky models when internet access is available.

    normalization_reference_frequencies
        Reference frequencies, in Hz, corresponding to ``normalization_skymodels``
        (default = ``None``). A sky model at the frequency of a survey used in the
        normalization (74 MHz for VLSSr and 327 MHz for WENSS) is treated as a copy
        of that survey, so it gives the same result as the downloaded catalog. Any
        other sky model is used without a flux correction and with no flux error.

.. _parset_cluster_options:

``[cluster]``
-------------

The options in this section set where and how the processing is run. For a run
on a single machine, the defaults are usually sufficient. See :ref:`running`
for how these options are used.

.. glossary::

    batch_system
        Cluster batch system (default = ``single_machine``). Use
        ``single_machine`` when running on a single machine, and ``slurm`` or
        ``slurm_static`` to use multiple nodes of a Slurm-based cluster.

        With ``single_machine``, Rapthor starts the Dask scheduler and workers
        that it needs itself. With ``slurm`` or ``slurm_static``, Rapthor uses a
        Dask scheduler and workers that you have started inside your Slurm job
        (see :ref:`running_on_cluster`), and the address of the scheduler must
        be given (see :term:`dask_scheduler`). Rapthor does not submit Slurm
        jobs itself.

        The ``slurm`` and ``slurm_static`` systems differ only when
        :term:`use_mpi` is set: with ``slurm_static``, all of the nodes set by
        :term:`max_nodes` are used for imaging with MPI, whereas with
        ``slurm`` one node fewer is used for each imaging sector.

    max_nodes
        When :term:`batch_system` is ``slurm`` or ``slurm_static``, the number
        of nodes of the cluster to use. The default is 0, which results in a
        value of 1 for ``single_machine`` and 12 for the Slurm batch systems.
        Set this to the number of nodes in your Slurm job. Each observation is
        split in time into chunks that the nodes can work on at the same time.
        When all of an observation is used, it is split into up to this many
        balanced chunks, times :term:`calibration_solves_per_node`; when only part
        of it is used, each of its time ranges is a chunk, or is split into several
        when there are fewer ranges than that (see :term:`selfcal_data_minutes`). Each chunk holds a whole
        number of the longest calibration solution intervals of the cycle and
        at least two samples, so cycles that solve only for phases can use more
        chunks than cycles that also solve for slow gains. All selfcal cycles
        use the same data, chosen with the longest solution interval of any of
        them, and cycles that split them into the same chunks share them, so
        that the data are not chunked again between them. Only the last chunk
        of the observation, or of each time range when only part of the
        observation is used, may also hold part of an interval: the ranges are
        whole numbers of the longest interval of any selfcal cycle, which need
        not be a whole number of the cycle's own. With 4-minute solves in one
        cycle and 10-minute solves in a later one, for example, each 10-minute
        range ends with half a 4-minute interval in the first cycle.

    local_dask_workers
        Number of Dask workers to start when Rapthor uses the ``single_machine``
        batch system (default = 1). For other batch systems, Rapthor ignores
        this setting. Each worker runs one step of the
        processing at a time, so this is the number of DP3 or WSClean commands
        that can be run at the same time. See :ref:`local_dask_runtime` for
        when it is useful to set this.

    cpus_per_task
        The number of processors that each task may use (default = 0 = all the
        processors of the machine on which Rapthor is started). When
        :term:`batch_system` = ``slurm``, set this value to the number of
        processors per node, so that each task gets the entire node to itself,
        which is the recommended way of running Rapthor.

    mem_per_node_gb
        The amount of memory per node in GB that Rapthor may use (default = 0
        = all). When set, it limits the memory of each Dask worker that Rapthor
        starts on a single machine, the memory used by WSClean (see
        :term:`mem_gb`), and the amount of data that the predict operation
        holds in memory at once.

        Rapthor also uses this value for DP3 calibration memory checks. A preflight
        check uses each strategy step's maximum number of directions, and a second
        check before each calibration cycle uses the resolved facet count and DP3
        solve intervals. If ``mem_per_node_gb`` is zero, the checks compare against
        memory available on the machine running Rapthor. When running on multiple
        nodes, set ``mem_per_node_gb``, because the memory of the machine on which
        Rapthor is started may not be the same as that of the other nodes.

        The estimate uses decimal GB and a conservative current DP3 peak-memory model
        of 80 bytes per visibility sample. It includes the original data buffer,
        visibility copies, weights, and weighted data. When the visibilities are
        averaged before the direction-dependent solves (see
        :term:`average_visibilities <average_visibilities (calibration)>`), the
        check before each calibration cycle uses the averaged number of channels
        and time slots. The preflight check runs before the averaging is known, so
        it uses the unaveraged data. Baseline-dependent averaging is not taken into
        account. By default, Rapthor logs likely out-of-memory configurations but
        continues processing.

        The estimated peak memory is calculated as follows, where ``timestep``
        and ``freqstep`` are the averaging steps in time slots and channels (1
        when the data are not averaged)::

            baselines = nstations * (nstations + 1) // 2
            channels = nchannels // freqstep
            sampling_interval_seconds = time_per_sample_seconds * timestep
            time_steps = ceil(solution_interval_seconds / sampling_interval_seconds)
            samples = baselines * channels * time_steps * (directions + 1)

            visibility_copies_gb = samples * 4 * 8 / 1e9
            weights_gb = samples * 4 * 4 / 1e9
            weighted_data_gb = samples * 4 * 8 / 1e9
            peak_memory_gb = visibility_copies_gb + weights_gb + weighted_data_gb

        A DI solve always uses one direction. A DD preflight estimate uses the
        strategy step's ``max_directions`` value, while the resolved estimate uses the
        actual number of calibration facets. The additional direction in
        ``directions + 1`` accounts for DP3 retaining the original data buffer.

    fail_on_calibration_oom_risk
        Stop Rapthor when a DP3 calibration memory estimate is greater than the
        applicable memory limit (default = ``False``). This applies to both the
        preflight upper bound and the resolved estimate immediately before each
        calibration cycle. An estimate exactly equal to the limit is allowed.

        When enabled, a high-risk estimate raises an actionable error before the
        affected pipeline operation starts. If capacity cannot be determined or the
        estimate cannot be calculated, the check remains advisory.

    calibration_solves_per_node
        Maximum number of DP3 calibration solves that run at the same time on each
        node (default = 1). A DP3 calibration often uses only part of the processors
        of a large node, so running several solves at once can calibrate faster.
        Each observation is split into time chunks, and channel sets if requested
        (see :term:`calibration_channel_sets`), for this many solves on each node
        (see :term:`max_nodes`). The solves that share a node run in one task, which
        gives each of them an equal share of :term:`max_threads`, while every other
        task still has a node to itself.

        Fewer solves share a node when fewer are needed to give every node its share
        of them, so that each solve has as many threads as possible, and when they
        would not all fit in the memory of the node by the DP3 memory estimate of the
        largest solve (see :term:`mem_per_node_gb`, which should be set when running
        on multiple nodes). If :term:`calibration_channel_sets` allows, the solves
        are first split into channel sets that fit. No more solves share a node than
        :term:`max_threads`. The solves are spread evenly over the nodes, so 12 solves
        of up to 3 at once on 5 nodes run as 3, 3, 2, 2 and 2 solves. The number used
        is logged. If the memory of the solves cannot be estimated, they run one at a
        time. This option is experimental: its gain in speed depends on the node and
        on the solves, and it is still being measured.

    calibration_numa_binding
        Keep each of the calibration solves that share a node on the processors of
        one NUMA node (default = ``False``). Many large nodes have two or more
        NUMA nodes, usually one per socket, each with memory of its own that its
        processors reach faster than the memory of the others. ``lscpu`` lists
        them, for example ``NUMA node0 CPU(s): 0-47,96-143``. When this option is
        set and a node runs several solves at once (see
        :term:`calibration_solves_per_node`), the solves are spread over the NUMA
        nodes in turn and each is kept on the processors of its NUMA node, so that
        it mostly uses the memory of that NUMA node. A solve uses the memory of
        another NUMA node only when that of its own is full, so this does not
        lower the memory available to it.

        Each solve gets its share of :term:`max_threads`, but no more threads than
        its NUMA node has processors for the solves on it. For example, on a node
        with two NUMA nodes of 96 processors each and ``max_threads = 192``, two
        solves at once get one NUMA node and 96 threads each, and three solves get
        48, 64 and 48 threads. Choose :term:`calibration_solves_per_node` as a
        multiple of the number of NUMA nodes, so that every NUMA node has the same
        number of solves. Only the processors that the job may use count, so a
        Slurm job given part of a node uses the NUMA nodes of that part. The NUMA
        node of each solve is logged and recorded in
        ``dir_working/logs/commands.jsonl``. A solve that runs alone on a node,
        and every other command, is not kept on a NUMA node. This option has no
        effect on macOS. This option is experimental: its gain in speed is still
        being measured.

    max_cores
        Maximum number of cores per task to use on each node (default = 0 = all).

    max_threads
        Maximum number of threads per task to use on each node (default = 0 = all).

    filter_skymodel_ncores
        Number of cores used by PyBDSF when filtering the sky model during
        imaging (default = 0 = :term:`max_threads`). This
        value can be set separately from :term:`max_threads`, since the
        filtering may run faster with fewer cores than DP3 or WSClean use.

    deconvolution_threads
        Number of threads to use by WSClean during deconvolution (default = 0 = 2/5 of
        ``max_threads``, but not more than 14).

    parallel_gridding_tasks
        Number of task groups WSClean can use for parallel gridding. This
        option is not used when screens are applied, because WSClean cannot
        grid in parallel in that case. If this is
        set to 0 (default), Rapthor uses one task for every eight threads of
        WSClean (:term:`max_threads` locally, or :term:`cpus_per_task` with
        MPI), with a minimum of 1. Rapthor caps the value by
        :term:`max_cores` and by
        the gridding work that is available on a node. With shared facet I/O
        this is the number of facets. Without sharing, it is the number of
        output channels per node (rounded down, with a minimum of one) times
        the number of facets, or the output channels per node when facets are
        not used.
        It then prefers a value that divides WSClean's actual ``-j`` thread
        count (:term:`max_threads` locally, or :term:`cpus_per_task` with MPI),
        so that every task gets the same number of threads. If that would give
        up more than a quarter of the tasks, as with a prime number of threads,
        the capped value is used and WSClean rounds the threads per task up.

        For example, with 20 output channels, 192 threads per rank,
        ``max_cores = 192`` and a requested limit of 24 tasks, the number of
        parallel gridding tasks is as follows when :term:`shared_facet_rw` is
        enabled:

        .. list-table:: Parallel gridding tasks for 20 output channels
            :header-rows: 1

            * - Nodes
              - 1 facet
              - 2 facets
              - 6 facets
              - 12 facets
              - 24 facets
            * - 1
              - 16
              - 24
              - 24
              - 12 (shared)
              - 24 (shared)
            * - 3
              - 6
              - 12
              - 24
              - 12 (shared)
              - 24 (shared)
            * - 5
              - 4
              - 8
              - 24
              - 12 (shared)
              - 24 (shared)
            * - 10
              - 2
              - 2 (shared)
              - 6 (shared)
              - 12 (shared)
              - 24 (shared)
            * - 20
              - 1
              - 2 (shared)
              - 6 (shared)
              - 12 (shared)
              - 24 (shared)

        When :term:`shared_facet_rw` is disabled, sharing is never used. The
        cells that are marked as shared then have the same number of tasks or
        twice as many. These examples describe the policy, not measured
        optimal node counts or runtimes.
        The facet count, sharing mode, channels, nodes, threads and
        gridding concurrency are recorded in the Rapthor log for each sector.

    local_scratch_dir
        Full path to a local disk on the nodes for the temporary files of each
        command, including those written by WSClean (default = ``None``). This
        parameter is useful if you have a fast local disk (e.g., an SSD). The
        path does not have to be on a shared filesystem, and does not have to
        exist on the machine on which Rapthor is started: Rapthor creates a
        directory for each command on the node that runs it and removes it
        when the command has finished. The path may contain environment
        variables (e.g., ``$TMPDIR``) and ``~``; these are expanded on the node
        that runs the command.

        If this parameter is not set, WSClean writes its temporary files to
        :term:`dir_working`, and the other commands use the default temporary
        directory of the node.

        With :term:`use_wsclean_predict`, WSClean keeps the reordered data of a
        calibration time chunk here while it predicts the model of each
        calibration patch, which needs space for about one copy of the data of
        the chunk.

        When Rapthor is run on a single machine, the Dask workers that it
        starts also use this directory for their own temporary data. If you
        start the Dask workers yourself, set this with the
        ``--local-directory`` option of ``dask worker``.

        .. note::

            The temporary files are kept if :term:`keep_temporary_files` is
            set. If a directory cannot be removed, Rapthor logs a warning that
            names it and continues.

        .. note::

            PyBDSF always writes its temporary files to ``/tmp``. WSClean jobs
            that use MPI (see :term:`use_mpi`) use :term:`global_scratch_dir`
            instead of this directory, since all the nodes must be able to see
            their temporary files.

    global_scratch_dir
        Full path to a directory on a shared disk that is readable and writable
        by all the compute nodes and the head node (default = ``None``). If
        set, the intermediate files of each operation (the files that are
        passed from one step to the next) are written to this directory
        instead of to :term:`dir_working`.

        While an operation runs, ``dir_working/pipelines/<operation>`` is a
        link to a directory that Rapthor creates inside the global scratch
        directory. When the operation ends, whether it succeeded or failed,
        its files are moved back to ``dir_working/pipelines/<operation>``, so
        that the run can be resumed whether or not the scratch directory still
        exists. If Rapthor is interrupted before the files have been moved
        back, the move is completed the next time the run is resumed. The
        final products and the logs are always written to :term:`dir_working`.

    use_container
        Not supported, and must be left at its default of ``False``: a run in
        which this option is ``True`` stops with an error. To use a container,
        run Rapthor itself inside it. See :ref:`using_containers` for details.

    container_type
        Not used (see :term:`use_container`).

    dask_scheduler
        Address of a Dask scheduler that you have started yourself, for
        example ``tcp://127.0.0.1:8786`` (default = ``None``). If this is not
        set, the ``DASK_SCHEDULER`` environment variable is used when present.
        If neither is set, Rapthor starts its own scheduler and workers on the
        machine on which it is run. See :ref:`external_dask_runtime` for
        details.

    dask_dashboard_address
        Address at which the dashboard of the Dask scheduler started by Rapthor
        is made available, for example ``:8787`` (default = ``None``, which
        lets Dask choose).

    prefect_task_runner
        How the steps of each operation are run (default = ``None``). The
        default results in ``external_dask`` when a Dask scheduler is given
        with :term:`dask_scheduler` and ``local_dask`` otherwise, and does not
        normally need to be changed. With ``local_dask``, Rapthor starts its
        own Dask scheduler and workers. With ``external_dask``, Rapthor uses
        the scheduler given by :term:`dask_scheduler`. With ``sync``, the
        steps are run one at a time without Dask; this is intended for testing
        only.

    prefect_api_url
        URL of a Prefect server that you have started yourself, for example
        ``http://127.0.0.1:4200/api`` (default = ``None``). If this is not set,
        the ``PREFECT_API_URL`` environment variable is used when present. See
        :ref:`persistent_prefect_dashboard` for details.

    prefect_api_mode
        Sets which Prefect server is used: ``auto``, ``external``, or
        ``ephemeral`` (default = ``auto``). If ``auto``, the server given by
        :term:`prefect_api_url` is used if there is one, and otherwise a
        temporary server is used that exists only for the duration of the run.
        If ``external``, a server must be given with :term:`prefect_api_url`.
        If ``ephemeral``, a temporary server is always used, even if a server
        is given. In the ``auto`` and ``external`` modes, the run stops with an
        error if the server that was given cannot be reached.

        .. note::

            Any server set in your own Prefect configuration (a Prefect
            profile) is ignored. Each run that uses a temporary server keeps
            its Prefect data in its own temporary directory, so several runs
            can be done at the same time without affecting one another.

    prefect_run_tags
        Optional comma-separated list of labels to attach to the run in the
        Prefect dashboard, for example ``prefect_run_tags = ngc891,
        test-robust`` (default = ``None``). The labels can be used in the
        dashboard to find the run and everything that belongs to it.

    prefect_log_commands
        Record every command that is run in ``dir_working/logs/commands.jsonl``
        and write its output to ``dir_working/logs/<operation>/<task>.log``
        (default = ``True``). These files are written whether or not a Prefect
        dashboard is in use, and include the output of commands that failed.

    prefect_stream_output
        Show the output of DP3, WSClean, and the other commands in the logs of
        the Prefect dashboard as well (default = ``True``). This does not
        affect the log files written when :term:`prefect_log_commands` is
        set.

    prefect_command_profile
        Sets how the resource use of each command is measured: ``auto``,
        ``time``, or ``off`` (default = ``auto``). If ``off`` only the run
        time of each command is recorded. If ``auto`` or ``time``, memory
        usage and disk I/O of are also recorded.
        The profile output is stored in ``dir_working/logs/commands.jsonl``.

    prefect_publish_fits_previews
        Make PNG previews of the images and show them in the Prefect dashboard
        (default = ``False``). The previews take extra time and disk space to
        make. The images themselves, the plots, and the image diagnostics are
        made whether or not this option is set.

    prefect_publish_postage_stamp_previews
        Make small PNG previews of the area around the brightest sources found
        by PyBDSF and show them in the Prefect dashboard (default =
        ``False``). The previews are made from the primary-beam-corrected
        image, are also saved in ``dir_working/.rapthor-artifacts/postage-stamps``,
        and are independent of the previews made with
        :term:`prefect_publish_fits_previews`.

    prefect_postage_stamp_preview_count
        Maximum number of sources for which a preview is made when
        :term:`prefect_publish_postage_stamp_previews` is set (default =
        ``5``).

    prefect_postage_stamp_preview_size_px
        Width and height, in image pixels, of each preview made when
        :term:`prefect_publish_postage_stamp_previews` is set (default =
        ``96``).

    prefect_fits_preview_clip_percentile
        Upper percentile used for FITS preview display limits (default =
        ``99.9``). Rapthor uses ``100 - value`` as the lower percentile, so the
        default displays whole-field previews and postage stamps with ``0.1``
        and ``99.9`` percentile clipping. Postage stamps use limits computed
        from the full FITS image plane, not from the cropped stamp, so their
        colour scale matches the corresponding full-field preview. Set this to
        ``100`` to use the finite minimum and maximum values.

    debug_workflow
        Has the same effect as :term:`keep_temporary_files` (default =
        ``False``).

    keep_temporary_files
        Keep the temporary and intermediate files of each operation (default =
        ``False``). If ``True``, these files will not be deleted when the
        operation has finished. This will require significantly more disk
        space. This option is useful for debugging purposes.

        .. note::

            This option will be set to ``True`` automatically when
            :term:`debug_workflow` = ``True``.

    allow_internet_access
        Allow internet access for downloading sky models when these are not provided.
        Default = ``True``. If ``False``, then the user must either provide the path
        to a sky model (see :term:`input_skymodel`) or set
        :term:`generate_initial_skymodel` = ``True``. If photometry and/or astrometry
        skymodels are not provided, then these will not be downloaded and the image
        diagnostics will not be generated.
        See :ref:`offline_sky_models` for how to download them beforehand.

Native Hebog source finding (experimental)
------------------------------------------

Install the optional ``rapthor[hebog]`` dependency on Python 3.12 or newer;
it installs Hebog 0.26 or a later 0.x release from PyPI. Hebog is
experimental and its releases can change results, so pin the version you
have checked. Set ``source_finder = hebog`` in ``[imaging]``. PyBDSF remains
the default and runs in its existing subprocess; Hebog runs inside the
Prefect filter task.

The current integration requires one single-threaded Dask worker per node.
Each filter task occupies that worker's only task slot and uses the cores
``filter_skymodel_ncores``, ``max_threads`` and ``cpus_per_task`` allow, the
smallest when set. With more than one, the task starts a local Dask cluster of
that many single-threaded worker processes for Hebog's tasks, with Dask's
memory actions off, and closes it when Hebog finishes. Worker processes run
about twice as fast as threads in one process, which share Python's
interpreter lock. With one core, or with ``prefect_task_runner = sync``, the
tasks run on a thread. Native numerical-library pools are limited to one
thread. Do not run multiple such workers on one node with overlapping core or
memory allocations.

A daemonic process cannot start processes, so the Dask workers that run the
filter task must not be daemonic. The workers Rapthor starts are not. If you
start the workers yourself, set this before ``dask worker``:

.. code-block:: console

    $ export DASK_DISTRIBUTED__WORKER__DAEMON=False

On a daemonic worker the filter step fails with an error naming this
setting, rather than running Hebog's tasks on threads, which would be many
times slower.

The budget is the smaller of the worker's memory limit and a nonzero
``mem_per_node_gb``, less the task process's current RSS. In synchronous
execution, available machine memory and container/process limits also bound
it. Hebog reserves from it ``hebog.analysis_memory_bytes`` for the sources
``hebog.expected_source_count`` estimates from the detection image at
``threshpix``, and 256 MiB for each worker process, and shares the rest
equally between the worker processes for its tile tasks. The estimate counts
the image's local maxima ``threshpix`` times the noise above the background,
so it errs high; peeled sources are not in the image and reserve nothing.
Each worker's share must hold Hebog's largest tile task, up to about 1.7 GB
on large sectors, so allow at least 2 GB per core. If no memory
remains for the tile tasks, or one needs more than a worker's share, the task
runs PyBDSF instead. An invalid worker layout fails the task.

The following ``[imaging]`` settings apply only to the native backend:

* ``hebog_profile = continuum`` (default), or ``compact``.
* ``hebog_background = zero`` (default), or ``estimated``.
* ``hebog_dual_run = False`` (default). If true, both finders run and Hebog's
  products are selected. Their complete product sets remain in separate
  directories under ``<root>.source-finders/``. The ordinary image diagnostics
  include the comparison, exact file hashes, finder selection and admission
  estimates, so normal diagnostics/restart handling retains them.

The defaults, Hebog's continuum profile with PyBDSF's zero mean map, are the
combination Hebog's comparison against known truth favours: it keeps the real
sky-model components PyBDSF keeps and finds fewer false sources, where the
compact profile trims extended emission. No combination is scientifically
qualified for Rapthor yet.
Dual-run differences are observations, not an automatic acceptance decision.
Both backends use the flat image for detection when no beam Measurement Set is
given; otherwise they use the true-sky image. LSMTool still filters, groups and
transfers component names. A no-island result uses LSMTool's negligible dummy
component; an all-blank image uses Rapthor's existing header-only models and
placeholder RMS copies.

The filter task's log says which image Hebog searches, on how many worker
processes or threads, how it divides its memory budget, and how long starting
the workers, finding sources and LSMTool's filtering take; a dual run adds
PyBDSF's time and a one-line comparison. The same times, in seconds, are in
the ``source_finding`` entry of the image diagnostics:
``worker_start_seconds``, ``source_finding_seconds``,
``sky_model_filtering_seconds`` and, for a dual run, ``pybdsf_seconds``.
While Hebog runs, its working files are in a hidden ``.<root>.hebog.*``
directory, which becomes ``<root>.hebog`` when it finishes.

A typed Hebog ``SourceFinderError`` or ``ExecutorAdmissionError`` invokes the
PyBDSF subprocess and records its reason in the image diagnostics. Missing
dependencies, missing configured peeled-source models, an invalid worker
layout, cancellation and unexpected exceptions fail the task. Retries reuse Hebog's validated bundle, restore its mask, then
repeat filtering. Keep the bundle and dual-run directories with their cycle's
working products until restart and comparison inspection are no longer needed.
