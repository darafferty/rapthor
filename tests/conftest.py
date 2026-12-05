"""
This files contains the configuration for pytest, including fixtures and hooks
for this directory.
"""

import configparser
import fcntl
import inspect
import logging
import os
import shutil
import tarfile
import tempfile
import warnings
import zlib
from contextlib import contextmanager
from pathlib import Path

import casacore.tables as pt
import lsmtool
import numpy as np
import pytest
import requests
from astropy.table import Table
from losoto.h5parm import h5parm
from lsmtool.facet import Facet

from rapthor.execution.capabilities import check_dp3_channel_step
from rapthor.lib.field import Field
from rapthor.lib.observation import Observation
from rapthor.lib.parset import Parset, prepare_run
from rapthor.lib.sector import Sector

TEST_ROOT_DIR = Path(__file__).parent
REPO_ROOT_DIR = TEST_ROOT_DIR.parent
RESOURCE_DIR = TEST_ROOT_DIR / "resources"


def prepare_run_from_parset(parset_file, use_log_file=True):
    """Read a parset file and prepare its run (working directory, log, input MSs) as a run does."""
    parset = Parset(str(parset_file)).as_parset_dict()
    prepare_run(parset, use_log_file=use_log_file)
    return parset


TEST_MS_ARCHIVE_URL = "https://users.astron.nl/dijkema/software/ci_data/rapthor/tDDECal.in_MS.tgz"
TEST_MS_ARCHIVE_DIRNAME = "tDDECal.MS"
TEST_MS_DIRNAME = "test.ms"
# Fail fast when the server is unreachable, but allow a slow transfer
TEST_MS_DOWNLOAD_TIMEOUT = (30, 300)
# The visibilities in the downloaded test MS are about four orders of magnitude
# below what the test sky models predict, so DDECal recovers gain amplitudes
# near 0.01. The slow-gain processing clamps its lower flagging threshold at
# 0.1 and would flag every solution. Scaling the session copy puts the gains
# near unity, as for real LOFAR data. The weight columns are scaled by the
# inverse square so they stay inverse-variance consistent.
TEST_MS_DATA_SCALE = 1.5e4


def copy_ms_to_next_band(source_ms, target_ms):
    """Copy an MS to frequencies just above its own, as another band of the same epoch."""
    shutil.copytree(source_ms, target_ms)
    with pt.table(f"{target_ms}::SPECTRAL_WINDOW", readonly=False, ack=False) as table:
        channel_freq = table.getcol("CHAN_FREQ")
        channel_width = table.getcol("CHAN_WIDTH")
        offset_hz = float(channel_freq.max() - channel_freq.min() + 2 * abs(channel_width).max())
        table.putcol("CHAN_FREQ", channel_freq + offset_hz)
        table.putcol("REF_FREQUENCY", table.getcol("REF_FREQUENCY") + offset_hz)
    return target_ms


def copy_ms_to_later_epoch(source_ms, target_ms):
    """Copy an MS to a time a day after its own, as another epoch."""
    shift_seconds = 86400.0
    shutil.copytree(source_ms, target_ms)
    with pt.table(str(target_ms), readonly=False, ack=False) as table:
        for column in ("TIME", "TIME_CENTROID"):
            table.putcol(column, table.getcol(column) + shift_seconds)
    with pt.table(f"{target_ms}::OBSERVATION", readonly=False, ack=False) as table:
        table.putcol("TIME_RANGE", table.getcol("TIME_RANGE") + shift_seconds)
    return target_ms


def file_tree_state(path):
    """Return the relative path, size and modification time of every file under ``path``."""
    path = Path(path)
    return sorted(
        (str(item.relative_to(path)), item.stat().st_size, item.stat().st_mtime_ns)
        for item in path.rglob("*")
        if item.is_file()
    )


def download_test_ms(destination: Path) -> None:
    """Download the shared small Measurement Set used by the tests."""
    response = requests.get(TEST_MS_ARCHIVE_URL, timeout=TEST_MS_DOWNLOAD_TIMEOUT)
    response.raise_for_status()

    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        archive_path = tmp_dir / "test.ms.tgz"
        archive_path.write_bytes(response.content)

        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(tmp_dir)

        extracted_dir = tmp_dir / TEST_MS_ARCHIVE_DIRNAME
        if not extracted_dir.exists():
            raise FileNotFoundError(f"Downloaded archive did not contain {TEST_MS_ARCHIVE_DIRNAME}")

        try:
            shutil.move(extracted_dir.as_posix(), destination.as_posix())
        except shutil.Error:
            if not destination.exists():
                raise


def ensure_test_ms(resource_dir: Path) -> Path:
    """Return the shared test Measurement Set, downloading it if needed."""
    destination = Path(resource_dir) / TEST_MS_DIRNAME
    if destination.exists():
        return destination

    download_test_ms(destination)
    return destination


TEST_TRUE_SKYMODEL = (RESOURCE_DIR / "test_true_sky.txt").as_posix()
TEST_APPARENT_SKYMODEL = (RESOURCE_DIR / "test_apparent_sky.txt").as_posix()
TEST_INTEGRATION_TRUE_SKYMODEL = (RESOURCE_DIR / "integration_true_sky.txt").as_posix()
TEST_INTEGRATION_APPARENT_SKYMODEL = (RESOURCE_DIR / "integration_apparent_sky.txt").as_posix()
TEST_RUN_ROOT_ENV = "RAPTHOR_TEST_RUN_ROOT"
PREFECT_HOME_ENV = "PREFECT_HOME"
PREFECT_EPHEMERAL_STARTUP_TIMEOUT_ENV = "PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS"
PREFECT_LOGGING_TO_API_ENABLED_ENV = "PREFECT_LOGGING_TO_API_ENABLED"

os.environ.setdefault(PREFECT_EPHEMERAL_STARTUP_TIMEOUT_ENV, "180")
os.environ.setdefault(PREFECT_LOGGING_TO_API_ENABLED_ENV, "false")

NOISY_ASYNC_LOGGERS = (
    "prefect",
    "prefect.events",
    "prefect.server",
    "prefect._internal",
    "httpcore",
    "httpx",
    "websockets",
)


def _quiet_async_runtime_loggers():
    """Keep async runtime shutdown logs from obscuring pytest failures."""
    for logger_name in NOISY_ASYNC_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def _close_rapthor_file_handlers():
    """Remove Rapthor run log handlers left by parset reads in temporary dirs."""
    for handler in list(logging.root.handlers):
        if not isinstance(handler, logging.FileHandler):
            continue
        if not str(getattr(handler, "baseFilename", "")).endswith("rapthor.log"):
            continue
        logging.root.removeHandler(handler)
        handler.close()


def _local_test_run_root():
    return REPO_ROOT_DIR / ".pytest_cache" / "rapthor-runs"


def _local_prefect_home_root():
    return REPO_ROOT_DIR / ".pytest_cache" / "rapthor-prefect-home"


def _prepare_local_test_run_root(config):
    if getattr(config, "workerinput", None):
        return
    if os.environ.get("CI_PROJECT_DIR") or os.environ.get(TEST_RUN_ROOT_ENV):
        return

    run_root = _local_test_run_root()
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)


def _get_test_run_root():
    """Keep CI integration runs inside the project so GitLab can upload logs."""
    if run_root := os.environ.get(TEST_RUN_ROOT_ENV):
        run_root = Path(run_root)
        run_root.mkdir(parents=True, exist_ok=True)
        return run_root
    if ci_project_dir := os.environ.get("CI_PROJECT_DIR"):
        # Keep the path short enough for multiprocessing AF_UNIX socket names.
        run_root = Path(ci_project_dir) / "ci" / "i"
        run_root.mkdir(parents=True, exist_ok=True)
        return run_root
    run_root = _local_test_run_root()
    run_root.mkdir(parents=True, exist_ok=True)
    return run_root


def _get_prefect_home_root():
    """Keep Prefect's state separate from test products that local runs clean up."""
    if run_root := os.environ.get(TEST_RUN_ROOT_ENV):
        prefect_home_root = Path(run_root) / "prefect-home"
    elif ci_project_dir := os.environ.get("CI_PROJECT_DIR"):
        prefect_home_root = Path(ci_project_dir) / "ci" / "prefect-home"
    else:
        prefect_home_root = _local_prefect_home_root()

    prefect_home_root.mkdir(parents=True, exist_ok=True)
    return prefect_home_root


def _set_prefect_home(worker_id, force=False):
    if not force and os.environ.get(PREFECT_HOME_ENV):
        return

    prefect_home = _get_prefect_home_root() / worker_id
    prefect_home.mkdir(parents=True, exist_ok=True)
    os.environ[PREFECT_HOME_ENV] = prefect_home.as_posix()


_set_prefect_home("main")


def _xdist_worker_id(config):
    worker_input = getattr(config, "workerinput", None)
    if worker_input:
        return worker_input.get("workerid", "worker")
    return "main"


def _is_xdist_controller(config):
    if getattr(config, "workerinput", None):
        return False
    numprocesses = getattr(config.option, "numprocesses", None)
    return numprocesses not in (None, 0, "0")


def _prepare_prefect_home(config):
    """Keep Prefect's local state isolated when integration tests use xdist."""
    if _is_xdist_controller(config):
        return

    worker_id = _xdist_worker_id(config)
    _set_prefect_home(worker_id, force=worker_id != "main")


@contextmanager
def _test_ms_download_lock():
    """Let one process download the test MS while others wait for it."""
    with open(RESOURCE_DIR / f".{TEST_MS_DIRNAME}.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def pytest_collection_finish(session):
    """Fetch the shared test MS before any selected test needs it.

    A test would otherwise download it from the first fixture that asks for it,
    which fails when that test carries the ``disable_socket`` marker. Only runs
    that will use the MS fetch it. Each xdist worker collects every test, so the
    workers share one download through a lock.
    """
    if session.config.option.collectonly:
        return
    if not any("test_ms" in getattr(item, "fixturenames", ()) for item in session.items):
        return
    try:
        with _test_ms_download_lock():
            ensure_test_ms(RESOURCE_DIR)
    except (
        OSError,
        EOFError,
        zlib.error,
        tarfile.TarError,
        requests.RequestException,
    ) as error:
        # The tests that need the MS fail with the cause; the others still run.
        warnings.warn(pytest.PytestWarning(f"Could not fetch the shared test MS: {error}"))


def pytest_configure(config):
    config.resource_dir = RESOURCE_DIR
    _quiet_async_runtime_loggers()
    _prepare_local_test_run_root(config)
    _prepare_prefect_home(config)


@pytest.fixture(autouse=True)
def quiet_async_runtime_loggers():
    _quiet_async_runtime_loggers()
    yield
    _quiet_async_runtime_loggers()


@pytest.fixture(autouse=True)
def close_rapthor_file_handlers():
    _close_rapthor_file_handlers()
    yield
    _close_rapthor_file_handlers()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Mark tests that start or share a Prefect test server as ``prefect``."""
    for item in items:
        if "prefect_server" in item.fixturenames:
            item.add_marker(pytest.mark.prefect)
            continue
        try:
            source = inspect.getsource(item.obj)
        except (OSError, TypeError):
            continue

        if "prefect_test_harness" in source:
            item.add_marker(pytest.mark.prefect)


def _copy_from_resource_folder_to_test_path(filename, tmp_path):
    """
    Copy test resource file to temporary test folder.

    Parameters
    ----------
    filename : str
        Name of the file in the resources folder to copy.
    tmp_path : pathlib.Path
        Path to the temporary directory where the file will be copied.

    Returns
    -------
    pathlib.Path
        Path to the copied file.
    """
    source = RESOURCE_DIR / filename
    target = tmp_path / filename
    shutil.copy(source, target)
    return target


def scale_visibilities(ms_path, scale):
    """Multiply the DATA column of an MS by ``scale`` and rescale the weights."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and greater than zero")
    with pt.table(ms_path, readonly=False, ack=False) as table:
        table.putcol("DATA", table.getcol("DATA") * scale)
        for column in ("WEIGHT", "WEIGHT_SPECTRUM"):
            if column in table.colnames():
                table.putcol(column, table.getcol(column) / scale**2)


@pytest.fixture(scope="session")
def test_ms(tmp_path_factory):
    """
    Fixture to provide a copy of the test MS in the resources directory.
    Yield the POSIX path to the copy of the MS.

    The DATA column of the copy is scaled by ``TEST_MS_DATA_SCALE`` so that the
    gain amplitudes solved against the test sky models come out near unity.

    The test MS contains:
        - 8 channels
        - Minimum frequency = 134288024.90234375 Hz
        - Maximum frequency = 134458923.33984375 Hz
        - Channel width = 24414.0625 Hz
        - Phase center at RA = 0.4262457236387493 radians, Dec = 0.5787469737178225 radians
    """
    source = ensure_test_ms(RESOURCE_DIR)
    target = (tmp_path_factory.mktemp("test_ms") / TEST_MS_DIRNAME).as_posix()
    shutil.copytree(source, target)
    scale_visibilities(target, TEST_MS_DATA_SCALE)
    yield target


@pytest.fixture(scope="session")
def requires_dp3_channel_step(test_ms):
    """Skip a test when the DP3 on the PATH has no msin.chanstep or filter chanstep."""
    issue = check_dp3_channel_step(test_ms, "DATA", "the channel step")
    if issue is not None:
        pytest.skip(issue.message)


@pytest.fixture
def parset(test_ms, tmp_path):
    """
    Fixture to create a parset dictionary for testing.
    """
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(RESOURCE_DIR / "test.parset")
    cfg.set("global", "dir_working", tmp_path.as_posix())
    cfg.set("global", "input_ms", test_ms)
    cfg.set("global", "input_skymodel", TEST_TRUE_SKYMODEL)
    cfg.set("global", "apparent_skymodel", TEST_APPARENT_SKYMODEL)

    parset_file = tmp_path / "test.parset"
    with parset_file.open("w") as fh:
        cfg.write(fh)

    yield prepare_run_from_parset(parset_file, use_log_file=False)


@pytest.fixture
def field(parset):
    """
    Fixture to create a Field object for testing.
    """
    return Field(parset)


@pytest.fixture
def sector(field):
    """Create a sector instance using the test Field and its phase center."""
    return Sector(
        name="test_sector", ra=field.ra, dec=field.dec, width_ra=1.0, width_dec=1.0, field=field
    )


@pytest.fixture
def outlier_sector(field):
    """Create an outlier sector instance using the test Field and its phase center."""
    s = Sector(
        name="outlier_sector",
        ra=field.ra,
        dec=field.dec,
        width_ra=1.0,
        width_dec=1.0,
        field=field,
    )
    s.is_outlier = True
    return s


@pytest.fixture
def sky_model_path(tmp_path):
    """
    Fixture to create an apparent SkyModel for testing.
    """
    return _copy_from_resource_folder_to_test_path("test_apparent_sky.txt", tmp_path)


@pytest.fixture
def selected_sky_model_path(tmp_path):
    """
    Fixture to create a selected apparent SkyModel for testing.
    """
    return _copy_from_resource_folder_to_test_path("test_apparent_sky_selected.txt", tmp_path)


@pytest.fixture
def single_source_sky_model(tmp_path):
    """
    Fixture to create simple sky model file with a single source.

    It returns a dictionary with the path of the file and the source values.
    """
    name = "src"
    ra = 4.0
    dec = 2.0
    reference_frequency = 142000000.0
    path = tmp_path / "single_source_sky.txt"
    path.write_text(
        "FORMAT = Name, Type, Ra, Dec, I, ReferenceFrequency\n"
        f"{name}, POINT, {ra}, {dec}, 0.042, {reference_frequency}\n"
    )
    return {
        "path": path,
        "name": name,
        "ra": ra,
        "dec": dec,
        "reference_frequency": reference_frequency,
    }


@pytest.fixture
def true_sky_path(tmp_path):
    """
    Fixture to create a true SkyModel for testing.
    """
    shutil.copy((RESOURCE_DIR / "integration_true_sky.txt"), tmp_path / "integration_true_sky.txt")
    return Path(tmp_path / "integration_true_sky.txt")


@pytest.fixture
def apparent_sky_path(tmp_path):
    """
    Fixture to create an apparent SkyModel for testing.
    """
    shutil.copy(
        (RESOURCE_DIR / "integration_apparent_sky.txt"), tmp_path / "integration_apparent_sky.txt"
    )
    return Path(tmp_path / "integration_apparent_sky.txt")


@pytest.fixture
def true_sky_model(sky_model_path):
    """
    Fixture to provide a mock sky model from a survey for testing.
    This is a placeholder and should be replaced with actual sky model creation logic.
    """
    return lsmtool.load(sky_model_path.as_posix())


@pytest.fixture
def soltab():
    """
    Fixture to provide a dummy soltab for testing.
    This is a placeholder and should be replaced with actual soltab creation logic.
    """
    # Create a dummy soltab or return a mock object as needed
    return "dummy_soltab"  # Replace with actual soltab creation logic if necessary


@pytest.fixture
def observation(test_ms):
    """
    Fixture to create an Observation object for testing.
    """
    return Observation(test_ms)


@pytest.fixture
def input_catalog_fits(tmp_path):
    """
    Fixture to provide a path for a mock input catalog FITS file.
    """
    catalog_path = tmp_path / "input_catalog.fits"
    # Create an empty file or copy a test FITS file if needed
    catalog_path.touch()
    return catalog_path


@pytest.fixture
def image_fits(tmp_path):
    """
    Fixture to provide a path for a mock image FITS file.

    Copy file from resources folder to temporary directory.
    Data adapted from fits.util.get_testdata_filepath('test0.fits'):

    .. code-block:: python

        from astropy.io import fits

        fits_image_filename = fits.util.get_testdata_filepath('test0.fits')
        with fits.open(fits_image_filename) as hdul:
            hdr = hdul[1].header
            hdr["BMAJ"] = 0.1
            hdr["BMIN"] = 0.1
            hdr["PA"] = 0.0
            hdul.writeto(tmp_path / "test_image.fits")

    """
    return _copy_from_resource_folder_to_test_path("test_image.fits", tmp_path)


@pytest.fixture
def facet_region_ds9(tmp_path):
    """
    Fixture to create a region file for testing.
    """
    return _copy_from_resource_folder_to_test_path("test.reg", tmp_path)


@pytest.fixture
def custom_strategy(tmp_path):
    """
    Fixture to create a custom strategy file for testing.
    """
    return _copy_from_resource_folder_to_test_path("custom_strategy.py", tmp_path)


def generate_parset(
    template_parset_path,
    input_ms,
    input_skymodel_path=None,
    apparent_skymodel_path=None,
    normalization_skymodel_paths=None,
):
    """
    Generate a complete parset from a template, optionally update the input
    skymodel paths and return the parset as a configparser.ConfigParser object.

    This function creates a temporary working folder and scratch folder, and
    updates the provided template parset with
     - `dir_working` to a temporary directory
     - `local_scratch_dir` to a temporary directory
     - `global_scratch_dir` to a temporary directory

    If either skymodel is provided, the following keys in the parset will be
    updated:
     - `input_skymodel` in [global] to the provided sky model path
     - `apparent_skymodel` in [global] to the provided sky model path
     - `photometry_skymodel` in [imaging] to the provided sky model path
     - `astrometry_skymodel` in [imaging] to the provided sky model path

    Parameters
    ----------
    template_parset_path : str
        Path to the template parset file.
    input_ms : str
        Path to the input measurement set to set in the parset.
    input_skymodel_path : str, optional (default=None)
        Path to the input skymodel file to set in the parset.
    apparent_skymodel_path : str, optional (default=None)
        Path to the apparent skymodel file to set in the parset.
    normalization_skymodel_paths : list of str, optional (default=None)
        List of paths to the normalization skymodel files to set in the parset.

    Returns
    -------
    configparser.ConfigParser
        The updated parset as a ConfigParser object.
    """
    parset_path = REPO_ROOT_DIR / template_parset_path
    if input_skymodel_path:
        input_skymodel_path = REPO_ROOT_DIR / input_skymodel_path
    if apparent_skymodel_path:
        apparent_skymodel_path = REPO_ROOT_DIR / apparent_skymodel_path
    if normalization_skymodel_paths:
        normalization_skymodel_paths = [
            REPO_ROOT_DIR / path for path in normalization_skymodel_paths
        ]

    # Keep runtime paths short to avoid AF_UNIX socket path length limits
    # in multiprocessing-based tooling (e.g. PyBDSF). In CI, place runs under
    # the project directory so the generated logs can be collected as artifacts.
    run_dir = Path(tempfile.mkdtemp(prefix="ical-", dir=_get_test_run_root()))
    work_dir = run_dir / "work"
    scratch_dir = run_dir / "scratch"
    work_dir.mkdir()
    scratch_dir.mkdir()

    parset = configparser.ConfigParser()
    parset.read(parset_path)
    parset["global"].update(
        dir_working=str(work_dir),
        input_ms=str(input_ms),
    )
    if input_skymodel_path:
        parset["global"]["input_skymodel"] = str(input_skymodel_path)
        parset["imaging"]["photometry_skymodel"] = str(input_skymodel_path)
        parset["imaging"]["astrometry_skymodel"] = str(input_skymodel_path)
    if apparent_skymodel_path:
        parset["global"]["apparent_skymodel"] = str(apparent_skymodel_path)
    if normalization_skymodel_paths:
        parset["imaging"]["normalization_skymodels"] = (
            "["
            + ", ".join([str(path) for path in normalization_skymodel_paths if path is not None])
            + "]"
        )
        parset["imaging"]["normalization_reference_frequencies"] = (
            "["
            + ", ".join(
                [
                    str(142000000.0 + i * 1000.0)
                    for i, _ in enumerate(normalization_skymodel_paths)
                    if _ is not None
                ]
            )
            + "]"
        )
    parset["cluster"].update(
        local_scratch_dir=str(scratch_dir),
        global_scratch_dir=str(scratch_dir),
    )
    return parset


def generate_parset_path(
    template_path,
    output_path,
    test_ms,
    input_skymodel_path,
    apparent_skymodel_path,
    normalization_skymodel_paths=None,
):
    """
    Fixture to generate a complete parset from a template and return the path.

    This fixture is used to read in and update a template parset file. It is
    parametrised using the pytest request fixture and expects a tuple
    containing three paths to the following files:

    1. Template parset (e.g. in tests/resources/parsets/)
    2. True sky model (e.g. in tests/resources/)
    3. Apparent sky model (e.g. in tests/resources/)

    This fixture can be used to test rapthor runs end to end on a small input
    measurement set with different strategies and sky models.
    For further details see `generate_parset` function.
    """
    parset_path = REPO_ROOT_DIR / template_path
    parset = generate_parset(
        parset_path,
        test_ms,
        input_skymodel_path,
        apparent_skymodel_path,
        normalization_skymodel_paths,
    )

    with output_path.open("w") as fp:
        parset.write(fp)


@pytest.fixture
def generated_parset_path(request, tmp_path, test_ms):
    """
    Fixture to generate a complete parset from a template and return the path.

    This fixture is used to read in and update a template parset file. It is
    parametrised using the pytest request fixture and expects a tuple
    containing three paths to the following files:

    1. Template parset (e.g. in tests/resources/parsets/)
    2. True sky model (e.g. in tests/resources/)
    3. Apparent sky model (e.g. in tests/resources/)

    This fixture can be used to test rapthor runs end to end on a small input
    measurement set with different strategies and sky models.
    For further details see `generate_parset` function.
    """
    parset_path, input_skymodel_path, apparent_skymodel_path = request.param
    parset_path = REPO_ROOT_DIR / parset_path
    output_parset_path = tmp_path / "generated.parset"

    generate_parset_path(
        parset_path,
        output_parset_path,
        test_ms,
        input_skymodel_path,
        apparent_skymodel_path,
        normalization_skymodel_paths=None,
    )

    return output_parset_path


@pytest.fixture
def normalization_skymodel_paths(request):
    """Return optional normalization sky model paths for integration tests."""
    return getattr(request, "param", None)


@pytest.fixture
def generated_parset_path_normalisation(
    request, tmp_path, ms_for_normalisation, normalization_skymodel_paths
):
    """
    Fixture to generate a complete parset from a template and return the path.

    This fixture is used to read in and update a template parset file. It is
    parametrised using the pytest request fixture and expects a tuple
    containing three paths to the following files:

    1. Template parset (e.g. in tests/resources/parsets/)
    2. True sky model (e.g. in tests/resources/)
    3. Apparent sky model (e.g. in tests/resources/)

    This fixture can be used to test rapthor runs end to end on a small input
    measurement set with different strategies and sky models.
    For further details see `generate_parset` function.
    """
    parset_path, input_skymodel_path, apparent_skymodel_path = request.param
    parset_path = REPO_ROOT_DIR / parset_path
    output_parset_path = tmp_path / "generated.parset"

    generate_parset_path(
        parset_path,
        output_parset_path,
        ms_for_normalisation,
        input_skymodel_path,
        apparent_skymodel_path,
        normalization_skymodel_paths=normalization_skymodel_paths,
    )
    # The normalization and photometry checks need enough sources in the image.
    # Averaging the six time slots and eight channels of the test MS before the
    # DD solves leaves too few for them, so the solves use the unaveraged data
    parset = configparser.ConfigParser()
    parset.read(output_parset_path)
    parset["calibration"]["average_visibilities"] = "False"
    with output_parset_path.open("w") as fp:
        parset.write(fp)
    return output_parset_path


@pytest.fixture
def parset_for_field_test(tmp_path_factory, test_ms):
    target = tmp_path_factory.mktemp("test_field") / "generated.parset"
    generate_parset_path(
        RESOURCE_DIR / "test.parset",
        target,
        test_ms,
        RESOURCE_DIR / "test_true_sky.txt",
        RESOURCE_DIR / "test_apparent_sky.txt",
    )
    return prepare_run_from_parset(target)


def _make_source_catalog(n_channels=8, n_sources=8, alpha=-0.7, ref_flux=1.0, outliers=False):
    """
    Build a minimal synthetic PyBDSF spectral-index-mode source catalog.

    Sources are placed on a small grid around the MS phase center so that
    they pass the radius, major-axis, and neighbor-distance cuts used by
    ``main()``.
    """
    # Frequencies of the test MS (tests/resources/test.ms), 8 channels ~134 MHz
    ms_channel_frequencies = (
        np.arange(1.34288025e08, 1.34458923e08, (1.34458923e08 - 1.34288025e08) / n_channels)
        if n_channels > 0
        else np.array([])
    )

    # Phase center of the test MS in degrees (RA, Dec)
    ra0, dec0 = (24.422081, 33.159759)

    # Number of channels
    n_chan = len(ms_channel_frequencies)

    ref_freq = (
        ms_channel_frequencies[n_chan // 2] if n_chan > 0 else 1.0
    )  # Use middle channel as reference frequency, or 1.0 if no channels

    # Place sources on a regular grid with ~0.3 deg spacing (well within
    # radius_cut=3 deg and well above neighbor_cut=30/3600 deg)
    step = 0.3  # degrees
    offsets = np.arange(-(n_sources // 2), n_sources - (n_sources // 2)) * step
    source_ra = ra0 + offsets
    source_dec = np.full(n_sources, dec0)

    # Add source outside the radius cut for testing
    source_ra[0] = ra0 + 4.0  # 4 degrees, which is outside the radius_cut of 3 degrees

    # Assign power-law SEDs with slight per-source flux variation
    base_fluxes = ref_flux * (1.0 + 0.1 * np.arange(n_sources))

    # Build the column data
    columns = {
        "RA": source_ra.astype(np.float32),
        "DEC": source_dec.astype(np.float32),
        "Total_flux": base_fluxes.astype(np.float32),
        "E_Total_flux": (base_fluxes * 0.05).astype(np.float32),
        # Small deconvolved major axis — well below major_axis_cut=30/3600 deg
        "DC_Maj": np.full(n_sources, 5.0 / 3600.0, dtype=np.float32),
    }

    # Per-channel fluxes and errors
    for ch, freq in enumerate(ms_channel_frequencies, start=1):
        ch_flux = base_fluxes * (freq / ref_freq) ** alpha
        columns[f"Total_flux_ch{ch}"] = ch_flux.astype(np.float32)
        columns[f"E_Total_flux_ch{ch}"] = (ch_flux * 0.05).astype(np.float32)
        columns[f"Freq_ch{ch}"] = np.full(n_sources, freq, dtype=np.float64)

    # Add some outliers that fail the major axis and radius cuts for testing
    if n_sources >= 10 and outliers:
        columns["DC_Maj"][2] = 0.02  # Source 2: above the major_axis_cut of 0.01 degrees
        columns["RA"][3] = columns["RA"][4] + 0.005  # Sources 3 and 4: inside neighbor_cut distance
        columns["DEC"][3] = columns["DEC"][4]
    table = Table(columns)
    return table


@pytest.fixture
def source_catalog_fits(tmp_path):
    """
    A synthetic PyBDSF spectral-index-mode source catalog FITS file whose
    sources are centered on the test MS phase center. Contains 8 channels.
    """
    catalog_path = str(tmp_path / "test_source_catalog.fits")
    table = _make_source_catalog()
    table.write(catalog_path, format="fits", overwrite=True)
    return catalog_path


@pytest.fixture
def source_catalog_zero_channels_fits(tmp_path):
    """
    A synthetic PyBDSF spectral-index-mode source catalog FITS file whose
    sources are centered on the test MS phase center but with zero channels.
    """
    catalog_path = str(tmp_path / "test_source_catalog.fits")
    table = _make_source_catalog(n_channels=0)
    table.write(catalog_path, format="fits", overwrite=True)
    return catalog_path


@pytest.fixture
def source_catalog_with_outliers_fits(tmp_path):
    """
    A synthetic PyBDSF spectral-index-mode source catalog FITS file whose
    sources include some that fail the radius and major axis cuts.
    """
    catalog_path = str(tmp_path / "test_source_catalog_with_outliers.fits")
    table = _make_source_catalog(
        n_sources=10, outliers=True
    )  # 10 sources, 4 of which will be outliers
    table.write(catalog_path, format="fits", overwrite=True)
    return catalog_path


def write_scalar_h5parm(
    path,
    antennas,
    *,
    with_amplitudes=False,
    phases=0.0,
    amplitudes=1.0,
    directions=("[Patch_0]",),
    times=(0.0,),
    frequencies=(1.0e8,),
    weights=1.0,
    polarizations=(),
):
    """Write a Rapthor-style scalar solution h5parm with phase000 and optionally amplitude000.

    ``phases``, ``amplitudes`` and ``weights`` may be scalars or arrays
    broadcastable to the (time, freq, ant, dir) solution shape. With
    ``polarizations``, such as ("XX", "YY") for a diagonal solve, the soltabs
    get a trailing pol axis and the shape becomes (time, freq, ant, dir, pol).
    Returns the path as a string.
    """
    antennas = list(antennas)
    directions = list(directions)
    axes = {
        "time": np.asarray(times, dtype=float),
        "freq": np.asarray(frequencies, dtype=float),
        "ant": antennas,
        "dir": directions,
    }
    if polarizations:
        axes["pol"] = list(polarizations)
    shape = tuple(len(values) for values in axes.values())
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        solset.obj._f_get_child("antenna").append([(name, np.zeros(3)) for name in antennas])
        solset.obj._f_get_child("source").append([(name, (0.0, 0.0)) for name in directions])
        soltabs = [("phase", "phase000", phases)]
        if with_amplitudes:
            soltabs.append(("amplitude", "amplitude000", amplitudes))
        for soltype, name, values in soltabs:
            solset.makeSoltab(
                soltype,
                name,
                axesNames=list(axes),
                axesVals=list(axes.values()),
                vals=np.broadcast_to(np.asarray(values, dtype=float), shape).copy(),
                weights=np.broadcast_to(np.asarray(weights, dtype=float), shape).copy(),
            )
    return str(path)
