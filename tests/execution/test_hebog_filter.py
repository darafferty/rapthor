"""Native Hebog filtering on Rapthor's current one-task-per-worker layout."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.image import outputs
from rapthor.lib.records import file_record

pytest.importorskip("hebog", reason="native source finder requires rapthor[hebog]")
from hebog import SourceFinderImageTooLargeError, expected_source_count
from hebog.adapters import WORKER_PROCESS_BYTES, RapthorCompatibilityConfig
from hebog.executors import ExecutorAdmissionError
from threadpoolctl import threadpool_info

from rapthor.execution.image import hebog_filter
from rapthor.execution.image.hebog_filter import FilterInputs, run_hebog_filter


def sector_inputs(directory: Path) -> tuple[dict, list[dict]]:
    """A small sector with a source at its centre and both input sky models."""
    directory.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:81, :97]
    plane = np.random.default_rng(7).normal(0, 1, (81, 97))
    plane += 40 * np.exp(-((xx - 48) ** 2 + (yy - 40) ** 2) / 4)
    header = fits.Header(
        {
            "BUNIT": "Jy/beam",
            "BMAJ": 4 / 3600,
            "BMIN": 4 / 3600,
            "BPA": 0,
            "CTYPE1": "RA---SIN",
            "CTYPE2": "DEC--SIN",
            "RADESYS": "ICRS",
            "CRPIX1": 49.0,
            "CRPIX2": 41.0,
            "CRVAL1": 180.0,
            "CRVAL2": 45.0,
            "CDELT1": -1 / 3600,
            "CDELT2": 1 / 3600,
            "RESTFRQ": 144e6,
            "CTYPE3": "FREQ",
            "CRPIX3": 1.0,
            "CRVAL3": 144e6,
            "CDELT3": 1e6,
            "CUNIT3": "Hz",
            "CTYPE4": "STOKES",
            "CRPIX4": 1.0,
            "CRVAL4": 1.0,
            "CDELT4": 1.0,
        }
    )
    paths = [directory / name for name in ("flat.fits", "true.fits", "apparent.txt", "true.txt")]
    for path in paths[:2]:
        fits.writeto(path, plane.astype("float32")[None, None], header, overwrite=True)
    for path in paths[2:]:
        path.write_text("FORMAT = Name, Type, Ra, Dec, I\ncentre, POINT, 180, 45, 1\n")
    vertices = directory / "vertices.npy"
    np.save(vertices, np.array([[179.9, 44.9], [180.1, 44.9], [180.1, 45.1], [179.9, 45.1]]))
    sector = {
        "save_source_list": True,
        "obs_original_paths": [],
        "threshisl": 3.0,
        "threshpix": 5.0,
        "filter_by_mask": True,
        "source_finder": "hebog",
        "max_threads": 2,
        "filter_skymodel_ncores": 2,
        "vertices_file": str(vertices),
    }
    return sector, [file_record(p) for p in paths]


def test_hebog_filter_runs_in_process_and_returns_rapthor_products(tmp_path, monkeypatch):
    """A Hebog sector uses the adapter and LSMTool without a Python subprocess."""
    sector, inputs = sector_inputs(tmp_path)

    def unexpected_subprocess(*args, **kwargs):
        raise AssertionError("Hebog must run inside the Prefect task")

    monkeypatch.setattr(outputs, "run_external_command", unexpected_subprocess)
    result = outputs.filter_skymodel_products(
        sector,
        "sector",
        *inputs,
        str(tmp_path),
        execution_config=ExecutionConfig(task_runner="sync", cpus_per_task=2, mem_per_node_gb=4),
    )
    assert len(result) == 7
    assert all(Path(record["path"]).is_file() for record in result)
    assert len(Table.read(result[5]["path"])) == 1
    assert "centre" in Path(result[0]["path"]).read_text()
    diagnostics = json.loads(Path(result[2]["path"]).read_text())
    assert diagnostics["nsources"] == 1
    assert diagnostics["source_finding"]["selected"] == "hebog"
    assert diagnostics["source_finding"]["analysis_memory_bytes"] > 0


def test_progress_is_logged_and_timed(tmp_path, caplog):
    """The task log says what Hebog runs on and how long each part takes.

    Rapthor's console handler colours each record, so messages are matched
    anywhere in the text. Without a beam the flat image is the detection image.
    """
    caplog.set_level(logging.INFO, logger="rapthor:image")
    sector, inputs = sector_inputs(tmp_path)
    result = invoke(tmp_path, sector, inputs)
    start = next(
        record.getMessage()
        for record in caplog.records
        if "Hebog: finding sources" in record.getMessage()
    )
    assert "flat.fits (97 x 81 pixels)" in start
    assert "continuum profile" in start and "on 2 threads" in start
    for expected in (
        "Hebog: memory budget",
        "Hebog: found 1 sources in 1 islands in ",
        "Hebog: filtered the sky model with LSMTool in ",
    ):
        assert expected in caplog.text
    summary = json.loads(Path(result[2]["path"]).read_text())["source_finding"]
    for timing in ("source_finding_seconds", "sky_model_filtering_seconds"):
        assert summary[timing] >= 0


def invoke(directory, sector, inputs, *, mem_per_node_gb=4, task_runner="sync", **config_options):
    return outputs.filter_skymodel_products(
        sector,
        "sector",
        *inputs,
        str(directory),
        execution_config=ExecutionConfig(
            task_runner=task_runner,
            cpus_per_task=2,
            mem_per_node_gb=mem_per_node_gb,
            **config_options,
        ),
    )


def native_inputs(directory, records):
    flat, true, apparent, model = (Path(record["path"]) for record in records)
    return FilterInputs(
        flat, true, model, apparent, directory / "sector", directory / "vertices.npy", []
    )


def test_hebog_defaults_to_continuum_with_zero_background(tmp_path):
    """Hebog's continuum profile passes its truth-based comparison; compact does not."""
    sector, inputs = sector_inputs(tmp_path)
    for setting in ("hebog_profile", "hebog_background"):
        sector.pop(setting, None)
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())["source_finding"]
    assert (summary["profile"], summary["background"]) == ("continuum", "zero")


@pytest.mark.parametrize("profile", ["continuum", "compact"])
@pytest.mark.parametrize("background", ["estimated", "zero"])
def test_hebog_settings_and_native_thread_limit(tmp_path, monkeypatch, profile, background):
    sector, inputs = sector_inputs(tmp_path)
    sector.update(hebog_profile=profile, hebog_background=background)
    original = hebog_filter.find_sector_sources
    pools = []

    def capture(request, compatibility, executor):
        pools.extend(threadpool_info())
        return original(request, compatibility, executor)

    monkeypatch.setattr(hebog_filter, "find_sector_sources", capture)
    before = threadpool_info()
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())["source_finding"]
    assert summary["profile"] == profile
    assert summary["background"] == background
    assert pools and all(pool["num_threads"] == 1 for pool in pools)
    assert [p["num_threads"] for p in threadpool_info()] == [p["num_threads"] for p in before]
    assert summary["expected_sources"] == 1
    assert 0 < summary["task_memory_bytes"] < 4e9 - summary["analysis_memory_bytes"]


def test_empty_sector_writes_lsmtool_dummy(tmp_path):
    import lsmtool

    sector, inputs = sector_inputs(tmp_path)
    sector.update(threshpix=1000.0, threshisl=999.0)
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["nsources"] == 0
    model = lsmtool.load(result[0]["path"])
    assert len(model) == 1
    assert model.getColValues("I")[0] == pytest.approx(1e-8)
    assert len(Table.read(result[5]["path"])) == 0


@pytest.mark.parametrize("value", [np.nan, 0.0])
def test_blanked_sector_keeps_existing_empty_contract(tmp_path, monkeypatch, value, caplog):
    caplog.set_level(logging.INFO, logger="rapthor:image")
    sector, inputs = sector_inputs(tmp_path)
    (tmp_path / "true.fits.mask.fits").write_bytes(b"stale normalized mask")
    for image in inputs[:2]:
        with fits.open(image["path"], mode="update") as hdus:
            hdus[0].data[:] = value

    def unexpected(*args, **kwargs):
        pytest.fail("Blank images must not fall back")

    monkeypatch.setattr(outputs, "run_external_command", unexpected)
    result = invoke(tmp_path, sector, inputs)
    assert result[6] is None
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["nsources"] == 0
    assert summary["source_finding"]["status"] == "blanked"
    assert any("is blanked" in record.getMessage() for record in caplog.records)
    assert Path(result[0]["path"]).read_text().count("\n") == 1
    np.testing.assert_equal(fits.getdata(result[3]["path"]), fits.getdata(inputs[0]["path"]))


def test_retry_reuses_bundle_and_replaces_lsmtool_modified_mask(tmp_path):
    sector, inputs = sector_inputs(tmp_path)
    result = invoke(tmp_path, sector, inputs)
    catalogue = tmp_path / "sector.hebog" / "catalogue.fits"
    modified = catalogue.stat().st_mtime_ns
    original_mask = Path(result[6]["path"]).read_bytes()
    Path(result[6]["path"]).write_bytes(b"clipped or interrupted earlier filtering")
    retried = invoke(tmp_path, sector, inputs)
    assert catalogue.stat().st_mtime_ns == modified
    assert Path(retried[6]["path"]).read_bytes() == original_mask
    assert result == retried


@pytest.mark.parametrize(
    "error",
    [
        SourceFinderImageTooLargeError("too wide"),
        ExecutorAdmissionError("too wide for the admitted memory"),
        RuntimeError("bug"),
        ValueError("bug"),
    ],
)
def test_only_typed_hebog_refusals_use_the_reference(tmp_path, monkeypatch, error):
    _, records = sector_inputs(tmp_path)
    inputs = native_inputs(tmp_path, records)
    called = []

    def refuse(*args, **kwargs):
        raise error

    def reference(root):
        called.append(root)
        Path(f"{root}.image_diagnostics.json").write_text('{"nsources": 3}')

    monkeypatch.setattr(hebog_filter, "find_sector_sources", refuse)
    arguments = dict(
        compatibility=RapthorCompatibilityConfig(5, 3),
        ncores=2,
        filter_by_mask=True,
        dual_run=True,
        run_reference=reference,
    )
    config = ExecutionConfig(task_runner="sync", cpus_per_task=2, mem_per_node_gb=4)
    if isinstance(error, (SourceFinderImageTooLargeError, ExecutorAdmissionError)):
        run_hebog_filter(inputs, config, **arguments)
        assert called == [inputs.output_root]
        summary = json.loads(Path(f"{inputs.output_root}.image_diagnostics.json").read_text())
        assert summary["nsources"] == 3
        assert summary["source_finding"]["selected"] == "bdsf"
        assert "too wide" in summary["source_finding"]["fallback_reason"]
    else:
        with pytest.raises(type(error), match="bug"):
            run_hebog_filter(inputs, config, **arguments)
        assert not called


def test_insufficient_memory_falls_back_to_pybdsf(tmp_path):
    """A worker that cannot hold the analysis and a tile task runs PyBDSF instead."""
    sector, inputs = sector_inputs(tmp_path)
    result = invoke(tmp_path, sector, inputs, command_profile="off", mem_per_node_gb=1)
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["source_finding"]["selected"] == "bdsf"
    assert summary["source_finding"]["fallback_reason"].startswith("ExecutorAdmissionError")
    assert summary["nsources"] == 1
    assert all(Path(record["path"]).is_file() for record in result)
    assert not (tmp_path / "sector.hebog").exists()


def test_dual_run_retains_separate_products_and_selects_hebog(tmp_path, caplog):
    """Exercise the actual PyBDSF subprocess as well as the in-process path."""
    import hashlib

    caplog.set_level(logging.INFO, logger="rapthor:image")
    sector, inputs = sector_inputs(tmp_path)
    sector["hebog_dual_run"] = True
    result = invoke(tmp_path, sector, inputs, command_profile="off")
    summary = json.loads(Path(result[2]["path"]).read_text())
    comparison = summary["source_finding"]["comparison"]
    assert summary["source_finding"]["selected"] == "hebog"
    assert summary["source_finding"]["pybdsf_seconds"] > 0
    assert comparison["matched_source_count"] == 1
    assert any(
        "Hebog: ran PyBDSF for comparison in " in record.getMessage()
        and "1 Hebog and 1 PyBDSF sources, 1 matched" in record.getMessage()
        for record in caplog.records
    )
    for finder in ("hebog", "pybdsf"):
        for kind in ("source_catalog", "true_sky_rms", "flat_noise_rms", "mask"):
            identity = comparison[finder][kind]
            product = Path(identity["path"])
            assert product.is_file()
            assert hashlib.sha256(product.read_bytes()).hexdigest() == identity["sha256"]
    assert (
        Path(result[5]["path"]).read_bytes()
        == Path(comparison["hebog"]["source_catalog"]["path"]).read_bytes()
    )
    assert comparison["hebog"]["mask"]["path"] != comparison["pybdsf"]["mask"]["path"]


@pytest.mark.prefect
def test_native_prefect_task_on_single_threaded_dask_worker(tmp_path):
    """The real production task runs Hebog's tasks on worker processes it starts.

    Dask starts daemonic workers by default, which cannot start processes.
    """
    import dask
    from distributed import Client, LocalCluster
    from prefect import flow
    from prefect.testing.utilities import prefect_test_harness
    from prefect_dask import DaskTaskRunner

    from rapthor.execution.image.flow import image_sector_filter_skymodel_task

    sector, records = sector_inputs(tmp_path)
    sector["image_name"] = "sector"
    prepared = dict(
        zip(("nonpb_image", "pb_image", "skymodel_nonpb", "skymodel_pb"), records, strict=True)
    )
    config = ExecutionConfig(task_runner="external_dask", cpus_per_task=2, mem_per_node_gb=8)

    @flow
    def filter_sector():
        return image_sector_filter_skymodel_task.submit(
            sector, prepared, str(tmp_path), execution_config=config
        ).result()

    with (
        prefect_test_harness(server_startup_timeout=None),
        dask.config.set({"distributed.worker.daemon": False}),
        LocalCluster(
            n_workers=1, threads_per_worker=1, memory_limit=8e9, dashboard_address=None
        ) as cluster,
        Client(cluster) as client,
    ):
        result = filter_sector.with_options(
            task_runner=DaskTaskRunner(address=client.scheduler.address)
        )()
    summary = json.loads(Path(result["diagnostics"]["path"]).read_text())
    assert summary["nsources"] == 1
    assert summary["source_finding"]["executor"] == "processes"
    assert summary["source_finding"]["cores"] == 2


def on_dask_worker(monkeypatch, memory_limit=4e9):
    """Run the task as on a single-threaded Dask worker of this process."""
    from types import SimpleNamespace

    worker = SimpleNamespace(
        state=SimpleNamespace(nthreads=1),
        memory_manager=SimpleNamespace(memory_limit=memory_limit),
    )
    monkeypatch.setattr(hebog_filter, "get_worker", lambda: worker)


def test_dask_worker_runs_the_tasks_on_worker_processes(tmp_path, monkeypatch, caplog):
    """A step of several cores escapes the interpreter lock; products do not change."""
    caplog.set_level(logging.INFO, logger="rapthor:image")
    sector, inputs = sector_inputs(tmp_path / "threads")
    threads = invoke(tmp_path / "threads", sector, inputs)
    sector, inputs = sector_inputs(tmp_path / "processes")
    # Each worker process holds its own share, enough for Hebog's largest task.
    on_dask_worker(monkeypatch, memory_limit=8e9)
    processes = invoke(
        tmp_path / "processes", sector, inputs, mem_per_node_gb=8, task_runner="external_dask"
    )
    summary = json.loads(Path(processes[2]["path"]).read_text())["source_finding"]
    assert summary["executor"] == "processes"
    assert summary["cores"] == 2
    assert summary["worker_start_seconds"] > 0
    assert "Hebog: starting 2 worker processes" in caplog.text
    assert "Hebog: started 2 worker processes in " in caplog.text
    assert summary["worker_process_bytes"] == 2 * WORKER_PROCESS_BYTES
    assert (
        0
        < summary["task_memory_bytes"]
        < (8e9 - summary["analysis_memory_bytes"] - summary["worker_process_bytes"])
    )
    for index in (3, 4, 6):
        np.testing.assert_array_equal(
            fits.getdata(processes[index]["path"]), fits.getdata(threads[index]["path"])
        )
    assert Table.read(processes[5]["path"]).pformat() == Table.read(threads[5]["path"]).pformat()


def test_daemonic_dask_worker_fails_the_step_and_names_the_setting(tmp_path, monkeypatch):
    """A daemonic process cannot start worker processes; threads would be far slower."""
    from types import SimpleNamespace

    sector, inputs = sector_inputs(tmp_path)
    on_dask_worker(monkeypatch)
    monkeypatch.setattr(hebog_filter, "current_process", lambda: SimpleNamespace(daemon=True))
    with pytest.raises(RuntimeError, match="DASK_DISTRIBUTED__WORKER__DAEMON=False"):
        invoke(tmp_path, sector, inputs, task_runner="external_dask")
    assert not list(tmp_path.glob("*.image_diagnostics.json"))


def test_one_core_runs_on_one_thread(tmp_path, monkeypatch):
    sector, inputs = sector_inputs(tmp_path)
    sector["filter_skymodel_ncores"] = 1
    on_dask_worker(monkeypatch)
    result = invoke(tmp_path, sector, inputs, task_runner="external_dask")
    summary = json.loads(Path(result[2]["path"]).read_text())["source_finding"]
    assert (summary["executor"], summary["cores"]) == ("threads", 1)
    assert summary["worker_process_bytes"] == 0


def test_no_beam_uses_flat_image_for_both_rms_products(tmp_path):
    sector, inputs = sector_inputs(tmp_path)
    with fits.open(inputs[1]["path"], mode="update") as hdus:
        hdus[0].data *= 5
    result = invoke(tmp_path, sector, inputs)
    np.testing.assert_array_equal(fits.getdata(result[3]["path"]), fits.getdata(result[4]["path"]))
    assert Path(result[6]["path"]).name == "true.fits.mask.fits"


def test_missing_peeled_model_fails_without_fallback(tmp_path, monkeypatch):
    sector, inputs = sector_inputs(tmp_path)
    sector["bright_skymodel_pb"] = str(tmp_path / "missing.txt")
    monkeypatch.setattr(
        outputs, "run_external_command", lambda *a, **kw: pytest.fail("missing input must fail")
    )
    with pytest.raises(FileNotFoundError):
        invoke(tmp_path, sector, inputs)
    assert not (tmp_path / "sector.hebog").exists()


def test_native_threads_are_capped_by_the_worker_cores(tmp_path):
    sector, inputs = sector_inputs(tmp_path)
    sector["filter_skymodel_ncores"] = 15
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["source_finding"]["cores"] == 2


def test_reservation_counts_the_image_sources_not_the_sky_model(tmp_path):
    """WSClean's model holds many components per source; the image bounds Hebog's."""
    sector, inputs = sector_inputs(tmp_path)
    rows = "".join(f"c{index}, POINT, 180, 45, 0.01\n" for index in range(50))
    for model in inputs[2:]:
        Path(model["path"]).write_text("FORMAT = Name, Type, Ra, Dec, I\n" + rows)
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())["source_finding"]
    assert summary["expected_sources"] == expected_source_count(
        Path(inputs[0]["path"]), detection_threshold_sigma=sector["threshpix"]
    )
    assert summary["expected_sources"] == 1


def test_native_no_model_reserves_from_the_image(tmp_path):
    sector, inputs = sector_inputs(tmp_path)
    sector["save_source_list"] = False
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["source_finding"]["expected_sources"] == 1
    assert summary["nsources"] == 1
    assert "0.00000001" in Path(result[0]["path"]).read_text()


def test_peeled_sources_are_not_in_the_image_and_reserve_nothing(tmp_path):
    sector, inputs = sector_inputs(tmp_path)
    sector.update(save_source_list=False, bright_skymodel_pb=inputs[3]["path"])
    result = invoke(tmp_path, sector, inputs)
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["source_finding"]["expected_sources"] == 1
    assert "centre" in Path(result[0]["path"]).read_text()


def test_beam_branch_measures_the_true_sky_image(tmp_path, monkeypatch):
    sector, inputs = sector_inputs(tmp_path)
    sector["obs_original_paths"] = ["beam.ms"]
    with fits.open(inputs[1]["path"], mode="update") as hdus:
        hdus[0].data *= 5
    original = hebog_filter.filter_sources

    def without_measurement_set(mask, vertices, true, apparent, bright, beam, *args):
        assert beam == ["beam.ms"]
        return original(mask, vertices, true, apparent, bright, [], *args)

    monkeypatch.setattr(hebog_filter, "filter_sources", without_measurement_set)
    result = invoke(tmp_path, sector, inputs)
    ratio = np.nanmedian(fits.getdata(result[4]["path"]) / fits.getdata(result[3]["path"]))
    assert ratio == pytest.approx(5, rel=1e-6)


def test_typed_refusal_runs_the_real_pybdsf_subprocess(tmp_path, monkeypatch):
    sector, inputs = sector_inputs(tmp_path)

    def refuse(*args, **kwargs):
        raise SourceFinderImageTooLargeError("outside the Hebog envelope")

    monkeypatch.setattr(hebog_filter, "find_sector_sources", refuse)
    result = invoke(tmp_path, sector, inputs, command_profile="off")
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["source_finding"]["selected"] == "bdsf"
    assert summary["nsources"] == 1
    assert all(Path(record["path"]).is_file() for record in result)
    assert not (tmp_path / "sector.hebog").exists()


@pytest.mark.parametrize(
    "threads,memory,configured,error,match",
    [
        (2, 4e9, 4, ValueError, "one task thread"),
        (1, 0, 0, ValueError, "finite worker"),
        (1, 1, 0, ExecutorAdmissionError, "No memory remains"),
    ],
)
def test_invalid_worker_admission_fails(threads, memory, configured, error, match, monkeypatch):
    """A misconfigured worker fails; one too small for the analysis is a typed refusal."""
    from types import SimpleNamespace

    worker = SimpleNamespace(
        state=SimpleNamespace(nthreads=threads), memory_manager=SimpleNamespace(memory_limit=memory)
    )
    monkeypatch.setattr(hebog_filter, "get_worker", lambda: worker)
    with pytest.raises(ValueError, match=match) as raised:
        hebog_filter._memory_budget(ExecutionConfig(mem_per_node_gb=configured), 2)
    assert (raised.type is ExecutorAdmissionError) == (error is ExecutorAdmissionError)


def test_configured_dask_task_must_really_run_on_a_worker():
    with pytest.raises(RuntimeError, match="Rapthor's Dask worker"):
        hebog_filter._memory_budget(ExecutionConfig(task_runner="external_dask"), 2)


def test_worker_memory_budget_leaves_out_the_resident_process(monkeypatch):
    from types import SimpleNamespace

    worker = SimpleNamespace(
        state=SimpleNamespace(nthreads=1),
        memory_manager=SimpleNamespace(memory_limit=3_000_000_000),
    )
    monkeypatch.setattr(hebog_filter, "get_worker", lambda: worker)
    monkeypatch.setattr(
        hebog_filter.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100_000_000)),
    )
    assert hebog_filter._memory_budget(ExecutionConfig(mem_per_node_gb=4), 2) == (
        2_900_000_000,
        2,
    )


def test_sync_memory_budget_respects_container_limit(monkeypatch):
    from types import SimpleNamespace

    import distributed.system

    monkeypatch.setattr(distributed.system, "memory_limit", lambda: 500_000_000)
    monkeypatch.setattr(
        hebog_filter.psutil, "virtual_memory", lambda: SimpleNamespace(available=8_000_000_000)
    )
    monkeypatch.setattr(
        hebog_filter.psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100_000_000)),
    )
    config = ExecutionConfig(task_runner="sync", mem_per_node_gb=4)
    assert hebog_filter._memory_budget(config, 2) == (400_000_000, 0)


def test_blanked_dual_run_reports_unavailable_comparison(tmp_path):
    sector, inputs = sector_inputs(tmp_path)
    sector["hebog_dual_run"] = True
    for directory in (tmp_path, tmp_path / "sector.source-finders" / "hebog"):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "true.fits.mask.fits").write_bytes(b"stale normalized mask")
    for record in inputs[:2]:
        with fits.open(record["path"], mode="update") as hdus:
            hdus[0].data[:] = np.nan
    result = invoke(tmp_path, sector, inputs, command_profile="off")
    assert result[6] is None
    summary = json.loads(Path(result[2]["path"]).read_text())
    assert summary["source_finding"]["comparison_unavailable"].startswith("blanked:")
    reference = tmp_path / "sector.source-finders" / "bdsf" / "sector.source_catalog.fits"
    assert len(Table.read(reference)) == 0


def test_invalid_native_core_budget_fails_before_allocation():
    with pytest.raises(ValueError, match="filter_skymodel_ncores"):
        hebog_filter._memory_budget(ExecutionConfig(task_runner="sync"), 0)


def test_dual_run_setting_rejects_non_boolean(tmp_path):
    _, records = sector_inputs(tmp_path)
    with pytest.raises(ValueError, match="hebog_dual_run"):
        run_hebog_filter(
            native_inputs(tmp_path, records),
            ExecutionConfig(),
            compatibility=RapthorCompatibilityConfig(5, 3),
            ncores=2,
            filter_by_mask=True,
            dual_run="false",
            run_reference=lambda root: pytest.fail("must validate first"),
        )
