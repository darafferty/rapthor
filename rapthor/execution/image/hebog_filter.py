"""Optional native source finding on Rapthor's one-task-per-worker layout.

The filter task owns the executor of Hebog's tile tasks: on a Dask worker with
several cores, a local cluster of single-threaded worker processes it starts
and closes, which needs a non-daemonic Dask worker; otherwise a thread pool.
Hebog divides the task's memory between the analysis, sized from the image's
estimated source count, the worker processes and the tile tasks. A worker too small for them runs PyBDSF
instead. The scientific package knows no Prefect or LSMTool objects.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from multiprocessing import current_process
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import dask
import psutil
from astropy.io import fits
from astropy.wcs import WCS
from distributed import Client, LocalCluster, get_worker, system
from hebog import SourceFinderError
from hebog.adapters import (
    RapthorBlankedImageError,
    RapthorCompatibilityConfig,
    RapthorSourceFindingRequest,
    RapthorSourceFindingResult,
    find_sector_sources,
    sector_memory,
)
from hebog.adapters.rapthor_comparison import RapthorSectorProducts, compare_sector_products
from hebog.executors import DaskExecutor, Executor, ExecutorAdmissionError, ThreadExecutor
from lsmtool.filter_skymodel.bdsf import create_dummy_skymodel, filter_sources
from threadpoolctl import threadpool_limits

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.environments import filter_skymodel_environment
from rapthor.execution.image.skymodel_filter import _write_blank_filter_outputs

logger = logging.getLogger("rapthor:image")


@dataclass(frozen=True)
class FilterInputs:
    """Paths used locally by the finder and LSMTool, never sent as open objects."""

    flat_noise_image: Path
    true_sky_image: Path
    true_sky_skymodel: Path | None
    apparent_sky_skymodel: Path | None
    output_root: Path
    vertices_file: Path
    beam_ms: Sequence[str]
    bright_true_sky_skymodel: Path | None = None

    @property
    def detection_image(self) -> Path:
        """Match LSMTool's no-beam branch, where the flat image supplies both RMS maps."""
        return self.true_sky_image if self.beam_ms else self.flat_noise_image


@dataclass(frozen=True)
class _DummyImagePosition:
    """The two attributes LSMTool's PyBDSF dummy writer consumes, in x/y order."""

    shape: tuple[int, int]
    wcs: WCS

    def pix2sky(self, pixel: tuple[float, float]) -> tuple[float, float]:
        """Convert PyBDSF's zero-origin centre pixel to celestial degrees."""
        ra, dec = self.wcs.all_pix2world([pixel], 0)[0]
        return float(ra), float(dec)


def _require_sky_models(inputs: FilterInputs) -> None:
    """Fail on a missing sky model before Hebog runs, not after."""
    for path in (inputs.true_sky_skymodel, inputs.bright_true_sky_skymodel):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)


def _memory_budget(config: ExecutionConfig, ncores: int) -> tuple[int, int]:
    """Return the memory left for Hebog and the worker processes to start.

    On a Dask worker, a step of several cores runs Hebog's tasks on one
    worker process a core, which the interpreter lock does not serialise; on
    one core, or in synchronous test runs, it runs them on threads.
    """
    if ncores < 1 or (config.cpus_per_task and ncores > config.cpus_per_task):
        raise ValueError("Hebog's filter_skymodel_ncores must fit cpus_per_task")
    limits = [config.mem_per_node_gb * 10**9] if config.mem_per_node_gb else []
    worker_processes = 0
    try:
        worker = get_worker()
    except ValueError:
        if config.task_runner != "sync":
            raise RuntimeError("The native Hebog task must run on Rapthor's Dask worker") from None
        limits.extend((psutil.virtual_memory().available, system.memory_limit()))
    else:
        if worker.state.nthreads != 1:
            raise ValueError("Native Hebog currently requires one task thread per Dask worker")
        if worker.memory_manager.memory_limit:
            limits.append(worker.memory_manager.memory_limit)
        if ncores > 1 and current_process().daemon:
            raise RuntimeError(
                "Native Hebog cannot start its worker processes: this Dask worker is "
                "daemonic. Start Rapthor's Dask workers with "
                "DASK_DISTRIBUTED__WORKER__DAEMON=False."
            )
        if ncores > 1:
            worker_processes = ncores
    if not limits:
        raise ValueError("Native Hebog requires a finite worker or mem_per_node_gb memory budget")
    # Existing Rapthor/LSMTool objects stay resident while Hebog runs. Their RSS
    # is additional to the analysis estimate and the tile-task declarations.
    remaining = int(min(limits)) - psutil.Process().memory_info().rss
    if remaining <= 0:
        raise ExecutorAdmissionError("No memory remains for Hebog in this worker")
    return remaining, worker_processes


@contextmanager
def _executor(ncores: int, worker_processes: int, task_bytes: int) -> Iterator[Executor]:
    """Start the executor of Hebog's tasks and close it on every exit."""
    if not worker_processes:
        with ThreadExecutor(thread_count=ncores, memory_bytes_per_worker=task_bytes) as executor:
            yield executor
        return
    memory_per_worker = task_bytes // worker_processes
    # Hebog's declared memory keeps its tasks within each worker's share, so
    # Dask's own memory actions stay off: a paused worker would hold the
    # analysis. Daemonic worker processes end with this task's process. Their
    # native pools get the PyBDSF subprocess's one-thread limits.
    with (
        dask.config.set(
            {
                "distributed.worker.daemon": True,
                **{
                    f"distributed.worker.memory.{name}": False
                    for name in ("target", "spill", "pause", "terminate")
                },
            }
        ),
        LocalCluster(
            n_workers=worker_processes,
            threads_per_worker=1,
            processes=True,
            memory_limit=memory_per_worker,
            resources={"memory": memory_per_worker, "cores": 1},
            dashboard_address=None,
            env={
                name: value
                for name, value in filter_skymodel_environment().items()
                if value is not None
            },
        ) as cluster,
        Client(cluster) as client,
    ):
        yield DaskExecutor(client, memory_resource="memory", core_resource="cores")


def _filter_products(
    inputs: FilterInputs, result: RapthorSourceFindingResult, filter_by_mask: bool
) -> None:
    """Apply the same island/no-model branch as pinned LSMTool's bdsf backend."""
    if result.island_count and (inputs.true_sky_skymodel or inputs.bright_true_sky_skymodel):
        filter_sources(
            str(result.mask_path),
            str(inputs.vertices_file),
            None if inputs.true_sky_skymodel is None else str(inputs.true_sky_skymodel),
            None if inputs.apparent_sky_skymodel is None else str(inputs.apparent_sky_skymodel),
            None
            if inputs.bright_true_sky_skymodel is None
            else str(inputs.bright_true_sky_skymodel),
            list(inputs.beam_ms),
            filter_by_mask,
            True,
            f"{inputs.output_root}.true_sky.txt",
            f"{inputs.output_root}.apparent_sky.txt",
        )
    else:
        header = fits.getheader(inputs.detection_image)
        centre = _DummyImagePosition((header["NAXIS1"], header["NAXIS2"]), WCS(header).celestial)
        create_dummy_skymodel(
            centre, f"{inputs.output_root}.true_sky.txt", f"{inputs.output_root}.apparent_sky.txt"
        )


def _native_filter(
    inputs: FilterInputs,
    config: ExecutionConfig,
    compatibility: RapthorCompatibilityConfig,
    ncores: int,
    filter_by_mask: bool,
) -> tuple[RapthorSourceFindingResult, dict]:
    _require_sky_models(inputs)
    budget, worker_processes = _memory_budget(config, ncores)
    header = fits.getheader(inputs.detection_image)
    logger.info(
        "Hebog: finding sources in %s (%d x %d pixels) with the %s profile and %s "
        "background on %d %s",
        inputs.detection_image.name,
        header["NAXIS1"],
        header["NAXIS2"],
        compatibility.profile,
        compatibility.background,
        ncores,
        "worker processes" if worker_processes else "threads",
    )
    request = RapthorSourceFindingRequest(
        true_sky_image_path=inputs.detection_image,
        flat_noise_image_path=inputs.flat_noise_image,
        output_root=inputs.output_root,
        run_id=uuid5(NAMESPACE_URL, inputs.output_root.resolve().as_uri()).hex,
    )
    # The image's peaks bound what Hebog publishes; peeled bright sources
    # are already subtracted from it and hold no analysis memory.
    memory = sector_memory(request, compatibility, budget, worker_processes=worker_processes)
    logger.info(
        "Hebog: memory budget %.1f GB: %.1f GB for the analysis of about %d expected "
        "sources, %.1f GB for worker processes and %.1f GB for tile tasks",
        budget / 1e9,
        memory.analysis_bytes / 1e9,
        memory.expected_sources,
        memory.worker_process_bytes / 1e9,
        memory.task_bytes / 1e9,
    )
    timings = {}
    if worker_processes:
        logger.info("Hebog: starting %d worker processes", worker_processes)
    started = time.perf_counter()
    # Safe on the supported layout: this Prefect task occupies the worker's
    # only task slot. Restore the process-wide native limits on every exit.
    with (
        threadpool_limits(limits=1),
        _executor(ncores, worker_processes, memory.task_bytes) as executor,
    ):
        if worker_processes:
            timings["worker_start_seconds"] = time.perf_counter() - started
            logger.info(
                "Hebog: started %d worker processes in %.1f s",
                worker_processes,
                timings["worker_start_seconds"],
            )
        started = time.perf_counter()
        result = find_sector_sources(request, compatibility, executor)
        timings["source_finding_seconds"] = time.perf_counter() - started
        logger.info(
            "Hebog: found %d sources in %d islands in %.1f s",
            result.source_count,
            result.island_count,
            timings["source_finding_seconds"],
        )
        started = time.perf_counter()
        _filter_products(inputs, result, filter_by_mask)
        timings["sky_model_filtering_seconds"] = time.perf_counter() - started
        logger.info(
            "Hebog: filtered the sky model with LSMTool in %.1f s",
            timings["sky_model_filtering_seconds"],
        )
    target_mask = RapthorSectorProducts.named(inputs.output_root, inputs.true_sky_image).mask_path
    if result.mask_path != target_mask:
        result.mask_path.replace(target_mask)
        result = replace(result, mask_path=target_mask)
    return result, {
        "selected": "hebog",
        "executor": "processes" if worker_processes else "threads",
        "cores": ncores,
        "expected_sources": memory.expected_sources,
        "analysis_memory_bytes": memory.analysis_bytes,
        "worker_process_bytes": memory.worker_process_bytes,
        "task_memory_bytes": memory.task_bytes,
        "profile": compatibility.profile,
        "background": compatibility.background,
        **timings,
    }


def _diagnostics(root: Path, nsources: int, source_finding: dict) -> None:
    """Publish finder identity within the diagnostics Rapthor already retains."""
    path = Path(f"{root}.image_diagnostics.json")
    path.write_text(
        json.dumps({"nsources": nsources, "source_finding": source_finding}), encoding="utf-8"
    )


def _run_dual_reference(
    inputs: FilterInputs, run_reference: Callable[[Path], None]
) -> tuple[Path, float]:
    """Run PyBDSF beside Hebog's dual-run products; return its root and seconds."""
    reference_root = inputs.output_root.parent.parent / "bdsf" / inputs.output_root.name
    reference_root.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    run_reference(reference_root)
    return reference_root, time.perf_counter() - started


def _select_products(source: FilterInputs, target: FilterInputs) -> None:
    """Copy the selected set; the dual-run originals and Hebog bundle stay intact."""
    for old, new in zip(
        RapthorSectorProducts.named(source.output_root, source.true_sky_image).paths(),
        RapthorSectorProducts.named(target.output_root, target.true_sky_image).paths(),
        strict=True,
    ):
        if old.is_file():
            shutil.copyfile(old, new)
        else:
            new.unlink(missing_ok=True)
    for suffix in (".true_sky.txt", ".apparent_sky.txt", ".image_diagnostics.json"):
        shutil.copyfile(f"{source.output_root}{suffix}", f"{target.output_root}{suffix}")


def run_hebog_filter(
    inputs: FilterInputs,
    config: ExecutionConfig,
    *,
    compatibility: RapthorCompatibilityConfig,
    ncores: int,
    filter_by_mask: bool,
    dual_run: bool,
    run_reference: Callable[[Path], None],
) -> None:
    """Run in-process, falling back only on Hebog's typed refusals.

    A refusal is an image or setting Hebog does not support, or a memory budget
    that cannot admit the analysis or one of its tasks: PyBDSF then runs as it
    would without Hebog. Blank images use Rapthor's existing empty products.
    Import, worker-configuration, missing-file, cancellation and unexpected
    failures propagate to Prefect. Dual runs select Hebog, compare the two
    *filtered* masks, and retain both complete sets under
    ``<root>.source-finders/``. The comparison lives in the ordinary image
    diagnostics and is not an automatic science decision.
    """
    if not isinstance(dual_run, bool):
        raise ValueError("hebog_dual_run must be a boolean")
    original = inputs
    if dual_run:
        directory = inputs.output_root.parent / f"{inputs.output_root.name}.source-finders"
        inputs = replace(inputs, output_root=directory / "hebog" / inputs.output_root.name)
    inputs.output_root.parent.mkdir(parents=True, exist_ok=True)
    # Without a beam the adapter cleans the flat-image mask; Rapthor's
    # normalized true-image mask must also disappear on a blank retry.
    RapthorSectorProducts.named(inputs.output_root, inputs.true_sky_image).mask_path.unlink(
        missing_ok=True
    )
    try:
        result, details = _native_filter(inputs, config, compatibility, ncores, filter_by_mask)
    except RapthorBlankedImageError:
        logger.info(
            "Hebog: every pixel of %s is blanked; writing empty products",
            inputs.detection_image.name,
        )
        _write_blank_filter_outputs(
            str(inputs.flat_noise_image),
            str(inputs.true_sky_image),
            None if inputs.true_sky_skymodel is None else str(inputs.true_sky_skymodel),
            None if inputs.apparent_sky_skymodel is None else str(inputs.apparent_sky_skymodel),
            str(inputs.output_root),
        )
        details = {"selected": "hebog", "status": "blanked"}
        if dual_run:
            _, details["pybdsf_seconds"] = _run_dual_reference(inputs, run_reference)
            details["comparison_unavailable"] = "blanked: no Hebog mask or measurable RMS"
        _diagnostics(inputs.output_root, 0, details)
    except (SourceFinderError, ExecutorAdmissionError) as error:
        logger.warning("Hebog refused the sector; falling back to PyBDSF: %s", error)
        run_reference(original.output_root)
        path = Path(f"{original.output_root}.image_diagnostics.json")
        summary = json.loads(path.read_text())
        _diagnostics(
            original.output_root,
            summary["nsources"],
            {
                "selected": "bdsf",
                "fallback_reason": f"{type(error).__name__}: {error}",
            },
        )
        return
    else:
        if dual_run:
            reference_root, details["pybdsf_seconds"] = _run_dual_reference(inputs, run_reference)
            report = compare_sector_products(
                result,
                RapthorSectorProducts.named(reference_root, inputs.true_sky_image),
                Path(f"{inputs.output_root}.image_diagnostics.json"),
            )
            details["comparison"] = report.model_dump(mode="json")
            logger.info(
                "Hebog: ran PyBDSF for comparison in %.1f s: %d Hebog and %d PyBDSF sources, "
                "%d matched; the masks share %d of %d and %d pixels",
                details["pybdsf_seconds"],
                report.hebog.source_count,
                report.pybdsf.source_count,
                report.matched_source_count,
                report.shared_mask_pixel_count,
                report.hebog_mask_pixel_count,
                report.pybdsf_mask_pixel_count,
            )
        _diagnostics(inputs.output_root, result.source_count, details)
    if dual_run:
        _select_products(inputs, original)
