"""Command-line entry point for the Rapthor pipeline."""

from __future__ import annotations

import logging
import optparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from rapthor._version import __version__ as version
from rapthor.execution.working_dir_lock import WorkingDirectoryLockError
from rapthor.reset import reset


def _build_parser() -> optparse.OptionParser:
    parser = optparse.OptionParser(
        prog="rapthor",
        usage="%prog <parset>",
        version="%%prog v%s" % (version),
    )
    parser.add_option("-q", help="enable quiet mode", action="store_true", default=False)
    parser.add_option("-v", help="enable verbose mode", action="store_true", default=False)
    parser.add_option("-r", help="reset one or more operations", action="store_true", default=False)
    parser.add_option(
        "--dask-scheduler",
        help="address of a Dask scheduler to use (overrides dask_scheduler in the parset)",
        metavar="ADDRESS",
        default=None,
    )
    return parser


def _logging_level(options: optparse.Values) -> str:
    if options.q:
        return "warning"
    if options.v:
        return "debug"
    return "info"


def _use_dask_scheduler(parset: dict, dask_scheduler: str) -> None:
    """Make the run use the Dask scheduler given on the command line."""
    cluster = parset.setdefault("cluster_specific", {})
    task_runner = cluster.get("prefect_task_runner")
    # Refuse rather than ignore the address when the parset asks for a runner
    # that does not use an external scheduler
    if task_runner not in (None, "external_dask"):
        raise ValueError(
            f"--dask-scheduler cannot be used with prefect_task_runner = {task_runner}"
        )
    cluster["dask_scheduler"] = dask_scheduler


def _run_pipeline(
    parset_file: str, *, logging_level: str, dask_scheduler: str | None = None
) -> None:
    from rapthor.execution.config import ExecutionConfig
    from rapthor.execution.runtime_bootstrap import bootstrapped_runtime
    from rapthor.lib.parset import Parset
    from rapthor.lib.parset_paths import materialize_parset_paths

    source_parset = Path(parset_file)
    with TemporaryDirectory(prefix="rapthor-parset-") as temp_dir:
        runtime_parset = materialize_parset_paths(
            source_parset,
            Path(temp_dir) / f"{source_parset.stem}.materialized.parset",
        )
        parset = Parset(runtime_parset).as_parset_dict()
        if dask_scheduler:
            _use_dask_scheduler(parset, dask_scheduler)
        execution_config = ExecutionConfig.from_parset(parset)
        with bootstrapped_runtime(execution_config) as runtime:
            from rapthor.execution.pipeline.flow import pipeline_flow

            pipeline_flow(
                str(runtime_parset),
                logging_level=logging_level,
                execution_config=runtime.execution_config,
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Rapthor command-line interface."""

    parser = _build_parser()
    options, args = parser.parse_args(list(argv) if argv is not None else None)

    if len(args) != 1:
        parser.print_help()
        return 0

    parset_file = args[0]

    if options.r:
        reset(parset_file)
        return 0

    try:
        _run_pipeline(
            parset_file,
            logging_level=_logging_level(options),
            dask_scheduler=options.dask_scheduler,
        )
    except WorkingDirectoryLockError as exc:
        logging.getLogger("rapthor").error(exc)
        return 1
    except Exception as exc:
        logging.getLogger("rapthor").exception(exc)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
