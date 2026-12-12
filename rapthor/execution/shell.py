"""Shell command wrappers used by Prefect tasks."""

import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Optional

from rapthor.execution.commands import CommandInput, command_to_string, normalize_command
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.environments import EnvironmentOverrides
from rapthor.execution.numa import bound_thread, format_cpu_list
from rapthor.execution.scratch import task_temporary_directory, temporary_environment
from rapthor.execution.task_metrics import current_prefect_task_metadata


class MissingPrefectShellError(RuntimeError):
    """Raised when prefect-shell is required but not installed."""


class ShellCommandError(RuntimeError):
    """Raised when an external command exits unsuccessfully."""

    def __init__(self, message: str, returncode: int):
        super().__init__(message)
        self.message = message
        self.returncode = returncode

    def __reduce__(self):
        return (type(self), (self.message, self.returncode))


log = logging.getLogger("rapthor:shell")
STREAM_LOG_FLUSH_INTERVAL_SECONDS = 1.0
STREAM_LOG_MAX_LINES_PER_RECORD = 40
TIME_PROFILE_MODES = {"auto", "time"}

_TIME_METRIC_FIELDS = {
    "User time (seconds)": ("user_seconds", float),
    "System time (seconds)": ("system_seconds", float),
    "Percent of CPU this job got": ("cpu_percent", lambda value: float(value.rstrip("%"))),
    "Elapsed (wall clock) time (h:mm:ss or m:ss)": ("elapsed_seconds", "elapsed"),
    "Maximum resident set size (kbytes)": ("max_rss_kb", int),
    "Average resident set size (kbytes)": ("average_rss_kb", int),
    "Major (requiring I/O) page faults": ("major_page_faults", int),
    "Minor (reclaiming a frame) page faults": ("minor_page_faults", int),
    "File system inputs": ("file_system_inputs", int),
    "File system outputs": ("file_system_outputs", int),
    "Voluntary context switches": ("voluntary_context_switches", int),
    "Involuntary context switches": ("involuntary_context_switches", int),
    "Exit status": ("exit_status", int),
}


# A task can run several commands at once, whose records must not interleave
_COMMAND_LOG_LOCK = threading.Lock()


@dataclass(frozen=True)
class ShellCommand:
    """A shell command plus metadata; None environment values remove inherited variables."""

    command: CommandInput
    environment: EnvironmentOverrides = field(default_factory=dict)
    working_directory: Optional[str] = None
    name: Optional[str] = None
    # Added to the name of the output log of a task that runs several commands at once
    log_suffix: Optional[str] = None
    # The CPUs the command is kept on (None for all), such as those of a NUMA node
    cpus: Optional[frozenset[int]] = None

    @property
    def command_string(self) -> str:
        return command_to_string(self.command)


def run_external_command(
    command: CommandInput,
    working_directory: Optional[str],
    execution_config: ExecutionConfig,
    *,
    environment: Optional[EnvironmentOverrides] = None,
    name: Optional[str] = None,
    log_suffix: Optional[str] = None,
    cpus: Optional[frozenset[int]] = None,
    shell_operation_cls=None,
):
    """Execute a command with child-only environment overrides (None means unset)."""
    run_shell_command(
        ShellCommand(
            command=command,
            environment={} if environment is None else dict(environment),
            working_directory=working_directory,
            name=name,
            log_suffix=log_suffix,
            cpus=cpus,
        ),
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )


def run_shell_command(
    shell_command: ShellCommand,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
):
    """Execute a command with worker-owned scratch and child-only temp variables.

    Commands that specify TMPDIR own their temporary storage, including WSClean
    and PyBDSF. Other commands receive an isolated local scratch directory.
    """
    if "TMPDIR" in shell_command.environment:
        _run_shell_command(shell_command, execution_config, shell_operation_cls)
        return
    with task_temporary_directory(
        execution_config, name=shell_command.name or "command"
    ) as temporary_directory:
        if temporary_directory is not None:
            shell_command = replace(
                shell_command,
                environment={
                    **temporary_environment(temporary_directory),
                    **shell_command.environment,
                },
            )
        _run_shell_command(shell_command, execution_config, shell_operation_cls)


def _run_shell_command(
    shell_command: ShellCommand,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
):
    """Run and record one command while its temporary directory is available."""
    started_at = datetime.now(timezone.utc)
    start_time = time.monotonic()
    status = "completed"
    returncode = 0
    error = None
    profile = {}
    output_log_path = None
    task_metadata = current_prefect_task_metadata()
    try:
        operation_cls = shell_operation_cls or _load_shell_operation_cls()
        if shell_operation_cls is None and _is_prefect_shell_operation_cls(operation_cls):
            if execution_config.log_commands:
                output_log_path = command_output_log_path(
                    shell_command,
                    task_metadata=task_metadata,
                )
            _run_captured_shell_command(
                shell_command,
                execution_config,
                started_at,
                profile,
                output_log_path=output_log_path,
                task_metadata=task_metadata,
            )
        else:
            operation = operation_cls(**shell_operation_kwargs(shell_command, execution_config))
            operation.run()
    except ShellCommandError as err:
        status = "failed"
        returncode = err.returncode
        error = str(err)
        raise
    except Exception as err:
        status = "failed"
        returncode = None
        error = str(err)
        raise
    finally:
        finished_at = datetime.now(timezone.utc)
        write_command_log_record(
            shell_command,
            execution_config,
            started_at=started_at,
            finished_at=finished_at,
            duration_seconds=time.monotonic() - start_time,
            status=status,
            returncode=returncode,
            error=error,
            profile=profile,
            output_log_path=output_log_path,
            task_metadata=task_metadata,
        )


def shell_operation_kwargs(
    shell_command: ShellCommand,
    execution_config: ExecutionConfig,
) -> dict:
    """Build keyword arguments for `prefect_shell.ShellOperation`."""
    kwargs = {
        "commands": [shell_command.command_string],
        "stream_output": execution_config.stream_output,
    }
    if shell_command.environment:
        environment = {
            key: value for key, value in shell_command.environment.items() if value is not None
        }
        if environment:
            kwargs["env"] = environment
        unset_variables = [key for key, value in shell_command.environment.items() if value is None]
        if unset_variables:
            # ShellOperation merges env into os.environ and only accepts strings.
            # Its commands share one script, so remove variables in that child shell.
            kwargs["commands"].insert(0, command_to_string(["unset", "--", *unset_variables]))
    if shell_command.working_directory is not None:
        kwargs["working_dir"] = shell_command.working_directory
    return kwargs


def command_log_path(working_directory: Optional[str]) -> Optional[Path]:
    """Return the backend-neutral command log path for an operation workdir."""
    if working_directory is None:
        return None
    workdir = Path(working_directory)
    if workdir.parent.name != "pipelines":
        return None
    return workdir.parent.parent / "logs" / "commands.jsonl"


def command_output_log_path(
    shell_command: ShellCommand,
    task_metadata: Optional[Mapping[str, object]] = None,
) -> Optional[Path]:
    """Return the durable combined-output log path for a shell task."""
    command_record_path = command_log_path(shell_command.working_directory)
    if command_record_path is None:
        return None

    metadata = dict(current_prefect_task_metadata() if task_metadata is None else task_metadata)
    command = normalize_command(shell_command.command)
    label = (
        metadata.get("task_run_name")
        or shell_command.name
        or (Path(command[0]).name if command else "command")
    )
    if shell_command.log_suffix:
        label = f"{label}_{shell_command.log_suffix}"
    operation = Path(str(shell_command.working_directory)).name
    return command_record_path.parent / operation / f"{_log_filename(label)}.log"


def write_command_log_record(
    shell_command: ShellCommand,
    execution_config: ExecutionConfig,
    *,
    started_at: Optional[datetime] = None,
    finished_at: Optional[datetime] = None,
    duration_seconds: Optional[float] = None,
    status: Optional[str] = None,
    returncode: Optional[int] = None,
    error: Optional[str] = None,
    profile: Optional[Mapping[str, object]] = None,
    output_log_path: Optional[Path] = None,
    task_metadata: Optional[Mapping[str, object]] = None,
) -> Optional[Path]:
    """Append a structured command record for integration assertions."""
    if not execution_config.log_commands:
        return None

    log_path = command_log_path(shell_command.working_directory)
    if log_path is None:
        return None

    cwd = None if shell_command.working_directory is None else str(shell_command.working_directory)
    record = {
        "backend": "prefect",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "operation": Path(cwd).name if cwd is not None else None,
        "name": shell_command.name,
        "cwd": cwd,
        "command": normalize_command(shell_command.command),
        "command_string": shell_command.command_string,
        "environment": dict(shell_command.environment),
    }
    if shell_command.cpus:
        record["cpus"] = format_cpu_list(shell_command.cpus)
    if started_at is not None:
        record["started_at"] = started_at.isoformat()
    if finished_at is not None:
        record["finished_at"] = finished_at.isoformat()
    if duration_seconds is not None:
        record["duration_seconds"] = round(duration_seconds, 6)
    if status is not None:
        record["status"] = status
    if returncode is not None:
        record["returncode"] = returncode
    if error is not None:
        record["error"] = error
    if profile:
        record["profile"] = dict(profile)
    if output_log_path is not None:
        record["output_log"] = str(output_log_path)

    metadata = current_prefect_task_metadata() if task_metadata is None else task_metadata
    if metadata:
        record.update(
            {key: value for key, value in metadata.items() if value not in (None, "", [])}
        )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with _COMMAND_LOG_LOCK, log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return log_path


def parse_gnu_time_metrics(path: Path) -> dict:
    """Parse selected metrics from GNU ``time -v`` output."""
    metrics = {}
    if not path.exists():
        return metrics

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"\s*(?P<key>.*?):\s+(?P<value>.*)$", line)
        if match is None:
            continue
        key = match.group("key").strip()
        value = match.group("value").strip()
        if key not in _TIME_METRIC_FIELDS:
            continue

        metric_name, parser = _TIME_METRIC_FIELDS[key]
        try:
            if parser == "elapsed":
                metrics[metric_name] = _parse_elapsed_seconds(value)
            else:
                metrics[metric_name] = parser(value)
        except ValueError:
            log.debug("Could not parse GNU time metric %s=%r from %s", key, value, path)
    return metrics


def _load_shell_operation_cls():
    try:
        from prefect_shell import ShellOperation
    except ImportError as err:
        raise MissingPrefectShellError("prefect-shell is required to execute shell tasks") from err
    return ShellOperation


def _is_prefect_shell_operation_cls(operation_cls) -> bool:
    return (
        getattr(operation_cls, "__module__", None) == "prefect_shell.commands"
        and getattr(operation_cls, "__name__", None) == "ShellOperation"
    )


def _get_command_logger():
    try:
        from prefect.logging import get_run_logger

        return get_run_logger()
    except Exception:
        return log


def _profiled_process_args(
    base_args: list[str],
    shell_command: ShellCommand,
    execution_config: ExecutionConfig,
    started_at: datetime,
    profile: dict,
) -> list[str]:
    if not execution_config.log_commands or execution_config.command_profile == "off":
        return base_args
    if execution_config.command_profile not in TIME_PROFILE_MODES:
        return base_args

    profile_dir = _profile_directory(shell_command, started_at)
    if profile_dir is None:
        return base_args

    profile_dir.mkdir(parents=True, exist_ok=True)
    profile.update(
        {
            "mode": execution_config.command_profile,
            "status": "resource",
            "resource_source": "python_resource",
        }
    )

    time_path = _gnu_time_path()
    if time_path is None:
        if execution_config.command_profile != "auto":
            profile["reason"] = "GNU time -v is not available"
        return base_args

    time_output_path = profile_dir / "time.txt"
    profile.update(
        {
            "mode": execution_config.command_profile,
            "status": "time",
            "resource_source": "gnu_time",
            "artifacts": {"gnu_time": str(time_output_path)},
        }
    )
    return [time_path, "-v", "-o", str(time_output_path), *base_args]


def _run_captured_shell_command(
    shell_command: ShellCommand,
    execution_config: ExecutionConfig,
    started_at: datetime,
    profile: dict,
    *,
    output_log_path: Optional[Path],
    task_metadata: Mapping[str, object],
):
    command_logger = _get_command_logger() if execution_config.stream_output else None
    process = None
    output_log_handle = None
    try:
        if output_log_path is not None:
            output_log_path.parent.mkdir(parents=True, exist_ok=True)
            output_log_handle = output_log_path.open("a", encoding="utf-8", buffering=1)
            _write_command_output_header(
                output_log_handle,
                shell_command,
                started_at,
                task_metadata=task_metadata,
            )

        env = os.environ.copy()
        for key, value in shell_command.environment.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        process_args = _profiled_process_args(
            normalize_command(shell_command.command),
            shell_command,
            execution_config,
            started_at,
            profile,
        )

        process_start_time = time.monotonic()
        # The process inherits the CPUs of the thread that starts it
        with bound_thread(shell_command.cpus):
            process = subprocess.Popen(
                process_args,
                cwd=shell_command.working_directory,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )

        _forward_output(process, output_log_handle, command_logger, label=shell_command.log_suffix)

        resource_usage = _wait_for_process(process)

        if execution_config.command_profile != "off":
            _finish_command_profile(
                profile,
                resource_usage=resource_usage,
                elapsed_seconds=time.monotonic() - process_start_time,
            )

        if process.returncode != 0:
            raise ShellCommandError(
                "Command failed with return code "
                f"{process.returncode}: {shell_command.command_string}",
                process.returncode,
            )

    finally:
        if process is not None and process.poll() is None:
            # Kill any remaining process.
            process.kill()
            process.wait()

        if output_log_handle is not None:
            _write_command_output_footer(
                output_log_handle,
                returncode=None if process is None else process.returncode,
            )
            output_log_handle.close()


def _profile_directory(shell_command: ShellCommand, started_at: datetime) -> Optional[Path]:
    log_path = command_log_path(shell_command.working_directory)
    if log_path is None:
        return None

    operation = Path(str(shell_command.working_directory)).name
    name = shell_command.name or normalize_command(shell_command.command)[0]
    timestamp = started_at.strftime("%Y%m%dT%H%M%S%fZ")
    digest = hashlib.sha1(shell_command.command_string.encode("utf-8")).hexdigest()[:8]
    return (
        log_path.parent
        / "profiles"
        / (f"{_slug(operation)}-{_slug(str(name))}-{timestamp}-{digest}")
    )


def _finish_command_profile(
    profile: dict,
    resource_usage,
    elapsed_seconds: float,
) -> None:
    artifacts = profile.get("artifacts")
    if isinstance(artifacts, dict) and artifacts.get("gnu_time"):
        metrics = parse_gnu_time_metrics(Path(artifacts["gnu_time"]))
        if metrics:
            profile["resource_metrics"] = metrics
    if "resource_metrics" not in profile:
        metrics = _resource_usage_metrics(resource_usage, elapsed_seconds)
        if metrics:
            profile["resource_metrics"] = metrics
            profile["resource_source"] = "python_resource"


def _wait_for_process(process):
    """
    Wait for a process and return the resources that it used, or None if unknown.

    The usage is that of the process (and its own child processes) alone, so it does
    not include other commands that the worker runs at the same time.
    """
    try:
        _, status, usage = os.wait4(process.pid, 0)
    except ChildProcessError:
        process.wait()
        return None
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage


def _resource_usage_metrics(usage, elapsed_seconds: float) -> dict:
    if usage is None:
        return {}

    user_seconds = usage.ru_utime
    system_seconds = usage.ru_stime
    cpu_seconds = user_seconds + system_seconds
    metrics = {
        "user_seconds": user_seconds,
        "system_seconds": system_seconds,
        "elapsed_seconds": max(0.0, elapsed_seconds),
        "max_rss_kb": usage.ru_maxrss,
        "major_page_faults": usage.ru_majflt,
        "minor_page_faults": usage.ru_minflt,
        "file_system_inputs": usage.ru_inblock,
        "file_system_outputs": usage.ru_oublock,
        "voluntary_context_switches": usage.ru_nvcsw,
        "involuntary_context_switches": usage.ru_nivcsw,
    }
    if elapsed_seconds > 0:
        metrics["cpu_percent"] = cpu_seconds / elapsed_seconds * 100.0
    return metrics


def _forward_output(process, output_log_handle, command_logger, label=None):
    """
    Forward output from 'process' to the loggers.

    If both loggers are None, the output is still read from the process. This way, the process
    output pipe doesn't get full, which could block the process. A label starts each line
    sent to command_logger, so that the output of commands that run at the same time in one
    task can be told apart.
    """
    prefix = f"[{label}] " if label else ""

    # Read until either the buffer contains STREAM_LOG_MAX_LINES_PER_RECORD lines or
    # STREAM_LOG_FLUSH_INTERVAL_SECONDS seconds have passed.
    # Since process.stdout is blocking, read the output in a separate thread which
    # stores it in a Queue. In the main thread, use Queue.get, which does support
    # non-blocking reads with a timeout.
    def read_output(process, output_queue):
        try:
            for line in iter(process.stdout.readline, b""):
                output_queue.put(line)
        finally:
            # output_queue.shutdown() did not work: The queue still raised queue.Empty instead of
            # queue.ShutDown. Instead, putting "None" into the queue signals the end.
            output_queue.put(None)

    output_queue = queue.Queue()
    reader_thread = threading.Thread(target=read_output, args=(process, output_queue))
    reader_thread.start()

    buffer = []
    while True:
        try:
            raw_line = output_queue.get(timeout=STREAM_LOG_FLUSH_INTERVAL_SECONDS)
        except queue.Empty:  # Timeout reached, flush buffer.
            if buffer:
                _flush_stream_log(command_logger, buffer)
            continue
        if raw_line is None:  # End of output.
            break

        line = raw_line.decode(errors="replace")
        if output_log_handle is not None:
            output_log_handle.write(line)
        if command_logger is not None:
            text = line.rstrip("\r\n")
            buffer.extend(prefix + part for part in text.splitlines() or [text])
            if len(buffer) >= STREAM_LOG_MAX_LINES_PER_RECORD:
                _flush_stream_log(command_logger, buffer)

    if buffer:
        _flush_stream_log(command_logger, buffer)

    reader_thread.join(timeout=1)


def _write_command_output_header(
    handle,
    shell_command: ShellCommand,
    started_at: datetime,
    *,
    task_metadata: Mapping[str, object],
) -> None:
    """Append a readable command preamble to a durable output log."""
    handle.write(f"=== Rapthor command started {started_at.isoformat()} ===\n")
    if task_metadata.get("task_run_name"):
        handle.write(f"Task: {task_metadata['task_run_name']}\n")
    if task_metadata.get("task_run_id"):
        handle.write(f"Task run ID: {task_metadata['task_run_id']}\n")
    task_tags = task_metadata.get("task_tags")
    if isinstance(task_tags, (list, tuple, set)) and task_tags:
        handle.write(f"Tags: {', '.join(str(tag) for tag in task_tags)}\n")
    if shell_command.working_directory is not None:
        handle.write(f"Working directory: {shell_command.working_directory}\n")
    handle.write(f"Command: {shell_command.command_string}\n\n")


def _write_command_output_footer(handle, *, returncode: Optional[int]) -> None:
    """Append completion metadata to a durable output log."""
    handle.write("\n")
    handle.write(f"Exit status: {returncode if returncode is not None else 'unknown'}\n")
    handle.write(f"=== Rapthor command finished {datetime.now(timezone.utc).isoformat()} ===\n\n")


def _flush_stream_log(command_logger, buffered_lines: list[str]) -> None:
    message = "\n".join(buffered_lines).rstrip("\n")
    buffered_lines.clear()
    if message:
        command_logger.info(message)


@lru_cache
def _gnu_time_path() -> Optional[str]:
    """Return the path to the GNU `time` command if available, otherwise None."""
    command = shutil.which("time")
    try:
        result = subprocess.run(
            [command, "-v", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            return command
    except (OSError, TypeError):
        pass
    return None


def _parse_elapsed_seconds(value: str) -> float:
    parts = value.strip().split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    return float(value)


def _slug(value: str, max_length: int = 80) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not slug:
        return "command"
    return slug[:max_length].strip("-") or "command"


def _log_filename(value: object, max_length: int = 120) -> str:
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    if not filename:
        return "command"
    return filename[:max_length].rstrip("._-") or "command"
