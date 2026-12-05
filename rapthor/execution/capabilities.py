"""Preflight checks for the Prefect/Dask execution path."""

import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Set

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.resources import ResourceRequest, collect_resource_request_issues
from rapthor.execution.slurm import collect_slurm_config_issues


@dataclass(frozen=True)
class PreflightIssue:
    """A single execution preflight issue."""

    code: str
    message: str
    option: Optional[str] = None


class PreflightError(RuntimeError):
    """Raised when execution preflight checks fail."""

    def __init__(self, issues: Sequence[PreflightIssue]):
        self.issues = list(issues)
        joined = "; ".join(issue.message for issue in self.issues)
        super().__init__(f"Execution preflight failed: {joined}")


ToolResolver = Callable[[str], Optional[str]]
SchedulerChecker = Callable[[str], object]
CommandRunner = Callable[..., subprocess.CompletedProcess]

# Lines of DP3 output given when the channel step probe fails
DP3_PROBE_OUTPUT_LINES = 10
# Time in seconds after which the channel step probe is taken to have failed
DP3_PROBE_TIMEOUT_SECONDS = 300


def preflight_execution(
    execution_config: ExecutionConfig,
    requested_features: Optional[Iterable[str]] = None,
    supported_features: Optional[Iterable[str]] = None,
    required_tools: Optional[Iterable[str]] = None,
    resource_requests: Optional[Iterable[ResourceRequest]] = None,
    tool_resolver: ToolResolver = shutil.which,
    scheduler_checker: Optional[SchedulerChecker] = None,
) -> None:
    """Run execution preflight checks and raise if any fail."""
    issues = collect_preflight_issues(
        execution_config=execution_config,
        requested_features=requested_features,
        supported_features=supported_features,
        required_tools=required_tools,
        resource_requests=resource_requests,
        tool_resolver=tool_resolver,
        scheduler_checker=scheduler_checker,
    )
    if issues:
        raise PreflightError(issues)


def collect_preflight_issues(
    execution_config: ExecutionConfig,
    requested_features: Optional[Iterable[str]] = None,
    supported_features: Optional[Iterable[str]] = None,
    required_tools: Optional[Iterable[str]] = None,
    resource_requests: Optional[Iterable[ResourceRequest]] = None,
    tool_resolver: ToolResolver = shutil.which,
    scheduler_checker: Optional[SchedulerChecker] = None,
) -> List[PreflightIssue]:
    """Collect preflight issues without raising.

    This skeleton intentionally checks only runtime concerns that are useful
    before the operation flows exist. Feature names are caller-defined strings
    so later PRs can add strategy-derived feature checks without changing this
    API.
    """
    issues = []

    scheduler = execution_config.resolved_dask_scheduler()
    if execution_config.task_runner == "external_dask":
        if not scheduler:
            issues.append(
                PreflightIssue(
                    code="missing_dask_scheduler",
                    option="dask_scheduler",
                    message="external_dask requires a dask_scheduler value or DASK_SCHEDULER",
                )
            )
        elif scheduler_checker is not None:
            try:
                scheduler_checker(scheduler)
            except Exception as err:
                issues.append(
                    PreflightIssue(
                        code="dask_scheduler_unreachable",
                        option="dask_scheduler",
                        message=str(err) or f"could not connect to Dask scheduler {scheduler!r}",
                    )
                )

    if execution_config.use_container:
        issues.append(
            PreflightIssue(
                code="unsupported_container",
                option="use_container",
                message="container execution is not supported by the Prefect/Dask path yet",
            )
        )

    if supported_features is not None:
        unsupported_features = _as_set(requested_features) - _as_set(supported_features)
        for feature in sorted(unsupported_features):
            issues.append(
                PreflightIssue(
                    code="unsupported_feature",
                    message=f"feature {feature!r} is not supported by the Prefect/Dask path",
                )
            )

    for tool in required_tools or ():
        if tool_resolver(tool) is None:
            issues.append(
                PreflightIssue(
                    code="missing_tool",
                    message=f"required external tool {tool!r} was not found",
                )
            )

    for code, message in collect_resource_request_issues(resource_requests or (), execution_config):
        issues.append(PreflightIssue(code=code, message=message, option="resources"))

    for code, message in collect_slurm_config_issues(execution_config):
        issues.append(PreflightIssue(code=code, message=message, option="slurm"))

    return issues


def _as_set(values: Optional[Iterable[str]]) -> Set[str]:
    return set(values or ())


def build_dp3_channel_step_probe_command(msin: str) -> list[str]:
    """
    Build a DP3 command that checks that DP3 can thin channels.

    DP3 only warns about parset keys it does not know, so a DP3 without the
    channel step would solve all channels. With checkparset=1 it stops instead
    when a key is unused, here the channel steps of the reader and of the
    filter step that thin the data without and with frequency averaging.
    """
    return [
        "DP3",
        "checkparset=1",
        f"msin={msin}",
        "msin.ntimes=1",
        "msin.chanstep=2",
        "steps=[thin]",
        "thin.type=filter",
        "thin.chanstep=1",
        "msout=",
    ]


def check_dp3_channel_step(
    msin: str, option: str, runner: CommandRunner = subprocess.run
) -> Optional[PreflightIssue]:
    """Return an issue if the DP3 on the PATH cannot thin the channels as option requests."""
    reason = probe_dp3_channel_step(msin, runner=runner)
    if reason is None:
        return None
    return PreflightIssue(
        code="dp3_missing_channel_step",
        option=option,
        message=(
            f"{option} > 1 needs a DP3 with msin.chanstep and the chanstep of the filter "
            f"step (see the installation notes). {reason}"
        ),
    )


def probe_dp3_channel_step(msin: str, runner: CommandRunner = subprocess.run) -> Optional[str]:
    """
    Return None if DP3 can thin channels, or else why it cannot.

    The probe reads one time slot of msin, so it takes about a second.
    """
    try:
        result = runner(
            build_dp3_channel_step_probe_command(msin),
            capture_output=True,
            text=True,
            check=False,
            timeout=DP3_PROBE_TIMEOUT_SECONDS,
        )
    except OSError as err:
        return f"DP3 could not be run: {err}"
    except subprocess.TimeoutExpired:
        return (
            "DP3 did not finish the check for the channel step options in "
            f"{DP3_PROBE_TIMEOUT_SECONDS} s"
        )
    if result.returncode == 0:
        return None
    output = (result.stdout or "") + (result.stderr or "")
    tail = "\n".join(output.strip().splitlines()[-DP3_PROBE_OUTPUT_LINES:])
    return (
        "DP3 failed the check for the channel step options (msin.chanstep and the "
        f"chanstep of the filter step):\n{tail}"
    )
