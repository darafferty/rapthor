import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SMOKE_SCRIPT = r"""
import json
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from dask.distributed import Client, LocalCluster
from prefect import flow, task
from prefect.settings import PREFECT_API_URL
from prefect.testing.utilities import prefect_test_harness

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.runtime_bootstrap import bootstrapped_runtime
from rapthor.execution.task_runner import run_flow_with_task_runner

for logger_name in ("prefect", "httpcore", "httpx", "websockets"):
    logging.getLogger(logger_name).setLevel(logging.WARNING)


@task
def add_one(value):
    return value + 1


@flow(name="runtime-bootstrap-smoke")
def runtime_smoke_flow(execution_config=None):
    return {
        "computed": add_one(1),
        "prefect_api_url": os.environ.get("PREFECT_API_URL"),
        "prefect_home": os.environ.get("PREFECT_HOME"),
        "analytics": os.environ.get("PREFECT_SERVER_ANALYTICS_ENABLED"),
    }


def run_smoke(scenario, prefect_home):
    use_prefect = scenario.startswith("prefect")
    use_external_dask = "external-dask" in scenario

    with ExitStack() as stack:
        if use_prefect:
            stack.enter_context(prefect_test_harness(server_startup_timeout=None))
            prefect_api_url = PREFECT_API_URL.value()
        else:
            prefect_api_url = None

        if use_external_dask:
            cluster = LocalCluster(
                n_workers=1,
                threads_per_worker=1,
                processes=False,
                dashboard_address=None,
            )
            client = Client(cluster)
            client.wait_for_workers(1, timeout="60s")
            stack.callback(client.close)
            stack.callback(cluster.close)
            task_runner = "external_dask"
            dask_scheduler = cluster.scheduler_address
        else:
            task_runner = "local_dask"
            dask_scheduler = None

        config = ExecutionConfig(
            task_runner=task_runner,
            prefect_api_mode="auto",
            prefect_api_url=prefect_api_url,
            dask_scheduler=dask_scheduler,
            dask_dashboard_address=None,
            local_dask_workers=1,
            cpus_per_task=1,
        )

        with bootstrapped_runtime(config) as plan:
            flow_result = run_flow_with_task_runner(
                runtime_smoke_flow,
                execution_config=plan.execution_config,
            )
            return {
                "scenario": scenario,
                "input_prefect_api_url": prefect_api_url,
                "input_dask_scheduler": dask_scheduler,
                "plan_prefect_api_url": plan.prefect_api_url,
                "plan_dask_scheduler": plan.dask_scheduler,
                "effective_task_runner": plan.execution_config.task_runner,
                "effective_dask_scheduler": plan.execution_config.dask_scheduler,
                "dask_worker_count": plan.dask_worker_count,
                "flow_result": flow_result,
                "outer_prefect_home": prefect_home,
            }


if __name__ == "__main__":
    result = run_smoke(sys.argv[1], Path(sys.argv[2]).as_posix())
    print("RESULT " + json.dumps(result, sort_keys=True))
"""

PREFECT_HOME_RESOLUTION_SCRIPT = r"""
import json
import os
import sys
from pathlib import Path

import rapthor.cli

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.runtime_bootstrap import bootstrapped_runtime

prefect_imported_before_bootstrap = "prefect" in sys.modules
with bootstrapped_runtime(
    ExecutionConfig(prefect_api_mode="ephemeral", task_runner="sync")
):
    from prefect.settings import PREFECT_API_URL, PREFECT_HOME

    resolved_home = Path(PREFECT_HOME.value())
    environment_home = Path(os.environ["PREFECT_HOME"])
    result = {
        "prefect_imported_before_bootstrap": prefect_imported_before_bootstrap,
        "resolved_api_url": PREFECT_API_URL.value(),
        "resolved_home": resolved_home.as_posix(),
        "environment_home": environment_home.as_posix(),
        "outer_home": sys.argv[1],
    }

print("RESULT " + json.dumps(result, sort_keys=True))
"""


PREFECT_EVENTS_SCRIPT = r"""
import json
import sys

import rapthor.cli

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.runtime_bootstrap import bootstrapped_runtime
from rapthor.execution.task_runner import run_flow_with_task_runner


def run_events_flow():
    prefect_imported_before_bootstrap = "prefect" in sys.modules
    with bootstrapped_runtime(
        ExecutionConfig(
            prefect_api_mode="ephemeral",
            task_runner="local_dask",
            dask_dashboard_address=None,
            local_dask_workers=1,
            cpus_per_task=1,
        )
    ) as plan:
        from prefect import flow, task

        @task
        def add_one(value):
            return value + 1

        @flow(name="runtime-bootstrap-events")
        def events_flow(execution_config=None):
            return add_one.submit(1).result()

        computed = run_flow_with_task_runner(
            events_flow,
            execution_config=plan.execution_config,
        )
    return {
        "computed": computed,
        "prefect_imported_before_bootstrap": prefect_imported_before_bootstrap,
    }


if __name__ == "__main__":
    print("RESULT " + json.dumps(run_events_flow(), sort_keys=True))
"""


@pytest.mark.prefect
@pytest.mark.serial
@pytest.mark.parametrize(
    "scenario",
    [
        "no-prefect-no-dask",
        "prefect-no-dask",
        "no-prefect-external-dask",
        "prefect-external-dask",
    ],
)
def test_runtime_bootstrap_process_matrix(tmp_path, scenario):
    pytest.importorskip("dask.distributed")
    pytest.importorskip("prefect")
    pytest.importorskip("prefect_dask")

    script = tmp_path / "runtime_bootstrap_smoke.py"
    script.write_text(SMOKE_SCRIPT)
    prefect_home = tmp_path / "prefect-home"
    prefect_home.mkdir()
    env = _isolated_runtime_environment(prefect_home)

    completed = subprocess.run(
        [sys.executable, script.as_posix(), scenario, prefect_home.as_posix()],
        cwd=Path(__file__).parents[2],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = _extract_smoke_result(completed.stdout)

    assert result["flow_result"]["computed"] == 2
    assert result["flow_result"]["analytics"] == "false"
    assert result["dask_worker_count"] == 1

    if scenario.startswith("prefect-"):
        assert result["plan_prefect_api_url"] == result["input_prefect_api_url"]
        assert result["flow_result"]["prefect_api_url"] == result["input_prefect_api_url"]
    else:
        assert result["plan_prefect_api_url"] is None
        assert result["flow_result"]["prefect_api_url"] is None
        assert result["flow_result"]["prefect_home"] != result["outer_prefect_home"]

    if scenario.endswith("-external-dask"):
        assert result["effective_task_runner"] == "external_dask"
        assert result["plan_dask_scheduler"] == result["input_dask_scheduler"]
        assert result["effective_dask_scheduler"] == result["input_dask_scheduler"]
    else:
        assert result["effective_task_runner"] == "local_dask"
        assert result["input_dask_scheduler"] is None
        assert result["plan_dask_scheduler"].startswith("tcp://")
        assert result["effective_dask_scheduler"] == result["plan_dask_scheduler"]


def test_ephemeral_prefect_resolves_isolated_home_before_import(tmp_path):
    pytest.importorskip("prefect")

    script = tmp_path / "prefect_home_resolution.py"
    script.write_text(PREFECT_HOME_RESOLUTION_SCRIPT)
    prefect_home = tmp_path / "outer-prefect-home"
    prefect_home.mkdir()

    completed = subprocess.run(
        [sys.executable, script.as_posix(), prefect_home.as_posix()],
        cwd=Path(__file__).parents[2],
        env=_isolated_runtime_environment(prefect_home),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = _extract_smoke_result(completed.stdout)

    assert result["prefect_imported_before_bootstrap"] is False
    assert result["resolved_home"] == result["environment_home"]
    assert result["resolved_home"] != result["outer_home"]


@pytest.mark.parametrize("profile_location", ["prefect_home", "profiles_path"])
def test_ephemeral_prefect_ignores_saved_profile_api_url(tmp_path, profile_location):
    pytest.importorskip("prefect")

    script = tmp_path / "prefect_home_resolution.py"
    script.write_text(PREFECT_HOME_RESOLUTION_SCRIPT)
    prefect_home = tmp_path / "outer-prefect-home"
    prefect_home.mkdir()
    env = _isolated_runtime_environment(prefect_home)
    if profile_location == "prefect_home":
        profiles_path = prefect_home / "profiles.toml"
    else:
        profiles_path = tmp_path / "site-profiles.toml"
        env["PREFECT_PROFILES_PATH"] = profiles_path.as_posix()
    profile_api_url = "http://site-prefect.invalid:4200/api"
    profiles_path.write_text(
        f'active = "site"\n\n[profiles.site]\nPREFECT_API_URL = "{profile_api_url}"\n'
    )

    # Check that Prefect uses the saved profile outside Rapthor's bootstrap
    outside = subprocess.run(
        [
            sys.executable,
            "-c",
            "from prefect.settings import PREFECT_API_URL; print(PREFECT_API_URL.value())",
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
        check=False,
    )
    assert outside.returncode == 0, outside.stdout + outside.stderr
    assert outside.stdout.strip().splitlines()[-1] == profile_api_url

    completed = subprocess.run(
        [sys.executable, script.as_posix(), prefect_home.as_posix()],
        cwd=Path(__file__).parents[2],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = _extract_smoke_result(completed.stdout)

    assert result["prefect_imported_before_bootstrap"] is False
    assert result["resolved_api_url"] is None


@pytest.mark.prefect
@pytest.mark.serial
def test_ephemeral_prefect_events_worker_starts_when_imported_after_bootstrap(tmp_path):
    pytest.importorskip("dask.distributed")
    pytest.importorskip("prefect")
    pytest.importorskip("prefect_dask")

    script = tmp_path / "prefect_events.py"
    script.write_text(PREFECT_EVENTS_SCRIPT)
    prefect_home = tmp_path / "outer-prefect-home"
    prefect_home.mkdir()

    completed = subprocess.run(
        [sys.executable, script.as_posix()],
        cwd=Path(__file__).parents[2],
        env=_isolated_runtime_environment(prefect_home),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
        check=False,
    )

    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    result = _extract_smoke_result(completed.stdout)

    assert result["prefect_imported_before_bootstrap"] is False
    assert result["computed"] == 2
    # Prefect's events worker fails at startup if PREFECT_API_URL is set but empty
    assert "Service 'EventsWorker' failed" not in output
    assert "Error emitting event" not in output


def _isolated_runtime_environment(prefect_home):
    env = os.environ.copy()
    env.pop("PREFECT_API_URL", None)
    env.pop("PREFECT_PROFILES_PATH", None)
    env.pop("DASK_SCHEDULER", None)
    env["PREFECT_HOME"] = prefect_home.as_posix()
    env["PREFECT_LOGGING_LEVEL"] = "WARNING"
    env["PREFECT_LOGGING_TO_API_ENABLED"] = "false"
    env["PREFECT_SERVER_ANALYTICS_ENABLED"] = "false"
    return env


def _extract_smoke_result(stdout):
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line.removeprefix("RESULT "))
    raise AssertionError(f"smoke process did not print a RESULT line:\n{stdout}")
