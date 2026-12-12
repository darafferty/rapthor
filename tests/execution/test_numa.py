import os
import threading

import pytest

from rapthor.execution import numa
from rapthor.execution.numa import (
    bound_thread,
    format_cpu_list,
    numa_node_cpus,
    parse_cpu_list,
    spread_over_numa_nodes,
)

needs_cpu_affinity = pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="CPU affinity is not supported here"
)

# Two sockets of 48 cores with two threads each, as listed by lscpu
TWO_SOCKETS = {
    0: frozenset(parse_cpu_list("0-47,96-143")),
    1: frozenset(parse_cpu_list("48-95,144-191")),
}


@pytest.mark.parametrize(
    "text, cpus",
    [
        ("0-47,96-143\n", set(range(48)) | set(range(96, 144))),
        ("0", {0}),
        ("0,2,4-5", {0, 2, 4, 5}),
        ("\n", set()),
    ],
)
def test_cpu_lists_are_parsed_and_formatted(text, cpus):
    assert parse_cpu_list(text) == cpus
    assert format_cpu_list(cpus) == text.strip()


def _write_nodes(directory, cpu_lists):
    for name, cpu_list in cpu_lists.items():
        (directory / name).mkdir()
        (directory / name / "cpulist").write_text(cpu_list + "\n")


def test_numa_nodes_are_read_in_order_with_the_cpus_the_job_may_use(tmp_path, monkeypatch):
    """A job given part of a machine, as by Slurm, uses only the NUMA nodes of that part."""
    _write_nodes(tmp_path, {"node0": "0-3,8-11", "node1": "4-7,12-15", "node10": "16-19"})
    (tmp_path / "possible").write_text("0-1\n")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 3, 10, 11, 16}, raising=False)

    assert numa_node_cpus(str(tmp_path)) == {0: frozenset({2, 3, 10, 11}), 10: frozenset({16})}


def test_numa_nodes_are_unknown_without_cpu_affinity(tmp_path, monkeypatch):
    """Where CPU affinity is not supported, as on macOS, nothing is bound."""
    _write_nodes(tmp_path, {"node0": "0-3", "node1": "4-7"})
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)

    assert numa_node_cpus(str(tmp_path)) == {}


def test_numa_nodes_are_unknown_without_the_node_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)

    assert numa_node_cpus(str(tmp_path / "missing")) == {}


@pytest.mark.parametrize(
    "count, max_threads, nodes, expected",
    [
        pytest.param(2, 192, TWO_SOCKETS, [(0, 96), (1, 96)], id="one-solve-per-socket"),
        pytest.param(
            4, 192, TWO_SOCKETS, [(0, 48), (1, 48), (0, 48), (1, 48)], id="two-per-socket"
        ),
        # The socket with two solves gives each half of its CPUs
        pytest.param(3, 192, TWO_SOCKETS, [(0, 48), (1, 64), (0, 48)], id="uneven"),
        pytest.param(2, 64, TWO_SOCKETS, [(0, 32), (1, 32)], id="fewer-threads"),
        pytest.param(2, 192, {0: TWO_SOCKETS[0]}, [(None, 96)] * 2, id="one-numa-node"),
        pytest.param(2, 192, {}, [(None, 96)] * 2, id="unknown"),
        pytest.param(1, 192, TWO_SOCKETS, [(None, 192)], id="one-solve"),
        pytest.param(3, 2, {0: frozenset({0}), 1: frozenset({1})}, [(0, 1), (1, 1), (0, 1)]),
    ],
)
def test_solves_are_spread_over_the_numa_nodes(count, max_threads, nodes, expected):
    assert spread_over_numa_nodes(count, max_threads, nodes) == expected


@needs_cpu_affinity
def test_bound_thread_binds_only_the_calling_thread_until_exit():
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed)
    seen = {}
    bound, checked = threading.Event(), threading.Event()

    def other_thread():
        bound.wait(10)
        seen["other"] = os.sched_getaffinity(0)
        checked.set()

    # Started before the binding, as a thread inherits the CPUs of its starter
    thread = threading.Thread(target=other_thread)
    thread.start()
    with bound_thread(frozenset({cpu})):
        seen["inside"] = os.sched_getaffinity(0)
        bound.set()
        checked.wait(10)
    thread.join()

    assert seen["inside"] == {cpu}
    assert seen["other"] == allowed
    assert os.sched_getaffinity(0) == allowed


def test_bound_thread_does_nothing_without_cpus(monkeypatch):
    monkeypatch.setattr(
        numa.os, "sched_setaffinity", lambda *args: pytest.fail("bound"), raising=False
    )

    with bound_thread(None):
        pass
