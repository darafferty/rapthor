"""NUMA nodes of the machine that runs a task, and binding commands to them.

On a machine with several NUMA nodes (usually one per socket), memory is
quickest to reach from the CPUs of its own node. Linux places memory on the
node of the thread that first writes it, so a process kept on the CPUs of one
node mostly uses that node's memory, and only uses the memory of other nodes
once its own is full.
"""

import glob
import os
import re
from contextlib import contextmanager
from typing import Iterator, Optional

NODE_DIRECTORY = "/sys/devices/system/node"


def numa_node_cpus(node_directory: str = NODE_DIRECTORY) -> dict[int, frozenset[int]]:
    """Return the CPUs of each NUMA node that this process may use, by node number.

    Nodes without such CPUs are left out, for example where Slurm gives the job
    only part of the machine. The result is empty where the nodes cannot be read
    or CPU affinity is not supported, as on macOS.
    """
    if not hasattr(os, "sched_getaffinity"):
        return {}
    allowed = os.sched_getaffinity(0)
    nodes = {}
    for path in glob.glob(os.path.join(node_directory, "node*", "cpulist")):
        match = re.fullmatch(r"node(\d+)", os.path.basename(os.path.dirname(path)))
        if match is None:
            continue
        with open(path, encoding="utf-8") as handle:
            cpus = parse_cpu_list(handle.read()) & allowed
        if cpus:
            nodes[int(match.group(1))] = frozenset(cpus)
    return dict(sorted(nodes.items()))


def parse_cpu_list(text: str) -> set[int]:
    """Return the CPUs of a Linux CPU list, such as ``0-47,96-143``."""
    cpus = set()
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def format_cpu_list(cpus) -> str:
    """Return the Linux CPU list of a set of CPUs, such as ``0-47,96-143``."""
    ranges = []
    for cpu in sorted(cpus):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(first) if first == last else f"{first}-{last}" for first, last in ranges)


def spread_over_numa_nodes(
    count: int, max_threads: int, nodes: dict[int, frozenset[int]]
) -> list[tuple[Optional[int], int]]:
    """Return the NUMA node and the number of threads of each of ``count`` commands
    that run at the same time.

    Command i runs on node i modulo the number of nodes, with an equal share of
    ``max_threads``, but no more threads than its node has CPUs for the commands
    that share it. With fewer than two nodes or commands, the commands are not
    bound (node None) and get an equal share of ``max_threads``.
    """
    share = max(1, max_threads // count)
    numbers = list(nodes)
    if count < 2 or len(numbers) < 2:
        return [(None, share)] * count
    sharing = [len(range(index, count, len(numbers))) for index in range(len(numbers))]
    spread = []
    for command in range(count):
        index = command % len(numbers)
        number = numbers[index]
        spread.append((number, max(1, min(share, len(nodes[number]) // sharing[index]))))
    return spread


@contextmanager
def bound_thread(cpus: Optional[frozenset[int]]) -> Iterator[None]:
    """Keep the calling thread on ``cpus`` (all CPUs allowed if None) until exit.

    A process started meanwhile by this thread inherits the CPUs; other threads
    are not affected, as Linux sets the CPUs of each thread separately.
    """
    if not cpus:
        yield
        return
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)
