"""Thread checks shared by the tasks that draw sky models with WSClean -draw-model."""

import os
from typing import Optional, Sequence

# WSClean 3.7 -draw-model with one thread draws nothing for a one-source model
# and hangs for larger models, so always use at least two threads
MIN_DRAW_MODEL_THREADS = 2


def draw_model_threads(num_threads: int) -> int:
    """Return the number of threads to give WSClean -draw-model: at least two."""
    return max(MIN_DRAW_MODEL_THREADS, int(num_threads))


def check_draw_model_threads(
    imsize: Sequence[int],
    num_terms: int,
    description: str,
    remedy: str,
) -> None:
    """Fail before running WSClean if it would draw the model with one thread.

    WSClean keeps one image of each spectral term for each thread, and caps the
    threads so that these images fit in half of the physical memory.

    Parameters
    ----------
    imsize : [int, int]
        Size of the image in pixels
    num_terms : int
        Number of spectral terms that are drawn
    description : str
        What is drawn, to start the error message
    remedy : str
        What the user can do instead, to end the error message
    """
    memory_bytes = physical_memory_bytes()
    if memory_bytes is None:
        return
    # WSClean rounds odd image sizes up to even
    width, height = (int(size) + int(size) % 2 for size in imsize)
    buffer_bytes = 4 * int(num_terms) * width * height
    if memory_bytes // 2 // buffer_bytes < MIN_DRAW_MODEL_THREADS:
        gb = 1024.0**3
        raise RuntimeError(
            f"{description} ({width} x {height} pixels, {num_terms} spectral term(s), "
            f"{buffer_bytes / gb:.1f} GB per thread) is too large for WSClean to draw with "
            f"more than one thread on a node with {memory_bytes / gb:.1f} GB of memory, "
            f"and WSClean cannot draw sky models with one thread. {remedy}"
        )


def physical_memory_bytes() -> Optional[int]:
    """Return the physical memory of this node as WSClean measures it."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
