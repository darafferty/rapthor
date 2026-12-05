"""Command-line adapter for merging the solutions of calibration channel sets."""

import os
import shutil
import tempfile
from argparse import ArgumentParser, Namespace
from typing import Optional, Sequence

from rapthor.execution.calibrate.channel_sets import merge_channel_set_h5parms
from rapthor.execution.calibrate.solves import (
    shift_solution_frequencies,
    thinned_solution_frequency_offset,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> Namespace:
    """Parse command-line arguments for merging channel-set h5parms."""
    parser = ArgumentParser(
        description=(
            "Merge the h5parms that the channel sets of one DP3 solve wrote into one "
            "h5parm with the solutions of the whole band. The h5parms that Rapthor keeps "
            "are already at the frequencies of all channels; give --channel-spacing for "
            "h5parms as DP3 wrote them."
        )
    )
    parser.add_argument("output", help="Name of the merged h5parm")
    parser.add_argument(
        "inputs", nargs="+", help="Names of the h5parms of all the channel sets, in set order"
    )
    parser.add_argument(
        "--channel-spacing",
        type=float,
        help=(
            "Spacing in Hz of the channels that were split into sets (after any "
            "averaging). The solution frequencies of copies of the inputs are first "
            "moved to the centres of the solution intervals of all channels"
        ),
    )
    parser.add_argument("--solset", help="Name of the solset (default: sol000)", default="sol000")
    return parser.parse_args(argv)


def run(argv: Optional[Sequence[str]] = None) -> None:
    """Run the channel-set merge CLI adapter."""
    args = parse_args(argv)
    channel_sets = len(args.inputs)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(args.output))) as tmp:
        inputs = args.inputs
        if args.channel_spacing is not None:
            inputs = []
            for set_index, path in enumerate(args.inputs):
                copy = os.path.join(tmp, f"set{set_index}_{os.path.basename(path)}")
                shutil.copyfile(path, copy)
                set_chunk = {
                    "channel_step": channel_sets,
                    "first_channel": set_index,
                    "channel_spacing": args.channel_spacing,
                }
                shift_solution_frequencies(copy, thinned_solution_frequency_offset(set_chunk))
                inputs.append(copy)
        merge_channel_set_h5parms(
            inputs, args.output, channel_sets=channel_sets, solset=args.solset
        )


if __name__ == "__main__":
    run()
