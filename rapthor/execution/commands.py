"""Command construction helpers shared by Prefect tasks."""

import shlex
from typing import Optional, Sequence, Union

CommandInput = Union[str, Sequence[object]]


def bool_token(value: bool) -> str:
    """Return the capitalized boolean spelling used by Rapthor command builders."""
    return "True" if value else "False"


def comma_join(values: Sequence[object]) -> str:
    """Return values as one comma-separated command token."""
    return ",".join(str(value) for value in values)


def bracketed_list_token(values: Sequence[object]) -> str:
    """Return values as a bracketed comma-separated command token."""
    return f"[{comma_join(values)}]"


def append_prefixed_value(command: list[str], prefix: str, value: object) -> None:
    """Append one combined command token when the optional value is present."""
    if value is not None:
        command.append(f"{prefix}{value}")


def append_option_value(command: list[str], option: str, value: object) -> None:
    """Append a command option and value as separate tokens."""
    command.extend([option, str(value)])


def append_flag(command: list[str], option: str, enabled: bool) -> None:
    """Append a flag token when its boolean setting is enabled."""
    if enabled:
        command.append(option)


def append_option_values(command: list[str], options: Sequence[tuple[str, object]]) -> None:
    """Append option/value pairs, expanding list values into repeated value tokens."""
    for option, value in options:
        if value is None:
            continue
        if isinstance(value, list):
            command.append(option)
            command.extend(str(item) for item in value)
        else:
            append_option_value(command, option, value)


def append_key_value(command: list[str], key: str, value: object) -> None:
    """Append a `key=value` token, using DP3-style bool and list values."""
    if value is None:
        return
    if isinstance(value, bool):
        value = bool_token(value)
    elif isinstance(value, list):
        if any(item is None for item in value):
            return
        value = bracketed_list_token(value)
    command.append(f"{key}={value}")


def parse_steps(steps: object) -> list[str]:
    """Parse a DP3 steps token into individual step names."""
    return [step.strip() for step in str(steps).strip("[]").split(",") if step.strip()]


def dp3_channel_step_options(
    steps: str,
    *,
    average_freqstep: int,
    channel_step: int,
    first_channel: int,
    channel_count: int = 0,
) -> tuple[str, list[tuple[str, object]]]:
    """
    Return the DP3 steps and options that keep one of every channel_step channels,
    or a range of channel_count channels from first_channel on.

    Thinning follows any frequency averaging, as averaged thinned channels would
    span channel_step times the bandwidth that the averaging allows. With
    frequency averaging, a filter step after the averager keeps the channels;
    otherwise the reader reads only those channels. With a channel step of 1,
    the steps are returned unchanged and no options are needed.

    A range of averaged channels is the average of the same range of input
    channels, so the reader reads that range before the averaging.
    """
    if channel_count:
        if channel_step > 1:
            raise ValueError("A range of channels cannot be thinned")
        return steps, [
            ("msin.startchan", first_channel * average_freqstep),
            ("msin.nchan", channel_count * average_freqstep),
        ]
    if channel_step == 1:
        return steps, []
    step_names = parse_steps(steps)
    if "avg" in step_names and average_freqstep > 1:
        step_names.insert(step_names.index("avg") + 1, "thin")
        return bracketed_list_token(step_names), [
            ("thin.type", "filter"),
            ("thin.startchan", first_channel),
            ("thin.chanstep", channel_step),
        ]
    return steps, [("msin.startchan", first_channel), ("msin.chanstep", channel_step)]


def thinned_bda_frequencybase(frequencybase: object, channel_step: int) -> Optional[float]:
    """
    Return the BDA frequency base for one of every channel_step channels.

    BDA averages a number of channels set by the frequency base, not a bandwidth.
    Thinned channels are channel_step apart, so dividing the base by the step
    averages them over about the same bandwidth as adjacent channels.
    """
    if frequencybase is None:
        return None
    return float(frequencybase) / channel_step


def build_fpack_command(image: str, output: str, *, lossless: bool = False) -> list[str]:
    """
    Build the `fpack` command that compresses one FITS image into ``output``.

    By default, fpack quantises floating-point pixels to a fraction of the image
    noise. ``lossless`` keeps every pixel value exactly instead (``-g -q 0``: GZIP
    without quantisation), which suits model images that are mostly zeros.
    """
    options = ["-g", "-q", "0"] if lossless else []
    return ["fpack", *options, "-O", output, image]


def python_module_command(module: str, *args: object) -> list[str]:
    """Build a command that runs an importable Python module."""
    return ["python3", "-m", module, *(str(arg) for arg in args)]


def normalize_command(command: CommandInput) -> list[str]:
    """Return command tokens suitable for golden parity comparisons."""
    if isinstance(command, str):
        return shlex.split(command)
    return [str(token) for token in command]


def command_to_string(command: CommandInput) -> str:
    """Return a shell-safe string representation of command tokens."""
    return shlex.join(normalize_command(command))
