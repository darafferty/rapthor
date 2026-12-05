"""Shared scientific metadata for supported calibration solve types."""

import math
from dataclasses import dataclass

# DP3 applycal sub-steps that a DDECal solve applies to the model it predicts
# itself. Direction-independent corrections (fastphase, slowgain, fulljones)
# are applied to the data by the stand-alone applycal step before the solves,
# so only the flux-scale normalization belongs here: it maps the sky model from
# the normalized flux scale onto the scale of the observed data.
DDECAL_MODEL_APPLYCAL_STEPS = ("normalization",)


@dataclass(frozen=True)
class CalibrationSolveMetadata:
    """Scientific and configuration metadata for one strategy solve type."""

    solution_interval_family: str
    dp3_mode: str
    timestep_key: str
    frequency_step_key: str
    target_timestep_key: str


CALIBRATION_SOLVE_METADATA = {
    "fast_phase": CalibrationSolveMetadata(
        solution_interval_family="fast",
        dp3_mode="scalarphase",
        timestep_key="solint_fast_timestep",
        frequency_step_key="solint_fast_freqstep",
        target_timestep_key="fast_timestep_sec",
    ),
    "medium_phase": CalibrationSolveMetadata(
        solution_interval_family="medium",
        dp3_mode="scalarphase",
        timestep_key="solint_medium_timestep",
        frequency_step_key="solint_medium_freqstep",
        target_timestep_key="medium_timestep_sec",
    ),
    "slow_gains": CalibrationSolveMetadata(
        solution_interval_family="slow",
        dp3_mode="diagonal",
        timestep_key="solint_slow_timestep",
        frequency_step_key="solint_slow_freqstep",
        target_timestep_key="slow_timestep_sec",
    ),
    "full_jones": CalibrationSolveMetadata(
        solution_interval_family="fulljones",
        dp3_mode="fulljones",
        timestep_key="solint_fulljones_timestep",
        frequency_step_key="solint_fulljones_freqstep",
        target_timestep_key="fulljones_timestep_sec",
    ),
}


def wsclean_predict_beam_interval(value) -> float:
    """Return the interval in seconds at which WSClean updates the beam of the model.

    WSClean updates the beam at every time sample for an interval of 0.

    Raises
    ------
    ValueError
        If the interval is negative, NaN or infinite
    """
    interval = float(value)
    if not math.isfinite(interval) or interval < 0:
        raise ValueError(
            f"The wsclean_predict_beam_interval parameter is {value}; it must be a finite "
            "number of seconds >= 0"
        )
    return interval
