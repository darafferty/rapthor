import logging

import pytest

from tests.conftest import prepare_run_from_parset


def _write_parset(tmp_path, sections):
    input_ms = tmp_path / "input.ms"
    input_ms.mkdir()

    merged_sections = {
        "global": {
            "input_ms": input_ms,
            "dir_working": tmp_path / "work",
        }
    }
    for section, options in sections.items():
        merged_sections.setdefault(section, {}).update(options)

    parset_path = tmp_path / "input.parset"
    lines = []
    for section, options in merged_sections.items():
        lines.append(f"[{section}]")
        for option, value in options.items():
            lines.append(f"{option} = {value}")
        lines.append("")
    parset_path.write_text("\n".join(lines), encoding="utf-8")
    return parset_path


def _prepare_run_from_parset(tmp_path, sections):
    return prepare_run_from_parset(_write_parset(tmp_path, sections), use_log_file=False)


def _section_value(parset, section, option):
    if section == "global":
        return parset[option]
    return parset[f"{section}_specific"][option]


@pytest.mark.parametrize(
    ("section", "option", "value", "expected"),
    [
        pytest.param(
            "global",
            "separation_tolerance_arcsec",
            "0.2",
            0.2,
            id="pointing-separation-tolerance",
        ),
        pytest.param(
            "global",
            "download_initial_skymodel_radius",
            "3.5",
            3.5,
            id="download-radius",
        ),
        pytest.param(
            "global",
            "download_initial_skymodel_server",
            "LOTSS",
            "LOTSS",
            id="download-server",
        ),
        pytest.param(
            "global",
            "download_overwrite_skymodel",
            "True",
            True,
            id="download-overwrite",
        ),
        pytest.param(
            "global",
            "input_fulljones_h5parm",
            "/data/fulljones.h5",
            "/data/fulljones.h5",
            id="input-fulljones-h5parm",
        ),
        pytest.param(
            "global",
            "input_normalization_h5parm",
            "/data/normalization.h5",
            "/data/normalization.h5",
            id="input-normalization-h5parm",
        ),
        pytest.param(
            "calibration",
            "use_included_skymodels",
            "True",
            True,
            id="included-skymodels",
        ),
        pytest.param(
            "calibration",
            "fulljones_smoothnessconstraint",
            "1.5",
            1.5,
            id="fulljones-smoothness",
        ),
    ],
)
def test_less_common_global_and_calibration_options_are_parsed(
    tmp_path, section, option, value, expected
):
    parset = _prepare_run_from_parset(tmp_path, {section: {option: value}})

    assert _section_value(parset, section, option) == expected


def test_wsclean_predict_beam_interval_below_the_integration_time_is_accepted(tmp_path):
    parset = _prepare_run_from_parset(
        tmp_path, {"calibration": {"wsclean_predict_beam_interval": "0.5"}}
    )

    assert parset["calibration_specific"]["wsclean_predict_beam_interval"] == 0.5


@pytest.mark.parametrize("value", ["0", "-1.0", "nan", "inf"])
def test_invalid_wsclean_predict_beam_interval_is_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="wsclean_predict_beam_interval"):
        _prepare_run_from_parset(
            tmp_path, {"calibration": {"wsclean_predict_beam_interval": value}}
        )


def test_custom_imaging_grid_options_are_parsed(tmp_path):
    parset = _prepare_run_from_parset(
        tmp_path,
        {
            "imaging": {
                "mem_gb": "64.0",
                "grid_center_ra": "14h41m01.884",
                "grid_center_dec": "+35d30m31.52",
                "grid_nsectors_ra": "3",
                "skip_corner_sectors": "True",
            }
        },
    )

    imaging = parset["imaging_specific"]
    assert imaging["mem_gb"] == 64.0
    assert imaging["grid_center_ra"] == pytest.approx(220.25785)
    assert imaging["grid_center_dec"] == pytest.approx(35.50875555555555)
    assert imaging["grid_nsectors_ra"] == 3
    assert imaging["skip_corner_sectors"] is True


def test_custom_sector_geometry_options_are_parsed(tmp_path):
    parset = _prepare_run_from_parset(
        tmp_path,
        {
            "imaging": {
                "sector_center_ra_list": "[14h41m01.884, 14h13m23.234]",
                "sector_center_dec_list": "[+35d30m31.52, +37d21m56.86]",
                "sector_width_ra_deg_list": "[0.532, 0.127]",
                "sector_width_dec_deg_list": "[0.533, 0.128]",
            }
        },
    )

    imaging = parset["imaging_specific"]
    assert imaging["sector_center_ra_list"] == pytest.approx([220.25785, 213.3468083333333])
    assert imaging["sector_center_dec_list"] == pytest.approx(
        [35.50875555555555, 37.36579444444445]
    )
    assert imaging["sector_width_ra_deg_list"] == [0.532, 0.127]
    assert imaging["sector_width_dec_deg_list"] == [0.533, 0.128]


def test_mismatched_time_frequency_smearing_options_warn(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="rapthor:parset"):
        parset = _prepare_run_from_parset(
            tmp_path,
            {
                "calibration": {"correct_time_frequency_smearing": "True"},
                "imaging": {"correct_time_frequency_smearing": "False"},
            },
        )

    assert parset["calibration_specific"]["correct_time_frequency_smearing"] is True
    assert parset["imaging_specific"]["correct_time_frequency_smearing"] is False
    assert "Correction for time and frequency smearing is enabled" in caplog.text


def test_disabled_direction_dependent_intervals_keep_the_solver(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="rapthor:parset"):
        parset = _prepare_run_from_parset(
            tmp_path,
            {
                "calibration": {
                    "dd_interval_factor": "3",
                    "solveralgorithm": "hybrid",
                    "fast_datause": "full",
                    "medium_datause": "full",
                    "slow_datause": "full",
                }
            },
        )

    calibration = parset["calibration_specific"]
    assert calibration["dd_interval_factor"] == 1
    assert calibration["solveralgorithm"] == "hybrid"
    assert "Switching off direction-dependent intervals" in caplog.text


@pytest.mark.parametrize(
    "predict_option",
    [
        pytest.param("use_image_based_predict", id="dp3-image"),
        pytest.param("use_wsclean_predict", id="wsclean"),
    ],
)
def test_image_based_prediction_switches_off_calibration_bda(tmp_path, caplog, predict_option):
    """BDA stays off until it is tested with a DP3 that keeps seed solutions on BDA data."""
    with caplog.at_level(logging.WARNING, logger="rapthor:parset"):
        parset = _prepare_run_from_parset(
            tmp_path,
            {
                "calibration": {
                    predict_option: "True",
                    "bda_timebase": "20000.0",
                    "bda_frequencybase": "5000.0",
                }
            },
        )

    assert parset["calibration_specific"]["bda_timebase"] == 0
    assert parset["calibration_specific"]["bda_frequencybase"] == 0
    assert f"Switching off BDA during calibration, since {predict_option}" in caplog.text
    # Imaging BDA does not depend on the calibration prediction method
    assert parset["imaging_specific"]["bda_timebase"] == 20000.0
