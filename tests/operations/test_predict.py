"""
Test cases for the `rapthor.operations.predict` module.
"""

from pathlib import Path

import pytest

from rapthor.lib.field import Field as RapthorField
from rapthor.operations.predict import Predict

PREDICT_COMMON_INPUT_KEYS = {
    "sector_filename",
    "data_colname",
    "sector_starttime",
    "sector_ntimes",
    "sector_model_filename",
    "sector_skymodel",
    "sector_patches",
    "h5parm",
    "normalize_h5parm",
    "dp3_applycal_steps",
    "onebeamperpatch",
    "use_array_beam",
    "sagecalpredict",
    "obs_filename",
    "obs_starttime",
    "obs_infix",
    "correctfreqsmearing",
    "correcttimesmearing",
    "max_threads",
}

PREDICT_DD_INPUT_KEYS = {
    "obs_solint_sec",
    "obs_solint_hz",
    "min_uv_lambda",
    "max_uv_lambda",
    "nr_outliers",
    "peel_outliers",
    "nr_bright",
    "peel_bright",
    "reweight",
}


@pytest.fixture
def predict_field(operation_parset):
    class Field:
        solution_cycle_number = RapthorField.solution_cycle_number

        def __init__(self, parset):
            self.parset = parset
            self.sectors = []
            self.imaging_sectors = []
            self.bright_source_sectors = []
            self.outlier_sectors = []
            self.predict_sectors = []
            self.observations = []
            self.data_colname = "DATA"
            self.h5parm_filename = "h5.parm"
            self.dd_h5parm_filename = None
            self.normalize_h5parm = "norm.h5"
            self.reweight = False
            self.apply_amplitudes = False
            self.dd_apply_amplitudes = False
            self.di_apply_amplitudes = False
            self.apply_normalizations = False
            self.onebeamperpatch = True
            self.use_array_beam = True
            self.sagecalpredict = False
            self.correct_smearing_in_calibration = False
            self.peel_outliers = False
            self.peel_bright_sources = False

    return Field(operation_parset)


class TestPredict:
    @pytest.mark.parametrize(
        "mode, expected_name, index",
        [
            ("dd", "predict", 1),
            ("di", "predict_di", 2),
        ],
    )
    def test_init_sets_name_and_mode(self, predict_field, mode, expected_name, index):
        predict = Predict(mode=mode, field=predict_field, index=index)
        assert predict.mode == mode
        assert predict.name == f"{expected_name}_{index}"

    def test_init_raises_on_invalid_mode(
        self,
        predict_field,
    ):
        with pytest.raises(ValueError, match="Only di and dd mode are supported"):
            Predict(mode="invalid", field=predict_field, index=1)

    @pytest.mark.parametrize(
        "mode, batch_system, max_cores, expected_cores",
        [
            ("dd", "some_other_system", 42, 42),
            ("dd", "slurm", 42, None),
            ("di", "some_other_system", 42, 42),
            ("di", "slurm", 42, None),
            ("dd", "single_machine", 42, 42),
            ("dd", "slurm_static", 42, None),
            ("di", "single_machine", 42, 42),
            ("di", "slurm_static", 42, None),
        ],
    )
    def test_set_parset_parameters(
        self, predict_field, mode, batch_system, max_cores, expected_cores
    ):
        predict_field.parset["cluster_specific"]["batch_system"] = batch_system
        predict_field.parset["cluster_specific"]["max_cores"] = max_cores

        predict = Predict(mode=mode, field=predict_field, index=1)
        predict.set_parset_parameters()

        assert predict.parset_parms["max_cores"] == expected_cores

    @pytest.mark.parametrize(
        "mode, reweight, peel_outliers, peel_bright_sources",
        [
            ("dd", False, False, False),
            ("dd", True, False, False),
            ("dd", False, True, False),
            ("dd", False, False, True),
            ("di", False, False, False),
            ("di", True, False, False),
            ("di", False, True, False),
            ("di", False, False, True),
        ],
    )
    def test_set_input_parameters(
        self, predict_field, mode, reweight, peel_outliers, peel_bright_sources
    ):
        predict_field.reweight = reweight
        predict_field.peel_outliers = peel_outliers
        predict_field.peel_bright_sources = peel_bright_sources

        predict = Predict(mode=mode, field=predict_field, index=1)
        predict.set_input_parameters()

        input_parms_keys = set(predict.input_parms.keys())
        expected_keys = set(PREDICT_COMMON_INPUT_KEYS)
        if mode == "dd":
            expected_keys.update(PREDICT_DD_INPUT_KEYS)
        assert input_parms_keys == expected_keys

        if mode == "dd":
            assert predict.input_parms["reweight"] is reweight
            assert predict.input_parms["peel_outliers"] is peel_outliers
            assert predict.input_parms["peel_bright"] is peel_bright_sources
        else:
            assert PREDICT_DD_INPUT_KEYS.isdisjoint(input_parms_keys)

    @pytest.mark.parametrize(
        "apply_amplitudes, apply_normalizations, expected_steps, expect_normalize_h5parm",
        [
            (False, False, ["fastphase"], False),
            (True, False, ["fastphase", "slowgain"], False),
            (False, True, ["fastphase", "normalization"], True),
            (True, True, ["fastphase", "slowgain", "normalization"], True),
        ],
    )
    def test_get_dp3_applycal_steps(
        self,
        predict_field,
        apply_amplitudes,
        apply_normalizations,
        expected_steps,
        expect_normalize_h5parm,
    ):
        predict_field.apply_amplitudes = apply_amplitudes
        predict_field.apply_normalizations = apply_normalizations

        predict = Predict("dd", predict_field, index=1)
        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps()

        assert steps == expected_steps
        assert h5parm_filename == "h5.parm"
        if expect_normalize_h5parm:
            assert normalize_h5parm is not None
        else:
            assert normalize_h5parm is None

    def test_get_dp3_applycal_steps_uses_the_dd_amplitude_flag_for_the_dd_product(
        self, predict_field
    ):
        """The DD product's own amplitude state decides the slowgain step, not the latest product's."""
        predict_field.h5parm_filename = "di-solutions.h5"
        predict_field.apply_amplitudes = False
        predict_field.dd_h5parm_filename = "dd-solutions.h5"
        predict_field.dd_h5parm_cycle_number = 1
        predict_field.dd_apply_amplitudes = True

        predict = Predict("dd", predict_field, index=1)
        steps, _, h5parm_filename = predict._get_dp3_applycal_steps()

        assert h5parm_filename == "dd-solutions.h5"
        assert steps == ["fastphase", "slowgain"]

    def test_get_dp3_applycal_steps_ignores_the_di_amplitude_flag_for_the_dd_product(
        self, predict_field
    ):
        predict_field.h5parm_filename = "dd-solutions.h5"
        predict_field.apply_amplitudes = False
        predict_field.dd_h5parm_filename = "dd-solutions.h5"
        predict_field.dd_h5parm_cycle_number = 1
        predict_field.dd_apply_amplitudes = False
        predict_field.di_apply_amplitudes = True

        predict = Predict("dd", predict_field, index=1)
        steps, _, _ = predict._get_dp3_applycal_steps()

        assert steps == ["fastphase"]

    def test_get_dp3_applycal_steps_prefers_current_cycle_dd_h5parm_for_di_predict(
        self, predict_field
    ):
        predict_field.h5parm_filename = "generic.h5"
        predict_field.dd_h5parm_filename = "dd-solutions.h5"
        predict_field.dd_h5parm_cycle_number = 1

        predict = Predict("di", predict_field, index=1)
        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps()

        assert steps == ["fastphase"]
        assert normalize_h5parm is None
        assert h5parm_filename == "dd-solutions.h5"

    def test_get_dp3_applycal_steps_keeps_matching_dd_h5parm_for_di_predict(
        self, predict_field, tmp_path, monkeypatch
    ):
        h5parm_file = tmp_path / "dd-solutions.h5"
        h5parm_file.touch()
        predict_field.dd_h5parm_filename = str(h5parm_file)
        predict_field.dd_h5parm_cycle_number = 1
        predict_field.dd_apply_amplitudes = True

        predict = Predict("di", predict_field, index=1)
        monkeypatch.setattr(
            predict,
            "_read_h5parm_directions",
            lambda filename: {"[Patch_1]", "[Patch_2]"},
        )

        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps(
            [["[Patch_1]"], ["[Patch_2]"]]
        )

        assert steps == ["fastphase", "slowgain"]
        assert normalize_h5parm is None
        assert h5parm_filename == str(h5parm_file)

    def test_get_dp3_applycal_steps_skips_mismatched_dd_h5parm_for_di_predict(
        self, predict_field, tmp_path, monkeypatch, caplog
    ):
        h5parm_file = tmp_path / "dd-solutions.h5"
        h5parm_file.touch()
        predict_field.dd_h5parm_filename = str(h5parm_file)
        predict_field.dd_h5parm_cycle_number = 1
        predict_field.apply_amplitudes = True

        predict = Predict("di", predict_field, index=1)
        monkeypatch.setattr(
            predict,
            "_read_h5parm_directions",
            lambda filename: {"[Patch_0]", "[Patch_1]"},
        )
        caplog.set_level("WARNING", logger="rapthor:predict")

        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps(
            [["[Patch_patch_10_sector_1]"]]
        )

        assert steps == []
        assert normalize_h5parm is None
        assert h5parm_filename is None
        assert "Skipping DD h5parm" in caplog.text
        assert "[Patch_patch_10_sector_1]" in caplog.text

    def test_get_dp3_applycal_steps_skips_previous_cycle_dd_h5parm_for_di_predict(
        self, predict_field, caplog
    ):
        predict_field.h5parm_filename = "generic.h5"
        predict_field.dd_h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"

        predict = Predict("di", predict_field, index=3)
        caplog.set_level("WARNING", logger="rapthor:predict")

        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps([["[Patch_0]"]])

        assert steps == []
        assert normalize_h5parm is None
        assert h5parm_filename is None
        assert "produced in cycle 2" in caplog.text

    def test_get_dp3_applycal_steps_skips_mismatched_dd_h5parm_for_dd_predict(
        self, predict_field, tmp_path, monkeypatch, caplog
    ):
        h5parm_file = tmp_path / "dd-solutions.h5"
        h5parm_file.touch()
        predict_field.dd_h5parm_filename = str(h5parm_file)
        predict_field.dd_h5parm_cycle_number = 1
        predict_field.apply_amplitudes = True

        predict = Predict("dd", predict_field, index=1)
        monkeypatch.setattr(
            predict,
            "_read_h5parm_directions",
            lambda filename: {"[Patch_0]", "[Patch_1]"},
        )
        caplog.set_level("WARNING", logger="rapthor:predict")

        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps(
            [["[Patch_patch_10_sector_1]"]]
        )

        assert steps == []
        assert normalize_h5parm is None
        assert h5parm_filename is None
        assert "Skipping DD h5parm" in caplog.text
        assert "[Patch_patch_10_sector_1]" in caplog.text

    def test_get_dp3_applycal_steps_skips_previous_cycle_dd_h5parm_for_dd_predict(
        self, predict_field, caplog
    ):
        predict_field.h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"
        predict_field.dd_h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"
        predict_field.dd_h5parm_cycle_number = 2

        predict = Predict("dd", predict_field, index=3)
        caplog.set_level("WARNING", logger="rapthor:predict")

        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps([["[Patch_0]"]])

        assert steps == []
        assert normalize_h5parm is None
        assert h5parm_filename is None
        assert "produced in cycle 2" in caplog.text

    def test_get_dp3_applycal_steps_ignores_di_h5parm_for_dd_predict(self, predict_field):
        predict_field.h5parm_filename = "di-solutions.h5"
        predict_field.di_h5parm_filename = "di-solutions.h5"

        predict = Predict("dd", predict_field, index=1)
        steps, normalize_h5parm, h5parm_filename = predict._get_dp3_applycal_steps()

        assert steps == []
        assert normalize_h5parm is None
        assert h5parm_filename is None

    @pytest.mark.parametrize(
        "mode, peel_outliers, has_outlier_sector, expected_sectors, expect_outlier_removed",
        [
            ("dd", True, True, 1, True),  # outlier removed when peel_outliers=True
            ("dd", True, False, 1, False),  # no outlier to remove
            ("dd", False, True, 2, False),  # outlier kept when peel_outliers=False
            ("di", False, False, 1, False),  # DI: only checks ms_predict_di_filename
        ],
    )
    def test_finalize(
        self,
        predict_field,
        sector,
        outlier_sector,
        observation,
        mode,
        peel_outliers,
        has_outlier_sector,
        expected_sectors,
        expect_outlier_removed,
    ):
        field = predict_field
        field.peel_outliers = peel_outliers
        field.observations = [observation]
        field.sectors = [sector]
        field.predict_sectors = [sector]
        field.data_colname = "CORRECTED_DATA"

        # Align the sector's copied observation with the field observation
        # so finalize() can match them by name/starttime
        sector_obs = sector.observations[0]
        sector_obs.name = observation.name
        sector_obs.starttime = observation.starttime
        sector_obs.ms_field = "sector_field1"
        sector_obs.ms_predict_di = "predict_di.ms"
        observation.ms_field = "field1"
        original_infix = observation.infix

        if has_outlier_sector:
            field.sectors.append(outlier_sector)
            field.outlier_sectors = [outlier_sector]

        predict = Predict(mode=mode, field=predict_field, index=1)
        predict.finalize()

        # The observations read DATA only once they point at the peeled data
        if mode == "dd" and peel_outliers:
            assert field.data_colname == "DATA"
        else:
            assert field.data_colname == "CORRECTED_DATA"
        if mode == "dd":
            assert len(field.sectors) == expected_sectors
            if expect_outlier_removed:
                assert all(not s.is_outlier for s in field.sectors)
            if peel_outliers:
                assert field.outlier_sectors == []
                assert field.imaged_sources_only is True
                assert observation.infix == ""
                assert observation.ms_filename.endswith(observation.ms_field)
                assert sector_obs.ms_imaging_filename == sector_obs.ms_filename

        if mode == "di":
            assert observation.ms_predict_di_filename.endswith("predict_di.ms")
            assert observation.infix == original_infix

        assert Path(predict.done_file).exists()

    @pytest.mark.parametrize(
        "mode, with_params",
        [
            ("dd", True),
            ("dd", False),
            ("di", False),
        ],
    )
    def test_collect_obs_parameters(
        self,
        predict_field,
        observation,
        mode,
        with_params,
    ):

        if with_params:
            observation.parameters = {
                "solint_fast_timestep": 2,
                "solint_slow_freqstep_separate": 3,
            }
            observation.timepersample = 5
            observation.channelwidth = 7
        else:
            observation.parameters = {}

        predict_field.observations = [observation]

        predict = Predict(mode=mode, field=predict_field, index=1)

        result = predict._collect_obs_parameters()

        assert result["obs_filename"] == [observation.ms_filename]
        assert result["obs_infix"] == [observation.infix]
        assert len(result["obs_starttime"]) == 1

        if mode == "dd":
            if with_params:
                expected_sec = [
                    observation.parameters["solint_fast_timestep"] * observation.timepersample
                ]
                expected_hz = [
                    observation.parameters["solint_slow_freqstep_separate"]
                    * observation.channelwidth
                ]
            else:
                expected_sec = [0]
                expected_hz = [0]
            assert result["obs_solint_sec"] == expected_sec
            assert result["obs_solint_hz"] == expected_hz
        else:
            assert "obs_solint_sec" not in result
            assert "obs_solint_hz" not in result

    @pytest.mark.parametrize(
        "n_imaging_sectors, reweight, has_outliers, peel_outliers, has_bright, peel_bright, expect_subtracted",
        [
            (1, False, False, False, False, False, False),  # no subtraction
            (2, False, False, False, False, False, True),  # multiple imaging sectors
            (1, True, False, False, False, False, True),  # reweight
            (1, False, True, True, False, False, True),  # outliers peeled
            (1, False, True, False, False, False, False),  # outliers present but not peeled
            (1, False, False, False, True, True, True),  # bright sources peeled
            (1, False, False, False, True, False, False),  # bright present but not peeled
        ],
    )
    def test_set_imaging_filenames(
        self,
        predict_field,
        sector,
        n_imaging_sectors,
        reweight,
        has_outliers,
        peel_outliers,
        has_bright,
        peel_bright,
        expect_subtracted,
    ):
        field = predict_field
        field.data_colname = "CORRECTED_DATA"
        field.reweight = reweight
        field.peel_outliers = peel_outliers
        field.peel_bright_sources = peel_bright
        field.imaging_sectors = [sector] * n_imaging_sectors
        if has_outliers:
            field.outlier_sectors = [sector]
        if has_bright:
            field.bright_source_sectors = [sector]
        field.sectors = [sector]

        # Set ms_subtracted_filename on the sector's observations so the method can use it
        subtracted_name = "subtracted.ms"
        for obs in sector.observations:
            obs.ms_subtracted_filename = subtracted_name

        predict = Predict(mode="dd", field=field, index=1)
        predict._set_imaging_filenames()

        for obs in sector.observations:
            if expect_subtracted:
                assert obs.ms_imaging_filename.endswith(subtracted_name)
            else:
                assert obs.ms_imaging_filename == obs.ms_filename
        # The subtracted data are written to DATA; otherwise imaging reads the data
        # that the observations read
        assert field.imaging_data_colname == ("DATA" if expect_subtracted else "CORRECTED_DATA")

    @pytest.mark.parametrize("n_sectors", [1, 2])
    def test_collect_sector_parameters(self, predict_field, sector, n_sectors):
        sector.patches = ["[patch1]"]
        sector.predict_skymodel_file = "skymodel.ms"
        predict_field.observations = sector.observations
        sectors = [sector] * n_sectors

        predict = Predict(mode="dd", field=predict_field, index=1)
        result = predict._collect_sector_parameters(sectors)

        n_obs = len(sector.observations)
        expected_len = n_sectors * n_obs
        assert len(result["sector_skymodel"]) == expected_len
        assert len(result["sector_filename"]) == expected_len
        assert len(result["sector_model_filename"]) == expected_len
        assert len(result["sector_patches"]) == expected_len
        assert len(result["sector_starttime"]) == expected_len
        assert len(result["sector_ntimes"]) == expected_len

        # basename should be applied to model filenames
        assert all("/" not in f for f in result["sector_model_filename"])

    @pytest.mark.parametrize(
        "attr, match, has_second_obs",
        [
            ("ms_filename", True, False),
            ("ms_predict_di_filename", True, False),
            ("ms_filename", False, False),
            ("ms_filename", True, True),
        ],
    )
    def test_sync_field_observation(self, predict_field, observation, attr, match, has_second_obs):
        other_obs = observation.copy()
        other_obs.name = "other_obs"
        other_obs.starttime = observation.starttime + 9999.0
        other_filename = other_obs.ms_filename
        other_infix = other_obs.infix

        predict_field.observations = [observation] + ([other_obs] if has_second_obs else [])

        sector_obs = observation.copy()
        if not match:
            sector_obs.name = "non_matching_obs"
            sector_obs.starttime = observation.starttime + 9999.0

        original_filename = observation.ms_filename
        original_infix = observation.infix

        predict = Predict(mode="dd", field=predict_field, index=1)
        predict._sync_field_observation(sector_obs, "/new/path.ms", attr=attr)

        if match:
            assert getattr(observation, attr) == "/new/path.ms"
            expected_infix = "" if attr == "ms_filename" else original_infix
            assert observation.infix == expected_infix
        else:
            assert observation.ms_filename == original_filename
            assert observation.infix == original_infix

        if has_second_obs:
            assert other_obs.ms_filename == other_filename
            assert other_obs.infix == other_infix
