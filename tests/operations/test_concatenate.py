"""
Test cases for the `rapthor.operations.concatenate` module.
"""

import json
from pathlib import Path

import pytest

from rapthor.lib.records import DirectoryRecord, directory_record
from rapthor.operations.concatenate import Concatenate


class ObservationStub:
    def __init__(self, ms_filename):
        self.ms_filename = ms_filename


class FieldStub:
    def __init__(self, parset, epoch_observations, data_colname, use_array_beam):
        self.parset = parset
        self.epoch_starttimes = [0, 1]
        self.epoch_observations = epoch_observations
        self.data_colname = data_colname
        self.input_data_colname = data_colname
        self.use_array_beam = use_array_beam
        self.ms_filenames = []
        self.scan_count = 0
        self.scanned_data_colname = None

    def scan_observations(self):
        self.scan_count += 1
        self.scanned_data_colname = self.input_data_colname


def _operation_parset(tmp_path, batch_system="single_machine"):
    return {
        "dir_working": str(tmp_path / "working"),
        "cluster_specific": {
            "debug_workflow": False,
            "keep_temporary_files": False,
            "batch_system": batch_system,
            "max_cores": 4,
        },
    }


def _field(
    tmp_path, *, batch_system="single_machine", data_colname="CORRECTED_DATA", use_array_beam=True
):
    return FieldStub(
        _operation_parset(tmp_path, batch_system=batch_system),
        [
            [ObservationStub("epoch_0_input_0.ms"), ObservationStub("epoch_0_input_1.ms")],
            [ObservationStub("epoch_1_single.ms")],
        ],
        data_colname,
        use_array_beam,
    )


def test_set_parset_parameters_records_runtime_inputs(tmp_path):
    operation = Concatenate(_field(tmp_path), index=1)

    operation.set_parset_parameters()

    assert operation.parset_parms == {
        "pipeline_working_dir": operation.pipeline_working_dir,
        "max_cores": 4,
    }


def test_set_parset_parameters_omits_max_cores_for_slurm(tmp_path):
    operation = Concatenate(_field(tmp_path, batch_system="slurm"), index=1)

    operation.set_parset_parameters()

    assert operation.parset_parms["max_cores"] is None


@pytest.mark.parametrize(
    ("data_colname", "use_array_beam", "single_converted"),
    [("DATA", True, False), ("CORRECTED_DATA", True, True), ("DATA", False, True)],
    ids=["data-column-and-array-beam", "other-column", "full-beam"],
)
def test_set_input_parameters_converts_a_single_ms_epoch_only_when_needed(
    tmp_path, data_colname, use_array_beam, single_converted
):
    """The single MS of an epoch is written like the concatenated ones when its data
    differ from theirs, so that the data of all epochs are read alike afterwards."""
    field = _field(tmp_path, data_colname=data_colname, use_array_beam=use_array_beam)
    operation = Concatenate(field, index=1)

    operation.set_input_parameters()

    working_dir = Path(operation.pipeline_working_dir)
    input_filenames = [DirectoryRecord(["epoch_0_input_0.ms", "epoch_0_input_1.ms"]).to_json()]
    output_filenames = ["epoch_0_concatenated.ms"]
    final_filenames = [str(working_dir / "epoch_0_concatenated.ms"), "epoch_1_single.ms"]
    if single_converted:
        input_filenames.append(DirectoryRecord(["epoch_1_single.ms"]).to_json())
        output_filenames.append("epoch_1_concatenated.ms")
        final_filenames[1] = str(working_dir / "epoch_1_concatenated.ms")
    assert operation.input_parms == {
        "input_filenames": input_filenames,
        "data_colname": data_colname,
        "use_array_beam": use_array_beam,
        "output_filenames": output_filenames,
    }
    assert operation.final_filenames == final_filenames


def test_finalize_updates_field_state_and_marks_done(tmp_path):
    field = _field(tmp_path)
    operation = Concatenate(field, index=1)
    operation.set_input_parameters()
    working_dir = Path(operation.pipeline_working_dir)
    made = [working_dir / "epoch_0_concatenated.ms", working_dir / "epoch_1_concatenated.ms"]
    operation.outputs = {"concatenated_filenames": [directory_record(path) for path in made]}

    operation.finalize()

    assert field.ms_filenames == [str(path) for path in made]
    assert field.scan_count == 1
    # The concatenated data, which later chunks of the input data read, are in DATA.
    # The scan checks that column, so it is set first
    assert field.data_colname == field.input_data_colname == "DATA"
    assert field.scanned_data_colname == "DATA"
    assert Path(operation.done_file).is_file()


def test_finalize_keeps_a_single_ms_epoch_that_an_earlier_version_did_not_convert(tmp_path):
    """A run whose concatenation an earlier version of Rapthor finished keeps the single
    MS of an epoch, which that version did not convert."""
    field = _field(tmp_path)
    operation = Concatenate(field, index=1)
    operation.set_input_parameters()
    concatenated = Path(operation.pipeline_working_dir) / "epoch_0_concatenated.ms"
    operation.outputs = {"concatenated_filenames": [directory_record(concatenated)]}

    operation.finalize()

    assert field.ms_filenames == [str(concatenated), "epoch_1_single.ms"]


def test_setup_writes_concatenate_flow_inputs(tmp_path):
    operation = Concatenate(_field(tmp_path), index=1)

    operation.setup()

    assert json.loads(Path(operation.pipeline_inputs_file).read_text()) == operation.input_parms
