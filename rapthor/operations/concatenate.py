"""
Module that holds the Concatenate class
"""

import os

from rapthor.execution.concatenate.flow import concatenate_flow
from rapthor.execution.concatenate.payloads import concatenate_payload_from_inputs
from rapthor.lib.records import DirectoryRecord
from rapthor.operations.flow_execution import FlowOperation, run_prefect_flow


class Concatenate(FlowOperation):
    """
    Operation to concatenate MS files
    """

    def __init__(self, field, index):
        super().__init__(field, index=index, name="concatenate")

    def set_parset_parameters(self):
        """
        Define parameters needed by the concatenate flow.
        """
        self.parset_parms = self.flow_parset_parameters(include_pipeline_working_dir=True)

    def set_input_parameters(self):
        """
        Define inputs passed to the concatenate flow.
        """
        # Identify which epochs need concatenation and define the input and
        # output filenames for each
        input_filenames = []
        output_filenames = []
        self.final_filenames = []  # used to store the full paths for later
        for starttime, obs_list in zip(self.field.epoch_starttimes, self.field.epoch_observations):
            if len(obs_list) > 1:
                input_filenames.append(
                    DirectoryRecord([obs.ms_filename for obs in obs_list]).to_json()
                )
                output_filename = f"epoch_{starttime}_concatenated.ms"
                output_filenames.append(output_filename)
                self.final_filenames.append(
                    os.path.join(self.pipeline_working_dir, output_filename)
                )
            else:
                self.final_filenames.append(obs_list[0].ms_filename)

        self.input_parms = {
            "input_filenames": input_filenames,
            "data_colname": self.field.data_colname,
            "use_array_beam": getattr(self.field, "use_array_beam", True),
            "output_filenames": output_filenames,
        }

    def execute_workflow(self):
        """
        Execute concatenation through the Prefect flow and return operation outputs.
        """
        payload = concatenate_payload_from_inputs(self.input_parms, self.pipeline_working_dir)
        outputs = run_prefect_flow(concatenate_flow, payload, self.parset)
        return True, outputs

    def finalize(self):
        """
        Finalize this operation
        """
        # Update the field object to use the new, concatenated MS file(s), which hold
        # their data in DATA. The column is set first, as the scan checks it
        self.field.ms_filenames = self.final_filenames
        self.field.input_data_colname = "DATA"
        self.field.data_colname = "DATA"
        self.field.scan_observations()

        # Finally call finalize() in the parent class
        super().finalize()
