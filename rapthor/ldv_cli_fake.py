"""Command-line entry point for the LDV executer service wrapper for Rapthor."""

from __future__ import annotations

import ast
import json
import optparse
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits as pyfits

ALLOWED_RAPTHOR_SECTIONS = ["global", "calibration", "imaging", "cluster"]


def parse_inputs(input_file: Path, error_file: Path) -> (Path, dict[str, Any]):
    """
    Parse input JSON file and return working directory and inputs as a dict

    Parameters
    ----------
    input_file : Path
        Filename of JSON file with input parameters
    error_file : Path
        Filename of file to which error messages are written

    Returns
    -------
    shared_dir, inputs : Path, dict
        The path of the shared working directory and the inputs dict
    """
    shared_dir = input_file.parent
    try:
        # Read input file as json
        with open(input_file, "r") as file:
            inputs = json.load(file)

        return shared_dir, inputs

    except Exception as e:
        # Log error to the error file
        with open(error_file, "w") as f:
            f.write(f"Error: {str(e)}")
        print(f"Error occurred: {str(e)}", file=sys.stderr)
        raise


def untar_input_dataproducts(input_data: Sequence[str], tmp_dir: Path):
    """Untar input data products"""
    os.makedirs(tmp_dir / "input_data", exist_ok=True)

    # Iterate over each item in input_data
    for item in input_data:
        # Check if the item is a tar file
        if item.endswith(".tar"):
            # Open the tar file and extract its contents
            with tarfile.open(item, "r") as tar:
                tar.extractall(path=tmp_dir / "input_data")
        else:
            # Copy the file to the temp directory
            shutil.copy2(item, tmp_dir / "input_data")


def copy_prefetched_skymodels(inputs: dict[str, Any], tmp_dir: Path) -> dict[str, Any]:
    """Copy prefetched sky models to the temp dir and return dict with entries"""
    # Set the various parameters for input sky models needed when run without internet
    # access (see rapthor/execution/image/catalog_preparation.py)
    skymodel_inputs = {"imaging": {}}
    if inputs.get("photometry_skymodel"):
        skymodel_inputs["imaging"]["photometry_skymodel"] = shutil.copy2(
            inputs.get("photometry_skymodel"), tmp_dir
        )
    else:
        raise ValueError("Photometry sky model was not provided")
    if inputs.get("astrometry_skymodel"):
        skymodel_inputs["imaging"]["astrometry_skymodel"] = shutil.copy2(
            inputs.get("astrometry_skymodel"), tmp_dir
        )
    else:
        raise ValueError("Astrometry sky model was not provided")
    if inputs.get("normalization_skymodels") and inputs.get("normalization_reference_frequencies"):
        if not isinstance(
            inputs.get("normalization_reference_frequencies"), list
        ) or not isinstance(inputs.get("normalization_skymodels"), list):
            raise ValueError("Normalization sky models and frequencies must be lists")
        copied_models = []
        for model in inputs.get("normalization_skymodels"):
            copied_models.append(shutil.copy2(model, tmp_dir))
        skymodel_inputs["imaging"]["normalization_skymodels"] = copied_models
        skymodel_inputs["imaging"]["normalization_reference_frequencies"] = inputs.get(
            "normalization_reference_frequencies"
        )
    else:
        raise ValueError("Normalization sky models and their frequencies were not provided")

    return skymodel_inputs


def make_rapthor_parset(
    inputs: dict[str, Any], tmp_dir: Path, error_file: Path
) -> Path:
    """Make a Rapthor-compatible JSON parset file from the inputs"""
    if "settings" in inputs:
        rapthor_inputs = inputs["settings"].copy()
    else:
        rapthor_inputs = inputs.copy()

    # Remove any non-Rapthor entries
    for k, v in inputs.items():
        if k not in ALLOWED_RAPTHOR_SECTIONS:
            rapthor_inputs.pop(k)
        elif isinstance(v, str) and v.startswith("{") and v.endswith("}"):
            rapthor_inputs[k] = ast.literal_eval(v)
        elif not isinstance(v, dict):
            # Log error to the error file
            error_msg = "Rapthor entries must be dictionaries, one per parset section."
            with open(error_file, "w") as f:
                f.write(f"Error: {error_msg}")
            print(f"Error occurred: {error_msg}", file=sys.stderr)
            raise ValueError(error_msg)

    # Add any missing sections
    for section in ALLOWED_RAPTHOR_SECTIONS:
        if section not in rapthor_inputs:
            rapthor_inputs[section] = {}

    # Add path to untarred input data
    rapthor_inputs["global"]["input_ms"] = str(tmp_dir / "input_data" / "*")

    # Add path to working directory
    rapthor_inputs["global"]["dir_working"] = str(tmp_dir)

    # Add entries for prefetched sky models
    # allow_internet_access = rapthor_inputs["cluster"].get("allow_internet_access", False)
    allow_internet_access = True  # Temporary setting for testing
    if not allow_internet_access:
        try:
            rapthor_inputs.update(copy_prefetched_skymodels(inputs, tmp_dir))
        except ValueError as e:
            # Log error to the error file
            with open(error_file, "w") as f:
                f.write(f"Error: {str(e)}")
            print(f"Error occurred: {str(e)}", file=sys.stderr)
            raise

    rapthor_parset = tmp_dir / "rapthor_inputs.json"
    with open(rapthor_parset, "w") as handle:
        json.dump(rapthor_inputs, handle)

    return rapthor_parset


def get_final_cycle_number(working_dir: Path) -> int:
    """Returns the final cycle number, determined from the pipeline outputs"""
    image_dir = working_dir / "images"
    images = image_dir.glob("image_*")
    if images:
        final_cycle_number = max([int(im.name.split("_")[-1]) for im in images])
        return final_cycle_number
    else:
        return None


def run_pipeline(
    parset_file: Path,
    shared_dir: Path,
    working_dir: Path,
    error_file: Path,
    singularity_file: Path,
    output_sas_id: str,
) -> (Sequence[Path], Sequence[Path]):
    """Run the Rapthor pipeline, tar the outputs, and return output filenames"""
    # Build the command to run
    command = [
        "singularity",
        "run",
        "--env",
        'SSL_CERT_FILE=""',
        "--bind",
        str(working_dir),
        str(singularity_file),
        "rapthor",
        "-v",
        str(parset_file),
    ]

    # Run the command
    try:
        pass
        # subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        with open(error_file, "w") as f:
            f.write(f"Error: {str(e)}")
        print(f"Error occurred: {str(e)}", file=sys.stderr)
        raise

    # Collect outputs
    final_cycle = 2  # get_final_cycle_number(working_dir)
    if final_cycle is None:
        return [], []

    primary_output_data = []
    shutil.copy2("/project/rapthor/Public/ldv/field-MFS-image-pb.fits", working_dir)
    primary_outputs = {
        "pb_image": working_dir / "field-MFS-image-pb.fits",
    }
    ancillary_output_data = []
    shutil.copytree("/project/rapthor/Public/ldv/plots/calibrate_2", working_dir / "calibrate_2", dirs_exist_ok=True)
    shutil.copytree("/project/rapthor/Public/ldv/plots/image_2", working_dir / "image_2", dirs_exist_ok=True)
    ancillary_outputs = {
        "calibration_plots": working_dir / "calibrate_2",
        "imaging_plots": working_dir / "image_2",
    }

    for output_type, output_path in primary_outputs.items():
        # Copy the file to shared_dir
        copied_path = shutil.copy2(output_path, shared_dir)
        primary_output_data.append(Path(copied_path))

    for output_type, output_path in ancillary_outputs.items():
        # Tar the directory
        tar_path = output_path.with_suffix(".tar")
        with tarfile.open(tar_path, "w") as tar:
            tar.add(output_path, arcname=output_type)

        # Copy the new tar file to shared_dir
        output_tar_path = shutil.copy2(tar_path, shared_dir)
        ancillary_output_data.append(Path(output_tar_path))

    return primary_output_data, ancillary_output_data


def get_image_noise(
    imagefile: Path, niter: int = 1000, eps: float = None, sampling: int = 4
) -> float:
    """
    Calculate the noise (rms) of all the pixels in an image

    Parameters
    ----------
    niter : float, optional
        Maximum number of iterations to perform for robust rms estimation
    eps : float, optional
        Fractional improvement in rms used to determine convergency. If None, a
        value of 0.1% of the initial rms is used
    sampling : int, optional
        Sampling interval to use to speed up the noise calculation (e.g.,
        sampling = 4 means use every forth pixel)
    """
    with pyfits.open(imagefile) as hdu_list:
        img_data = hdu_list[0].data[0, 0, :, :]

    if eps is None:
        eps = np.nanstd(img_data) * 1e-3
    sampling = int(sampling)
    if sampling < 1:
        sampling = 1
    data = img_data[::sampling]
    data = data[np.isfinite(data)]
    oldrms = 1.0
    for i in range(niter):
        rms = np.nanstd(data)
        if np.abs(oldrms - rms) / rms < eps:
            noise = float(rms)
            break
        else:
            data = data[np.abs(data) < 3 * rms]
            oldrms = rms

    return noise


def create_image_dataproduct_structure(key: str, location: Path) -> dict[str, Any]:
    """Create the required json output structure for a single image dataproduct (filename)"""
    filename = location.name

    # Get the image header
    try:
        with pyfits.open(location) as hdu_list:
            header = hdu_list[0].header
    except OSError:
        # Not a valid FITS image
        return {}

    # Add pipeline metadata
    structure = {
        "path": key,
        "metadata": {
            "project": {"projectCode": "DDT2_001"},
            "pipelineRun": {
                "_type": "ImagingPipeline",
                "pipelineName": "imaging_pipeline",
                "strategyName": "POC-5 python pipeline",
                "pipelineVersion": "v1.0",
                "strategyDescription": "POC-5 python",
                "frequencyIntegrationStep": "1",
                "timeIntegrationStep": "1",
                "skyModelDatabase": "",
                "demixing": "false",
                "imagerStrategy": "default",
                "calibrationStrategy": "default",
                "imagerIntegrationTime": "8",
                "numberOfMajorCycles": "12",
                "numberOfInstrumentModels": "0",
                "numberOfCorrelatedDataProducts": "0",
                "numberOfSkyImages": "1",
            },
            "dataProduct": {
                "size": os.path.getsize(location),
                "_type": "SkyImageDataProduct",
                "numberofaxes": str(header["NAXIS"]),
                "numberCoordinates": "3",
                "locationFrame": "LSRK",
                "observationPointing": {
                    "equinox": "J2000",
                    "rightAscension": str(header["CRVAL1"]),
                    "declination": str(header["CRVAL2"]),
                },
                "restoringBeamMajor": str(header["BMAJ"]),
                "restoringBeamMinor": str(header["BMIN"]),
                "DirectionCoordinate": {
                    "equinox": "J2000",
                    "raDecSystem": "FK5",
                    "projection": header["CTYPE1"].split("---")[1],
                    "raAxis": {
                        "increment": str(header["CDELT1"]),
                        "referencePixel": str(header["CRPIX1"]),
                        "referenceValue": str(header["CRVAL1"]),
                    },
                    "decAxis": {
                        "increment": str(header["CDELT2"]),
                        "referencePixel": str(header["CRPIX2"]),
                        "referenceValue": str(header["CRVAL2"]),
                    },
                },
                "SpectralCoordinate": {
                    "spectralQuantityType": "frequency",
                    "spectralQuantityValue": str(header["CRVAL3"]),
                    "spectralAxis": {
                        "increment": str(header["CDELT3"]),
                        "referencePixel": str(header["CRPIX3"]),
                        "referenceValue": str(header["CRVAL3"]),
                    },
                },
                "PolarizationCoordinate": {
                    "polarization": ["stokes"],
                    "stokes": "I",
                    "polarizationTabularAxis": {
                        "increment": str(header["CDELT4"]),
                        "referencePixel": str(header["CRPIX4"]),
                        "referenceValue": str(header["CRVAL4"]),
                    },
                },
                "rmsNoise": str(get_image_noise(location)),
                "dataProductType": "Sky Image",
                "fileName": filename,
                "md5checksum": "0",
            },
        },
    }
    return structure


def create_location_structure(location: Path, i: int) -> dict[str, Any]:
    """Create the required json output structure for a single dataproduct (location)"""
    filename = location.name

    structure = {
        "size": os.path.getsize(location),
        "class": "File",
        "nameext": ".tar",
        "basename": filename,
        "checksum": str(i),
        "location": str(location),
        "nameroot": filename,
    }
    return structure


def create_ancillary_structure(location: Path, i: int) -> dict[str, Any]:
    """Encapsulate the ancillary file in its required json structure"""
    filename = location.name

    structure = {
        "location": str(location),
        "path": str(location),
        "size": os.path.getsize(location),
        "class": "File",
        "basename": filename,
        "checksum": str(i),
    }
    return structure


def create_outputs_metadata(
    primary_output_data: Sequence[Path], ancillary_output_data: Sequence[Path]
) -> dict[str, str]:
    """Creates the required outputs json for Poppy, based on the tarred files."""
    outputs = {}

    key = "images"

    # Construct the 'ingest' section (primary dataproducts to be ingested)
    ingest = []
    for location in primary_output_data:
        primary_dataproduct = create_image_dataproduct_structure(key, location)
        if primary_dataproduct:
            ingest.append(primary_dataproduct)
    outputs["ingest"] = ingest

    # Construct the quality section
    # Construct the quality.plots section (ancillary dataproducts to be ingested)
    plots = []
    i = 0
    for ancillary in ancillary_output_data:
        if ancillary:
            ancillary_dataproduct = create_ancillary_structure(ancillary, i)
            plots.append(ancillary_dataproduct)
            i += 1

    quality = {}
    quality["plots"] = plots
    outputs["quality"] = quality

    # construct the files section (identified by the key)
    output_files = []
    i = 0
    for location in primary_output_data:
        output_file = create_location_structure(location, i)
        output_files.append(output_file)
        i += 1
    outputs[key] = output_files

    return outputs


def write_outputs(output_file: Path, outputs: str) -> None:
    """Write the outputs to the output JSON file"""
    with open(output_file, "w") as file:
        file.write(json.dumps(outputs, indent=4))


def main(input_file: Path, output_file: Path, error_file: Path, singularity_file: Path) -> None:
    """Set up the pipeline inputs, run the pipeline, and handle the outputs"""
    # Read the input parameters
    shared_dir, inputs = parse_inputs(input_file, error_file)

    # The tmp_dir simulates a location on the processing node. So make it the current local directory + 'out'
    tmp_dir = Path.cwd() / "out"

    # Copy the input dataproducts from a shared location and update inputs
    # so that Rapthor can find the untarred files
    untar_input_dataproducts(inputs["data"], tmp_dir)

    # Make the Rapthor parset
    rapthor_parset = make_rapthor_parset(inputs, tmp_dir, error_file)

    # Run the pipeline
    output_sas_id = inputs.get("output_sas_id")
    primary_output_data, ancillary_output_data = run_pipeline(
        rapthor_parset, shared_dir, tmp_dir, error_file, singularity_file, output_sas_id
    )

    # Cleanup - remove the tmp_dir
#    if os.path.exists(tmp_dir):
#        shutil.rmtree(tmp_dir)

    # Create outputs metadata
    outputs = create_outputs_metadata(primary_output_data, ancillary_output_data)

    # Write the output json to the output_file
    write_outputs(output_file, outputs)


def _build_parser() -> optparse.OptionParser:
    parser = optparse.OptionParser(
        prog="rapthor_ldv",
    )
    parser.add_option("--input", help="filename of input JSON file")
    parser.add_option("--output", help="filename of output JSON file")
    parser.add_option("--error", help="filename of output file with error messages")
    parser.add_option("--singularity", help="filename of Singularity image")
    return parser


if __name__ == "__main__":
    """
    This (python) pipeline can be run with bash on a headnode, or as slurm job on processing nodes.
    """
    # Parse the input arguments
    parser = _build_parser()
    options, args = parser.parse_args()

    main(Path(options.input), Path(options.output), Path(options.error), Path(options.singularity))
