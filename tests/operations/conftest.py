import pytest


@pytest.fixture(autouse=True)
def single_facet(monkeypatch):
    """
    Find one facet inside the image of every sector by default: the sky model
    of the test field has no patches near the imaging sectors to make facets from.
    """
    monkeypatch.setattr("rapthor.operations.image.base.read_facets", lambda *args: [])
    monkeypatch.setattr(
        "rapthor.operations.image.base.count_facets_in_image", lambda *args, **kwargs: 1
    )


@pytest.fixture
def operation_parset(tmp_path):
    """Create a mock parset for creating an Operation or an object derived from it.

    The parset only has the keys needed to create an Operation.
    """
    return {
        "dir_working": str(tmp_path / "working"),
        "cluster_specific": {
            "debug_workflow": False,
            "keep_temporary_files": False,
            "batch_system": "mock_batch_system",
            "max_nodes": 2,
            "calibration_solves_per_node": 1,
            "max_threads": 4,
            "max_cores": 4,
        },
        "imaging_specific": {
            "cellsize_arcsec": 1.5,
            "min_uv_lambda": 0,
            "max_uv_lambda": 1e9,
        },
    }


@pytest.fixture
def expected_image_output():
    """
    Fixture which provides the expected output structure for the mocked image flow
    of an image step in the non-last cycle.
    """
    return {
        "sector_I_images": [
            [
                "sector_1-MFS-I-image-pb.fits",
                "sector_1-MFS-I-image-pb-ast.fits",
                "sector_1-MFS-I-image.fits",
            ]
        ],
        "sector_extra_images": [
            [
                "sector_1-MFS-I-residual.fits",
                "sector_1-MFS-I-model-pb.fits",
                "sector_1-MFS-I-dirty.fits",
            ]
        ],
        "filtered_skymodel_true_sky": ["sector_1.true_sky.txt"],
        "filtered_skymodel_apparent_sky": ["sector_1.apparent_sky.txt"],
        "pybdsf_catalog": ["sector_1.source_catalog.fits"],
        "sector_diagnostics": ["sector_1_diagnostics.json"],
        "sector_offsets": ["sector_1_offsets.txt"],
        "source_filtering_mask": ["sector_1_mask.fits"],
    }


@pytest.fixture
def expected_image_output_last_cycle():
    """
    Fixture which provides the expected output structure for the mocked image flow
    of the image step in the last cycle.
    """
    return {
        "sector_I_images": [
            [
                "sector_1-MFS-I-image-pb.fits",
                "sector_1-MFS-I-image-pb-ast.fits",
                "sector_1-MFS-I-image.fits",
            ]
        ],
        "filtered_skymodel_true_sky": ["sector_1.true_sky.txt"],
        "filtered_skymodel_apparent_sky": ["sector_1.apparent_sky.txt"],
        "pybdsf_catalog": ["sector_1.source_catalog.fits"],
        "sector_diagnostics": ["sector_1_diagnostics.json"],
        "sector_offsets": ["sector_1_offsets.txt"],
        "source_filtering_mask": ["sector_1_mask.fits"],
        "sector_extra_images": [
            [
                "sector_1-MFS-I-image-pb.fits",
                "sector_1-MFS-I-image-pb.fits",
                "sector_1-MFS-I-image.fits",
                "sector_1-MFS-Q-image.fits",
                "sector_1-MFS-U-image.fits",
                "sector_1-MFS-V-image.fits",
                "sector_1-MFS-Q-image-pb.fits",
                "sector_1-MFS-U-image-pb.fits",
                "sector_1-MFS-V-image-pb.fits",
                "sector_1-MFS-I-residual.fits",
                "sector_1-MFS-Q-residual.fits",
                "sector_1-MFS-U-residual.fits",
                "sector_1-MFS-V-residual.fits",
                "sector_1-MFS-I-model-pb.fits",
                "sector_1-MFS-Q-model-pb.fits",
                "sector_1-MFS-U-model-pb.fits",
                "sector_1-MFS-V-model-pb.fits",
                "sector_1-MFS-I-dirty.fits",
                "sector_1-MFS-Q-dirty.fits",
                "sector_1-MFS-U-dirty.fits",
                "sector_1-MFS-V-dirty.fits",
            ]
        ],
    }
