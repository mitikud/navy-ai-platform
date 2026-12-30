import json

import pandas as pd
import pytest

from navy_ai.pipeline_models import PipelineConfig

from navy_ai.preprocessing_pipeline import (
    PreprocessingPipeline
)

from navy_ai.pipeline_registry import (
    PipelineRegistry
)


@pytest.fixture
def fitted_pipeline():

    X = pd.DataFrame({
        "amount": [100, 200, 300, 400, 500],
        "channel": [
            "WEB",
            "MOBILE",
            "WEB",
            "BRANCH",
            "MOBILE"
        ]
    })

    config = PipelineConfig(
        numerical_features=("amount",),
        categorical_features=("channel",),
        log_features=("amount",)
    )

    pipeline = PreprocessingPipeline(
        config
    ).fit(X)

    return pipeline, X


def test_save_pipeline(
    fitted_pipeline,
    tmp_path
):

    pipeline, _ = fitted_pipeline

    artifact = PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    assert artifact.exists()

    assert (
        tmp_path / "metadata.json"
    ).exists()


def test_load_pipeline(
    fitted_pipeline,
    tmp_path
):

    pipeline, X = fitted_pipeline

    PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    loaded = PipelineRegistry.load(
        tmp_path,
        trusted=True
    )

    pd.testing.assert_frame_equal(
        pipeline.transform(X),
        loaded.transform(X)
    )


def test_untrusted_artifact_rejected(
    fitted_pipeline,
    tmp_path
):

    pipeline, _ = fitted_pipeline

    PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    with pytest.raises(PermissionError):

        PipelineRegistry.load(tmp_path)


def test_checksum_validation(
    fitted_pipeline,
    tmp_path
):

    pipeline, _ = fitted_pipeline

    artifact = PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    with artifact.open("ab") as file:

        file.write(b"corrupted")

    with pytest.raises(
        ValueError,
        match="checksum"
    ):

        PipelineRegistry.load(
            tmp_path,
            trusted=True
        )


def test_duplicate_version_rejected(
    fitted_pipeline,
    tmp_path
):

    pipeline, _ = fitted_pipeline

    PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    with pytest.raises(FileExistsError):

        PipelineRegistry.save(
            pipeline,
            tmp_path
        )


def test_runtime_mismatch(
    fitted_pipeline,
    tmp_path
):

    pipeline, _ = fitted_pipeline

    PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    manifest = tmp_path / "metadata.json"

    metadata = json.loads(
        manifest.read_text(encoding="utf-8")
    )

    metadata["runtime"]["python"] = "0.0.0"

    manifest.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        RuntimeError,
        match="runtime version"
    ):

        PipelineRegistry.load(
            tmp_path,
            trusted=True
        )


def test_metadata_schema_mismatch(
    fitted_pipeline,
    tmp_path
):

    pipeline, _ = fitted_pipeline

    PipelineRegistry.save(
        pipeline,
        tmp_path
    )

    manifest = tmp_path / "metadata.json"

    metadata = json.loads(
        manifest.read_text(encoding="utf-8")
    )

    metadata["output_features"] = [
        "incorrect_feature"
    ]

    manifest.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Metadata mismatch"
    ):

        PipelineRegistry.load(
            tmp_path,
            trusted=True
        )