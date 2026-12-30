import hashlib
import json
import platform

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib

from navy_ai.preprocessing_pipeline import (
    PreprocessingPipeline
)


class PipelineRegistry:

    PACKAGES = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "pydantic",
        "joblib"
    )

    @classmethod
    def runtime_versions(cls) -> dict:

        return {
            "python": platform.python_version(),
            "packages": {
                package: version(package)
                for package in cls.PACKAGES
            }
        }

    @staticmethod
    def calculate_checksum(
        path: Path
    ) -> str:

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for block in iter(
                lambda: file.read(65536),
                b""
            ):

                digest.update(block)

        return digest.hexdigest()

    @classmethod
    def save(
        cls,
        pipeline: PreprocessingPipeline,
        directory: str | Path
    ) -> Path:

        metadata = pipeline.metadata()

        destination = Path(directory)

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        artifact = destination / "pipeline.joblib"

        manifest = destination / "metadata.json"

        if artifact.exists() or manifest.exists():

            raise FileExistsError(
                "Pipeline version already exists"
            )

        joblib.dump(
            pipeline,
            artifact,
            compress=3
        )

        metadata.update({
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "runtime": cls.runtime_versions(),
            "artifact": artifact.name,
            "sha256": cls.calculate_checksum(
                artifact
            )
        })

        manifest.write_text(
            json.dumps(
                metadata,
                indent=2
            ),
            encoding="utf-8"
        )

        return artifact

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        trusted: bool = False
    ) -> PreprocessingPipeline:

        if not trusted:

            raise PermissionError(
                "Only trusted pipeline artifacts "
                "may be loaded"
            )

        directory = Path(directory)

        artifact = directory / "pipeline.joblib"

        manifest = directory / "metadata.json"

        metadata = json.loads(
            manifest.read_text(
                encoding="utf-8"
            )
        )

        actual_checksum = (
            cls.calculate_checksum(artifact)
        )

        if actual_checksum != metadata["sha256"]:

            raise ValueError(
                "Pipeline checksum mismatch"
            )

        if metadata["runtime"] != (
            cls.runtime_versions()
        ):

            raise RuntimeError(
                "Pipeline runtime version mismatch"
            )

        pipeline = joblib.load(artifact)

        if not isinstance(
            pipeline,
            PreprocessingPipeline
        ):

            raise TypeError(
                "Invalid pipeline artifact"
            )

        loaded_metadata = pipeline.metadata()

        for field in (
            "name",
            "version",
            "input_features",
            "output_features",
            "configuration"
        ):

            if loaded_metadata[field] != metadata[field]:

                raise ValueError(
                    f"Metadata mismatch: {field}"
                )

        return pipeline