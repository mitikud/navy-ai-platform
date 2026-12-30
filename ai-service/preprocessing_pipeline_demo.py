from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from navy_ai.pipeline_models import PipelineConfig

from navy_ai.preprocessing_pipeline import (
    PreprocessingPipeline
)

from navy_ai.pipeline_registry import (
    PipelineRegistry
)

from navy_ai.selection_models import (
    SelectionConfig,
    SelectionMethod
)


def main() -> None:

    X_train = pd.DataFrame({
        "amount_cents": [
            10000,
            20000,
            np.nan,
            40000,
            50000,
            900000,
            1000000,
            1500000
        ],
        "count_1h": [
            1, 2, 3, 4, 5, 20, 25, 30
        ],
        "channel": [
            "MOBILE",
            "WEB",
            "MOBILE",
            "BRANCH",
            None,
            "WEB",
            "MOBILE",
            "WEB"
        ],
        "new_device": [
            0, 0, 0, 0, 0, 1, 1, 1
        ]
    })

    y_train = pd.Series(
        [0, 0, 0, 0, 0, 1, 1, 1],
        index=X_train.index
    )

    X_test = pd.DataFrame({
        "amount_cents": [
            np.nan,
            5000000
        ],
        "count_1h": [
            2,
            50
        ],
        "channel": [
            "ATM",
            "MOBILE"
        ],
        "new_device": [
            0,
            1
        ]
    }, index=[1001, 1002])

    config = PipelineConfig(
        numerical_features=(
            "amount_cents",
            "count_1h"
        ),
        categorical_features=(
            "channel",
        ),
        binary_features=(
            "new_device",
        ),
        outlier_features=(
            "amount_cents",
        ),
        log_features=(
            "amount_cents",
            "count_1h"
        ),
        selection=SelectionConfig(
            method=SelectionMethod.VARIANCE,
            variance_threshold=0.0
        )
    )

    pipeline = PreprocessingPipeline(
        config
    )

    train_processed = pipeline.fit_transform(
        X_train,
        y_train
    )

    test_processed = pipeline.transform(
        X_test
    )

    print("Training features:")
    print(train_processed)

    print("\nTesting features:")
    print(test_processed)

    print("\nPipeline metadata:")
    print(pipeline.metadata())

    for name, report in pipeline.reports().items():

        print(f"\nReport: {name}")

        print(report)

    # Temporary directory makes the demo repeatable.
    with TemporaryDirectory() as temporary:

        destination = Path(temporary)

        artifact = PipelineRegistry.save(
            pipeline,
            destination
        )

        print("\nSaved artifact:")
        print(artifact)

        loaded = PipelineRegistry.load(
            destination,
            trusted=True
        )

        restored = loaded.transform(
            X_test
        )

        pd.testing.assert_frame_equal(
            test_processed,
            restored
        )

        print(
            "\nSUCCESS: "
            "Training and inference pipeline "
            "serialization verified"
        )


if __name__ == "__main__":
    main()