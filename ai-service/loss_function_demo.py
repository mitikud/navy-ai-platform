import numpy as np

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)

from navy_ai.loss_function_engine import (
    LossFunctionEngine
)

from navy_ai.loss_models import (
    LossConfig,
    LossType
)


def regression_demo():

    actual = [100, 200, 300]

    predicted = [120, 180, 350]

    methods = [
        LossType.MAE,
        LossType.MSE,
        LossType.RMSE,
        LossType.HUBER
    ]

    print("\nREGRESSION LOSSES")

    for method in methods:

        engine = LossFunctionEngine(
            LossConfig(
                loss_type=method,
                delta=10
            )
        )

        report = engine.evaluate(
            actual,
            predicted
        )

        print(report.model_dump_json())


def classification_demo():

    X = np.array([
        [0.2, 0, 0, 0.1],
        [0.8, 1, 1, 0.6],
        [0.3, 0, 0, 0.2],
        [0.9, 1, 1, 0.8]
    ])

    weights = np.array([
        0.5, 1.2, 0.8, 1.5
    ])

    bias = -2.0

    actual = np.array([
        0, 1, 0, 1
    ])

    logits = HypothesisEngine.linear(
        X,
        weights,
        bias
    )

    probabilities = (
        HypothesisEngine.sigmoid(logits)
    )

    probability_loss = (
        LossFunctionEngine.binary_cross_entropy(
            actual,
            probabilities
        )
    )

    logit_loss = (
        LossFunctionEngine.binary_cross_entropy_from_logits(
            actual,
            logits
        )
    )

    print("\nCLASSIFICATION")

    print("Logits:", logits)

    print("Probabilities:", probabilities)

    print("Probability loss:", probability_loss)

    print("Logit loss:", logit_loss)

    np.testing.assert_allclose(
        probability_loss,
        logit_loss,
        atol=1e-12
    )


def multiclass_demo():

    logits = np.array([
        [1.0, 2.0, 4.0],
        [4.0, 1.0, 2.0],
        [1.0, 4.0, 2.0]
    ])

    actual = np.array([
        2, 0, 1
    ])

    probabilities = (
        HypothesisEngine.softmax(logits)
    )

    probability_loss = (
        LossFunctionEngine.categorical_cross_entropy(
            actual,
            probabilities
        )
    )

    logit_loss = (
        LossFunctionEngine.categorical_cross_entropy_from_logits(
            actual,
            logits
        )
    )

    print("\nMULTICLASS CLASSIFICATION")

    print("Probabilities:")

    print(probabilities)

    print("Probability loss:", probability_loss)

    print("Logit loss:", logit_loss)

    np.testing.assert_allclose(
        probability_loss,
        logit_loss,
        atol=1e-12
    )


def main() -> None:

    regression_demo()

    classification_demo()

    multiclass_demo()

    print("\nSUCCESS: Loss functions verified")


if __name__ == "__main__":
    main()