import inspect
import math

from sklearn.linear_model import LogisticRegression


def create_l1_logistic_regression(
    regularization_c: float = 0.1,
    random_state: int = 42
) -> LogisticRegression:

    if (
        not math.isfinite(regularization_c)
        or regularization_c <= 0
    ):

        raise ValueError(
            "regularization_c must be finite and positive"
        )

    parameters = inspect.signature(
        LogisticRegression
    ).parameters

    kwargs = {
        "solver": "saga",
        "max_iter": 10000,
        "tol": 1e-4,
        "random_state": random_state
    }

    if "alpha" in parameters:

        # Newer API observed in your environment.
        kwargs["alpha"] = (
            1.0 / regularization_c
        )

        kwargs["l1_ratio"] = 1.0

    elif (
        "penalty" in parameters
        and parameters["penalty"].default
        != "deprecated"
    ):

        # Older scikit-learn API.
        kwargs["C"] = regularization_c

        kwargs["penalty"] = "l1"

    elif "l1_ratio" in parameters:

        # Transitional API.
        kwargs["C"] = regularization_c

        kwargs["l1_ratio"] = 1.0

    else:

        raise RuntimeError(
            "Unsupported LogisticRegression API"
        )

    return LogisticRegression(**kwargs)