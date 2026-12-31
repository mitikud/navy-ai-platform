import numpy as np
import pandas as pd

from sklearn.dummy import (
    DummyClassifier,
    DummyRegressor
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from navy_ai.ml_models import (
    MLTask,
    BaselineConfig,
    ClassificationReport,
    RegressionReport
)


class BaselineEngine:

    FORBIDDEN_FEATURES = {
        "is_fraud",
        "transaction_id",
        "customer_id",
        "timestamp"
    }

    def __init__(
        self,
        config: BaselineConfig
    ):

        self.config = config

        self._reset()

    def _reset(self):

        self._model = None

        self._columns = None

        self._training_rows = 0

    def _require_fitted(self):

        if self._model is None:

            raise RuntimeError(
                "Model must be fitted first"
            )

    def _validate_features(
        self,
        X: pd.DataFrame
    ) -> np.ndarray:

        if not isinstance(X, pd.DataFrame):

            raise TypeError(
                "Expected a pandas DataFrame"
            )

        if X.empty:

            raise ValueError(
                "Features cannot be empty"
            )

        if not X.columns.is_unique:

            raise ValueError(
                "Duplicate feature columns"
            )

        if not X.index.is_unique:

            raise ValueError(
                "Duplicate row identifiers"
            )

        forbidden = (
            set(X.columns)
            & self.FORBIDDEN_FEATURES
        )

        if forbidden:

            raise ValueError(
                f"Forbidden features: "
                f"{sorted(forbidden)}"
            )

        for column in X.columns:

            if (
                not pd.api.types.is_numeric_dtype(
                    X[column]
                )
                or pd.api.types.is_complex_dtype(
                    X[column]
                )
            ):

                raise ValueError(
                    f"Non-numeric feature: {column}"
                )

        if self._columns is not None:

            if set(X.columns) != set(
                self._columns
            ):

                raise ValueError(
                    "Feature schema mismatch"
                )

            X = X[self._columns]

        values = X.to_numpy(
            dtype=np.float64,
            na_value=np.nan
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Features must be finite"
            )

        return values

    def _validate_target(
        self,
        X,
        y,
        *,
        training=False
    ):

        if isinstance(y, pd.Series):

            if not X.index.equals(y.index):

                raise ValueError(
                    "Feature and target indexes differ"
                )

        target = np.asarray(y)

        if target.ndim != 1:

            raise ValueError(
                "Target must be one-dimensional"
            )

        if len(target) != len(X):

            raise ValueError(
                "Target length mismatch"
            )

        if pd.isna(target).any():

            raise ValueError(
                "Target contains missing values"
            )

        if self.config.task == MLTask.CLASSIFICATION:

            if not np.isin(target, [0, 1]).all():

                raise ValueError(
                    "Expected binary labels"
                )

            target = target.astype(int)

            if training and len(
                np.unique(target)
            ) != 2:

                raise ValueError(
                    "Training requires both classes"
                )

        else:

            if (
                not pd.api.types.is_numeric_dtype(
                    target.dtype
                )
                or pd.api.types.is_complex_dtype(
                    target.dtype
                )
            ):

                raise ValueError(
                    "Regression target must be real numeric"
                )

            target = target.astype(float)

            if not np.isfinite(target).all():

                raise ValueError(
                    "Target must be finite"
                )

        return target

    def fit(
        self,
        X: pd.DataFrame,
        y
    ) -> "BaselineEngine":

        # Invalidate any previous fitted state.
        self._reset()

        values = self._validate_features(X)

        target = self._validate_target(
            X,
            y,
            training=True
        )

        if self.config.task == MLTask.CLASSIFICATION:

            model = DummyClassifier(
                strategy=self.config.strategy.value,
                random_state=self.config.random_state
            )

        else:

            model = DummyRegressor(
                strategy=self.config.strategy.value
            )

        model.fit(values, target)

        self._model = model

        self._columns = X.columns.tolist()

        self._training_rows = len(X)

        return self

    def predict(
        self,
        X: pd.DataFrame
    ) -> pd.Series:

        self._require_fitted()

        values = self._validate_features(X)

        predictions = self._model.predict(
            values
        )

        return pd.Series(
            predictions,
            index=X.index,
            name="prediction"
        )

    def predict_proba(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        if self.config.task != MLTask.CLASSIFICATION:

            raise RuntimeError(
                "Probabilities require classification"
            )

        values = self._validate_features(X)

        probabilities = (
            self._model.predict_proba(values)
        )

        return pd.DataFrame(
            probabilities,
            index=X.index,
            columns=[
                f"class_{label}"
                for label in self._model.classes_
            ]
        )

    def evaluate(
        self,
        X: pd.DataFrame,
        y
    ):

        self._require_fitted()

        target = self._validate_target(X, y)

        if self.config.task == MLTask.CLASSIFICATION:

            # Generate probabilities once so stochastic
            # strategies use a consistent realization.
            probabilities = self.predict_proba(X)

            predictions = (
                probabilities.to_numpy().argmax(axis=1)
            )

            scores = probabilities[
                "class_1"
            ].to_numpy()

            tn, fp, fn, tp = confusion_matrix(
                target,
                predictions,
                labels=[0, 1]
            ).ravel()

            both_classes = (
                len(np.unique(target)) == 2
            )

            return ClassificationReport(
                sample_count=len(target),

                accuracy=accuracy_score(
                    target,
                    predictions
                ),

                precision=precision_score(
                    target,
                    predictions,
                    zero_division=0
                ),

                recall=recall_score(
                    target,
                    predictions,
                    zero_division=0
                ),

                f1=f1_score(
                    target,
                    predictions,
                    zero_division=0
                ),

                balanced_accuracy=(
                    balanced_accuracy_score(
                        target,
                        predictions
                    )
                    if both_classes
                    else None
                ),

                average_precision=(
                    average_precision_score(
                        target,
                        scores
                    )
                    if both_classes
                    else None
                ),

                true_positive=int(tp),

                true_negative=int(tn),

                false_positive=int(fp),

                false_negative=int(fn)
            )

        predictions = self.predict(X)

        mse = mean_squared_error(
            target,
            predictions
        )

        return RegressionReport(
            sample_count=len(target),

            mae=mean_absolute_error(
                target,
                predictions
            ),

            mse=mse,

            rmse=float(np.sqrt(mse)),

            r2=(
                r2_score(
                    target,
                    predictions
                )
                if (
                    len(target) >= 2
                    and np.ptp(target) > 0
                )
                else None
            )
        )

    def metadata(self) -> dict:

        self._require_fitted()

        return {
            "task": self.config.task.value,

            "strategy": self.config.strategy.value,

            "training_rows": self._training_rows,

            "features": self._columns.copy(),

            "feature_count": len(self._columns),

            "configuration": (
                self.config.model_dump(mode="json")
            )
        }