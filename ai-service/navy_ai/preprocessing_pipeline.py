import numpy as np
import pandas as pd

from navy_ai.pipeline_models import PipelineConfig

from navy_ai.pipeline_transformers import (
    FeatureSchemaValidator,
    NumericalImputer
)

from navy_ai.outlier_handler import OutlierHandler

from navy_ai.outlier_models import (
    OutlierConfig,
    OutlierMethod
)

from navy_ai.categorical_encoder import (
    CategoricalEncoder
)

from navy_ai.encoding_models import (
    EncodingConfig,
    EncodingMethod
)

from navy_ai.feature_transformer import (
    FeatureTransformer
)

from navy_ai.transformation_models import (
    TransformationConfig,
    TransformationMethod
)

from navy_ai.feature_selector import FeatureSelector

from navy_ai.dimensionality_reducer import (
    DimensionalityReducer
)


class PreprocessingPipeline:

    def __init__(
        self,
        config: PipelineConfig
    ):

        self.config = config

        self._validator = FeatureSchemaValidator(
            config
        )

        self._reset()

    def _reset(self):

        self._imputer = None

        self._outlier_handler = None

        self._encoder = None

        self._transformer = None

        self._selector = None

        self._reducer = None

        self._output_features = None

        self._training_rows = 0

        self._fitted = False

    def _require_fitted(self):

        if not self._fitted:

            raise RuntimeError(
                "Pipeline must be fitted first"
            )

    @staticmethod
    def _validate_target(X, y):

        if y is None:
            return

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

        if not np.isin(target, [0, 1]).all():

            raise ValueError(
                "Invalid binary target"
            )

    def _fit_imputer(self, X):

        if self.config.numerical_features:

            self._imputer = NumericalImputer(
                columns=self.config.numerical_features
            )

            X = self._imputer.fit_transform(X)

        return X

    def _fit_outliers(self, X):

        if self.config.outlier_features:

            self._outlier_handler = OutlierHandler(
                columns=list(
                    self.config.outlier_features
                ),
                config=OutlierConfig(
                    method=OutlierMethod.IQR,
                    iqr_multiplier=(
                        self.config.outlier_multiplier
                    )
                )
            )

            self._outlier_handler.fit(X)

            # Preserve original amounts.
            # Add anomaly flags instead of clipping.
            X = self._outlier_handler.flag(X)

        return X

    def _fit_encoder(self, X):

        if not self.config.categorical_features:
            return None

        configurations = [

            EncodingConfig(
                column=column,
                method=EncodingMethod.ONE_HOT
            )

            for column
            in self.config.categorical_features
        ]

        self._encoder = CategoricalEncoder(
            configurations
        )

        return self._encoder.fit_transform(X)

    def _fit_scaler(self, X):

        if not self.config.numerical_features:
            return None

        configurations = []

        for column in self.config.numerical_features:

            method = (
                TransformationMethod.LOG1P
                if column in self.config.log_features
                else TransformationMethod.ROBUST
            )

            configurations.append(
                TransformationConfig(
                    column=column,
                    method=method
                )
            )

        self._transformer = FeatureTransformer(
            configurations
        )

        return self._transformer.fit_transform(X)

    def _combine_features(
        self,
        X,
        numerical,
        categorical
    ):

        parts = []

        if numerical is not None:
            parts.append(numerical)

        if categorical is not None:
            parts.append(categorical)

        if self.config.binary_features:

            parts.append(
                X[list(self.config.binary_features)]
            )

        if self.config.outlier_features:

            flag_columns = [

                f"{column}_is_outlier"

                for column
                in self.config.outlier_features
            ]

            flag_columns.append("has_outlier")

            parts.append(X[flag_columns])

        result = pd.concat(
            parts,
            axis=1
        )

        if not result.columns.is_unique:

            raise ValueError(
                "Generated feature name collision"
            )

        values = result.to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Nonfinite processed features"
            )

        return result

    def fit(
        self,
        X: pd.DataFrame,
        y=None
    ) -> "PreprocessingPipeline":

        # Remove previous fitted state.
        self._reset()

        try:

            working = self._validator.validate(X)

            self._validate_target(working, y)

            # Stage 1: Missing value imputation.
            working = self._fit_imputer(working)

            # Stage 2: Outlier flagging.
            working = self._fit_outliers(working)

            # Stage 3: Categorical encoding.
            categorical = self._fit_encoder(
                working
            )

            # Stage 4: Numerical scaling.
            numerical = self._fit_scaler(
                working
            )

            # Stage 5: Combine feature groups.
            processed = self._combine_features(
                working,
                numerical,
                categorical
            )

            # Stage 6: Optional feature selection.
            if self.config.selection is not None:

                self._selector = FeatureSelector(
                    self.config.selection
                )

                processed = (
                    self._selector.fit_transform(
                        processed,
                        y
                    )
                )

            # Stage 7: Optional reduction.
            if self.config.reduction is not None:

                self._reducer = DimensionalityReducer(
                    self.config.reduction
                )

                processed = (
                    self._reducer.fit_transform(
                        processed
                    )
                )

            self._output_features = (
                processed.columns.tolist()
            )

            self._training_rows = len(X)

            self._fitted = True

            return self

        except Exception:

            # Never expose partially fitted state.
            self._reset()

            raise

    def transform(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:

        self._require_fitted()

        working = self._validator.validate(X)

        if self._imputer is not None:

            working = self._imputer.transform(
                working
            )

        if self._outlier_handler is not None:

            working = self._outlier_handler.flag(
                working
            )

        categorical = None

        if self._encoder is not None:

            categorical = self._encoder.transform(
                working
            )

        numerical = None

        if self._transformer is not None:

            numerical = self._transformer.transform(
                working
            )

        processed = self._combine_features(
            working,
            numerical,
            categorical
        )

        if self._selector is not None:

            processed = self._selector.transform(
                processed
            )

        if self._reducer is not None:

            processed = self._reducer.transform(
                processed
            )

        if processed.columns.tolist() != (
            self._output_features
        ):

            raise RuntimeError(
                "Output feature schema changed"
            )

        if not processed.index.equals(X.index):

            raise RuntimeError(
                "Output row alignment changed"
            )

        return processed

    def fit_transform(
        self,
        X: pd.DataFrame,
        y=None
    ) -> pd.DataFrame:

        return self.fit(X, y).transform(X)

    @property
    def output_features(self) -> list[str]:

        self._require_fitted()

        return self._output_features.copy()

    def metadata(self) -> dict:

        self._require_fitted()

        return {
            "name": self.config.name,
            "version": self.config.version,
            "training_rows": self._training_rows,
            "input_features": list(
                self.config.input_features
            ),
            "output_features": (
                self.output_features
            ),
            "input_feature_count": len(
                self.config.input_features
            ),
            "output_feature_count": len(
                self.output_features
            ),
            "configuration": self.config.model_dump(
                mode="json"
            )
        }

    def reports(self) -> dict[str, pd.DataFrame]:

        self._require_fitted()

        reports = {}

        if self._imputer is not None:

            reports["imputation"] = (
                self._imputer.report()
            )

        if self._selector is not None:

            reports["feature_selection"] = (
                self._selector.report()
            )

        if self._reducer is not None:

            reports["explained_variance"] = (
                self._reducer.explained_variance_report()
            )

            reports["component_weights"] = (
                self._reducer.component_report()
            )

        return reports