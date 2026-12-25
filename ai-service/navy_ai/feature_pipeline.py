from enum import Enum

from navy_ai.feature_scaling import (
    BaseScaler,
    MinMaxScaler,
    StandardScaler,
    RobustScaler
)

from navy_ai.statistics_math import (
    validate_values
)

class ScalingMethod(str, Enum):

    MIN_MAX = "MIN_MAX"

    STANDARD = "STANDARD"

    ROBUST = "ROBUST"

FeatureData = dict[str, list[float]]

class FeaturePipeline:

    def __init__(
        self,
        configuration: dict[str, ScalingMethod]
    ):

        if not configuration:
            raise ValueError(
                "Configuration cannot be empty"
            )

        self._configuration = configuration.copy()

        self._scalers: dict[str, BaseScaler] = {}

        self._fitted = False

    def _create_scaler(
        self,
        method: ScalingMethod
    ) -> BaseScaler:

        match method:

            case ScalingMethod.MIN_MAX:
                return MinMaxScaler()

            case ScalingMethod.STANDARD:
                return StandardScaler()

            case ScalingMethod.ROBUST:
                return RobustScaler()

            case _:
                raise ValueError(
                    f"Unsupported scaling method: {method}"
                )

    def _validate_features(
        self,
        data: FeatureData
    ) -> None:

        if set(data) != set(self._configuration):
            raise ValueError(
                "Dataset does not match configured features"
            )

        for values in data.values():

            validate_values(values)

        lengths = {
            len(values)
            for values in data.values()
        }

        if len(lengths) != 1:
            raise ValueError(
                "All features must have equal lengths"
            )

    def fit(
        self,
        data: FeatureData
    ) -> "FeaturePipeline":

        self._validate_features(data)

        scalers: dict[str, BaseScaler] = {}

        for name, method in self._configuration.items():

            scaler = self._create_scaler(method)

            scaler.fit(data[name])

            scalers[name] = scaler

        self._scalers = scalers

        self._fitted = True

        return self

    def transform(
        self,
        data: FeatureData
    ) -> FeatureData:

        if not self._fitted:
            raise RuntimeError(
                "Pipeline must be fitted first"
            )

        self._validate_features(data)

        return {
            name: scaler.transform(data[name])
            for name, scaler in self._scalers.items()
        }

    def fit_transform(
        self,
        data: FeatureData
    ) -> FeatureData:

        return self.fit(data).transform(data)

    def inverse_transform(
        self,
        data: FeatureData
    ) -> FeatureData:

        if not self._fitted:
            raise RuntimeError(
                "Pipeline must be fitted first"
            )

        self._validate_features(data)

        return {
            name: scaler.inverse_transform(data[name])
            for name, scaler in self._scalers.items()
        }

    def to_matrix(
        self,
        data: FeatureData
    ) -> list[list[float]]:

        self._validate_features(data)

        columns = [
            data[name]
            for name in self._configuration
        ]

        return [
            list(row)
            for row in zip(*columns)
        ]

    @property
    def feature_names(self) -> list[str]:

        return list(self._configuration)