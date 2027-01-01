import numpy as np

from navy_ai.gradient_engine import (
    GradientEngine
)

from navy_ai.hypothesis_engine import (
    HypothesisEngine
)

from navy_ai.loss_function_engine import (
    LossFunctionEngine
)

from navy_ai.optimization_models import (
    OptimizationConfig,
    OptimizationResult,
    OptimizerType,
    ObjectiveType,
    StopReason,
    EpochRecord
)


class OptimizationEngine:

    def __init__(
        self,
        config: OptimizationConfig
    ):

        self.config = config

    def _calculate_loss(
        self,
        X,
        y,
        parameters
    ):

        logits = HypothesisEngine.linear(
            X,
            parameters[:-1],
            parameters[-1]
        )

        if self.config.objective == ObjectiveType.MSE:

            return LossFunctionEngine.mse(
                y, logits
            )

        return (
            LossFunctionEngine
            .binary_cross_entropy_from_logits(
                y, logits
            )
        )

    def _calculate_gradient(
        self,
        X,
        y,
        parameters
    ):

        dw, db = GradientEngine.calculate(
            self.config.objective,
            X,
            y,
            parameters[:-1],
            parameters[-1]
        )

        return np.concatenate([
            dw,
            np.array([db])
        ])

    def _update(
        self,
        parameters,
        gradient,
        first_moment,
        second_moment,
        step
    ):

        config = self.config

        method = config.optimizer

        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise"
        ):

            if method == OptimizerType.GRADIENT_DESCENT:

                direction = gradient

            elif method == OptimizerType.MOMENTUM:

                first_moment = (
                    config.beta1 * first_moment
                    + (1 - config.beta1) * gradient
                )

                direction = first_moment

            elif method == OptimizerType.RMSPROP:

                second_moment = (
                    config.beta2 * second_moment
                    + (1 - config.beta2) * gradient ** 2
                )

                direction = gradient / (
                    np.sqrt(second_moment)
                    + config.epsilon
                )

            elif method == OptimizerType.ADAM:

                first_moment = (
                    config.beta1 * first_moment
                    + (1 - config.beta1) * gradient
                )

                second_moment = (
                    config.beta2 * second_moment
                    + (1 - config.beta2) * gradient ** 2
                )

                m_hat = first_moment / (
                    1 - config.beta1 ** step
                )

                v_hat = second_moment / (
                    1 - config.beta2 ** step
                )

                direction = m_hat / (
                    np.sqrt(v_hat)
                    + config.epsilon
                )

            else:

                raise ValueError(
                    f"Unsupported optimizer: {method}"
                )

            updated = (
                parameters
                - config.learning_rate * direction
            )

        if not all(
            np.isfinite(array).all()
            for array in (
                updated,
                first_moment,
                second_moment
            )
        ):

            raise FloatingPointError(
                "Optimizer produced non-finite state"
            )

        return (
            updated,
            first_moment,
            second_moment
        )

    def fit(
        self,
        X,
        y,
        X_validation=None,
        y_validation=None,
        initial_weights=None,
        initial_bias=0.0
    ) -> OptimizationResult:

        X, y = GradientEngine.validate_data(X, y)

        config = self.config

        if (
            (X_validation is None)
            != (y_validation is None)
        ):

            raise ValueError(
                "Both validation features and labels are required"
            )

        has_validation = X_validation is not None

        if has_validation:

            X_validation, y_validation = (
                GradientEngine.validate_data(
                    X_validation,
                    y_validation
                )
            )

            if X_validation.shape[1] != X.shape[1]:

                raise ValueError(
                    "Validation feature count mismatch"
                )

        if config.patience is not None and not has_validation:

            raise ValueError(
                "Early stopping requires validation data"
            )

        if config.objective == (
            ObjectiveType.BINARY_CROSS_ENTROPY
        ):

            if not np.isin(y, [0, 1]).all():

                raise ValueError(
                    "Invalid binary training labels"
                )

            if len(np.unique(y)) != 2:

                raise ValueError(
                    "Training requires both binary classes"
                )

            if (
                has_validation
                and not np.isin(
                    y_validation, [0, 1]
                ).all()
            ):

                raise ValueError(
                    "Invalid binary validation labels"
                )

        feature_count = X.shape[1]

        if initial_weights is None:

            weights = np.zeros(
                feature_count,
                dtype=np.float64
            )

        else:

            weights = HypothesisEngine._validate_array(
                initial_weights,
                "Initial weights"
            )

            if weights.shape != (feature_count,):

                raise ValueError(
                    "Initial weight shape mismatch"
                )

        bias = HypothesisEngine._validate_array(
            initial_bias,
            "Initial bias"
        )

        if bias.ndim != 0:

            raise ValueError(
                "Initial bias must be scalar"
            )

        parameters = np.concatenate([
            weights,
            [float(bias)]
        ])

        first_moment = np.zeros_like(parameters)

        second_moment = np.zeros_like(parameters)

        rng = np.random.default_rng(
            config.random_state
        )

        batch_size = (
            len(X)
            if config.batch_size is None
            else min(config.batch_size, len(X))
        )

        history = []

        step = 0

        best_loss = float("inf")

        best_epoch = 0

        best_parameters = parameters.copy()

        patience_reference = float("inf")

        waiting = 0

        stop_reason = StopReason.MAX_EPOCHS

        for epoch in range(
            1,
            config.epochs + 1
        ):

            indices = (
                rng.permutation(len(X))
                if config.shuffle
                else np.arange(len(X))
            )

            for start in range(
                0,
                len(X),
                batch_size
            ):

                batch = indices[
                    start:start + batch_size
                ]

                gradient = self._calculate_gradient(
                    X[batch],
                    y[batch],
                    parameters
                )

                if config.gradient_clip_norm is not None:

                    gradient = GradientEngine.clip_gradient(
                        gradient,
                        config.gradient_clip_norm
                    )

                step += 1

                (
                    parameters,
                    first_moment,
                    second_moment
                ) = self._update(
                    parameters,
                    gradient,
                    first_moment,
                    second_moment,
                    step
                )

            training_loss = self._calculate_loss(
                X, y, parameters
            )

            validation_loss = None

            if has_validation:

                validation_loss = self._calculate_loss(
                    X_validation,
                    y_validation,
                    parameters
                )

            monitored_loss = (
                validation_loss
                if has_validation
                else training_loss
            )

            full_gradient = self._calculate_gradient(
                X, y, parameters
            )

            gradient_norm = (
                GradientEngine.gradient_norm(
                    full_gradient
                )
            )

            history.append(
                EpochRecord(
                    epoch=epoch,
                    training_loss=training_loss,
                    validation_loss=validation_loss,
                    gradient_norm=gradient_norm,
                    parameter_updates=step
                )
            )

            # Track the actual best observed loss.
            if monitored_loss < best_loss:

                best_loss = monitored_loss

                best_epoch = epoch

                best_parameters = parameters.copy()

            # Patience uses a separate improvement threshold.
            if (
                monitored_loss
                < patience_reference - config.min_delta
            ):

                patience_reference = monitored_loss

                waiting = 0

            else:

                waiting += 1

            if (
                gradient_norm
                <= config.gradient_tolerance
            ):

                stop_reason = StopReason.CONVERGED

                break

            if (
                config.patience is not None
                and waiting >= config.patience
            ):

                stop_reason = StopReason.EARLY_STOPPING

                break

        final_parameters = (
            best_parameters
            if config.restore_best_weights
            else parameters
        )

        return OptimizationResult(
            weights=tuple(
                final_parameters[:-1].tolist()
            ),
            bias=float(final_parameters[-1]),
            epochs_completed=len(history),
            best_epoch=best_epoch,
            best_loss=best_loss,
            stop_reason=stop_reason,
            history=tuple(history)
        )