# NavyAI Machine Learning Engine

## AI-108 - Machine Learning Fundamentals

### Part 1 - Foundations and Baseline Models

- Traditional programming versus machine learning
- Supervised and unsupervised learning
- Features, labels and predictions
- Training and inference
- Regression and classification
- Classification baseline models
- Regression baseline models
- Class imbalance
- Confusion matrix and evaluation metrics

### Enterprise Components

- MLTask
- BaselineStrategy
- BaselineConfig
- ClassificationReport
- RegressionReport
- BaselineEngine

### Enterprise Capabilities

- Feature schema validation
- Target alignment validation
- Binary classification baselines
- Regression baselines
- Classification probability estimates
- Evaluation reports
- Training metadata
- Preprocessing pipeline integration

### Testing

25 baseline engine unit tests.

### Assignment

Establish fraud detection reference performance
using the enterprise preprocessed banking datasets.

## Part 2 - Hypothesis Functions and Loss Functions

### Mathematical Foundations

- Linear hypothesis functions
- Model weights and biases
- Parameters and hyperparameters
- Nonlinear hypothesis functions
- Sigmoid and softmax
- Empirical risk minimization

### Loss Functions

- Mean absolute error
- Mean squared error
- Root mean squared error
- Huber loss
- Binary cross-entropy
- Categorical cross-entropy
- Numerically stable logit-based losses

### Enterprise Components

- HypothesisEngine
- LossType
- LossConfig
- LossReport
- LossFunctionEngine

### Testing

- Mathematical correctness
- Input dimension validation
- Probability validation
- Numerical stability
- Extreme logit handling
- Comparison with scikit-learn

### Enterprise Assignment

Compare fraud probability prediction scenarios
using binary cross-entropy and Brier score.

Oracle scenarios are demonstrations only and
must not be treated as deployable models.