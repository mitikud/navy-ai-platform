# NavyAI - Data Preprocessing

## AI-107

Enterprise machine learning data preparation.

## Part 1

- Feature and target separation
- Numerical and categorical feature identification
- Missing data analysis
- Mean and median imputation
- Constant categorical imputation
- Fit and transform lifecycle
- Training and testing data isolation
- Data leakage prevention

## Enterprise Components

MissingValueHandler:

- Dataset validation
- Numerical median imputation
- Categorical missing value handling
- Data quality reporting
- Automated unit testing

## Part 2 - Outlier Detection

- Z-score detection
- Interquartile range
- Percentile clipping
- Winsorization
- Isolation Forest
- Local Outlier Factor
- Multivariate anomaly detection
- Training-only boundary estimation
- Outlier flagging
- Data leakage prevention

## Enterprise Components

OutlierHandler:

- Configurable statistical detection
- Fitted feature boundaries
- Non-destructive outlier flagging
- Optional feature clipping
- Data quality reporting
- Automated unit testing

## Part 3 - Categorical Encoding

- Nominal and ordinal variables
- Label encoding
- One-hot encoding
- Dummy variable encoding
- Ordinal encoding
- Frequency encoding
- Target encoding and smoothing
- High-cardinality features
- Feature hashing
- Missing and unknown categories
- Data leakage prevention

## Enterprise Components

CategoricalEncoder:

- Configurable encoding strategies
- Training-only category learning
- Stable numerical feature schema
- Explicit unknown category handling
- Missing category handling
- Categorical data quality reporting
- Automated unit testing

## Practical Assignment

Banking categorical feature preparation:

- Customer and transaction integration
- Chronological dataset splitting
- Categorical feature transformation
- Target separation
- CSV feature export

## Part 4 - Advanced Feature Scaling

### Mathematical Concepts

- Standardization
- Min-max scaling
- Robust scaling
- Maximum absolute scaling
- L1 normalization
- L2 normalization
- Logarithmic transformation
- Box-Cox transformation
- Yeo-Johnson transformation
- Quantile transformation
- Power transformation

### Enterprise Components

FeatureTransformer:

- Configurable transformation strategies
- Training-only parameter estimation
- Numerical schema validation
- Transformation domain validation
- Stable feature ordering
- Supported inverse transformations
- Transformation reporting
- Automated unit testing

### Practical Assignment

Banking numerical feature preparation:

- Chronological training/validation/test split
- Numerical feature transformation
- Binary feature preservation
- Target separation
- Transaction identity preservation
- CSV feature export
- Transformation reports