# AI-106 — NumPy and Pandas

## Objective

Build foundational numerical computing and
data processing skills for AI engineering.

## NumPy Foundations

- NumPy introduction
- Array creation
- Multidimensional arrays
- Shape and dimensions
- Memory representation
- Strides
- Numerical data types
- Vector operations
- Matrix multiplication
- Statistical operations

## Project Integration

Reusable NumPy numerical engine implemented
inside the navy_ai package.

## Quality Assurance

- Pytest unit tests
- Ruff static analysis
- Python syntax validation
- GitHub Actions smoke tests
- Code coverage reporting

## NumPy Array Manipulation

- Indexing and slicing
- Boolean masking
- Advanced integer indexing
- Reshaping and transposing
- Stacking and concatenation
- Dataset splitting and batching
- Copies and shared memory
- Banking dataset manipulation engine
- Automated unit and smoke testing

## Advanced NumPy

- Vectorization and broadcasting
- Universal functions
- Matrix multiplication
- Linear algebra
- Eigenvalues and eigenvectors
- Principal Component Analysis
- Statistical operations
- Performance benchmarking

## Vectorized AI Computing Engine

- Batch embedding normalization
- Cosine similarity matrices
- Vectorized activation functions
- Numerically stable softmax
- Dense neural network forward propagation
- Least-squares linear regression
- Feature standardization
- Batch document retrieval

## Quality Assurance

- Unit testing
- Regression testing
- Ruff static analysis
- GitHub Actions smoke tests
- Code coverage reporting

## Random Number Generation

- Modern NumPy Generator API
- Random seeds and reproducibility
- Independent random streams
- Uniform distributions
- Normal and lognormal distributions
- Bernoulli and binomial distributions
- Poisson distributions
- Weighted random sampling
- Training, validation, and testing splits
- Memory optimization and numerical precision

## Synthetic Banking Data Generator

The generator creates fictional customer and transaction
datasets for AI development and testing.

Features:

- Configurable dataset sizes
- Reproducible generation
- Synthetic fraud labels
- Simulated behavioral features
- Missing values
- Duplicate transactions
- Statistical anomalies
- CSV export
- Dataset provenance metadata
- Automated unit testing

The generated data does not represent actual customers
or actual financial institution fraud patterns.

## Generate datasets

From the repository root:

    python ai-service/synthetic_data_demo.py

Generated files are stored in:

    data/raw/synthetic/


## Pandas Fundamentals

- Series and DataFrames
- Index alignment
- Label and positional indexing
- Nullable data types
- Categorical memory optimization
- CSV and JSON ingestion
- Chunk-based data processing
- Boolean filtering
- Sorting and ranking
- Column transformations
- Exploratory data analysis

## Banking Data Explorer

Reusable components for:

- Banking dataset ingestion
- Required column validation
- Dataset profiling
- Missing value detection
- Duplicate detection
- Transaction filtering
- Transaction statistics
- Time-based feature engineering
- JSON profile export

All datasets are synthetic and intended for education.

## Advanced Pandas - Part 1

- GroupBy and split-apply-combine
- Named aggregation
- Multi-column grouping
- SQL-style joins
- Join cardinality validation
- Referential integrity
- Vertical and horizontal concatenation
- Pivot tables
- Cross-tabulation
- Apply, map and transform
- Customer-level behavioral aggregation
- Financial reconciliation
- Stable feature schemas
- Future data leakage awareness

## Customer Aggregation Engine

Components:

- DatasetIntegrationService
- CustomerAggregationEngine

The generated behavioral snapshot is intended
for retrospective analytics and educational use.
It is not yet a point-in-time training dataset.

## Advanced Pandas - Time-Series Processing

Topics:

- Datetime conversion and UTC normalization
- Time-series resampling
- Shift and lag features
- Transaction amount differences
- Rolling windows
- Expanding windows
- Exponentially weighted moving averages
- Transaction velocity
- Historical behavioral deviations
- Point-in-time feature engineering
- Future data leakage prevention
- Pandas performance benchmarking

## Temporal Feature Engine

The TemporalFeatureEngine generates 19 historical
and behavioral features for each transaction.

Historical calculations exclude the current
transaction and future transactions.

The current implementation assumes that earlier
events are available at prediction time and that
timestamps are unique within each customer.

All datasets are synthetic and intended for
educational use.