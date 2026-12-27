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