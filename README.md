# NavyAI — Enterprise AI Engineering Platform

## Overview

NavyAI is an independent, educational enterprise AI engineering platform designed to demonstrate the development, integration, evaluation, governance, and deployment of AI capabilities within a simulated financial services environment.

The platform focuses on responsible AI, Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), AI agents, data engineering, cloud-native architecture, and AI operations.

## Project Objectives

- Develop enterprise-grade AI applications.
- Implement structured and unstructured data ingestion pipelines.
- Build RAG-based knowledge assistants.
- Integrate large language models and AI agents.
- Evaluate model accuracy, groundedness, and reliability.
- Implement AI governance, security, and transparency controls.
- Establish automated testing and CI/CD pipelines.
- Deploy scalable AI services using Azure cloud technologies.

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python, Java, TypeScript, SQL |
| Machine Learning | Scikit-learn, NumPy, Pandas |
| Deep Learning | PyTorch |
| AI Orchestration | LangChain, LangGraph |
| AI Platform | Microsoft Foundry, Azure OpenAI |
| Backend | FastAPI, Spring Boot |
| Frontend | Angular |
| Database | PostgreSQL, MongoDB |
| Vector Database | pgvector, Chroma |
| Graph Database | Neo4j |
| Data Engineering | Apache Spark, Databricks |
| Model Management | MLflow |
| Testing | Pytest, JUnit |
| Infrastructure | Docker, Kubernetes, Azure |
| CI/CD | GitHub Actions |
| Observability | OpenTelemetry, ELK, Prometheus, Grafana |

## Implementation Progress

- [x] AI engineering foundations — instructional implementation
- [x] Python foundations — instructional implementation
- [x] Banking intent classification — instructional implementation
- [x] Document ingestion pipeline — instructional implementation
- [ ] Mathematics for AI
- [ ] Machine learning and model evaluation
- [ ] Deep learning
- [ ] Natural language processing
- [ ] Embedding generation
- [ ] Vector databases
- [ ] Retrieval-Augmented Generation
- [ ] Large language model integration
- [ ] Prompt engineering
- [ ] AI agents and tool calling
- [ ] Enterprise REST APIs
- [ ] Angular frontend
- [ ] AI security and governance
- [ ] Model catalog and registration
- [ ] Azure cloud deployment
- [ ] MLOps and LLMOps
- [ ] Production monitoring and incident management

## Getting Started

### Prerequisites

- Python 3.12
- Git
- VS Code

### Installation

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

### Run the Intent Classifier

```powershell
python machine-learning/intent_classifier.py
```

### Run the Document Ingestion Pipeline

```powershell
python ai-service/main.py
```

### Run Unit Tests

```powershell
cd ai-service

python -m pytest -v
```

## Responsible AI Principles

The platform is designed around the following principles:

- Fairness
- Transparency
- Accountability
- Privacy and security
- Reliability and safety
- Human oversight
- Continuous evaluation

## Disclaimer

This is an independent educational and portfolio project. It is not affiliated with Navy Federal Credit Union or any other financial institution.

All banking policies, member records, and financial datasets used in this project are fictional or synthetic. The application is not intended for real-world financial decision-making.

## Project Status

Active development.

## Mathematics for AI Engineering

The platform includes a foundational vector
mathematics library implemented in Python.

### Implemented capabilities

- Scalar, vector, matrix and tensor representation
- Vector addition and subtraction
- Scalar multiplication
- Dot product
- Vector magnitude
- Vector normalization
- Dimension validation
- Automated mathematical unit tests

### Continuous Integration

GitHub Actions provides:

- Python dependency validation
- Python syntax validation
- Automated unit testing
- Code coverage reporting
- Downloadable test artifacts

These mathematical components provide the
foundation for future embedding generation,
semantic search and RAG implementations.

## Vector Retrieval Engine

NavyAI includes an educational in-memory vector
retrieval engine implemented using Python.

### Supported Similarity Metrics

- Cosine similarity
- Cosine distance
- Euclidean distance
- Manhattan distance

### Retrieval Capabilities

- Document indexing and deletion
- Embedding dimension validation
- Top-K nearest-neighbor search
- Similarity threshold filtering
- Deterministic result ranking
- Document metadata preservation

### Mathematical Foundations

- Vector arithmetic
- Vector normalization
- Dot products
- Matrix multiplication
- Matrix transpose
- Artificial neuron calculations

### Quality Assurance

- Pytest automated unit tests
- Ruff static code analysis
- Code coverage reporting
- Retrieval smoke testing
- GitHub Actions CI

### Current Limitations

The retrieval engine uses manually assigned
educational embeddings and in-memory storage.

Actual embedding models, persistent vector
databases, authorization and RAG integration
will be implemented in subsequent modules.

## Statistics and Anomaly Detection

NavyAI includes a reusable statistical analysis
library implemented using pure Python.

### Statistical Capabilities

- Mean, median and mode
- Population and sample variance
- Standard deviation
- Normal probability density
- Z-score calculation
- Statistical data validation

### Transaction Anomaly Detection

- Historical transaction baseline fitting
- Configurable deviation thresholds
- High and low anomaly detection
- Zero-variance handling
- Explainable evaluation results
- Automated unit tests

### Limitations

The current implementation uses synthetic data
and statistical rules. It does not classify
transactions as fraudulent.

Production use requires representative data,
threshold calibration, model validation,
monitoring and governance approval.

## Feature Engineering

NavyAI provides a reusable feature engineering
pipeline implemented using pure Python.

### Supported Capabilities

- Min-Max normalization
- Standardization
- Robust scaling
- Percentile calculation
- Population and sample covariance
- Pearson correlation
- Correlation matrices
- Configurable feature preprocessing
- Fit and transform separation
- Inverse transformations
- Feature matrix generation
- Input validation
- Automated regression tests

### Design Principles

- Prevent preprocessing data leakage
- Preserve feature ordering
- Reuse fitted transformation parameters
- Support extensible scaling strategies
- Validate numerical inputs

### Limitations

The current implementation is educational
and operates on in-memory numerical datasets.

Production use requires additional validation,
scalable data processing, persistence of fitted
parameters, model governance and monitoring.