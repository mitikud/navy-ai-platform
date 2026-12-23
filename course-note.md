AI Engineering Masterclass — Beginner to Enterprise AI Engineer
We will build a complete, hands-on AI engineering course based on the Navy Federal Credit Union (NFCU) job description you provided.

I will teach you from the ground up, assuming you have no previous knowledge of artificial intelligence, machine learning, mathematics for AI, LLMs, or generative AI.

Since you already have experience with Java, Spring Boot, Angular, REST APIs, microservices, databases, and production support, we will leverage that experience while introducing Python and the AI engineering ecosystem.

Our goal is not simply to build a chatbot. You will learn how to design, develop, evaluate, secure, deploy, govern, and maintain enterprise-grade AI applications in a regulated financial environment.
Part 1 — Our enterprise project
NavyAI — Enterprise Intelligent Banking Platform
We will build a fictional credit union AI platform inspired by the requirements of NFCU, using synthetic financial data.
NavyAI
Enterprise AI Center for Enablement

Member AI Assistant
Banking questions and conversational AI

Knowledge Assistant
Document retrieval and RAG

AI Agents
Tool calling and workflow automation

AI Governance
Security, compliance and model validation

Data Engineering
Structured and unstructured data pipelines

AI Operations
Monitoring, evaluation and performance



Project business requirements
ID	Feature
AI-101	AI-powered banking chatbot
AI-102	Banking policy document ingestion
AI-103	Semantic document search
AI-104	Retrieval-Augmented Generation
AI-105	Answers with source citations
AI-106	Conversational memory
AI-107	AI agents and tool calling
AI-108	Member account API integration
AI-109	Loan policy assistant
AI-110	Fraud investigation assistant
AI-111	Personally identifiable information protection
AI-112	Hallucination detection and evaluation
AI-113	Prompt injection protection
AI-114	Model catalog and registration
AI-115	AI governance dashboard
AI-116	Azure cloud deployment
AI-117	AI observability and incident management
AI-118	Developer productivity assistant
Part 2 — Technology stack
We will start with simple tools and progressively introduce enterprise technologies. You do not need to install everything today.
Category	Technology
Programming	Python, Java, SQL, TypeScript
AI fundamentals	NumPy, Pandas, Scikit-learn
Deep learning	PyTorch
NLP	Hugging Face Transformers
LLM providers	OpenAI, Azure OpenAI, local models
AI platform	Azure AI Foundry / Microsoft Foundry
Local LLM	Ollama
AI framework	LangChain
Agent orchestration	LangGraph
AI backend	FastAPI
Enterprise backend	Spring Boot
Frontend	Angular
Relational database	PostgreSQL
Vector database	pgvector, Chroma
Graph database	Neo4j
NoSQL	MongoDB
Caching	Redis
Data engineering	Apache Spark, Databricks
Messaging	Apache Kafka
Model management	MLflow
AI evaluation	RAGAS, custom evaluation
Security	OAuth2, JWT, Microsoft Entra ID
Monitoring	ELK, OpenTelemetry, Prometheus, Grafana
Infrastructure	Docker, Kubernetes, Azure
CI/CD	GitHub Actions
AI-assisted development	GitHub Copilot
Testing	Pytest, JUnit
Part 3 — Complete course roadmap
I recommend approximately 24 weeks of learning and hands-on practice, although we can progress faster depending on your availability.
Phase 1 — Artificial intelligence foundations
Module	Topics
1	Introduction to AI engineering
2	Python from beginner to advanced
3	Mathematics for AI
4	NumPy and Pandas
5	Data preprocessing and feature engineering
6	Machine learning fundamentals
7	Supervised and unsupervised learning
8	Model training, testing and evaluation
Project milestone: Train a simple banking transaction classification model.
Phase 2 — Deep learning and NLP
Module	Topics
9	Neural networks
10	Activation functions, loss and backpropagation
11	Deep learning with PyTorch
12	Natural language processing
13	Tokenization and vocabulary
14	Word and sentence embeddings
15	Attention and self-attention
16	Transformer architecture
Project milestone: Build a banking customer intent classifier and semantic search engine.
Phase 3 — Large language models and generative AI
Module	Topics
17	LLM architecture and inference
18	Running local models with Ollama
19	OpenAI and Azure model integration
20	Prompt engineering
21	Structured outputs and function calling
22	Context windows and token management
23	Fine-tuning, LoRA and QLoRA
24	Conversational AI and memory
Project milestone: Build an intelligent banking chatbot.
Phase 4 — Data engineering and RAG
Module	Topics
25	Structured and unstructured data
26	ETL and ELT pipelines
27	PDF, Word, CSV, JSON and HTML ingestion
28	Apache Spark and Databricks
29	Document chunking strategies
30	Embedding generation
31	Vector databases and similarity search
32	Retrieval-Augmented Generation
33	Advanced RAG and hybrid search
34	Reranking and query transformation
35	Graph databases and Neo4j
36	GraphRAG
Project milestone: Build an enterprise banking knowledge assistant that provides answers with document citations.
Phase 5 — AI agents
Module	Topics
37	AI agent fundamentals
38	LangChain
39	LangGraph
40	Tools and function calling
41	Model Context Protocol (MCP)
42	Multi-agent architecture
43	Human-in-the-loop workflows
44	Agent memory, state and checkpoints
Project milestone: Build banking agents that retrieve information, interact with authorized APIs and perform controlled workflows.
Phase 6 — Enterprise application engineering
Module	Topics
45	FastAPI REST API development
46	Spring Boot and Python AI integration
47	Angular AI chatbot interface
48	Streaming AI responses
49	Asynchronous processing and Kafka
50	Redis caching and performance
51	Unit, integration and end-to-end testing
52	Enterprise AI microservice architecture
Project milestone: Deliver a complete full-stack AI application.
Phase 7 — Responsible AI, security and governance
This phase is particularly important for the job you want.
Module	Topics
53	Responsible AI principles
54	AI governance and regulatory considerations
55	Hallucination detection
56	LLM output evaluation
57	RAG evaluation
58	Bias and fairness detection
59	Prompt injection and jailbreak protection
60	PII detection and data masking
61	AI access control and security
62	Model cards and model documentation
63	Model catalog and registration
64	AI audit trails and transparency
Project milestone: Build an AI governance and validation framework.
Phase 8 — Azure, MLOps and LLMOps
Module	Topics
65	Azure cloud fundamentals
66	Microsoft Foundry
67	Azure OpenAI
68	Azure AI Search
69	Azure Databricks
70	Azure Key Vault and identity management
71	MLflow experiment tracking
72	Model lifecycle management
73	Docker and Kubernetes
74	GitHub Actions CI/CD
75	AI monitoring and observability
76	Cost optimization and scalability
77	Production incident management
78	AI Center for Enablement architecture
Project milestone: Deploy and operate an enterprise AI platform.
Phase 9 — Job and interview preparation
Module	Topics
79	AI engineering system design
80	AI engineering coding questions
81	RAG interview questions
82	LLM and NLP interview questions
83	Azure AI interview questions
84	AI governance interview questions
85	Production troubleshooting scenarios
86	STAR method interview preparation
87	GitHub portfolio and resume
88	Final mock interview
Every lesson will include definitions, architecture, real-world examples, hands-on implementation, code explanations, common mistakes, testing, assignments, solutions and interview questions.
Module 1 — Introduction to Artificial Intelligence Engineering
Lesson 1.1 — What is artificial intelligence?
Artificial Intelligence (AI) is a field of computer science concerned with building systems that perform tasks that normally require human intelligence.

These tasks include:
- Understanding human language.
- Recognizing images.
- Making predictions.
- Detecting patterns.
- Solving problems.
- Generating content.
- Making recommendations.
- Assisting with decisions.
For example, a credit union can use AI to identify suspicious transactions, answer member questions, classify documents and assist employees in finding internal policies.
Lesson 1.2 — AI vs. ML vs. Deep Learning vs. Generative AI
These terms are related, but they are not interchangeable.
A simplified relationship between AI technologies, focusing on modern neural generative AI.
1. Artificial Intelligence (AI)
AI is the broadest category. It includes rule-based systems, machine learning, robotics, planning and other intelligent systems.

A simple rule-based banking system might use:
transaction_amount = 15000if transaction_amount > 10000:    print("Flag transaction for review")else:    print("Transaction below review threshold")


This is a rule-based decision system. It does not learn from data.
2. Machine Learning (ML)
Machine learning allows computers to learn patterns from data instead of requiring developers to explicitly program every decision.

Imagine we have historical transaction data:
Amount	Foreign transaction	Transactions in 1 hour	Fraud
$50	No	1	No
$120	No	2	No
$9,000	Yes	15	Yes
$7,500	Yes	12	Yes
$300	No	1	No
A machine learning model can learn relationships between transaction characteristics and known fraud outcomes.

When a new transaction arrives, the model estimates whether it resembles previously observed fraudulent transactions.
3. Deep Learning
Deep learning is a subset of machine learning that uses neural networks with multiple layers.
Illustration of a multilayer neural network.
A neural network receives input, performs mathematical transformations and produces an output.

Deep learning is used for speech recognition, image recognition, language translation and modern large language models.
4. Generative AI
Generative AI creates new content based on patterns learned during training.

Examples include generating text, source code, images, audio and video.

A banking generative AI application could summarize a financial policy or explain how a loan application works.
5. Large Language Models (LLMs)
An LLM is a model trained on large amounts of data to process and generate language.

Examples include GPT, Claude, Gemini, Llama, Mistral and Qwen.

Most modern generative LLMs produce text by repeatedly predicting the next token based on their input and previously generated tokens.

For example:
Input promptThe capital of the United States is
Illustrative next-token probabilitiesWashington

91%

New

4%

located

3%

Other

2%

Possible generated continuationWashington, D.C.

The probabilities above are illustrative, not measured from a real model.

An important concept is that predicting plausible language is not the same as verifying facts. This is one reason LLMs can hallucinate.
Lesson 1.3 — Traditional software engineering vs. AI engineering
As a software engineer, you normally implement explicit business logic.
Traditional software engineering
Input data
Programmed business rules
Result

Java example:
public boolean requiresReview(double amount) {
    return amount > 10000;
}


Given the same input and unchanged program state, this function returns the same result.
Machine learning engineering
Historical data

Learning algorithm


Model training
Trained model
Prediction on new data

Instead of manually defining all the rules, we train a model to discover useful patterns.
Generative AI engineering
User question
Prompt + retrieved context
Large language model
Output validation
Generated response

Characteristic	Traditional software	Generative AI
Logic	Explicit rules	Learned patterns and instructions
Output	Usually predictable	Can vary
Testing	Expected values	Accuracy, quality and safety
Errors	Bugs and exceptions	Hallucinations, bias and bugs
Performance	CPU, memory, latency	Also tokens and inference costs
Monitoring	Logs and metrics	Also response quality and safety
Security	Traditional application security	Also AI-specific attacks
Lesson 1.4 — What does an AI engineer do?
An AI engineer combines software engineering, data engineering, machine learning and cloud engineering.
Role	Primary responsibility
Software Engineer	Builds applications and services
Data Engineer	Builds and maintains data pipelines
Data Scientist	Analyzes data and develops models
ML Engineer	Trains, deploys and operates ML models
AI Engineer	Integrates AI capabilities into applications
MLOps Engineer	Automates model deployment and operations
AI Governance Engineer	Supports model risk, safety and compliance
AI Platform Engineer	Builds reusable AI infrastructure
The NFCU position combines several of these responsibilities, with particular emphasis on applied generative AI engineering.

You will not necessarily be expected to train a model like GPT from scratch. You will need to understand how models work and how to integrate them into reliable enterprise systems.
Lesson 1.5 — Important AI terminology
Term	Definition
Dataset	Collection of data used by an AI system
Feature	Input variable used by a model
Label	Known target or expected outcome
Model	Learned mathematical representation
Training	Process of learning from data
Inference	Using a trained model
Parameter	Internal learned model value
Hyperparameter	Configuration controlling model training or generation
Token	Unit of text processed by a language model
Embedding	Numerical vector representing information
Prompt	Input instructions provided to an AI model
Context window	Amount of information a model can process in one request
Hallucination	Unsupported or fabricated model output
RAG	Retrieving information to ground generated answers
Fine-tuning	Further training an existing model
AI agent	System that uses models and tools to pursue a task
Grounding	Connecting model responses to reliable information
Evaluation	Measuring AI output quality and safety
Guardrail	Control that constrains unsafe or undesirable behavior
Model catalog	Managed inventory of models and related metadata
LLMOps	Operational management of LLM applications
Lesson 1.6 — What is Retrieval-Augmented Generation (RAG)?
RAG is one of the most important technologies in your target job description.

Suppose a credit union member asks:
What is the minimum credit score required for a personal loan?

A general-purpose LLM might provide a plausible answer that is not based on the credit union's actual lending policy.

With RAG, the application first searches approved documents and then provides the relevant information to the LLM.

RAG helps organizations use private, current and approved information without retraining the entire language model.

However, RAG does not eliminate hallucinations. We still need retrieval evaluation, output validation, access control and appropriate fallback behavior.

We will implement all of these.
Lesson 1.7 — Enterprise project architecture
This is the target architecture we will progressively build throughout the course.
Target conceptual architecture. We will develop and validate the individual components before integrating them.
We will follow a modular architecture so that different AI models, databases and applications can be integrated without rewriting the entire system.
Lesson 1.8 — Setting up our development environment
We will use your Windows 11 computer and VS Code.
Step 1 — Install the required software
Software	Download
Python 3.12	Download Python
VS Code	Download VS Code
Git	Download Git
Docker Desktop	Download Docker
I recommend Python 3.12 initially for broad compatibility with AI libraries.

During Python installation, select Add Python to PATH if the installer presents that option.
Step 2 — Verify installation
Open PowerShell.
python --version
pip --version
git --version
docker --version
code --version


Step 3 — Install VS Code extensions
Open VS Code and install the following extensions.
Extension	Purpose
Python	Python development
Pylance	Code completion and analysis
Python Debugger	Debugging
Jupyter	Interactive AI experiments
GitHub Copilot	AI-assisted development
Docker	Container management
Step 4 — Create our project
Open PowerShell:
mkdir navy-ai-platform

cd navy-ai-platform

git init

code .


Our eventual repository structure will look like this:
navy-ai-platform/
│
├── ai-service/
├── banking-service/
├── frontend/
│
├── data-engineering/
├── machine-learning/
├── knowledge-base/
├── ai-agents/
├── evaluation/
├── governance/
├── model-catalog/
│
├── infrastructure/
├── monitoring/
├── notebooks/
├── tests/
├── docs/
│
├── .github/
│   └── workflows/
│
├── .gitignore
└── README.md


We will create these directories as we need them rather than generating unnecessary empty modules.
Step 5 — Create a Python virtual environment
python -m venv .venv


What is a virtual environment?
A virtual environment isolates the Python libraries used by one project from other projects.

Think of it as a project-specific Python dependency environment, similar in purpose to dependency isolation in Maven or Gradle projects.

Activate it:
.\.venv\Scripts\Activate.ps1


If PowerShell blocks the script, you can use a process-scoped execution policy:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned


Then activate the environment again.

You should see something similar to:
(.venv) PS C:\Projects\navy-ai-platform>


Step 6 — Install initial Python libraries
python -m pip install --upgrade pip

python -m pip install numpy pandas scikit-learn pytest jupyter


Library	Purpose
NumPy	Numerical and mathematical operations
Pandas	Data manipulation
Scikit-learn	Machine learning
Pytest	Automated testing
Jupyter	Interactive learning and experiments
Save your installed dependencies:
pip freeze > requirements.txt


Another developer can install the same recorded dependencies using:
pip install -r requirements.txt


Step 7 — Create .gitignore
.venv/
__pycache__/
*.pyc
.env
.env.*
!.env.example
.pytest_cache/
.ipynb_checkpoints/
.idea/
models/
data/private/


We will never commit API keys, credentials or private financial data to GitHub.
Lesson 1.9 — Build your first machine learning model
Before working with LLMs, let us understand what it means to train a model.

We will create a simple banking customer intent classifier.
Business requirement
When a member sends a message, our model should classify it into one of these categories:
Intent	Example
BALANCE	What is my account balance?
LOAN	How do I apply for a loan?
FRAUD	I see an unauthorized transaction
CARD	My debit card is not working
Step 1 — Create the Python file
Create:
machine-learning/
└── intent_classifier.py


Step 2 — Write the code
from sklearn.feature_extraction.text import CountVectorizerfrom sklearn.naive_bayes import MultinomialNBfrom sklearn.pipeline import Pipeline# Step 1: Create training datamessages = [    "What is my account balance",    "How much money is in my account",    "Check my savings balance",    "Show my checking account balance",    "How do I apply for a loan",    "I need a personal loan",    "What are the loan requirements",    "Can I get an auto loan",    "Someone used my account without permission",    "I see an unauthorized transaction",    "Report a fraudulent transaction",    "I noticed suspicious activity",    "My debit card is not working",    "I lost my credit card",    "How do I replace my card",    "Activate my new debit card"]# Step 2: Create corresponding labelslabels = [    "BALANCE", "BALANCE", "BALANCE", "BALANCE",    "LOAN", "LOAN", "LOAN", "LOAN",    "FRAUD", "FRAUD", "FRAUD", "FRAUD",    "CARD", "CARD", "CARD", "CARD"]# Step 3: Create the machine learning pipelinemodel = Pipeline([    ("vectorizer", CountVectorizer()),    ("classifier", MultinomialNB())])# Step 4: Train the modelmodel.fit(messages, labels)# Step 5: Predict new messagesnew_messages = [    "I want to apply for a personal loan",    "My debit card is lost",    "Check my account balance",    "Report a suspicious transaction"]predictions = model.predict(new_messages)# Step 6: Display resultsfor message, prediction in zip(new_messages, predictions):    print(f"Message: {message}")    print(f"Intent: {prediction}")    print("-" * 40)


Step 3 — Run the application
python machine-learning/intent_classifier.py


Expected output:
Message: I want to apply for a personal loan
Intent: LOAN
----------------------------------------
Message: My debit card is lost
Intent: CARD
----------------------------------------
Message: Check my account balance
Intent: BALANCE
----------------------------------------
Message: Report a suspicious transaction
Intent: FRAUD
----------------------------------------


Step 4 — Understand every component
CountVectorizer
Computers need numerical representations of text.

CountVectorizer converts text into numerical vectors representing word counts.

Consider three sentences:
apply for loan
check account balance
report loan fraud


A simplified vocabulary could be:
Bag-of-words numerical representationWord	Sentence 1	Sentence 2	Sentence 3
account	0	1	0
apply	1	0	0
balance	0	1	0
check	0	1	0
for	1	0	0
fraud	0	0	1
loan	1	0	1
report	0	0	1
For example, sentence 1 becomes:
[0, 1, 0, 0, 1, 0, 1, 0]


This is called a feature vector.

Later, we will learn how embeddings provide richer representations that capture aspects of semantic meaning rather than simply counting words.
MultinomialNB
MultinomialNB stands for Multinomial Naive Bayes.

It is a probabilistic machine learning algorithm commonly used for text classification.

It estimates how likely each category is based on the words found in a message.

For example, if words such as loan, apply and personal frequently occur in messages labeled LOAN, the model may learn that these words are useful indicators of loan-related messages.
Pipeline
model = Pipeline([    ("vectorizer", CountVectorizer()),    ("classifier", MultinomialNB())])


A pipeline combines multiple processing steps into one workflow.
Raw text: "Apply for a loan"
CountVectorizer
Numerical feature vector
Multinomial Naive Bayes
Prediction: LOAN

Training — fit()
model.fit(messages, labels)


The fit() method learns from the training data.

The vectorizer learns the vocabulary, and the classifier learns statistical relationships between words and categories.
Inference — predict()
model.predict(new_messages)


The predict() method uses the trained model to classify new data.

It does not retrain the model.
Lesson 1.10 — Add prediction probabilities
Add the following code at the end of your Python file:
message = ["I need a new loan"]probabilities = model.predict_proba(message)[0]categories = model.classes_for category, probability in zip(categories, probabilities):    print(f"{category}: {probability:.2%}")


The predict_proba() method returns the model's estimated probability for each category.

The following interactive example illustrates how a confidence threshold can affect an AI workflow.
Interactive intent classification simulator
Illustrative probabilities, not live model inference.Choose a member messageI want to apply for a personal loan
I lost my debit card
I see an unauthorized transaction
I need some help with my account

BALANCE

4%

CARD

88%

FRAUD

5%

LOAN

3%

Confidence threshold75%

Predicted intentCARD

Estimated probability88%


 Route to card assistance


Why is this important in enterprise AI?
A banking AI application should not blindly trust every prediction.

When confidence is low, it may need to ask a clarifying question, refuse to make an unsupported assertion or route the request to a human.

Model probabilities are not automatically reliable measures of confidence. In production, thresholds must be validated using representative test data, and probability calibration may be necessary.

This is our first introduction to AI validation and governance.
Lesson 1.11 — The AI development lifecycle
1. Business requirements
   
   Define the problem and expected outcome.
2. Data collection
   
   Collect authorized and relevant data.
3. Data preprocessing
   
   Clean, transform and validate the data.
4. Model selection
   
   Choose an appropriate algorithm or pretrained model.
5. Training or integration
   
   Train a model or integrate an existing one.
6. Evaluation
   
   Measure accuracy, reliability, fairness and safety.
7. Governance approval
   
   Document risks, limitations and required controls.
8. Deployment
   
   Release through a controlled CI/CD process.
9. Monitoring
   
   Monitor latency, errors, quality, drift and costs.
10. Continuous improvement
    
    Evaluate feedback and release validated improvements.

Unlike a traditional application, AI system quality can degrade when real-world data or user behavior changes, even when the application code has not changed.

We will learn how to detect and manage this.
Lesson 1.12 — Interview preparation
Q1. What is artificial intelligence?
Artificial intelligence is the field of developing computer systems capable of performing tasks that normally require human intelligence, such as understanding language, recognizing patterns and making predictions.
Q2. What is the difference between AI and machine learning?
AI is the broader concept of intelligent computer systems. Machine learning is a subset of AI that enables systems to learn patterns from data.
Q3. What is an LLM?
A large language model is a model trained on large datasets to understand and generate language, commonly using transformer architecture.
Q4. What is the difference between training and inference?
Training is the process of learning model parameters from data. Inference is using a trained model to generate predictions or responses.
Q5. What is RAG?
Retrieval-Augmented Generation retrieves relevant information from external knowledge sources and provides it to an LLM to improve grounding and response accuracy.
Q6. What is hallucination?
Hallucination occurs when an AI model generates information that is incorrect or unsupported while presenting it as factual.
Q7. How do you reduce hallucinations?
I use RAG, approved knowledge sources, structured prompts, source citations, output validation, evaluation and human oversight where necessary.
Q8. How do you ensure responsible AI in banking?
I implement data protection, access control, model evaluation, bias testing, audit logging, governance approvals and human oversight for high-risk decisions.
Module 1 — Assignment
Hands-on lab checklist
0 / 10 completed
[ ] Install and verify Python
[ ] Configure VS Code extensions
[ ] Create navy-ai-platform repository
[ ] Create and activate Python virtual environment
[ ] Install required Python libraries
[ ] Create and run the intent classifier
[ ] Add prediction probabilities
[ ] Add a new TRANSFER intent with training examples
[ ] Test the classifier with five new messages
[ ] Commit the project to Git

Commit your work:
git add .

git commit -m "AI-001: Implement banking intent classification model"


Module 1 completion criteria
You should now understand the differences between AI, ML, deep learning and LLMs, the fundamentals of training and inference, why RAG is important, and how an AI engineering project is structured.

Project assumptions and limitations: I selected Python, FastAPI, Angular, Spring Boot and an Azure-first architecture based on your existing experience and the job requirements. We will initially use free or local development tools wherever practical. The first classifier is educational, uses synthetic data and has not been validated for production use. Our project is independent of NFCU and does not use its internal systems or policies. Completing the course will build practical experience, but it does not substitute for years of professional AI engineering experience.