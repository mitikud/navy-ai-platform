# Lesson 2.10 — File processing, CSV and JSON

# 1. Structured vs. unstructured data

# Structured data
# Consistent schema, rows and columns.SQL tables, transaction records, CSV files.

# Unstructured data
# Content without a fixed tabular schema.Documents, emails, images, audio.

# JSON is commonly considered semi-structured data.


# Read text from file

from pathlib import Path

path = Path("knowledge-base/loan_policy.txt")

content = path.read_text(encoding="utf-8")

print(content)

# 3. Writing files
from pathlib import Path

output = Path("data/processed")

output.mkdir(parents=True, exist_ok=True)

file = output / "clean_policy.txt"

file.write_text(
    "Personal loan applications require verification.",
    encoding="utf-8"
)

# 4. Reading CSV data

import csv
from decimal import Decimal

# The with statement manages resources and automatically closes the file when processing completes, including when an exception occurs.
# It is similar to Java's try-with-resources.
with open(
    "data/transactions.csv",
    mode="r",
    encoding="utf-8",
    newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        amount = Decimal(row["amount"])

        print(
            row["transaction_id"],
            amount,
            row["category"]
        )

# 5. Processing JSON    

# Serialization => converting Python objects to JSON strings
import json

model_metadata = {
    "name": "banking-assistant",
    "version": "1.0",
    "status": "DEVELOPMENT",
    "approved": False
}

json_string = json.dumps(
    model_metadata,
    indent=4
)

print(json_string)


# Deserialization => converting JSON strings to Python objects

data = json.loads(json_string)

print(data["name"])

# These operations are essential when integrating REST APIs and LLM services.

# Lesson 2.11 — Type hints and Pydantic

# 1. Type hints
# Python supports optional type annotations.
def calculate_total(
    amount: float,
    tax: float
) -> float:

    return amount + tax

# 2. Pydantic
# Pydantic is a data validation and serialization library commonly used with FastAPI and AI applications.

# Install
# python -m pip install "pydantic>=2,<3"