# Lesson 2.4 — Python collections

# 1. Lists
# A list is an ordered, mutable collection that allows duplicate values.

models = [
    "GPT",
    "Llama",
    "Mistral",
    "Gemini"
]

print(models[0])
print(models[-1])

# List operations
models.append("Qwen")

models.remove("Mistral")

models.insert(1, "Claude")

print(len(models))

print(models)

# List slicing
transactions = [100, 200, 300, 400, 500]

print(transactions[0:3])
print(transactions[:2])
print(transactions[2:])
print(transactions[::-1])


# 2. Tuples
# A tuple is an ordered collection whose elements cannot be reassigned after creation.

model_config = (
    "banking-classifier",
    "1.0.0",
    768
)

print(model_config[0])

# Tuple unpacking: Tuples are useful for returning multiple values from functions.
name, version, dimensions = model_config

print(name)
print(version)
print(dimensions)

# 3. Sets
# A set stores unique, hashable elements without positional indexing.

categories = {
    "LOAN",
    "CARD",
    "FRAUD",
    "LOAN"
}

print(categories)
# The duplicate LOAN is removed.

# AI application: removing duplicate documents
document_ids = [
    "DOC-001",
    "DOC-002",
    "DOC-001",
    "DOC-003"
]

unique_documents = set(document_ids)

print(unique_documents)

# Set operations are useful when comparing datasets.

dataset_a = {"DOC-001", "DOC-002"}
dataset_b = {"DOC-002", "DOC-003"}

print(dataset_a | dataset_b)  # Union
print(dataset_a & dataset_b)  # Intersection
print(dataset_a - dataset_b)  # Difference

# 4. Dictionaries
# A dictionary stores key-value pairs, similar to Java's HashMap.

member = {
    "id": 1001,
    "name": "Michael",
    "account_type": "CHECKING",
    "balance": 5000,
    "active": True
}

print(member["name"])
print(member["balance"])

# Adding and updating values
member["email"] = "member@example.com"

member["balance"] = 6000

print(member)

# Safe access

# print(member["phone"])
phone = member.get("phone", "Not available")
# Unlike direct indexing, get() can return a default value when a key is missing.
print(phone)


# 5. Nested dictionaries and lists
# A typical AI API response may contain nested data.

response = {
    "model": "banking-assistant",
    "answer": "You can apply for a personal loan online.",
    "sources": [
        {
            "document_id": "POL-001",
            "title": "Personal Loan Policy"
        },
        {
            "document_id": "POL-002",
            "title": "Loan Application Guide"
        }
    ],
    "usage": {
        "input_tokens": 120,
        "output_tokens": 35
    }
}

# Access nested values:
print(response["answer"])

print(response["sources"][0]["title"])

print(response["usage"]["input_tokens"])