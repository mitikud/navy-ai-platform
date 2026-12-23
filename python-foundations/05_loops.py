# 1. For loops

messages = [
    "Check my balance",
    "Apply for a loan",
    "Report fraud"
]

for message in messages:
    print(message)


# 2. Range

for index in range(5):
    print(index)

# 3. Enumerate
# enumerate() provides both the position and the value.

# for index, message in enumerate(messages):
for index, message in enumerate(messages, start=1):
    print(f"{index}: {message}")

# 4. Zip
# zip() combines corresponding elements from multiple iterables. This is useful for combining training samples with their labels.

messages = ["Apply for loan", "Report fraud","Check balance"]

labels = ["LOAN", "FRAUD"]

for message, label in zip(messages, labels):
    print(message, label)