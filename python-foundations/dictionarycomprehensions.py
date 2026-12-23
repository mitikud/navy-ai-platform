# 7. Dictionary comprehensions


# Traditional approach

models = ["GPT", "Llama", "Mistral"]

results = {}

for model in models:
    results[model] = len(model)
print(results)

# Dictionary comprehension approach
results = {model: len(model) for model in models}
print(results)

# Java Streams equivalent
# Map<String, Integer> results = models.stream()
#     .collect(Collectors.toMap(model -> model, model -> model.length()));