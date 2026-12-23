# 5. List comprehensions
# A list comprehension is a concise way to transform or filter a collection.

# Traditional approach

amounts = [100, 200, 300, 400]

results = []

for amount in amounts:
    results.append(amount * 2)

print(results)

# List comprehension approach
results = [amount * 2 for amount in amounts]
print(results)

# Java Streams equivalent
# List<Integer> results = amounts.stream()
#     .map(amount -> amount * 2)
#     .toList();