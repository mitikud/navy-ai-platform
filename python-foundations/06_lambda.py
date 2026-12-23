# 5. Lambda expressions
# A lambda is a small anonymous function containing a single expression.

square = lambda number: number ** 2

print(square(5))

# Java equivalent:
# Function<Integer, Integer> square =
#     number -> number * number;

# 6. Map, filter and reduce

# Map
amounts = [100, 200, 300]

result = list(
    map(lambda amount: amount * 2, amounts)
)

print(result)

# Filter
result = list(
    filter(lambda amount: amount > 150, amounts)
)

print(result)

# Reduce
from functools import reduce

total = reduce(
    lambda first, second: first + second,
    amounts,
    0
)

print(total)