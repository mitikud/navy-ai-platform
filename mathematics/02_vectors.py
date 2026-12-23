member_vector = [
    35,
    85000,
    15000,
    25
]

print("Member vector:", member_vector)

print("Dimensions:", len(member_vector))

print("Age:", member_vector[0])

print("Income:", member_vector[1])

# 1. Vector addition
# A+B=[2+4,3+1]=[6,4]

a = [2, 3]
b = [4, 1]

result = [
    x + y
    for x, y in zip(a, b)
]

print(result)

# Be careful: Python list addition concatenates lists instead of performing mathematical vector addition.
print(a + b)
# Output: [2, 3, 4, 1]

# 2. Vector subtraction
# A-B=[2-4,3-1]=[-2,2]

result = [
    x - y
    for x, y in zip(a, b)
]

print(result)

# 3. Scalar multiplication
# Multiplying a vector by a scalar changes its magnitude.
# 3[2,4]=[6,12]
# Scalar multiplication is used when adjusting model weights, applying learning rates and scaling numerical data.

vector = [2, 4]

scalar = 3

result = [
    scalar * value
    for value in vector
]

print(result)

# 4. Vector magnitude
# Magnitude is the Euclidean length of a vector.

# For a two-dimensional vector:
# ||v||=sqrt{x^2+y^2}

import math


def magnitude(vector: list[float]) -> float:

    squared_values = [
        value ** 2
        for value in vector
    ]

    total = sum(squared_values)

    return math.sqrt(total)


print(magnitude([3, 4]))

# 5. Vector normalization
# Normalization here means converting a nonzero vector into a unit vector with magnitude 1 while preserving its direction.
# hat{v}=frac{v}{||v||}

import math


def normalize(vector: list[float]) -> list[float]:

    length = math.sqrt(
        sum(value ** 2 for value in vector)
    )

    if length == 0:
        raise ValueError(
            "Cannot normalize a zero vector"
        )

    return [
        value / length
        for value in vector
    ]


print(normalize([3, 4]))

