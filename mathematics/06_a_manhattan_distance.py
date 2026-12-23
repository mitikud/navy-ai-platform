# 1. Definition
# Manhattan distance calculates the sum of the absolute differences between corresponding vector components.

# It is sometimes called L1 distance.

# Unlike Euclidean distance, it does not calculate the straight-line distance.

# d(A,B)=sum(abs(ai-bi))
# A=[1,2], B=[4,6]
# d(A,B)=|1-4|+|2-6|=3+4=7

def manhattan_distance(
    a: list[float],
    b: list[float]
) -> float:

    if not a or not b or len(a) != len(b):
        raise ValueError("Invalid vector dimensions")

    return sum(
        abs(x - y)
        for x, y in zip(a, b)
    )


print(manhattan_distance([1, 2], [4, 6]))