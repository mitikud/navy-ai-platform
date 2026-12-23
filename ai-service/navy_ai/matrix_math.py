Matrix = list[list[float]]


def matrix_shape(matrix: Matrix) -> tuple[int, int]:

    if not matrix or not matrix[0]:
        raise ValueError("Matrix cannot be empty")

    columns = len(matrix[0])

    # Every row must have the same length
    if any(len(row) != columns for row in matrix):
        raise ValueError("Invalid rectangular matrix")

    return len(matrix), columns


def multiply(a: Matrix, b: Matrix) -> Matrix:

    rows_a, columns_a = matrix_shape(a)

    rows_b, columns_b = matrix_shape(b)

    if columns_a != rows_b:
        raise ValueError(
            "Incompatible matrix dimensions"
        )

    # Initialize output matrix with zeros
    result = [
        [0.0 for _ in range(columns_b)]
        for _ in range(rows_a)
    ]

    # Iterate through rows of A
    for i in range(rows_a):

        # Iterate through columns of B
        for j in range(columns_b):

            # Calculate row-column dot product
            for k in range(columns_a):

                result[i][j] += (
                    a[i][k] * b[k][j]
                )

    return result


if __name__ == "__main__":

    a = [
        [1, 2],
        [3, 4]
    ]

    b = [
        [5, 6],
        [7, 8]
    ]

    print(multiply(a, b))

def transpose(matrix: Matrix) -> Matrix:

    matrix_shape(matrix)

    return [
        list(column)
        for column in zip(*matrix)
    ]