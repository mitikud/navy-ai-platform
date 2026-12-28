import numpy as np


def main() -> None:

    # Traditional Python lists
    python_amounts = [100, 200, 300, 400, 500]

    # NumPy array
    numpy_amounts = np.array(
        [100, 200, 300, 400, 500]
    )

    print("Python list:", python_amounts)
    print("NumPy array:", numpy_amounts)

    # Traditional Python implementation
    python_result = [
        amount * 2
        for amount in python_amounts
    ]

    # NumPy vectorized implementation
    numpy_result = numpy_amounts * 2

    print("Python result:", python_result)
    print("NumPy result:", numpy_result)

    print("Python type:", type(python_amounts))
    print("NumPy type:", type(numpy_amounts))

    print("Total:", np.sum(numpy_amounts))
    print("Average:", np.mean(numpy_amounts))
    print("Minimum:", np.min(numpy_amounts))
    print("Maximum:", np.max(numpy_amounts))


if __name__ == "__main__":
    main()