import numpy as np


def describe_array(
    name: str,
    array: np.ndarray
) -> None:

    print(f"\n--- {name} ---")

    print("Array:", array)
    print("Dimensions:", array.ndim)
    print("Shape:", array.shape)
    print("Size:", array.size)
    print("Data type:", array.dtype)
    print("Item size:", array.itemsize)
    print("Total bytes:", array.nbytes)
    print("Strides:", array.strides)

    print(
        "C contiguous:",
        array.flags.c_contiguous
    )


def main() -> None:

    scalar = np.array(
        100,
        dtype=np.int32
    )

    vector = np.array(
        [100, 200, 300],
        dtype=np.int32
    )

    matrix = np.array(
        [
            [100, 200, 300],
            [400, 500, 600]
        ],
        dtype=np.int32
    )

    tensor = np.array(
        [
            [
                [1, 2, 3],
                [4, 5, 6]
            ],
            [
                [7, 8, 9],
                [10, 11, 12]
            ]
        ],
        dtype=np.int32
    )

    describe_array("Scalar", scalar)
    describe_array("Vector", vector)
    describe_array("Matrix", matrix)
    describe_array("Tensor", tensor)


if __name__ == "__main__":
    main()