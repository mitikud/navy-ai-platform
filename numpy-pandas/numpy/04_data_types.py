import numpy as np


def describe_dtype(dtype: type) -> None:

    values = np.array(
        [10, 20, 30, 40, 50],
        dtype=dtype
    )

    print(f"\nData type: {values.dtype}")
    print("Values:", values)
    print("Bytes per element:", values.itemsize)
    print("Total bytes:", values.nbytes)


def main() -> None:

    data_types = [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64
    ]

    for dtype in data_types:
        describe_dtype(dtype)

    # Integer limits
    print("\nInt8 limits:")
    print(np.iinfo(np.int8))

    # Floating-point limits
    print("\nFloat32 limits:")
    print(np.finfo(np.float32))

    # Convert between data types
    amounts = np.array(
        [100.75, 200.25, 300.99],
        dtype=np.float64
    )

    converted = amounts.astype(np.int32)

    print("\nOriginal:", amounts)
    print("Converted:", converted)

    # Convert to float32 for ML processing
    ml_features = amounts.astype(np.float32)

    print("ML features:", ml_features)
    print("ML dtype:", ml_features.dtype)


if __name__ == "__main__":
    main()