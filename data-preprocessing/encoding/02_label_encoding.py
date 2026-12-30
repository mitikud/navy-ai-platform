from sklearn.preprocessing import LabelEncoder


def main() -> None:

    labels = [
        "NOT_FRAUD",
        "FRAUD",
        "NOT_FRAUD",
        "FRAUD"
    ]

    encoder = LabelEncoder()

    encoded = encoder.fit_transform(labels)

    print("Original labels:")
    print(labels)

    print("\nLearned classes:")
    print(encoder.classes_)

    print("\nEncoded labels:")
    print(encoded)

    mapping = {
        label: index
        for index, label
        in enumerate(encoder.classes_)
    }

    print("\nMapping:")
    print(mapping)

    decoded = encoder.inverse_transform(encoded)

    print("\nDecoded labels:")
    print(decoded)


if __name__ == "__main__":
    main()