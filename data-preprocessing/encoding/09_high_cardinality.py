import pandas as pd

from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction import FeatureHasher


def main() -> None:

    df = pd.DataFrame({
        "merchant": (
            ["M001"] * 50
            + ["M002"] * 30
            + ["M003"] * 10
            + ["M004"] * 5
            + ["M005"] * 3
            + ["M006"] * 2
        )
    })

    # Group infrequent categories
    encoder = OneHotEncoder(
        min_frequency=10,

        handle_unknown="infrequent_if_exist",

        sparse_output=True
    )

    result = encoder.fit_transform(df)

    print("One-hot output shape:")
    print(result.shape)

    print("\nFeature names:")
    print(encoder.get_feature_names_out())

    print("\nNonzero elements:")
    print(result.nnz)

    # Fixed-dimensional feature hashing
    records = [
        {f"merchant={merchant}": 1}
        for merchant in df["merchant"]
    ]

    hasher = FeatureHasher(
        n_features=8,
        input_type="dict"
    )

    hashed = hasher.transform(records)

    print("\nHashed output shape:")
    print(hashed.shape)


if __name__ == "__main__":
    main()