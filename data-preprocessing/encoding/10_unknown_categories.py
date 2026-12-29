import pandas as pd

from sklearn.preprocessing import OneHotEncoder


def main() -> None:

    train = pd.DataFrame({
        "channel": [
            "MOBILE",
            "WEB",
            "ATM",
            "BRANCH"
        ]
    })

    test = pd.DataFrame({
        "channel": [
            "MOBILE",
            "VOICE",
            None
        ]
    })

    known_categories = set(
        train["channel"].dropna().unique()
    )

    # Separate missing from unknown categories
    normalized = (
        test["channel"]
        .fillna("__MISSING__")
    )

    allowed = known_categories | {
        "__MISSING__"
    }

    normalized = normalized.where(
        normalized.isin(allowed),
        "__UNKNOWN__"
    )

    categories = sorted(
        known_categories
        | {"__MISSING__", "__UNKNOWN__"}
    )

    encoder = OneHotEncoder(
        categories=[categories],

        handle_unknown="error",

        sparse_output=False,

        dtype=int
    )

    encoder.fit(train)

    encoded = encoder.transform(
        normalized.to_frame("channel")
    )

    print("Normalized categories:")
    print(normalized)

    print("\nEncoded dataset:")

    print(pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out()
    ))


if __name__ == "__main__":
    main()