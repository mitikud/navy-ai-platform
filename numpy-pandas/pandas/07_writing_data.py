from pathlib import Path

import pandas as pd


def main() -> None:

    root = Path(__file__).resolve().parents[2]

    source = (
        root
        / "data"
        / "raw"
        / "synthetic"
        / "transactions.csv"
    )

    output = (
        root / "data" / "processed" / "pandas"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(source)

    sample = df.head(100).copy()

    # Export CSV
    sample.to_csv(
        output / "transaction_sample.csv",
        index=False
    )

    # Export JSON
    sample.to_json(
        output / "transaction_sample.json",
        orient="records",
        indent=2
    )

    # Export compressed CSV
    sample.to_csv(
        output / "transaction_sample.csv.gz",
        index=False,
        compression="gzip"
    )

    print("Files exported to:", output)


if __name__ == "__main__":
    main()