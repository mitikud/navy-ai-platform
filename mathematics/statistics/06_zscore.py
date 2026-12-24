def z_score(
    value: float,
    mean: float,
    std: float
) -> float:

    if std <= 0:
        raise ValueError(
            "Standard deviation must be positive"
        )

    return (value - mean) / std


def is_anomaly(
    value: float,
    mean: float,
    std: float,
    threshold: float = 3.0
) -> bool:

    if threshold <= 0:
        raise ValueError(
            "Threshold must be positive"
        )

    score = z_score(value, mean, std)

    return abs(score) >= threshold


if __name__ == "__main__":

    print(z_score(600, 300, 50))

    print(is_anomaly(600, 300, 50))