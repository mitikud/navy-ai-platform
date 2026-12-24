import math

# 11.1 What is Softmax?
# Softmax converts a vector of raw numerical scores, called logits, into a probability distribution.

# The resulting values are between zero and one and sum to one.

# Softmax is widely used in multiclass classification and transformer-based language models.

# Imagine NavyAI receives this customer message:
# I noticed an unauthorized transaction on my account.
# Our classification model produces four raw scores.
# Intent: FRAUD, CARD, BALANCE, LOAN
# Logits: [4.0, 2.0, 1.0, 0.5]

# The softmax function converts these logits into probabilities:
# 11.3 Mathematical formula
# softmax(z_i) = exp(z_i) / sum(exp(z_j)) for j in range(len(logits))
# Where z_i is the logit(Raw score) for class i, and the denominator is the sum of exponentials of all logits.
# given logits [4.0, 2.0, 1.0, 0.5], the softmax probabilities are:

# FRAUD: 
# softmax(4.0) = exp(4.0) / (exp(4.0) + exp(2.0) + exp(1.0) + exp(0.5)) ≈ 0.8438

# CARD:
# softmax(2.0) = exp(2.0) / (exp(4.0) + exp(2.0) + exp(1.0) + exp(0.5)) ≈ 0.1142

# BALANCE:
# softmax(1.0) = exp(1.0) / (exp(4.0) + exp(2.0) + exp(1.0) + exp(0.5)) ≈ 0.0421

# LOAN:
# softmax(0.5) = exp(0.5) / (exp(4.0) + exp(2.0) + exp(1.0) + exp(0.5)) ≈ 0.0038

# for stability, we subtract the maximum logit from each logit before exponentiating.
# formula: softmax(z_i) = exp(z_i - max(logits)) / sum(exp(z_j - max(logits))) for j in range(len(logits))
def softmax(
    logits: list[float]
) -> list[float]:

    if not logits:
        raise ValueError("Logits cannot be empty")

    if not all(math.isfinite(z) for z in logits):
        raise ValueError("Logits must be finite")

    # Numerical stability
    maximum = max(logits)

    exponentials = [
        math.exp(value - maximum)
        for value in logits
    ]

    total = math.fsum(exponentials)

    return [
        value / total
        for value in exponentials
    ]


def predict_class(
    labels: list[str],
    logits: list[float]
) -> tuple[str, float]:

    if len(labels) != len(logits):
        raise ValueError("Invalid dimensions")

    probabilities = softmax(logits)

    index = max(
        range(len(probabilities)),
        key=probabilities.__getitem__
    )

    return labels[index], probabilities[index]


if __name__ == "__main__":

    labels = [
        "FRAUD",
        "CARD",
        "BALANCE",
        "LOAN"
    ]

    logits = [4.0, 2.0, 1.0, 0.5]

    probabilities = softmax(logits)

    for label, p in zip(labels, probabilities):

        print(f"{label}: {p:.4%}")

    print("Total:", sum(probabilities))

    label, confidence = predict_class(
        labels,
        logits
    )

    print("Prediction:", label)

    print(f"Score: {confidence:.4%}")

    print(
        "Large logits:",
        softmax([1000, 1001, 1002])
    )