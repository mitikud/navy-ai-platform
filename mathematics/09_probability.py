
# Lesson 09 — Probability
# 9.1 What is probability?
# Probability is a mathematical measurement of how likely an event is to occur.

# Probability ranges between zero and one.
# 0 <= P(A) <= 1

# 0.0	    Impossible
# 0.25	25% likelihood
# 0.50	50% likelihood
# 0.75	75% likelihood
# 1.0	    Certain

# 9.2 Basic probability
# For equally likely outcomes, or when calculating observed relative frequency:
# P(A)= Favorable outcomes /Total outcomes

# Legitimate	980
# Fraudulent	20
# Total	1,000
# P(Fraud)=20/1000=0.02

# 9.4 Joint probability
# Joint probability measures the probability that two events occur together.
#   P(A n B)

# If events A and B are independent:
#   P(A n B)=P(A)P(B)


# For dependent events, the general formula is:
#   P(A n B)=P(A|B)P(B)

# 9.5 Conditional probability
# Conditional probability measures the probability of an event given that another event has occurred.
#   P(A|B) = P(A n B) / P(B)

# Category	               Fraudulent	Legitimate	Total
# --------------------------------------------------------
# High-value transactions	15	           85	     100
# Other transactions	    5	           895	     900
# =========================================================
# Total	                    20	           980	     1,000

# Calculate the probability of fraud given a high-value transaction:
# P(Fraud|HighValue) = (15/1000)/(100/1000) = 15/100 = 0.15

# 9.6 Bayes' theorem
# Bayes' theorem allows us to update probabilities when new evidence becomes available.
# P(A|B) = P(B|A)P(A) / P(B)

# P(Fraud|HighValue) = P(HighValue|Fraud)P(Fraud) / P(HighValue)
# P(Fraude) = 20/1000 = 0.02
# P(HighValue) = 100/1000 = 0.1
# P(HighValue|Fraud) = (15/1000)/(20/1000) = 15/20 = 0.75

# P(Fraud|HighValue) = (0.75 * 0.02) / 0.1 = 0.15

def probability(
    favorable: int,
    total: int
) -> float:

    if total <= 0:
        raise ValueError("Total must be positive")

    if favorable < 0 or favorable > total:
        raise ValueError("Invalid favorable outcomes")

    return favorable / total


def complement(p: float) -> float:

    return 1 - p


def joint_probability(
    p_a: float,
    p_b: float
) -> float:

    # Assumes independent events
    return p_a * p_b


def conditional_probability(
    p_joint: float,
    p_b: float
) -> float:

    if p_b <= 0:
        raise ValueError("Evidence must be positive")

    return p_joint / p_b


def bayes_theorem(
    likelihood: float,
    prior: float,
    evidence: float
) -> float:

    if evidence <= 0:
        raise ValueError("Evidence must be positive")

    return likelihood * prior / evidence


if __name__ == "__main__":

    fraud = probability(20, 1000)

    high_value = probability(100, 1000)

    joint = probability(15, 1000)

    likelihood = probability(15, 20)

    posterior = bayes_theorem(
        likelihood,
        fraud,
        high_value
    )

    print("Fraud probability:", fraud)

    print("Legitimate probability:", complement(fraud))

    print(
        "Conditional probability:",
        conditional_probability(joint, high_value)
    )

    print("Bayesian posterior:", posterior)