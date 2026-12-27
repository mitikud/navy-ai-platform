import numpy as np


def main() -> None:

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    first = rng1.random(5)
    second = rng2.random(5)

    print("First:", first)
    print("Second:", second)

    print(
        "Same seed:",
        np.array_equal(first, second)
    )

    # Generator state advances
    third = rng1.random(5)

    print(
        "Same generator, next sequence:",
        np.array_equal(first, third)
    )

    # Different seed
    rng3 = np.random.default_rng(100)

    fourth = rng3.random(5)

    print(
        "Different seed:",
        np.array_equal(first, fourth)
    )

    # Independent random streams
    seed_sequence = np.random.SeedSequence(42)

    child_seeds = seed_sequence.spawn(2)
    print("Child seeds:", child_seeds)

    customer_rng = np.random.default_rng(
        child_seeds[0]
    )

    transaction_rng = np.random.default_rng(
        child_seeds[1]
    )

    print("Customer stream:")
    print(customer_rng.random(5))

    print("Transaction stream:")
    print(transaction_rng.random(5))


if __name__ == "__main__":
    main()