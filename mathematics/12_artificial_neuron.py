import math

from matrix_math import multiply

def sigmoid(z: float) -> float:

    # Numerically stable sigmoid
    if z >= 0:
        return 1 / (1 + math.exp(-z))

    exp_z = math.exp(z)

    return exp_z / (1 + exp_z)


def relu(z: float) -> float:

    return max(0.0, z)


def neuron(
    inputs: list[float],
    weights: list[float],
    bias: float
) -> float:

    if not inputs or len(inputs) != len(weights):
        raise ValueError("Invalid input dimensions")

    weighted_sum = sum(
        x * w
        for x, w in zip(inputs, weights)
    )

    z = weighted_sum + bias

    return sigmoid(z)

def multi_neuron(
    inputs: list[list[float]],
    weights: list[list[float]],
    biases: list[float]
) -> list[float]:

    if not inputs or not weights or len(inputs[0]) != len(weights):
        raise ValueError("Invalid input dimensions")

    
    result = multiply(inputs, weights)
    z = [
        value + bias
        for value, bias in zip(
            result[0],
            biases
        )
    ]
    print(f"Weighted sums (z): {z}")
    return [sigmoid(value) for value in z]

# Multiple neurons using matrix multiplication

if __name__ == "__main__":

    inputs = [0.8, 0.4, 0.6]

    weights = [0.5, -0.2, 0.9]

    bias = 0.1

    result = neuron(
        inputs,
        weights,
        bias
    )

    print(f"Neuron output: {result:.4f}")

    inputs = [[0.8, 0.4, 0.6]]

    weights = [
        [0.5, 0.2],
        [-0.2, 0.7],
        [0.9, -0.3]
    ]

    biases = [0.1, 0.2]
    print(f"Multi-neuron output: {multi_neuron(inputs, weights, biases)}")