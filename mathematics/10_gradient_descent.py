
# 10.1 How does an AI model learn?
# Consider a simple linear model:
# y = wx+b
# where x Input, w Trainable weight,b Trainable bias
# y	Predicted output and# Y Actual output

# x=2, w=1, and b=0
# y = 2*1+0=2
# Actual output Y = 6

# The model needs to adjust its weight to produce a better prediction.

# 10.2 Loss function
# L = (y-Y)^2 = (2-6)^2 = 16

# The goal of training is to minimize this loss.

# 10.3 What is a derivative?
# A derivative measures how a function changes when its input changes.

#    f(w)=w^2
# Its derivative is:
# f'(w)=2w

# 10.4 Gradient descent formula
# w(new) = w(old) - alpha * L'(w)
# w model weight, alpha learning rate, L'(w) derivative of loss function with respect to weight
# The learning rate determines how large each optimization step will be.

# L = (y-Y)^2 = (y-Y)^2 = (wx+b-Y)^2
# L'(w) = 2(y-Y)x = 2(wx+b-Y)x

# initial weight w=1, learning rate alpha=0.1, input x=2, bias b=0, actual output Y=6

# Iteration 1
#  Prediction: y = 2*1+0=2
# Error: e = 2-6=-4
# Loss: L = (-4)^2=16
# Derivative(gradiant): L'(w) = 2(-4)*2=-16
# Weight update: w(new) = 1-0.1*(-16)=2.6

# Iteration 2
#  Prediction: y = 2*2.6+0=5.2
# Error: e = 5.2-6=-0.8
# Loss: L = (-0.8)^2=0.64
# Derivative(gradiant): L'(w) = 2(-0.8)*2=-3.2
# Weight update: w(new) = 2.6-0.1*(-3.2)=2.92

# Iteration 3
#  Prediction: y = 2*2.92+0=5.84
# Error: e = 5.84-6=-0.16
# Loss: L = (-0.16)^2=0.0256
# Derivative(gradiant): L'(w) = 2(-0.16)*2=-0.64
# Weight update: w(new) = 2.92-0.1*(-0.64)=2.984

def predict(
    x: float,
    weight: float
) -> float:

    return x * weight


def squared_error(
    actual: float,
    predicted: float
) -> float:

    return (predicted - actual) ** 2


def calculate_gradient(
    x: float,
    actual: float,
    predicted: float
) -> float:

    return 2 * (predicted - actual) * x


def gradient_descent(
    x: float,
    y: float,
    weight: float,
    learning_rate: float,
    epochs: int
) -> float:

    if learning_rate <= 0:
        raise ValueError(
            "Learning rate must be positive"
        )

    if epochs <= 0:
        raise ValueError(
            "Epochs must be positive"
        )

    for epoch in range(epochs):

        # Forward pass
        prediction = predict(x, weight)

        # Calculate prediction error
        loss = squared_error(y, prediction)

        # Calculate derivative
        gradient = calculate_gradient(
            x,
            y,
            prediction
        )

        print(
            f"Epoch: {epoch + 1}, "
            f"Weight: {weight:.6f}, "
            f"Prediction: {prediction:.6f}, "
            f"Loss: {loss:.6f}, "
            f"Gradient: {gradient:.6f}"
        )

        # Update model parameter
        weight -= learning_rate * gradient

    return weight


if __name__ == "__main__":

    trained_weight = gradient_descent(
        x=2,
        y=6,
        weight=1,
        learning_rate=0.1,
        epochs=10
    )

    print("\nFinal weight:", trained_weight)

    print(
        "Final prediction:",
        predict(2, trained_weight)
    )