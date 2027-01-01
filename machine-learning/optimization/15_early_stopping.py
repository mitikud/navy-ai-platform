def main():

    validation_losses = [
        1.20, 0.94, 0.76,
        0.61, 0.52, 0.46,
        0.43, 0.45, 0.49,
        0.55, 0.63
    ]

    patience = 3

    min_delta = 0.001

    best_loss = float("inf")

    best_epoch = 0

    waiting = 0

    for epoch, loss in enumerate(
        validation_losses,
        start=1
    ):

        if loss < best_loss - min_delta:

            best_loss = loss

            best_epoch = epoch

            waiting = 0

        else:

            waiting += 1

        print(
            f"Epoch={epoch}, "
            f"Loss={loss}, "
            f"Waiting={waiting}"
        )

        if waiting >= patience:

            print("Early stopping triggered")

            break

    print("Best epoch:", best_epoch)

    print("Best loss:", best_loss)


if __name__ == "__main__":
    main()