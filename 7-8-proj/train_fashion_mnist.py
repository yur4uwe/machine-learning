from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from libmlp import MLP

from fashion_mnist import SEED, build_model, load_data

EPOCHS = 25
BATCH_SIZE = 128
LEARNING_RATE = 0.05


def evaluate(model: MLP, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    model.eval()
    probabilities = model.forward(X)
    correct_class = probabilities[np.arange(len(y)), y]
    loss = -np.log(np.clip(correct_class, 1e-15, 1.0)).mean()
    accuracy = 100.0 * (probabilities.argmax(axis=1) == y).mean()
    return float(loss), float(accuracy)


if __name__ == "__main__":
    X_train, X_val, y_train, y_val = load_data()
    model = build_model()
    rng = np.random.default_rng(SEED)
    train_metrics = np.empty((EPOCHS, 2))
    val_metrics = np.empty((EPOCHS, 2))
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            model.train_step(X_train[batch], y_train[batch], lr=LEARNING_RATE)
        train_metrics[epoch] = evaluate(model, X_train[:5000], y_train[:5000])
        val_metrics[epoch] = evaluate(model, X_val, y_val)

    final_loss, final_accuracy = val_metrics[-1]
    print(f"Validation accuracy: {final_accuracy:.2f}%; CCE: {final_loss:.4f}")

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    epochs = np.arange(1, EPOCHS + 1)
    for i, (axis, ylabel) in enumerate(zip(axes, ("Втрати (CCE)", "Точність, %"))):
        axis.plot(epochs, train_metrics[:, i], label="Навчальна вибірка")
        axis.plot(epochs, val_metrics[:, i], label="Валідаційна вибірка")
        axis.set(xlabel="Епоха", ylabel=ylabel)
        axis.legend()
    figure.savefig(
        Path(__file__).with_name("assets") / "fashion-mnist-learning-curves.png",
        dpi=150,
    )
    plt.close(figure)
