import numpy as np
from libmlp import MLP

from fashion_mnist import SEED, build_model, load_data


def check_reference_gradients(model: MLP, X: np.ndarray, y: np.ndarray) -> None:
    # Independent float64 reference for the experiment's ReLU/Softmax model.
    parameters = [
        model.get_layer_parameters(layer) for layer in range(model.num_layers)
    ]
    activations = [X.astype(np.float64)]
    for weights, bias in parameters[:-1]:
        activations.append(np.maximum(activations[-1] @ weights + bias, 0))

    weights, bias = parameters[-1]
    logits = activations[-1] @ weights + bias
    exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
    delta = exponentials / exponentials.sum(axis=1, keepdims=True)
    delta[np.arange(len(y)), y] -= 1.0

    model.train_step(X, y, lr=0.0)
    max_weight_error = 0.0
    max_bias_error = 0.0
    for layer in reversed(range(model.num_layers)):
        expected_weights = activations[layer].T @ delta / len(y)
        expected_bias = delta.mean(axis=0)
        actual_weights, actual_bias = model.get_layer_gradients(layer)
        np.testing.assert_allclose(
            actual_weights, expected_weights, rtol=1e-5, atol=1e-7
        )
        np.testing.assert_allclose(actual_bias, expected_bias, rtol=1e-5, atol=1e-7)
        max_weight_error = max(
            max_weight_error, np.abs(actual_weights - expected_weights).max()
        )
        max_bias_error = max(max_bias_error, np.abs(actual_bias - expected_bias).max())
        if layer:
            delta = (delta @ parameters[layer][0].T) * (activations[layer] > 0)

    print(
        "Float64 reference passed; max absolute error: "
        f"weights={max_weight_error:.3g}, biases={max_bias_error:.3g}"
    )


if __name__ == "__main__":
    X_train, _, y_train, _ = load_data()

    # Library-provided check
    np.random.seed(SEED)
    gradient_model = build_model()
    X_check, y_check = X_train[:64], y_train[:64]
    gradient_check = gradient_model.check_gradients(
        X_check, y_check, epsilon=1e-3, num_checks=3
    )
    print(f"Gradient check passed: {gradient_check['passed']}")
    print(f"Maximum relative error: {gradient_check['max_relative_error']:.6g}")
    for entry in gradient_check["details"]:
        print(
            f"{entry['param']:>15}: analytical={entry['analytic']:+.6g}, "
            f"numerical={entry['numeric']:+.6g}, relative error={entry['rel_error']:.6g}"
        )

    check_reference_gradients(gradient_model, X_check, y_check)
