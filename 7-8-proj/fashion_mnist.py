import numpy as np
from libmlp import MLP, Activation, DenseLayer, LayerInit, Loss, set_rng_seed
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

SEED = 42


def load_data():
    images, labels = fetch_openml(
        "Fashion-MNIST", version=1, return_X_y=True, as_frame=False, parser="auto"
    )
    return train_test_split(
        (images / 255.0).astype(np.float32),
        labels.astype(np.int32),
        train_size=25_000,
        test_size=5_000,
        stratify=labels,
        random_state=SEED,
    )


def build_model() -> MLP:
    set_rng_seed(SEED)
    return MLP(
        Loss.CCE,
        DenseLayer(784, 128, Activation.RELU, LayerInit.KAIMING),
        DenseLayer(128, 64, Activation.RELU, LayerInit.KAIMING),
        DenseLayer(64, 32, Activation.RELU, LayerInit.KAIMING),
        DenseLayer(32, 10, Activation.SOFTMAX, LayerInit.XAVIER),
    )
