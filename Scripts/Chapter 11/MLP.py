# -*- coding: utf-8 -*-
"""
This example applies a multilayer perceptron implemented from scratch to a
classification problem. The network combines nonlinear hidden units, mini-batch
learning, forward propagation, backpropagation, regularization, and validation
monitoring to illustrate the main computational ingredients of neural-network
training.

Created on Fri Jul 24 16:02:37 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from seaborn import load_dataset


class NeuralNetMLP:
    """One-hidden-layer multilayer perceptron classifier."""

    def __init__(
        self,
        n_hidden=30,
        l2=0.0,
        epochs=100,
        eta=1e-3,
        shuffle=True,
        minibatch_size=32,
        seed=None,
        early_stopping=False,
        patience=20,
        tol=1e-5,
        verbose=False,
    ):

        self.n_hidden = n_hidden
        self.l2 = l2
        self.epochs = epochs
        self.eta = eta
        self.shuffle = shuffle
        self.minibatch_size = minibatch_size
        self.seed = seed
        self.early_stopping = early_stopping
        self.patience = patience
        self.tol = tol
        self.verbose = verbose

        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _sigmoid(z):
        """Numerically stable sigmoid."""
        z = np.clip(z, -250.0, 250.0)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _softmax(z):
        """Numerically stable row-wise softmax."""
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _initialize_parameters(self, n_features, n_classes):
        """Xavier initialization."""
        hidden_limit = np.sqrt(6.0 / (n_features + self.n_hidden))
        output_limit = np.sqrt(6.0 / (self.n_hidden + n_classes))

        self.w_h = self.rng.uniform(
            -hidden_limit,
            hidden_limit,
            size=(n_features, self.n_hidden),
        )
        self.b_h = np.zeros(self.n_hidden)

        self.w_out = self.rng.uniform(
            -output_limit,
            output_limit,
            size=(self.n_hidden, n_classes),
        )
        self.b_out = np.zeros(n_classes)

    def _forward(self, X):
        """Forward propagation."""
        z_h = X @ self.w_h + self.b_h
        a_h = self._sigmoid(z_h)

        z_out = a_h @ self.w_out + self.b_out
        a_out = self._softmax(z_out)

        return z_h, a_h, z_out, a_out

    def _encode_labels(self, y):
        """Convert original labels into integer indices."""
        encoded = np.empty(len(y), dtype=int)

        for i, label in enumerate(y):
            if label not in self.class_to_index_:
                raise ValueError(f"Unknown class label: {label}")
            encoded[i] = self.class_to_index_[label]

        return encoded

    def _loss(self, probabilities, y_encoded):
        """Cross-entropy loss with L2 regularization."""
        eps = np.finfo(float).eps

        correct_probabilities = probabilities[np.arange(len(y_encoded)), y_encoded]

        cross_entropy = -np.mean(np.log(np.clip(correct_probabilities, eps, 1.0)))

        regularization = (
            0.5  * self.l2 / self.n_train_
            * (np.sum(self.w_h**2) + np.sum(self.w_out**2))
        )

        return cross_entropy + regularization

    @staticmethod
    def _accuracy(probabilities, y_encoded):
        predictions = np.argmax(probabilities, axis=1)
        return np.mean(predictions == y_encoded)

    def _save_parameters(self):
        return {
            "w_h": self.w_h.copy(),
            "b_h": self.b_h.copy(),
            "w_out": self.w_out.copy(),
            "b_out": self.b_out.copy(),
        }

    def _restore_parameters(self, parameters):
        self.w_h = parameters["w_h"]
        self.b_h = parameters["b_h"]
        self.w_out = parameters["w_out"]
        self.b_out = parameters["b_out"]

    def fit(
        self,
        X_train,
        y_train,
        X_valid=None,
        y_valid=None,
    ):
        """Train the neural network."""
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train)

        self.classes_, y_train_encoded = np.unique(
            y_train,
            return_inverse=True,
        )

        self.class_to_index_ = {
            label: index
            for index, label in enumerate(self.classes_)
        }

        self.n_features_in_ = X_train.shape[1]
        self.n_outputs_ = len(self.classes_)
        self.n_train_ = len(X_train)

        if X_valid is not None:
            X_valid = np.asarray(X_valid, dtype=float)
            y_valid = np.asarray(y_valid)
            y_valid_encoded = self._encode_labels(y_valid)
        else:
            y_valid_encoded = None

        self.rng = np.random.default_rng(self.seed)
        self._initialize_parameters(
            self.n_features_in_,
            self.n_outputs_,
        )

        self.eval_ = {
            "train_loss": [],
            "train_acc": [],
        }

        if X_valid is not None:
            self.eval_["valid_loss"] = []
            self.eval_["valid_acc"] = []

        indices = np.arange(self.n_train_)

        best_loss = np.inf
        best_parameters = None
        epochs_without_improvement = 0

        for epoch in range(self.epochs):

            if self.shuffle:
                self.rng.shuffle(indices)

            for start in range(
                0,
                self.n_train_,
                self.minibatch_size,
            ):
                batch_indices = indices[start:start + self.minibatch_size]

                X_batch = X_train[batch_indices]
                y_batch = y_train_encoded[batch_indices]

                batch_size = len(X_batch)

                _, a_h, _, probabilities = self._forward(X_batch)

                # Softmax-cross-entropy derivative.
                delta_out = probabilities.copy()
                delta_out[np.arange(batch_size), y_batch] -= 1.0
                delta_out /= batch_size

                grad_w_out = a_h.T @ delta_out
                grad_b_out = np.sum(delta_out, axis=0)

                delta_h = (delta_out @ self.w_out.T) * a_h * (1.0 - a_h)

                grad_w_h = X_batch.T @ delta_h
                grad_b_h = np.sum(delta_h, axis=0)

                # Regularize weights, but not biases.
                reg_scale = self.l2 / self.n_train_

                grad_w_out += (reg_scale * self.w_out)
                grad_w_h += reg_scale * self.w_h

                # Gradient-descent update.
                self.w_out -= self.eta * grad_w_out
                self.b_out -= self.eta * grad_b_out

                self.w_h -= self.eta * grad_w_h
                self.b_h -= self.eta * grad_b_h

            # Training metrics.
            train_probabilities = self._forward(X_train)[-1]

            train_loss = self._loss(train_probabilities, y_train_encoded)
            train_acc = self._accuracy(train_probabilities, y_train_encoded)

            self.eval_["train_loss"].append(train_loss)
            self.eval_["train_acc"].append(train_acc)

            # Validation metrics.
            if X_valid is not None:
                valid_probabilities = self._forward(X_valid)[-1]

                valid_loss = self._loss(valid_probabilities, y_valid_encoded)
                valid_acc = self._accuracy(valid_probabilities, y_valid_encoded)

                self.eval_["valid_loss"].append(valid_loss)
                self.eval_["valid_acc"].append(valid_acc)

                monitored_loss = valid_loss
            else:
                valid_loss = None
                valid_acc = None
                monitored_loss = train_loss

            if self.verbose:
                interval = max(1, self.epochs // 10)

                if epoch == 0 or (epoch + 1) % interval == 0:
                    message = (
                        f"Epoch {epoch + 1}/{self.epochs} "
                        f"- loss: {train_loss:.4f} "
                        f"- acc: {train_acc:.4f}"
                    )

                    if valid_loss is not None:
                        message += (
                            f" - val_loss: {valid_loss:.4f}"
                            f" - val_acc: {valid_acc:.4f}"
                        )

                    print(message)

            # Optional early stopping.
            if monitored_loss < best_loss - self.tol:
                best_loss = monitored_loss
                best_parameters = self._save_parameters()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            self.n_epochs_ = epoch + 1

            if (
                self.early_stopping
                and epochs_without_improvement
                >= self.patience
            ):
                if self.verbose:
                    print(
                        "Early stopping after "
                        f"{self.n_epochs_} epochs."
                    )
                break

        if (
            self.early_stopping
            and best_parameters is not None
        ):
            self._restore_parameters(best_parameters)

        return self

    def predict_proba(self, X):
        """Return the estimated class probabilities."""
        self._check_is_fitted()

        X = np.asarray(X, dtype=float)

        return self._forward(X)[-1]

    def predict(self, X):
        """Return predicted class labels."""
        probabilities = self.predict_proba(X)
        encoded_predictions = np.argmax(
            probabilities,
            axis=1,
        )
        return self.classes_[encoded_predictions]

    def score(self, X, y):
        """Return the classification accuracy."""
        y = np.asarray(y)
        predictions = self.predict(X)
        return np.mean(predictions == y)

    def _check_is_fitted(self):
        required_attributes = (
            "classes_",
            "w_h",
            "b_h",
            "w_out",
            "b_out",
        )

        if not all(
            hasattr(self, name)
            for name in required_attributes
        ):
            raise RuntimeError(
                "The model must be fitted before prediction."
            )




# %% Apply MLP to the Penguin dataset

rng = np.random.default_rng(42)
data = load_dataset("penguins")
columns = [
    "species",
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]

data = data[columns].dropna()
idx = rng.permutation(len(data))
data = data.iloc[idx].reset_index(drop=True)

X = data.iloc[:, 1:].to_numpy(dtype=float)
label_map = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
y = data["species"].map(label_map).to_numpy(dtype=int)

n_train = int(0.67 * len(data))
X_train, X_test = X[:n_train], X[n_train:]
y_train, y_test = y[:n_train], y[n_train:]


mlp = NeuralNetMLP(
    n_hidden=400,
    minibatch_size=16,
    eta=5e-6,
    epochs=1000,
    l2=0.1,
)
mlp.fit(X_train, y_train)
y_pred = mlp.predict(X_test)

accuracy = np.mean(y_pred == y_test)
print(f"Accuracy = {100.0 * accuracy:.2f}%")


# Plot the loss function
plt.figure()
plt.plot(mlp.eval_["train_loss"])
plt.grid()
plt.title('Loss function')
plt.xlabel('Iteration')
plt.ylabel('Loss')
