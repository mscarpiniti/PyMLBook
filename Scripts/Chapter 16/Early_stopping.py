# -*- coding: utf-8 -*-
"""
This example illustrates early stopping as an implicit regularization strategy
for iterative learning algorithms.
An MLPClassifier is trained while monitoring performance on an internal
validation subset, and training is automatically terminated when the validation
score no longer improves sufficiently, reducing unnecessary computation and
limiting overfitting.
This example examines the optimization history of the neural network used for
early stopping. The training loss and validation accuracy are plotted as functions
of the epoch number, illustrating how continued reduction of the training loss
does not necessarily correspond to continued improvement in generalization
performance.

Created on Mon Sep 14 16:44:59 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""



import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier


X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    stratify=y,
    random_state=1,
)


mlp_pipe = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(50,),
        solver='adam',
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        tol=1e-4,
        random_state=1,
    ),
)

mlp_pipe.fit(X_train, y_train)
mlp = mlp_pipe.named_steps['mlpclassifier']

print(f'Stopped after {mlp.n_iter_} epochs')
print(f'Best validation accuracy: {mlp.best_validation_score_:.3f}')
print(f'Test accuracy: {mlp_pipe.score(X_test, y_test):.3f}')


epochs = np.arange(1, mlp.n_iter_ + 1)

fig, ax1 = plt.subplots()
ax1.plot(epochs, mlp.loss_curve_)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Training loss')

ax2 = ax1.twinx()
ax2.plot(epochs, mlp.validation_scores_, ls='--', color='red')
ax2.set_ylabel('Validation accuracy')

fig.tight_layout()
plt.show()
