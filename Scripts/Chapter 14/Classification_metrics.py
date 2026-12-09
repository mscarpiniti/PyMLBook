# -*- coding: utf-8 -*-
"""
This example computes several commonly used classification metrics,
including accuracy, balanced accuracy, precision, recall, and the (F_1) score.
The comparison illustrates how different metrics emphasize different aspects of
classifier performance and why the most appropriate measure depends on the
application.
This example illustrates also the confusion matrix as a fundamental tool for
evaluating classification models. The numbers of true positives, true negatives,
false positives, and false negatives are displayed explicitly, providing
information about the types of classification errors that cannot be obtained
from accuracy alone.

Created on Fri Sep 18 23:02:34 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import matthews_corrcoef


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_true = train_test_split(X, y, test_size=0.2, random_state=42)

tree = DecisionTreeClassifier(max_depth=5)

tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)


cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['negative', 'positive']
)
disp.plot(values_format='d', cmap='Blues')
disp.ax_.set_title('Confusion matrix')


acc = accuracy_score(y_true, y_pred)
bacc = balanced_accuracy_score(y_true, y_pred)
pre = precision_score(y_true, y_pred)
rec = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
mcc = matthews_corrcoef(y_true, y_pred)

print("Accuracy:", round(100*acc, 2))
print("Balanced accuracy:", round(bacc, 2))
print("Precision:", round(pre, 2))
print("Recall:", round(rec, 2))
print("F1-score:", round(f1, 2))
print("MCC:", round(mcc, 2))


# %% Multiclass

"""
This example illustrates how precision, recall, and (F_1) scores can be extended
to multiclass problems. Macro, micro, weighted, and class-wise averages are
compared to show how the contribution of individual classes changes according to
the selected aggregation strategy.
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

X, y = load_wine(return_X_y=True)

X_train, X_test, y_train, y_true = train_test_split(X, y, test_size=0.2, random_state=42)

tree = DecisionTreeRegressor(max_depth=10)

tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)


# Metrics
pre_macro = precision_score(y_true, y_pred, average='macro')
rec_micro = recall_score(y_true, y_pred, average='micro')
f1_weighted = f1_score(y_true, y_pred, average='weighted')
f1_per_class = f1_score(y_true, y_pred, average=None)


print("Macro precision:", round(pre_macro, 2))
print("Micro recall:", round(rec_micro, 2))
print("Weighted F1-score:", round(f1_weighted, 2))
print("Per-class F1-score:", f1_per_class)


"""
This example uses Scikit-learn's classification_report to obtain a compact
summary of classifier performance. Precision, recall, (F_1) score, and support
are reported for each class together with suitable aggregate measures, providing
a convenient overview of class-wise behavior.
"""
from sklearn.metrics import classification_report

print(classification_report(
    y_true,
    y_pred,
    target_names=['Class 1', 'Class 2', 'Class 3'],
    digits=3   # Set the numeric precision
))



# %% ROC and AUC

"""
This example evaluates a binary classifier over a range of decision thresholds
using the Receiver Operating Characteristic curve.
The true-positive and false-positive rates are analyzed together with the area
under the ROC curve, providing a threshold-independent measure of the model's
ranking ability.
"""

from sklearn.metrics import roc_curve
from sklearn.metrics import RocCurveDisplay
# from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.metrics import average_precision_score


y_proba = tree.predict_proba(X_test)
y_score = y_proba[:,1]

fpr, tpr, thresholds = roc_curve(y_true, y_score)

RocCurveDisplay.from_predictions(
    y_true, y_score,
    plot_chance_level=True
)


# roc_auc = auc(fpr, tpr)
roc_auc = roc_auc_score(y_true, y_score)

print("AUC:", roc_auc)


"""
This example illustrates precision--recall analysis for binary classification.
Precision and recall are evaluated as the decision threshold varies, while
average precision provides a scalar summary that is particularly useful when the
positive class is relatively rare.
"""
precision, recall, thresholds = precision_recall_curve(y_true, y_score)

PrecisionRecallDisplay.from_predictions(y_true, y_score)


ap = average_precision_score(y_true, y_score)

print("Average precision:", ap)
