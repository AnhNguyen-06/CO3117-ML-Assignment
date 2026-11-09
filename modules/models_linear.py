"""Logistic Regression and linear SVM for the runner (Thành; written by Tuấn Anh before 06/11).

MODELS contract (see modules/model_registry.py): "make" builds the default estimator, "dense" says whether it needs
a dense matrix, "nan_ok" whether it accepts NaN, "score" which continuous output AUC/AP use.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def make_logreg():
    # lbfgs on standardised numerics plus one-hot converges well inside 2000 iterations on Kick
    return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)


def make_linear_svm():
    # dual="auto" picks the primal problem here, since rows outnumber columns
    return LinearSVC(dual="auto", max_iter=5000, random_state=RANDOM_STATE)


MODELS = {
    "logreg": {"make": make_logreg, "dense": False, "nan_ok": False, "score": "proba"},
    "linear_svm": {"make": make_linear_svm, "dense": False, "nan_ok": False, "score": "decision"},
}
