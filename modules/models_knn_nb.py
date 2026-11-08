"""QA-3.4: model registry consumed by experiment_runner/pipeline_slots."""
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


def make_knn():
    return KNeighborsClassifier(n_jobs=-1)


def make_gaussian_nb():
    return GaussianNB()


MODELS = {
    "knn": {"make": make_knn, "dense": False, "nan_ok": False, "score": "proba"},
    "gaussian_nb": {"make": make_gaussian_nb, "dense": True, "nan_ok": False, "score": "proba"},
}
