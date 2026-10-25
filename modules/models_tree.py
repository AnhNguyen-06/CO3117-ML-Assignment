from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

def make_decision_tree():
    return DecisionTreeClassifier(random_state=42)

def make_random_forest():
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)

MODELS = {
    "decision_tree": {"make": make_decision_tree, "dense": False, "nan_ok": False, "score": "proba"},
    "random_forest": {"make": make_random_forest, "dense": False, "nan_ok": True, "score": "proba"},
}