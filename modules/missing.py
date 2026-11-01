from typing import Any
from sklearn.base import BaseEstimator
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

def make_numeric_imputer(name: str = "mean", add_indicator: bool = False, random_state=42) -> BaseEstimator:
    if name == "mean":
        return SimpleImputer(strategy="mean", add_indicator=add_indicator)
    if name == "median":
        return SimpleImputer(strategy="median", add_indicator=add_indicator)
    if name == "knn":
        return KNNImputer(n_neighbors=5, add_indicator=add_indicator)
    if name == "iterative":
        return IterativeImputer(
            max_iter=10,
            random_state=random_state,
            add_indicator=add_indicator,
        )
    raise ValueError(f"Unknown numeric imputer strategy: '{name}'")

def make_categorical_imputer(name: str = "constant_missing") -> BaseEstimator:
    if name == "constant_missing":
        return SimpleImputer(strategy="constant", fill_value="Missing")
    if name == "most_frequent":
        return SimpleImputer(strategy="most_frequent")
    raise ValueError(f"Unknown categorical imputer strategy: '{name}'")
