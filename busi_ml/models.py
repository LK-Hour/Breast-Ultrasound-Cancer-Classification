"""The classical models: scikit-learn pipelines and the hyperparameter grids searched in the inner CV.

Every pipeline starts with a StandardScaler, so scaling is fitted on the training fold only.
Models that support it use class_weight="balanced" because the classes are imbalanced (56/27/17%).
"""
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 0


def _pipe(clf):
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def model_zoo():
    """name -> (pipeline, param_grid, course week)."""
    return {
        "Logistic regression": (
            _pipe(LogisticRegression(class_weight="balanced", max_iter=5000)),
            {"clf__C": [0.001, 0.01, 0.1, 1, 10]}, "W4"),
        "k-nearest neighbours": (
            _pipe(KNeighborsClassifier()),
            {"clf__n_neighbors": [3, 5, 9, 15, 25], "clf__weights": ["uniform", "distance"]}, "W6"),
        "SVM (linear)": (
            _pipe(SVC(kernel="linear", class_weight="balanced", probability=True, random_state=SEED)),
            {"clf__C": [0.0001, 0.001, 0.01, 0.1, 1]}, "W6"),
        "SVM (RBF)": (
            _pipe(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.1, 0.01]}, "W6"),
        "Decision tree": (
            _pipe(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
            {"clf__max_depth": [2, 3, 5, 8, None], "clf__min_samples_leaf": [1, 5, 10]}, "W6"),
        "Random forest": (
            _pipe(RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=1)),
            {"clf__max_features": ["sqrt", 0.2], "clf__min_samples_leaf": [1, 3]}, "W6"),
        "Gradient boosting": (
            _pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, max_iter=300,
                                                 early_stopping=False)),
            {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [7, 15],
             "clf__l2_regularization": [0.0, 1.0]}, "W6"),
        "MLP": (
            _pipe(MLPClassifier(max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=SEED)),
            {"clf__hidden_layer_sizes": [(64,), (256,), (256, 64)], "clf__alpha": [1e-4, 1e-2, 1.0]}, "W7"),
    }


def pca_model(name, n_components):
    """Logistic regression or RBF SVM after PCA with n_components (for the PCA sweep)."""
    pipe, grid, _ = model_zoo()[name]
    steps = [s for s in pipe.steps if s[0] != "clf"]
    steps += [("pca", PCA(n_components=n_components, random_state=SEED)), ("rescale", StandardScaler()),
              pipe.steps[-1]]
    return Pipeline(steps), grid
