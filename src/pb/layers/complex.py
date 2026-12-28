from typing import Optional, List
import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from pb.layers.logreg import SparseLogisticRegression
from sklearn.metrics import hinge_loss, log_loss
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_X_y, check_array
from sklearn.exceptions import NotFittedError

from pb.cpl import WarmStartColumnGenerationCPL


class _CPLLPWrapper:
    def __init__(self, C: float, class_weight_mode: str = "balanced"):
        self.C = C
        self.class_weight_mode = class_weight_mode
        self.model_ = None

    def fit(self, X, y, sample_weight=None):
        if hasattr(X, "toarray"):
            X = X.toarray()
        y_enc = np.asarray(y)
        self.model_ = WarmStartColumnGenerationCPL(
            C=self.C, class_weight_mode=self.class_weight_mode, threads=1
        )
        self.model_.fit(X, y_enc, sample_weight=sample_weight)
        self.coef_ = np.asarray(self.model_.w_).reshape(1, -1)
        self.intercept_ = np.asarray([self.model_.b_])
        # Use common objective semantics and shape: (sum_i xi_i, ||w||_1).
        scores = np.asarray(self.model_.decision_function(X)).reshape(-1)
        pos_label = self.model_.classes_[1]
        y_pm = np.where(y_enc == pos_label, 1.0, -1.0)
        xi_sum = float(np.maximum(0.0, 1.0 - y_pm * scores).sum())
        l1_norm = float(np.abs(self.model_.w_).sum())
        self.final_objective_ = (xi_sum, l1_norm)
        return self

    def decision_function(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        return self.model_.decision_function(X)

    def predict(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        return self.model_.predict(X).astype(int)

class ComplexL1NeuronsClassifier(BaseEstimator, ClassifierMixin):
    """
    Complex layer classifier with sequentially fitted sparse linear neurons.

    Each neuron trains on the remaining features. Features with nonzero
    coefficients are removed from the pool before fitting the next neuron.
    The fitted neurons predict by majority vote.

    Parameters
    ----------
    n_neurons : int
        Maximum number of neurons (L).
    base_model : {"logreg", "svm", "cpl"}
        "logreg" -> SparseLogisticRegression with L1 regularization,
                    feature generation and an unpenalized intercept.
        "svm"    -> LinearSVC with L1 regularization.
        "cpl"    -> convex piecewise-linear neuron solved by LP.
    C : float
        Regularization parameter shared by all neurons.
    class_weight_mode : {"balanced", "uniform"}
        Sample weighting scheme for all base models.
    max_iter : int
        Maximum number of iterations.
    random_state : Optional[int]
        Random seed.
    zero_threshold : float
        Treat coefficients with absolute values at or below this threshold as zero.
    verbose : int
        Set to 0 for silent operation or a positive value to print training progress.
    """

    def __init__(
        self,
        n_neurons: int = 5,
        base_model: str = "logreg",
        C: float = 1.0,
        class_weight_mode: str = "balanced",
        max_iter: int = 2000,
        random_state: Optional[int] = None,
        zero_threshold: float = 1e-8,
        verbose: int = 0,
    ):
        self.n_neurons = n_neurons
        self.base_model = base_model
        self.C = C
        self.class_weight_mode = class_weight_mode
        self.max_iter = max_iter
        self.random_state = random_state
        self.zero_threshold = zero_threshold
        self.verbose = verbose

    # ---------- base neuron construction ----------

    def _make_base_estimator(self, n_samples: Optional[int] = None):
        if self.base_model == "logreg":
            return SparseLogisticRegression(C=self.C, max_iter=self.max_iter)
        elif self.base_model == "svm":
            return LinearSVC(
                penalty="l1",
                loss="squared_hinge",
                dual=False,
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
        elif self.base_model == "cpl":
            return _CPLLPWrapper(C=self.C, class_weight_mode=self.class_weight_mode)
        else:
            raise ValueError(
                f"Unknown base_model='{self.base_model}' (use 'logreg', 'svm', or 'cpl')."
            )

    def _build_sample_weight(self, y_enc: np.ndarray) -> np.ndarray:
        mode = self.class_weight_mode
        n = int(y_enc.shape[0])
        if n == 0:
            raise ValueError("Empty target array.")
        if mode == "uniform":
            return np.full(n, 1.0 / n, dtype=float)
        if mode == "balanced":
            classes, counts = np.unique(y_enc, return_counts=True)
            k = len(classes)
            weights = np.zeros(n, dtype=float)
            for c, cnt in zip(classes, counts):
                if cnt <= 0:
                    continue
                weights[y_enc == c] = 1.0 / (k * cnt)
            return weights
        raise ValueError("class_weight_mode must be one of {'balanced', 'uniform'}.")

    def _compute_objective_tuple(self, base_clf, X_sub, y_enc, coef) -> Optional[tuple]:
        existing = getattr(base_clf, "final_objective_", None)
        if isinstance(existing, tuple) and len(existing) >= 2:
            return existing

        l1_norm = float(np.abs(coef).sum())

        if self.base_model == "logreg":
            proba = base_clf.predict_proba(X_sub)
            loss = float(log_loss(y_enc, proba, labels=[0, 1]))
            return (loss, l1_norm)

        if self.base_model == "svm":
            return self._compute_common_objective_tuple(base_clf, X_sub, y_enc, coef)

        return None

    def _compute_common_objective_tuple(self, base_clf, X_sub, y_enc, coef) -> Optional[tuple]:
        # Common scale across models: empirical loss on training subset + raw L1 norm of coefficients.
        l1_norm = float(np.abs(coef).sum())

        if self.base_model == "logreg":
            proba = base_clf.predict_proba(X_sub)
            loss = float(log_loss(y_enc, proba, labels=[0, 1]))
            return (loss, l1_norm)

        scores = np.asarray(base_clf.decision_function(X_sub)).reshape(-1)
        y_pm = np.where(y_enc == 1, 1, -1)
        if self.base_model == "svm":
            hinge = np.maximum(0.0, 1.0 - y_pm * scores)
            loss = float(np.mean(np.square(hinge)))
        else:
            loss = float(hinge_loss(y_pm, scores, labels=[-1, 1]))
        return (loss, l1_norm)

    # ---------- fit ----------

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse="csr")
        self.n_features_in_ = X.shape[1]

        # Encode class labels as integers from 0 to K-1.
        self._label_encoder = LabelEncoder().fit(y)
        y_enc = self._label_encoder.transform(y)
        self.classes_ = self._label_encoder.classes_
        self.n_classes_ = len(self.classes_)

        if self.n_classes_ > 2:
            raise ValueError("ComplexL1NeuronsClassifier supports only binary classification.")

        remaining_features = np.arange(self.n_features_in_, dtype=int)

        self.neurons_: List = []
        self._input_feature_groups_: List[np.ndarray] = []   # Training features for each neuron
        self.feature_groups_: List[np.ndarray] = []          # Features with nonzero weights for interpretation

        for i in range(self.n_neurons):
            if remaining_features.size == 0:
                if self.verbose:
                    print(f"[ComplexL1] No features remain. Stopping after neuron {i}.")
                break

            if self.verbose:
                print(f"[ComplexL1] Training neuron {i+1}/{self.n_neurons} "
                      f"(available features: {remaining_features.size}).")

            # Record the features available to this neuron before selection.
            input_features = remaining_features.copy()
            base_clf = self._make_base_estimator(n_samples=X.shape[0])

            X_sub = X[:, input_features]
            sample_weight = self._build_sample_weight(y_enc)
            base_clf.fit(X_sub, y_enc, sample_weight=sample_weight)

            coef = getattr(base_clf, "coef_", None)
            if coef is None:
                raise RuntimeError("Base estimator must expose coef_ after fitting.")
            coef = np.asarray(coef)
            if coef.ndim == 1:
                coef = coef.reshape(1, -1)

            objective = self._compute_objective_tuple(base_clf, X_sub, y_enc, coef)
            if objective is not None:
                base_clf.final_objective_ = objective
            common_objective = self._compute_common_objective_tuple(base_clf, X_sub, y_enc, coef)
            if common_objective is not None:
                base_clf.common_objective_ = common_objective

            coef_threshold = self.zero_threshold
            used_mask = np.any(np.abs(coef) > coef_threshold, axis=0)

            if not np.any(used_mask):
                if self.verbose:
                    print(f"[ComplexL1] Neuron {i+1} selected no features. Stopping.")
                break

            selected_features = input_features[used_mask]

            if self.verbose:
                print(f"[ComplexL1] Neuron {i+1} selected features: {selected_features.size}.")

            self.neurons_.append(base_clf)
            self._input_feature_groups_.append(input_features)
            self.feature_groups_.append(selected_features)

            # Remove selected features from the pool for subsequent neurons.
            remaining_features = remaining_features[~used_mask]

        self.n_neurons_ = len(self.neurons_)
        if self.n_neurons_ == 0:
            raise RuntimeError("No neurons were fitted. Try adjusting C "
                               "or changing the data preprocessing.")

        # Mark the classifier as fitted before computing neuron outputs.
        self.is_fitted_ = True

        return self

    # ---------- helpers ----------

    def _check_is_fitted(self):
        if not hasattr(self, "is_fitted_") or not self.is_fitted_:
            raise NotFittedError(
                "ComplexL1NeuronsClassifier has not been fitted yet. "
                "Call .fit(X, y) first."
            )

    def _vote_counts(self, X):
        P = self._vote_matrix(X)
        counts = np.zeros((P.shape[0], self.n_classes_), dtype=float)
        for i in range(P.shape[0]):
            counts[i, :] = np.bincount(P[i, :], minlength=self.n_classes_)
        return counts

    def _vote_matrix(self, X):
        X = check_array(X, accept_sparse="csr")
        if not hasattr(self, "n_neurons_") or self.n_neurons_ == 0:
            raise RuntimeError("No fitted neurons are available for voting.")

        all_preds = []
        for clf, input_idx in zip(self.neurons_, self._input_feature_groups_):
            X_sub = X[:, input_idx]
            y_j = clf.predict(X_sub)
            all_preds.append(y_j.reshape(-1, 1))

        return np.hstack(all_preds).astype(int)   # [n_samples, n_neurons_]

    # ---------- scikit-learn API ----------

    def predict(self, X):
        self._check_is_fitted()
        P = self._vote_matrix(X)
        return self._predict_from_votes(P, P.shape[1])

    def predict_proba(self, X):
        """
        Return each class's share of the votes for each sample.
        Each neuron contributes one vote, including logistic regression neurons.
        """
        self._check_is_fitted()
        counts = self._vote_counts(X)
        return counts / counts.sum(axis=1, keepdims=True)

    def decision_function(self, X):
        raise AttributeError("decision_function is unavailable for majority voting.")

    def vote_matrix(self, X):
        self._check_is_fitted()
        return self._vote_matrix(X)

    def predict_with_votes(self, P, n_neurons: int):
        self._check_is_fitted()
        P = np.asarray(P)
        if P.ndim != 2:
            raise ValueError("P must be a 2D vote matrix.")
        return self._predict_from_votes(P, n_neurons)

    # ---------- getters ----------

    def get_feature_groups(self) -> List[np.ndarray]:
        """
        Return the original column indices in X of the features each neuron
        selected based on its nonzero weights.
        """
        self._check_is_fitted()
        return self.feature_groups_

    def get_input_feature_groups(self) -> List[np.ndarray]:
        """
        Return the feature indices available to each neuron during training,
        expressed as column indices in the original X.
        """
        self._check_is_fitted()
        return self._input_feature_groups_

    def get_neurons(self) -> List:
        """Return the list of fitted base classifiers (neurons)."""
        self._check_is_fitted()
        return self.neurons_

    def _predict_from_votes(self, P, n_neurons: int):
        if n_neurons < 1:
            raise ValueError("n_neurons must be >= 1.")
        n_effective = min(n_neurons, P.shape[1])
        Pn = P[:, :n_effective]
        counts = np.zeros((Pn.shape[0], self.n_classes_), dtype=float)
        for i in range(Pn.shape[0]):
            counts[i, :] = np.bincount(Pn[i, :], minlength=self.n_classes_)

        max_counts = counts.max(axis=1, keepdims=True)
        tie_mask = (counts == max_counts).sum(axis=1) > 1

        y_enc = np.argmax(counts, axis=1).astype(int)
        # Break ties in favor of the first neuron, which had the largest feature pool.
        if np.any(tie_mask):
            y_enc[tie_mask] = Pn[tie_mask, 0]

        return self._label_encoder.inverse_transform(y_enc)










class ComplexL1OvRClassifier(BaseEstimator, ClassifierMixin):
    """
    One-vs-rest wrapper for ComplexL1NeuronsClassifier.
    For K classes, fit K binary complex layers, each separating one class from the rest.
    """

    def __init__(
        self,
        n_neurons: int = 5,
        base_model: str = "logreg",
        C: float = 1.0,
        class_weight_mode: str = "balanced",
        max_iter: int = 2000,
        random_state: Optional[int] = None,
        zero_threshold: float = 1e-8,
        verbose: int = 0,
    ):
        self.n_neurons = n_neurons
        self.base_model = base_model
        self.C = C
        self.class_weight_mode = class_weight_mode
        self.max_iter = max_iter
        self.random_state = random_state
        self.zero_threshold = zero_threshold
        self.verbose = verbose

    def _make_base_complex(self):
        # Use ComplexL1NeuronsClassifier for each binary classification task.
        return ComplexL1NeuronsClassifier(
            n_neurons=self.n_neurons,
            base_model=self.base_model,
            C=self.C,
            class_weight_mode=self.class_weight_mode,
            max_iter=self.max_iter,
            random_state=self.random_state,
            zero_threshold=self.zero_threshold,
            verbose=self.verbose,
        )

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse="csr")
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.estimators_: List[ComplexL1NeuronsClassifier] = []

        for c in self.classes_:
            if self.verbose:
                print(f"[OvR] Training a complex layer for class {c} against the rest.")
            y_bin = (y == c).astype(int)
            est = self._make_base_complex()
            est.fit(X, y_bin)   # Fit the complex layer to the binary labels.
            self.estimators_.append(est)

        self.is_fitted_ = True
        return self

    def _check_is_fitted(self):
        if not hasattr(self, "is_fitted_") or not self.is_fitted_:
            raise NotFittedError(
                "ComplexL1OvRClassifier has not been fitted yet. "
                "Call .fit(X, y) first."
            )

    def decision_function(self, X):
        """
        Return a matrix of one-vs-rest scores with shape (n_samples, n_classes_).
        """
        self._check_is_fitted()
        X = check_array(X, accept_sparse="csr")

        scores = []
        for est in self.estimators_:
            if hasattr(est, "decision_function"):
                s = est.decision_function(X)
                s = np.asarray(s).reshape(-1)
            elif hasattr(est, "predict_proba"):
                proba = est.predict_proba(X)
                if proba.shape[1] == 2:
                    s = proba[:, 1]          # Probability of the positive class (1)
                else:
                    s = np.max(proba, axis=1)
            else:
                s = est.predict(X)           # Fall back to binary labels as scores.

            scores.append(s.reshape(-1, 1))

        return np.hstack(scores)             # [n_samples, n_classes_]

    def predict(self, X):
        scores = self.decision_function(X)
        idx = np.argmax(scores, axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        """
        Apply softmax to the one-vs-rest scores to obtain a probability
        distribution over classes for each sample.
        """
        scores = self.decision_function(X)
        scores = scores - scores.max(axis=1, keepdims=True)  # Improve numerical stability.
        exp_scores = np.exp(scores)
        proba = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        return proba
