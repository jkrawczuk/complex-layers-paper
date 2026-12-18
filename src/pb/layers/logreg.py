"""L1 logistic regression with feature generation and a free intercept."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class SparseLogisticRegression(ClassifierMixin, BaseEstimator):
    """Minimize ||w||_1 + C * sum_i weight_i * logistic_loss_i.

    Solve a restricted smooth convex problem over nonnegative signed weights,
    then price every omitted feature. Terminate only when all coefficients and
    the unpenalized intercept satisfy the full-problem KKT tolerance.
    """

    def __init__(self, C=1.0, max_iter=5000, tolerance=1e-6, batch_size=16):
        self.C = C
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.batch_size = batch_size

    def fit(self, X, y, sample_weight=None):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X, y = check_X_y(X, y, dtype=np.float64)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Binary labels required.")
        if self.C <= 0 or self.tolerance <= 0 or self.batch_size < 1:
            raise ValueError("Invalid logistic optimization parameters.")
        target = (y == self.classes_[1]).astype(float)
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights.shape != target.shape or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid sample weights.")
        mass = weights * self.C
        positive_mass = mass @ target
        negative_mass = mass @ (1 - target)
        if min(positive_mass, negative_mass) <= 0:
            raise ValueError("Both classes must have positive weight.")

        intercept = float(np.log(positive_mass / negative_mass))
        coef = np.zeros(X.shape[1])
        active = np.zeros(X.shape[1], dtype=bool)
        self.n_iter_ = 0
        refits = 0

        while True:
            residual = mass * (expit(X @ coef + intercept) - target)
            gradient = X.T @ residual
            violations = np.maximum(0.0, np.abs(gradient) - 1.0)
            nonzero = coef != 0
            violations[nonzero] = np.abs(gradient[nonzero] + np.sign(coef[nonzero]))
            kkt = max(float(violations.max(initial=0)), abs(float(residual.sum())))
            if kkt <= self.tolerance:
                break

            omitted = np.flatnonzero(~active & (violations > self.tolerance))
            if len(omitted):
                ranking = omitted[np.argsort(-violations[omitted], kind="stable")]
                active[ranking[:self.batch_size]] = True
                refits = 0
            else:
                refits += 1
                if refits > 3:
                    raise RuntimeError(f"Restricted logistic solve failed full KKT check: {kkt:.3g}")
                # Near convergence, the L-BFGS-B objective change can round to
                # zero before the gradient has met the KKT tolerance. Polish
                # the current nonzero support with an exact Newton step.
                support = np.flatnonzero(nonzero)
                design = np.column_stack([X[:, support], np.ones(len(y))])
                probabilities = expit(X @ coef + intercept)
                curvature = mass * probabilities * (1 - probabilities)
                hessian = design.T @ (curvature[:, None] * design)
                grad = np.r_[gradient[support] + np.sign(coef[support]), residual.sum()]
                step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
                proposed = coef[support] - step[:-1]
                if np.all(np.sign(proposed) == np.sign(coef[support])):
                    coef[support] = proposed
                    intercept -= step[-1]
                    continue
            Z = X[:, active]
            q = Z.shape[1]
            current = coef[active]
            initial = np.r_[np.maximum(current, 0), np.maximum(-current, 0), intercept]

            def objective(params):
                w = params[:q] - params[q:2*q]
                scores = Z @ w + params[-1]
                loss = mass @ np.logaddexp(0.0, (1 - 2*target)*scores)
                residual = mass * (expit(scores) - target)
                grad = Z.T @ residual
                return float(loss + params[:2*q].sum()), np.r_[1 + grad, 1 - grad, residual.sum()]

            result = minimize(
                objective, initial, jac=True, method="L-BFGS-B",
                bounds=[(0, None)] * (2*q) + [(None, None)],
                options={"maxiter": self.max_iter, "ftol": 1e-15, "gtol": 1e-9},
            )
            if not np.isfinite(result.x).all():
                raise RuntimeError(f"Restricted logistic solve failed: {result.message}")
            coef[active] = result.x[:q] - result.x[q:2*q]
            intercept = float(result.x[-1])
            self.n_iter_ += int(result.nit)

        self.coef_ = coef.reshape(1, -1)
        self.intercept_ = np.array([intercept])
        self.kkt_violation_ = kkt
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])
        if hasattr(X, "toarray"):
            X = X.toarray()
        return check_array(X) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
