import numpy as np

class LinearRegressorScratch:
    """
    Linear Regression from scratch using Normal Equation.
    Supports Ridge (L2) regularization via alpha.
    """
    def __init__(self, alpha=0.0, fit_intercept=True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        
        n_samples, n_features = X.shape
        
        if self.fit_intercept:
            # Augment X with a column of ones
            X_aug = np.column_stack([np.ones(n_samples), X])
            # Identity matrix for regularization
            I = np.eye(n_features + 1)
            # Do not regularize the intercept term (position 0,0)
            I[0, 0] = 0
        else:
            X_aug = X
            I = np.eye(n_features)

        # Normal Equation: w = (X^T X + alpha I)^-1 X^T y
        XtX = X_aug.T @ X_aug
        XtX_reg = XtX + self.alpha * I
        XtY = X_aug.T @ y
        
        # Use solve for better numerical stability than inv
        try:
            w = np.linalg.solve(XtX_reg, XtY)
        except np.linalg.LinAlgError:
            # Fallback to pseudoinverse if singular
            w = np.linalg.pinv(XtX_reg) @ XtY

        if self.fit_intercept:
            self.intercept_ = w[0]
            self.coef_ = w[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = w

        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        return X @ self.coef_ + self.intercept_
