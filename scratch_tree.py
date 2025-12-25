import numpy as np

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class DecisionTreeRegressorScratch:
    """
    CART-style Decision Tree Regressor from scratch.
    Uses MSE (variance reduction) for splits.
    Supports max_depth and min_samples_split.
    """
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        self.root = self._grow_tree(X, y)
        return self

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        # Stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or \
           n_labels == 1:
            return Node(value=np.mean(y))

        # Find best split
        best_feat, best_thresh = self._best_split(X, y)
        
        if best_feat is None:
            return Node(value=np.mean(y))

        # Split
        left_idxs = X[:, best_feat] <= best_thresh
        right_idxs = X[:, best_feat] > best_thresh
        
        # If split fails to separate (e.g. all points go to one side due to precision), stop
        if np.sum(left_idxs) == 0 or np.sum(right_idxs) == 0:
             return Node(value=np.mean(y))
        
        left = self._grow_tree(X[left_idxs], y[left_idxs], depth+1)
        right = self._grow_tree(X[right_idxs], y[right_idxs], depth+1)
        
        return Node(feature=best_feat, threshold=best_thresh, left=left, right=right)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        if n_samples <= 1:
            return None, None
            
        best_mse = float("inf")
        best_feat, best_thresh = None, None
        
        # Standard deviation reduction equivalent to minimizing weighted SSE (Sum Squared Error)
        # SSE = Sum(y^2) - (Sum(y)^2)/n
        
        for feat in range(n_features):
            # Sort by feature
            idxs = np.argsort(X[:, feat])
            X_sorted = X[idxs, feat]
            y_sorted = y[idxs]
            
            lhs_cnt = 0
            lhs_sum = 0.0
            lhs_sq_sum = 0.0
            
            total_cnt = n_samples
            total_sum = np.sum(y)
            total_sq_sum = np.sum(y**2)
            
            # Linear scan through sorted values
            for i in range(1, n_samples):
                val = y_sorted[i-1]
                lhs_cnt += 1
                lhs_sum += val
                lhs_sq_sum += val**2
                
                # Check for duplicate feature values; cannot split between identical values
                if X_sorted[i] == X_sorted[i-1]:
                    continue
                
                # RHS stats
                rhs_cnt = total_cnt - lhs_cnt
                rhs_sum = total_sum - lhs_sum
                rhs_sq_sum = total_sq_sum - lhs_sq_sum
                
                # Calculate Error
                # mse_l*n_l + mse_r*n_r = SSE_l + SSE_r
                sse_l = lhs_sq_sum - (lhs_sum**2)/lhs_cnt
                sse_r = rhs_sq_sum - (rhs_sum**2)/rhs_cnt
                
                current_err = sse_l + sse_r
                
                if current_err < best_mse:
                    best_mse = current_err
                    best_feat = feat
                    best_thresh = (X_sorted[i] + X_sorted[i-1]) / 2.0
                    
        return best_feat, best_thresh

    def predict(self, X):
        X = np.array(X, dtype=float)
        return np.array([self._traverse(x, self.root) for x in X])

    def _traverse(self, x, node):
        if node.value is not None:
            return node.value
        
        if x[node.feature] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)
