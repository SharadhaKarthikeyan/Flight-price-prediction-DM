import numpy as np

class KNNRegressorScratch:
    """
    k-Nearest Neighbors Regression from scratch.
    Supports L2 (Euclidean) and L1 (Manhattan) distances.
    Supports 'uniform' and 'distance' weighting.
    """
    def __init__(self, n_neighbors=5, metric="euclidean", weighting="uniform"):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weighting = weighting
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.array(X, dtype=float)
        self.y_train = np.array(y, dtype=float)
        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        n_test = X.shape[0]
        preds = np.zeros(n_test)

        for i in range(n_test):
            x_query = X[i]
            
            # Compute distances to all training points
            # diff shape: (n_train, n_features)
            diff = self.X_train - x_query
            
            if self.metric == "manhattan":
                dists = np.sum(np.abs(diff), axis=1)
            else: # euclidean
                dists = np.sqrt(np.sum(diff**2, axis=1))
            
            # Identify k nearest neighbors
            # argsort is O(N log N), argpartition is O(N)
            # We want exact sorted order of top k
            k_indices = np.argpartition(dists, self.n_neighbors)[:self.n_neighbors]
            # Now sort just these k to get correct order for checking (though order doesn't matter for mean)
            # But valid to have them.
            
            k_dists = dists[k_indices]
            k_vals  = self.y_train[k_indices]

            if self.weighting == "distance":
                # Inverse distance weighting
                # Add epsilon to avoid division by zero
                eps = 1e-10
                weights = 1.0 / (k_dists + eps)
                prediction = np.sum(weights * k_vals) / np.sum(weights)
            else:
                # Uniform weighting
                prediction = np.mean(k_vals)
            
            preds[i] = prediction
            
        return preds
