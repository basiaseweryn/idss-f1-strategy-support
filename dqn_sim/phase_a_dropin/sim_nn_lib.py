"""Plain-numpy MLP regressor, picklable, minimal sklearn interface (.predict, n_jobs).

The weights are extracted from a trained torch network (see train_nn_sim_dropin.py). To load
sim_nn.pkl (joblib.load), this module must be importable (run from dqn_sim/phase_a_dropin/ or
add it to PYTHONPATH).
"""
import numpy as np


class NumpyMLPRegressor:
    residual_idx = None  # class default (old pickles)

    def __init__(self, weights, biases, x_mean, x_std, y_mean, y_std, residual_idx=None):
        self.weights = [np.ascontiguousarray(w, dtype=np.float32) for w in weights]  # (in,out)
        self.biases = [np.ascontiguousarray(b, dtype=np.float32) for b in biases]
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.asarray(x_std, dtype=np.float32)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)
        # if residual_idx is given, the network predicts (target - input column residual_idx)
        self.residual_idx = residual_idx
        self.n_jobs = 1  # dummy attribute: Victor's env does m.n_jobs = 1

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        h = (X - self.x_mean) / self.x_std
        n = len(self.weights)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < n - 1:
                np.maximum(h, 0.0, out=h)
        out = h[:, 0].astype(np.float64) * self.y_std + self.y_mean
        if self.residual_idx is not None:
            out = out + X[:, self.residual_idx]
        return out
