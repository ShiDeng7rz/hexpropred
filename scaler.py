import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


class GroupScaler:
    def __init__(self, alphas, use_robust=False):
        self.alphas = alphas
        self.scalers = {}
        self.dims = {}
        self.Scaler = StandardScaler if not use_robust else RobustScaler

    def fit(self, groups_train):
        for name, X in groups_train.items():
            X = np.asarray(X, dtype=np.float32)
            self.dims[name] = X.shape[1]
            sc = self.Scaler()
            sc.fit(X)
            self.scalers[name] = sc

    def transform_groups(self, groups):
        out = {}
        for name, X in groups.items():
            X = np.asarray(X, dtype=np.float32)
            Xn = self.scalers[name].transform(X)
            d = float(self.dims[name])
            Xn = Xn / np.sqrt(max(d, 1.0))
            Xn = Xn * float(self.alphas[name])
            out[name] = Xn.astype(np.float32)
        return out

    def transform(self, groups):
        scaled_groups = self.transform_groups(groups)
        return np.hstack([scaled_groups[name] for name in groups.keys()]).astype(np.float32)
