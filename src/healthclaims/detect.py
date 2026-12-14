"""Unsupervised detectors. Each is fitted on development providers; higher score means odder."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from . import config

SIGNED = ["claims", "patients", "claims_per_patient", "mean_payment", "median_payment",
          "p95_payment", "payment_per_patient", "mean_days"]


class Scaler:
    """Signed log for skewed columns, then median and IQR from the development providers."""

    def fit(self, table):
        x = self._log(table)
        self.center = np.median(x, axis=0)
        q75, q25 = np.percentile(x, [75, 25], axis=0)
        sd = x.std(axis=0)
        iqr = (q75 - q25) / 1.349
        self.scale = np.where(iqr > 1e-9, iqr, np.where(sd > 1e-9, sd, 1.0))
        return self

    def _log(self, table):
        x = table.copy()
        for c in SIGNED:
            if c in x:
                x[c] = np.sign(x[c]) * np.log1p(np.abs(x[c]))
        return x.to_numpy(float)

    def transform(self, table):
        return np.clip((self._log(table) - self.center) / self.scale, -20, 20)


def fit(dev):
    """Return {name: scoring function of a provider table}."""
    scaler = Scaler().fit(dev)
    z = scaler.transform(dev)
    i_pay = list(dev.columns).index("mean_payment")
    forest = IsolationForest(n_estimators=300, random_state=config.SEED).fit(z)
    lof = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(z)
    pca = PCA(n_components=0.90, random_state=config.SEED).fit(z)

    def residual(t):
        x = scaler.transform(t)
        return ((x - pca.inverse_transform(pca.transform(x))) ** 2).sum(axis=1)

    return {
        "payment_rule": lambda t: scaler.transform(t)[:, i_pay],
        "max_robust_z": lambda t: np.abs(scaler.transform(t)).max(axis=1),
        "isolation_forest": lambda t: -forest.score_samples(scaler.transform(t)),
        "local_outlier_factor": lambda t: -lof.score_samples(scaler.transform(t)),
        "pca_residual": residual,
    }
