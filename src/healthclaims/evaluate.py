"""Score detectors by how well they recover the planted providers."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config
from .data import features
from .inject import plant_providers


def precision_at(y, score, k):
    order = np.argsort(-score, kind="stable")[:k]
    return float(np.mean(y[order]))


def run_repeats(groups, table, detectors, seeds):
    """For each seed, plant behaviours, rebuild the changed profiles and rank everyone."""
    rows, found = [], []
    for seed in seeds:
        claims, plan = plant_providers(groups, list(table.index), seed)
        changed = table.copy()
        new = features(claims)
        changed.loc[new.index] = new
        y = changed.index.isin(plan.index).astype(int)
        for name, score in detectors.items():
            s = np.asarray(score(changed), float)
            rows.append((seed, name, average_precision_score(y, s),
                         precision_at(y, s, config.TOP_K), float(y[np.argsort(-s)[:100]].sum() / y.sum())))
            rank = pd.Series(s, index=changed.index).rank(ascending=False, method="first")
            hit = plan.assign(found=rank.loc[plan.index] <= config.TOP_K, detector=name, seed=seed)
            found.append(hit.reset_index())
    cols = ["seed", "detector", "average_precision", f"precision_at_{config.TOP_K}", "recall_at_100"]
    return pd.DataFrame(rows, columns=cols), pd.concat(found, ignore_index=True)


def summarise(repeats):
    """Mean and 2.5 to 97.5 percentile range across planted draws, plus gain over the baseline."""
    m = config.PRIMARY_METRIC
    wide = repeats.pivot(index="seed", columns="detector", values=m)
    out = []
    for name, g in repeats.groupby("detector"):
        gain = wide[name] - wide[config.BASELINE]
        row = {"detector": name}
        for col in repeats.columns[2:]:
            row[col] = g[col].mean()
        row.update(ap_low=g[m].quantile(.025), ap_high=g[m].quantile(.975), gain=gain.mean(),
                   gain_low=gain.quantile(.025), gain_high=gain.quantile(.975),
                   draws_better=(gain > 0).mean())
        out.append(row)
    return pd.DataFrame(out).sort_values(m, ascending=False).reset_index(drop=True)
