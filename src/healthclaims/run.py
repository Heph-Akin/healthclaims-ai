"""python -m healthclaims.run --outpatient file.csv --inpatient file.csv"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, detect, evaluate, plots
from .data import FEATURES, features, load_claims, split
from .inject import plant_providers


def run_setting(name, claims, out, figures):
    everyone = features(claims)
    table = everyone[everyone["claims"] >= config.MIN_CLAIMS[name]]
    dev, test = split(table)
    groups = {p: g for p, g in claims[claims["provider"].isin(table.index)].groupby("provider")}
    dev_claims = claims[claims["provider"].isin(dev.index)]
    plots.eda(dev_claims, dev, figures / name, name.title())

    detectors = detect.fit(dev)
    dev_rep, _ = evaluate.run_repeats(groups, dev, detectors, range(100, 100 + config.DEV_REPEATS))
    dev_sum = evaluate.summarise(dev_rep)
    chosen = dev_sum.iloc[0]["detector"]            # picked on development providers only
    plots.comparison(dev_sum, figures / name, "development_comparison.png", "Development providers")

    test_rep, found = evaluate.run_repeats(groups, test, detectors, range(500, 500 + config.TEST_REPEATS))
    test_sum = evaluate.summarise(test_rep)
    plots.comparison(test_sum, figures / name, "test_comparison.png", "Held-out providers")
    plots.recovery(found, figures / name, chosen, config.TOP_K)

    planted_claims, plan = plant_providers(groups, list(dev.index), 100)
    shown = dev.copy()
    new = features(planted_claims)
    shown.loc[new.index] = new
    mask = shown.index.isin(plan.index)
    plots.per_detector({d: np.asarray(f(shown)) for d, f in detectors.items()}, mask,
                       figures / name, "score_distributions.png")

    out.mkdir(parents=True, exist_ok=True)
    dev_sum.to_csv(out / f"{name}_development.csv", index=False)
    test_sum.to_csv(out / f"{name}_test.csv", index=False)
    by_kind = found.groupby(["detector", "kind", "level"])["found"].mean().reset_index()
    by_kind.to_csv(out / f"{name}_recovery.csv", index=False)
    rank = table.assign(score=detectors[chosen](table)).sort_values("score", ascending=False)
    rank.head(20).to_csv(out / f"{name}_top20_unplanted.csv")
    test.to_csv(out / f"{name}_test_features.csv")      # input to the R check; not committed
    info = {"setting": name, "claims": len(claims), "providers": len(everyone), "eligible": len(table),
            "development": len(dev), "test": len(test), "chosen": chosen,
            "planted_per_draw_test": max(1, int(round(config.PREVALENCE * len(test))))}
    print(info)
    print(test_sum.round(3).to_string(index=False))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outpatient", required=True)
    ap.add_argument("--inpatient")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="docs/figures")
    a = ap.parse_args()
    infos = []
    for name in ("outpatient", "inpatient"):
        path = getattr(a, name)
        if path:
            infos.append(run_setting(name, load_claims(path), Path(a.out), Path(a.figures)))
    pd.DataFrame(infos).to_csv(Path(a.out) / "run_info.csv", index=False)


if __name__ == "__main__":
    main()
