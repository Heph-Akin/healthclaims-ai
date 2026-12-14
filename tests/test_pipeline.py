import numpy as np
import pandas as pd
import pytest

from healthclaims import config, detect, evaluate
from healthclaims.data import features, is_test, load_claims, split
from healthclaims.inject import plant, plant_providers


def fake(n_providers=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_providers):
        n = int(rng.integers(30, 60))
        start = pd.Timestamp("2009-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
        rows.append(pd.DataFrame({
            "patient": rng.integers(0, 20, n).astype(str), "provider": f"P{p:04d}",
            "start": start, "end": start, "payment": rng.gamma(2, 50, n).round(),
            "dx_codes": rng.integers(1, 4, n), "proc_codes": rng.integers(1, 5, n),
            "top_dx": rng.integers(0, 30, n).astype(str)}))
    return pd.concat(rows, ignore_index=True)


def test_split_is_stable_and_disjoint():
    table = features(fake())
    dev, test = split(table)
    assert not set(dev.index) & set(test.index)
    assert all(is_test(p) for p in test.index)
    assert 0.2 < len(test) / len(table) < 0.4


def test_planting_changes_only_the_chosen_providers():
    claims = fake()
    before = features(claims)
    groups = dict(tuple(claims.groupby("provider")))
    changed, plan = plant_providers(groups, list(before.index), seed=1)
    assert set(changed["provider"]) == set(plan.index)
    pd.testing.assert_frame_equal(features(claims), before)


def test_each_behaviour_moves_its_feature():
    one = fake(1)
    rng = np.random.default_rng(0)
    base = features(one).iloc[0]
    assert features(plant(one, "inflated_payments", 2.0, rng)).iloc[0]["mean_payment"] > 1.9 * base["mean_payment"]
    assert features(plant(one, "duplicate_claims", 0.5, rng)).iloc[0]["duplicate_share"] > base["duplicate_share"]
    assert features(plant(one, "extra_visits", 1.0, rng)).iloc[0]["claims_per_patient"] > base["claims_per_patient"]
    assert features(plant(one, "code_stuffing", 2, rng)).iloc[0]["mean_proc_codes"] == pytest.approx(base["mean_proc_codes"] + 2)


def test_detectors_beat_chance_on_strong_anomalies():
    claims = fake(400)
    table = features(claims)
    groups = dict(tuple(claims.groupby("provider")))
    detectors = detect.fit(table)
    repeats, _ = evaluate.run_repeats(groups, table, detectors, range(3))
    means = repeats.groupby("detector")["average_precision"].mean()
    assert means.drop(config.BASELINE).max() > 5 * config.PREVALENCE


def test_loader_drops_second_segments(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("DESYNPUF_ID,CLM_ID,SEGMENT,CLM_FROM_DT,CLM_THRU_DT,PRVDR_NUM,CLM_PMT_AMT,ICD9_DGNS_CD_1,HCPCS_CD_1\n"
                 "a,1,1,20090101,20090102,X,10.00,4019,99213\n"
                 "a,1,2,,,X,0.00,,\n")
    out = load_claims(f)
    assert len(out) == 1 and out.loc[0, "dx_codes"] == 1
