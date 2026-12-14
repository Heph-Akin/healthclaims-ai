"""Plant documented odd behaviour in chosen providers' claims. These are not real fraud labels."""
import numpy as np
import pandas as pd

from . import config


def plant(claims, kind, strength, rng):
    """Return a changed copy of one provider's claims."""
    c = claims.copy()
    if kind == "inflated_payments":
        c["payment"] = c["payment"] * strength
        return c
    if kind == "code_stuffing":
        c["proc_codes"] = c["proc_codes"] + int(strength)
        return c
    n = max(1, int(round(strength * len(c))))
    extra = c.iloc[rng.integers(0, len(c), n)].copy()
    if kind == "duplicate_claims":
        return pd.concat([c, extra], ignore_index=True)
    if kind == "extra_visits":
        shift = pd.to_timedelta(rng.integers(1, 29, n), unit="D")
        extra["start"] = extra["start"] + shift
        extra["end"] = extra["end"] + shift
        return pd.concat([c, extra], ignore_index=True)
    raise ValueError(f"unknown behaviour: {kind}")


def plant_providers(groups, providers, seed, prevalence=None):
    """Pick providers at random and give each one behaviour at one strength, in rotation."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round((prevalence or config.PREVALENCE) * len(providers))))
    chosen = rng.choice(np.asarray(providers), size=n, replace=False)
    kinds = list(config.STRENGTHS)
    offset = int(rng.integers(0, len(kinds) * 3))
    plan, changed = [], []
    for i, provider in enumerate(chosen):
        j = i + offset
        kind, level = kinds[j % len(kinds)], (j // len(kinds)) % 3
        changed.append(plant(groups[provider], kind, config.STRENGTHS[kind][level], rng))
        plan.append((provider, kind, ("mild", "moderate", "strong")[level]))
    plan = pd.DataFrame(plan, columns=["provider", "kind", "level"]).set_index("provider")
    return pd.concat(changed, ignore_index=True), plan
