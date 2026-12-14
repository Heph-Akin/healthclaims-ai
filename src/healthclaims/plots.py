"""Figures: serif font, 300 dpi, no figure numbers inside the image."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})
LABEL = {
    "claims": "Claims", "patients": "Patients", "claims_per_patient": "Claims per patient",
    "mean_payment": "Mean payment (USD)", "median_payment": "Median payment (USD)",
    "p95_payment": "95th percentile payment (USD)", "payment_per_patient": "Payment per patient (USD)",
    "mean_dx_codes": "Diagnosis codes per claim", "mean_proc_codes": "Procedure codes per claim",
    "duplicate_share": "Share of repeated claims", "top_dx_share": "Share with commonest diagnosis",
    "zero_pay_share": "Share paid zero", "mean_days": "Claim length (days)",
    "payment_rule": "Payment rule (baseline)", "max_robust_z": "Largest robust z",
    "isolation_forest": "Isolation forest", "local_outlier_factor": "Local outlier factor",
    "pca_residual": "PCA residual", "inflated_payments": "Inflated payments",
    "duplicate_claims": "Duplicate claims", "extra_visits": "Extra visits", "code_stuffing": "Code stuffing",
}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def eda(claims, table, folder, title):
    """Development providers only."""
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    ax[0].hist(claims["payment"], bins=50, color="#2b6777")
    ax[0].set(xlabel="Payment per claim (USD)", ylabel="Claims", yscale="log")
    ax[1].hist(np.log10(table["claims"]), bins=40, color="#2b6777")
    ax[1].set(xlabel="Claims per provider (log10)", ylabel="Providers")
    monthly = claims.groupby(claims["start"].dt.to_period("M")).size()
    ax[2].plot(monthly.index.to_timestamp(), monthly.values, color="#2b6777")
    ax[2].set(ylabel="Claims per month")
    ax[2].tick_params(axis="x", rotation=45)
    fig.suptitle(f"{title}: claims of development providers")
    fig.tight_layout()
    save(fig, folder / "eda_claims.png")

    fig, axes = plt.subplots(4, 4, figsize=(11, 9))
    for a, col in zip(axes.flat, table.columns):
        a.hist(table[col], bins=40, color="#52ab98")
        a.set(title=LABEL[col], yscale="log")
    for a in axes.flat[len(table.columns):]:
        a.axis("off")
    fig.tight_layout()
    save(fig, folder / "eda_provider_features.png")

    corr = table.rank().corr()
    fig, a = plt.subplots(figsize=(7, 6))
    im = a.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    names = [LABEL[c] for c in corr.columns]
    a.set_xticks(range(len(names)), names, rotation=90)
    a.set_yticks(range(len(names)), names)
    fig.colorbar(im, label="Spearman correlation", shrink=0.8)
    save(fig, folder / "eda_correlation.png")


def comparison(summary, folder, name, title):
    s = summary.iloc[::-1]
    y = np.arange(len(s))
    fig, a = plt.subplots(figsize=(7, 3))
    a.errorbar(s["average_precision"], y,
               xerr=[s["average_precision"] - s["ap_low"], s["ap_high"] - s["average_precision"]],
               fmt="o", color="#2b6777", capsize=3)
    a.set_yticks(y, [LABEL[d] for d in s["detector"]])
    a.set(xlabel="Average precision (mean and 95% range over planted draws)", title=title, xlim=0)
    save(fig, folder / name)


def recovery(found, folder, chosen, k):
    f = found[found["detector"] == chosen]
    t = f.groupby(["kind", "level"])["found"].mean().unstack()[["mild", "moderate", "strong"]]
    fig, a = plt.subplots(figsize=(6, 3.2))
    im = a.imshow(t, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(3), ["Mild", "Moderate", "Strong"])
    a.set_yticks(range(len(t)), [LABEL[i] for i in t.index])
    for i in range(len(t)):
        for j in range(3):
            a.text(j, i, f"{t.iat[i, j]:.0%}", ha="center", va="center",
                   color="white" if t.iat[i, j] > 0.5 else "black")
    a.set_title(f"Planted providers found in the top {k}: {LABEL[chosen].lower()}")
    fig.colorbar(im, shrink=0.8)
    save(fig, folder / "recovery_by_behaviour.png")


def per_detector(scores, planted, folder, name):
    """Score distributions of planted and untouched providers, one panel for each detector."""
    fig, axes = plt.subplots(1, len(scores), figsize=(3 * len(scores), 2.8))
    for a, (det, s) in zip(axes, scores.items()):
        v = np.sign(s) * np.log1p(np.abs(s))
        bins = np.linspace(v.min(), v.max(), 40)
        a.hist(v[~planted], bins=bins, density=True, color="#9aa5b1", label="Untouched")
        a.hist(v[planted], bins=bins, density=True, color="#c0392b", alpha=0.7, label="Planted")
        a.set(title=LABEL[det], xlabel="Score (signed log)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, folder / name)
