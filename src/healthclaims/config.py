"""Every choice that could flatter a result. Written before any detector was scored."""
SEED = 2026
TEST_SHARE = 0.30                 # providers held out, split by a hash of the provider number
MIN_CLAIMS = {"outpatient": 30, "inpatient": 20}
PRIMARY = "outpatient"
PREVALENCE = 0.02                 # share of providers given a planted behaviour
DEV_REPEATS = 10                  # planted-anomaly draws used to choose the detector
TEST_REPEATS = 30                 # fresh draws on held-out providers
PRIMARY_METRIC = "average_precision"
BASELINE = "payment_rule"         # one rule: unusually high mean payment per claim
TOP_K = 50

# How strongly each behaviour is planted: (mild, moderate, strong)
STRENGTHS = {
    "inflated_payments": (1.5, 2.0, 3.0),     # multiply every payment
    "duplicate_claims": (0.15, 0.30, 0.60),   # share of claims billed again
    "extra_visits": (0.3, 0.7, 1.5),          # extra claims per existing claim, on new dates
    "code_stuffing": (1, 2, 4),               # extra procedure codes per claim
}
