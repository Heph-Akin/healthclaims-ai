# Model card

**Model:** local outlier factor (35 neighbours) on 13 robust-scaled provider features.
**Intended use:** demonstrating an anomaly-ranking pipeline. **Not for** audit, payment, sanction or any decision about a real provider.

## Evaluation
Recovery of planted behaviours on held-out providers. See README. There are no real fraud labels, so real-world
precision is unknown.

## Failure analysis
- Mild changes other than payment inflation are mostly missed.
- Duplicate claims are under-weighted because the feature is constant in the development data (see README).
- Small providers are excluded, so their behaviour is never ranked.
- Providers are compared with all others: no specialty or case-mix adjustment, so a legitimate specialist can rank high.
- The planted behaviours were chosen by the same people who chose the features, which favours the method.
- Development scores use providers whose unaltered profiles were in the fit; held-out providers were not.

## Monitoring plan (if used on a live feed)
Refit on a fixed schedule; track feature distributions and the share of providers above the alert threshold;
have a reviewer record the outcome of each alert, and report precision from those outcomes.
