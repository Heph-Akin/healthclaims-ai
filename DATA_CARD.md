# Data card

**Source:** CMS 2008-2010 DE-SynPUF, Sample 1. Synthetic Medicare claims; CMS states it has very limited inferential value.

| File | Claims used | Providers | Eligible |
| --- | --- | --- | --- |
| Outpatient | 779,537 | 6,291 | 3,539 |
| Inpatient | 66,705 | 2,675 | 809 |

- Segment 2 rows (11,253 outpatient, 68 inpatient) carry no dates and are dropped.
- Negative payments are kept.
- Payments pile up at the upper limit (3,300 USD outpatient), and monthly volume falls through 2010. Treat both as
  features of the synthetic file, not of Medicare.
- Figures describing the data use development providers only.
