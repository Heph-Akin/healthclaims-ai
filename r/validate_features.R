# Independent check of the Python provider profiles, from the raw claim file.
# Rscript r/validate_features.R <outpatient.csv> results/outpatient_test_features.csv
suppressMessages(library(data.table))
a <- commandArgs(trailingOnly = TRUE)
raw <- fread(a[1], select = c("DESYNPUF_ID", "SEGMENT", "CLM_FROM_DT", "PRVDR_NUM", "CLM_PMT_AMT"),
             colClasses = list(character = c("DESYNPUF_ID", "PRVDR_NUM")))
raw <- raw[SEGMENT == 1 & !is.na(CLM_FROM_DT) & !is.na(CLM_PMT_AMT) & PRVDR_NUM != ""]
r <- raw[, .(claims_r = .N, patients_r = uniqueN(DESYNPUF_ID), mean_r = mean(CLM_PMT_AMT)), by = PRVDR_NUM]
py <- fread(a[2], colClasses = list(character = "provider"))
m <- merge(py, r, by.x = "provider", by.y = "PRVDR_NUM")
stopifnot(nrow(m) == nrow(py), all(m$claims == m$claims_r), all(m$patients == m$patients_r),
          max(abs(m$mean_payment - m$mean_r)) < 1e-6)
cat("R and Python agree on claims, patients and mean payment for", nrow(m), "held-out providers\n")
