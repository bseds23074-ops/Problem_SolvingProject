"""STEP 1 - Inspect and clean the original CSV. The raw file is never modified."""
import re
import pandas as pd
from config import RAW_CSV, CLEAN_CSV, LOW_QUANTILE, TARGET

df = pd.read_csv(RAW_CSV)
log = []
log.append(f"Rows x columns: {df.shape}")
log.append(f"Duplicate full rows: {df.duplicated().sum()}; duplicate school-year pairs: {df.duplicated(['school_id','year']).sum()}")
log.append("Missing values per column (non-zero only):")
log.append(str(df.isna().sum()[df.isna().sum() > 0].to_string()))

# --- Clean school names: trim, collapse spaces, fix punctuation spacing, title case
def clean_name(s):
    s = re.sub(r"\s+", " ", str(s)).strip()
    s = re.sub(r"\s*,\s*", ", ", s)
    s = s.title()
    s = re.sub(r"\bGovt\b\.?", "Govt.", s)
    s = re.sub(r"\b(Gcs|Gghs|Ggss|Ghs|Gmcs)\b", lambda m: m.group(1).upper(), s)
    return s
df["school_name"] = df["school_name"].map(clean_name)

# --- Categorical standardisation
df["gender"] = df["gender"].str.strip().str.upper().map({"MALE": "Boys", "FEMALE": "Girls", "BOTH": "Co-education"})
df["tehsil"] = df["tehsil"].str.strip().str.title()
df["district"] = df["district"].str.strip().str.title()
df["level"] = df["level"].str.strip().str.title()
df["board"] = df["board"].str.strip().str.title()

# --- Sanity checks on numbers
assert (df["passed"] <= df["appeared"]).all(), "passed > appeared"
calc = df["passed"] / df["appeared"] * 100
log.append(f"pass_pct matches passed/appeared (+-0.1): {(abs(calc - df['pass_pct']) <= 0.1).all()}")
log.append(f"Rows with very few candidates (<10): {(df['appeared'] < 10).sum()}")

# --- Verify the target column
# Rule: low_performing = 1 if pass_pct is in the bottom 25% of that year.
thr = df.groupby("year")["pass_pct"].transform(lambda s: s.quantile(LOW_QUANTILE))
recomputed = (df["pass_pct"] <= thr).astype(int)
agree = (recomputed == df[TARGET]).mean()
log.append(f"Recomputed bottom-25%-per-year target agrees with file: {agree:.4f}")
yr_thr = df.groupby("year")["pass_pct"].quantile(LOW_QUANTILE).round(2)
log.append("Yearly 25th-percentile pass% thresholds:\n" + yr_thr.to_string())
if agree < 0.99:  # keep the verified definition if the file differs
    df[TARGET] = recomputed
log.append(f"Final target share (1 = lower-performing): {df[TARGET].mean():.3f}")

df = df.sort_values(["school_id", "year"]).reset_index(drop=True)
df.to_csv(CLEAN_CSV, index=False)
print("\n".join(log))
open(CLEAN_CSV.parent / "cleaning_log.txt", "w").write("\n".join(log))
