"""
02_clean_hr_data.py
===================
Reproducible cleaning + validation pipeline for the raw HR extract.

Pipeline (each step is logged to outputs/cleaning_log.csv):
  1. Load everything as text (no silent type guessing) and profile the raw data
  2. Standardise missing-value tokens ("N/A", "-", "?", "" ...) to real nulls
  3. Trim whitespace and normalise text casing
  4. Standardise categorical labels (department, gender, status, location)
  5. Parse mixed-format dates into true datetimes
  6. Convert salary / rating / numeric fields to numeric types
  7. Repair or null-out malformed emails
  8. Remove duplicate records
  9. Apply business-rule (logical consistency) checks -> flag + correct
 10. Handle missing values (impute only where defensible; otherwise flag)
 11. Derive helper fields (age, tenure)
 12. Validate (assertions + summary statistics) and export

Design principle: NEVER silently destroy information. Invalid values are set to
null and recorded in a `dq_flags` column so every change is traceable.

Run:  python 01_generate_raw_hr_data.py && python 02_clean_hr_data.py
"""
import re, json
import numpy as np
import pandas as pd

RAW_PATH  = "data/raw_hr_data.csv"
REF_DATE  = pd.Timestamp("2025-06-30")      # fixed "as-of" date => reproducible age/tenure
LOG = []                                     # audit trail

def log(step, field, issue, n, action):
    """Append one line to the audit trail."""
    LOG.append({"step": step, "field": field, "issue": issue, "records_affected": int(n), "action": action})
    print(f"[{step:>2}] {field:<20} {issue:<48} {int(n):>5}  -> {action}")

# ============================================================================ 1. LOAD
# dtype=str + keep_default_na=False => pandas does NOT guess types or convert "NA" to NaN;
# we decide explicitly how every value is interpreted.
raw = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)
df  = raw.copy()
print(f"Loaded raw data: {df.shape[0]} rows x {df.shape[1]} columns\n")

# per-row issue tracker (list of flags per row, joined at the end)
flags = pd.Series([[] for _ in range(len(df))], index=df.index)
def flag(mask, text):
    for i in df.index[mask.fillna(False)]:
        flags[i].append(text)

# ============================================================================ 2. MISSING TOKENS
MISSING_TOKENS = {"", "n/a", "na", "null", "none", "-", "?", "unknown", "nan"}
def to_null(s):
    s = s.astype(str).str.strip()
    return s.mask(s.str.lower().isin(MISSING_TOKENS))
for c in df.columns:
    before = (df[c].astype(str).str.strip() == "").sum()
    df[c] = to_null(df[c])
raw_missing = df.isna().sum()                              # missingness after token standardisation
# termination_date is legitimately blank for current staff, so it is excluded from the placeholder count
placeholder_cnt = {c: int(raw[c].astype(str).str.strip().str.lower().isin(MISSING_TOKENS).sum())
                   for c in raw.columns if c != "termination_date"}
log(2, "ALL", "placeholder strings (N/A, -, ?, null, '', Unknown)", sum(placeholder_cnt.values()),
    "converted to true null")

# ============================================================================ 3. WHITESPACE / CASE
for c in ["first_name", "last_name"]:
    changed = (df[c].fillna("") != df[c].fillna("").str.strip().str.title()).sum()
    df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    log(3, c, "leading/trailing spaces or inconsistent case", changed, "trimmed + Title Case")
df["email"] = df["email"].str.strip().str.lower()
df["employee_id"] = df["employee_id"].str.strip().str.upper()
df["job_title"] = df["job_title"].str.strip()

# ============================================================================ 4. CATEGORICAL LABELS
def standardise(col, mapping, step=4):
    key = df[col].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()   # 'H.R.' -> 'hr'
    mapped = key.map(mapping)
    unmapped = df[col].notna() & mapped.isna()
    changed = (df[col].notna() & (mapped != df[col])).sum()
    log(step, col, "non-standard labels / spelling variants", changed, "mapped to controlled vocabulary")
    if unmapped.sum():
        log(step, col, "labels not in mapping", unmapped.sum(), "set to null + flagged")
        flag(unmapped, f"unrecognised_{col}")
    df[col] = mapped

DEPT = {"human resources":"Human Resources","hr":"Human Resources",
        "engineering":"Engineering","eng":"Engineering","engg":"Engineering",
        "sales":"Sales","sales dept":"Sales","marketing":"Marketing","mktg":"Marketing",
        "finance":"Finance","fin":"Finance","operations":"Operations","ops":"Operations",
        "customer support":"Customer Support","support":"Customer Support","cust support":"Customer Support"}
GENDER = {"m":"Male","male":"Male","f":"Female","female":"Female",
          "nb":"Non-binary","non binary":"Non-binary","nonbinary":"Non-binary"}
STATUS = {"active":"Active","actv":"Active","terminated":"Terminated","term":"Terminated",
          "on leave":"On Leave","onleave":"On Leave","loa":"On Leave"}
LOC = {k.lower():k for k in ["Bengaluru","Hyderabad","Mumbai","London","New York","Singapore"]}
standardise("department", DEPT); standardise("gender", GENDER)
standardise("employment_status", STATUS); standardise("location", LOC)

# ============================================================================ 5. DATES
def parse_date(v):
    """Separator-aware parser: '/' => DD/MM/YYYY, '-' with leading 4 digits => ISO,
    '-' otherwise => MM-DD-YYYY, plus '25 Dec 2023' and 'July 16, 2024'.
    (Documented assumption: the source system used the separator to distinguish DMY vs MDY.)"""
    if pd.isna(v): return pd.NaT
    v = v.strip()
    for pattern, fmt in [(r"^\d{4}-\d{2}-\d{2}$", "%Y-%m-%d"), (r"^\d{2}/\d{2}/\d{4}$", "%d/%m/%Y"),
                         (r"^\d{2}-\d{2}-\d{4}$", "%m-%d-%Y"), (r"^\d{1,2} [A-Za-z]{3} \d{4}$", "%d %b %Y"),
                         (r"^[A-Za-z]+ \d{1,2}, \d{4}$", "%B %d, %Y")]:
        if re.match(pattern, v):
            try: return pd.to_datetime(v, format=fmt)
            except ValueError: return pd.NaT
    return pd.NaT
DATE_COLS = ["date_of_birth", "hire_date", "termination_date", "last_review_date"]
for c in DATE_COLS:
    non_iso = (df[c].notna() & ~df[c].fillna("").str.match(r"^\d{4}-\d{2}-\d{2}$")).sum()
    df[c] = df[c].map(parse_date)
    unparsed = df[c].isna().sum() - raw_missing[c]
    log(5, c, "mixed date formats (5 patterns)", non_iso, "parsed to datetime64")
    if unparsed > 0: log(5, c, "unparseable dates", unparsed, "set to null")

# ============================================================================ 6. NUMERICS
def parse_salary(v):
    if pd.isna(v): return np.nan
    s = re.sub(r"(?i)usd|\$|,|\s", "", v)
    mult = 1000 if s.lower().endswith("k") else 1
    s = s.rstrip("kK")
    try: return float(s) * mult
    except ValueError: return np.nan
text_fmt = df["salary_usd"].notna() & ~df["salary_usd"].fillna("").str.match(r"^\d+(\.\d+)?$|^-\d+(\.\d+)?$")
df["salary_usd"] = df["salary_usd"].map(parse_salary)
log(6, "salary_usd", "text formats ($, commas, 'k', USD)", text_fmt.sum(), "converted to float USD")

RATING_TXT = {"poor":1,"needs improvement":2,"meets expectations":3,"exceeds expectations":4,"outstanding":5}
txt_rating = df["performance_rating"].str.lower().isin(RATING_TXT)
df["performance_rating"] = pd.to_numeric(df["performance_rating"].str.lower().replace(RATING_TXT), errors="coerce")
log(6, "performance_rating", "text labels instead of 1-5 scale", txt_rating.sum(), "mapped to numeric 1-5")
for c in ["engagement_score", "training_hours"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
log(6, "engagement/training", "numeric values stored as text", df[["engagement_score","training_hours"]].notna().sum().sum(), "cast to numeric")

# ============================================================================ 7. EMAIL
EMAIL_RE = r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$"
def fix_email(e):
    if pd.isna(e): return e
    if re.match(EMAIL_RE, e) and e.endswith(".com"): return e
    e2 = e.replace(".con", ".com") if e.endswith(".con") else e                # typo in TLD
    if "@" not in e2 and e2.endswith("acmecorp.com"): e2 = e2[:-len("acmecorp.com")] + "@acmecorp.com"  # lost '@'
    return e2 if re.match(EMAIL_RE, e2) else np.nan
bad_email = df["email"].notna() & ~df["email"].fillna("").str.match(EMAIL_RE)
bad_tld = df["email"].fillna("").str.endswith(".con")
fixed = df["email"].map(fix_email)
log(7, "email", "malformed (missing '@' or '.con' typo)", (bad_email | bad_tld).sum(),
    f"repaired {int((fixed.notna() & (bad_email|bad_tld)).sum())}; unrecoverable set to null")
df["email"] = fixed

# ============================================================================ 8. DUPLICATES
n0 = len(df)
dup_exact = df.duplicated(keep="first").sum()
df = df.drop_duplicates(keep="first")
log(8, "ROW", "exact duplicate records (after standardisation)", dup_exact, "dropped (kept first)")
# any remaining repeats of employee_id with conflicting values: keep most complete row
df["_nulls"] = df.isna().sum(axis=1)
dup_id = df.duplicated("employee_id", keep=False).sum()
df = df.sort_values(["employee_id", "_nulls"]).drop_duplicates("employee_id", keep="first").drop(columns="_nulls")
log(8, "employee_id", "same ID with conflicting content (post exact-dedupe)", dup_id, "kept most-complete row")
df = df.sort_values("employee_id").reset_index(drop=True)
flags = pd.Series([[] for _ in range(len(df))], index=df.index)    # re-align row flags to de-duplicated frame

# ============================================================================ 9. BUSINESS RULES
# 9a salary
m = df["salary_usd"] <= 0
log(9, "salary_usd", "zero or negative salary", m.sum(), "set to null + flagged"); flag(m, "invalid_salary"); df.loc[m, "salary_usd"] = np.nan
q1 = df.groupby("department")["salary_usd"].transform(lambda s: s.quantile(.25))
q3 = df.groupby("department")["salary_usd"].transform(lambda s: s.quantile(.75))
m = df["salary_usd"] > (q3 + 3 * (q3 - q1))                      # extreme Tukey fence (3 x IQR) within dept
log(9, "salary_usd", "extreme outlier (> Q3 + 3xIQR in dept)", m.sum(), "set to null + flagged"); flag(m, "salary_outlier"); df.loc[m, "salary_usd"] = np.nan
# 9b rating / ranges
m = df["performance_rating"].notna() & ~df["performance_rating"].isin([1, 2, 3, 4, 5])
log(9, "performance_rating", "outside valid scale 1-5", m.sum(), "set to null + flagged"); flag(m, "invalid_rating"); df.loc[m, "performance_rating"] = np.nan
m = df["engagement_score"].notna() & ~df["engagement_score"].between(0, 100)
log(9, "engagement_score", "outside 0-100", m.sum(), "set to null + flagged"); flag(m, "invalid_engagement"); df.loc[m, "engagement_score"] = np.nan
m = df["training_hours"].notna() & (df["training_hours"] < 0)
log(9, "training_hours", "negative hours", m.sum(), "set to null"); df.loc[m, "training_hours"] = np.nan
# 9c hire date
m = df["hire_date"] > REF_DATE
log(9, "hire_date", "hire date in the future", m.sum(), "set to null + flagged"); flag(m, "future_hire_date"); df.loc[m, "hire_date"] = pd.NaT
# 9d date of birth (age at hire must be 16-75; DOB cannot be in future)
age_at_hire = (df["hire_date"] - df["date_of_birth"]).dt.days / 365.25
m = df["date_of_birth"].notna() & ((age_at_hire < 16) | (age_at_hire > 75) | (df["date_of_birth"] > REF_DATE - pd.DateOffset(years=16)))
log(9, "date_of_birth", "implies age < 16 (today/at hire) or > 75 at hire", m.sum(), "set to null + flagged"); flag(m, "implausible_dob"); df.loc[m, "date_of_birth"] = pd.NaT
# 9e termination vs hire vs status
m = df["termination_date"].notna() & df["hire_date"].notna() & (df["termination_date"] < df["hire_date"])
log(9, "termination_date", "termination before hire date", m.sum(), "set to null + flagged"); flag(m, "term_before_hire"); df.loc[m, "termination_date"] = pd.NaT
m = (df["employment_status"] != "Terminated") & df["termination_date"].notna() & df["employment_status"].notna()
log(9, "termination_date", "termination date on non-terminated employee", m.sum(), "removed; status treated as source of truth"); flag(m, "term_date_on_active"); df.loc[m, "termination_date"] = pd.NaT
m = (df["employment_status"] == "Terminated") & df["termination_date"].isna()
log(9, "termination_date", "terminated employee with no termination date", m.sum(), "left null + flagged"); flag(m, "terminated_no_date")
# 9f review date
m = df["last_review_date"].notna() & df["hire_date"].notna() & (df["last_review_date"] < df["hire_date"])
log(9, "last_review_date", "review before hire date", m.sum(), "set to null + flagged"); flag(m, "review_before_hire"); df.loc[m, "last_review_date"] = pd.NaT

# ============================================================================ 10. MISSING VALUES
post_rules_missing = df.isna().sum()
# (a) numeric engagement/training: median of department (robust to skew) + indicator column
for c in ["engagement_score", "training_hours"]:
    m = df[c].isna()
    df[f"{c}_imputed"] = m
    df[c] = df[c].fillna(df.groupby("department")[c].transform("median")).fillna(df[c].median())
    df[c] = df[c].round(1)
    log(10, c, "missing values", m.sum(), "imputed with department median + *_imputed flag")
# (b) categorical descriptors -> explicit category instead of null
for c, label in [("gender", "Not Specified"), ("location", "Unknown"), ("job_title", "Unknown"), ("department", "Unknown")]:
    m = df[c].isna(); log(10, c, "missing values", m.sum(), f"filled with '{label}'"); df[c] = df[c].fillna(label)
# (c) deliberately NOT imputed
for c, why in [("salary_usd", "compensation: imputing would bias pay analysis"),
               ("performance_rating", "outcome variable: imputing would fabricate performance"),
               ("hire_date", "key date: cannot be inferred"), ("date_of_birth", "personal data: cannot be inferred"),
               ("email", "identifier: cannot be inferred"), ("phone", "identifier: cannot be inferred"),
               ("last_review_date", "event date: cannot be inferred")]:
    log(10, c, "missing values", df[c].isna().sum(), f"left null ({why})")
flag(df["hire_date"].isna(), "missing_hire_date")   # only the key date forces manual review

# ============================================================================ 11. DERIVED FIELDS
df["age"] = ((REF_DATE - df["date_of_birth"]).dt.days / 365.25).round(1)
end = df["termination_date"].fillna(REF_DATE)
df["tenure_years"] = ((end - df["hire_date"]).dt.days / 365.25).round(2)
df["is_active"] = df["employment_status"].isin(["Active", "On Leave"])
df["tenure_band"] = pd.cut(df["tenure_years"], [-0.01, 1, 3, 5, 10, 50], labels=["<1y", "1-3y", "3-5y", "5-10y", "10y+"])
df["dq_flags"] = flags.map(lambda x: ";".join(sorted(set(x))))
df["needs_review"] = df["dq_flags"] != ""
log(11, "DERIVED", "created age, tenure_years, tenure_band, is_active, dq_flags, needs_review", len(df), "added")

# ============================================================================ 12. VALIDATE
checks = {
 "employee_id is unique":                       df["employee_id"].is_unique,
 "no missing employee_id":                      df["employee_id"].notna().all(),
 "department in controlled list":               df["department"].isin(list(set(DEPT.values())) + ["Unknown"]).all(),
 "gender in controlled list":                   df["gender"].isin(list(set(GENDER.values())) + ["Not Specified"]).all(),
 "status in controlled list":                   df["employment_status"].dropna().isin(set(STATUS.values())).all(),
 "salary > 0 where present":                    (df["salary_usd"].dropna() > 0).all(),
 "rating in 1..5 where present":                df["performance_rating"].dropna().isin([1,2,3,4,5]).all(),
 "engagement in 0..100":                        df["engagement_score"].between(0, 100).all(),
 "hire_date <= reference date":                 (df["hire_date"].dropna() <= REF_DATE).all(),
 "termination_date >= hire_date":               (df.dropna(subset=["termination_date","hire_date"]).eval("termination_date >= hire_date")).all(),
 "non-terminated have no termination_date":     df.loc[df["employment_status"]!="Terminated","termination_date"].isna().all(),
 "age at hire between 16 and 75":               ((df["hire_date"]-df["date_of_birth"]).dt.days/365.25).dropna().between(16,75).all(),
 "emails match pattern":                        df["email"].dropna().str.match(EMAIL_RE).all(),
 "no duplicate rows":                           not df.drop(columns=["dq_flags"]).duplicated().any(),
}
print("\nVALIDATION CHECKS")
for k, v in checks.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}")
assert all(checks.values()), "Validation failed - inspect output above"

# ============================================================================ EXPORT
out = df[["employee_id","first_name","last_name","email","phone","gender","date_of_birth","age","hire_date","termination_date",
          "tenure_years","tenure_band","employment_status","is_active","department","job_title","location","salary_usd",
          "performance_rating","engagement_score","engagement_score_imputed","training_hours","training_hours_imputed",
          "last_review_date","dq_flags","needs_review"]]
out.to_csv("outputs/cleaned_hr_data.csv", index=False, date_format="%Y-%m-%d")
pd.DataFrame(LOG).to_csv("outputs/cleaning_log.csv", index=False)

# summary artefacts used by the report
summary = {
  "raw_rows": int(len(raw)), "clean_rows": int(len(out)), "duplicates_removed": int(len(raw) - len(out)),
  "raw_missing": {k:int(v) for k,v in raw_missing.items()},
  "clean_missing": {k:int(v) for k,v in out.isna().sum().items() if k in raw_missing.index},
  "checks": {k: bool(v) for k,v in checks.items()},
  "flag_counts": out["dq_flags"].str.split(";").explode().replace("", np.nan).value_counts().to_dict(),
  "needs_review": int(out["needs_review"].sum()),
  "numeric_summary": out[["age","tenure_years","salary_usd","performance_rating","engagement_score","training_hours"]].describe().round(2).to_dict(),
  "dept_counts": out["department"].value_counts().to_dict(),
  "gender_counts": out["gender"].value_counts().to_dict(),
  "status_counts": out["employment_status"].value_counts(dropna=False).to_dict(),
  "dept_salary_median": out.groupby("department")["salary_usd"].median().round(0).to_dict(),
  "dept_rating_mean": out.groupby("department")["performance_rating"].mean().round(2).to_dict(),
  "dept_engagement_mean": out.groupby("department")["engagement_score"].mean().round(1).to_dict(),
}
json.dump(summary, open("outputs/validation_summary.json", "w"), indent=2, default=str)
print(f"\nDone. Clean dataset: {out.shape[0]} rows x {out.shape[1]} columns; {summary['needs_review']} rows flagged for review.")
