"""
03_export_workbook_and_charts.py
Packages the outputs of 02_clean_hr_data.py into a single Excel workbook
(cleaned data + data dictionary + cleaning log + validation) and produces charts for the report.
"""
import json, openpyxl, openpyxl.styles, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

clean = pd.read_csv("outputs/cleaned_hr_data.csv")
log   = pd.read_csv("outputs/cleaning_log.csv")
s     = json.load(open("outputs/validation_summary.json"))

dictionary = pd.DataFrame([
 ("employee_id","Text","Unique employee key (primary key)","Upper-cased, trimmed, unique"),
 ("first_name / last_name","Text","Employee name","Title Case, trimmed"),
 ("email","Text","Work email","Lower-case, valid pattern or null"),
 ("phone","Text","Contact number","Null when absent (not imputed)"),
 ("gender","Category","Male / Female / Non-binary / Not Specified","Controlled vocabulary"),
 ("date_of_birth","Date","Date of birth (YYYY-MM-DD)","Null if implausible (age <16 or >75 at hire)"),
 ("age","Number","Age in years at 2025-06-30","Derived"),
 ("hire_date","Date","Date of joining","Not in future; null if invalid"),
 ("termination_date","Date","Date of exit","Only for Terminated; >= hire_date"),
 ("tenure_years / tenure_band","Number / Category","Years of service (to exit or 2025-06-30)","Derived"),
 ("employment_status","Category","Active / On Leave / Terminated","Controlled vocabulary"),
 ("is_active","Boolean","True for Active or On Leave","Derived"),
 ("department","Category","7 standard departments (+Unknown)","Controlled vocabulary"),
 ("job_title","Text","Role title","Unknown if missing"),
 ("location","Category","Office location","Controlled vocabulary (+Unknown)"),
 ("salary_usd","Number","Annual base salary in USD","> 0; extreme outliers nulled; not imputed"),
 ("performance_rating","Integer","1 (Poor) to 5 (Outstanding)","Invalid values nulled; not imputed"),
 ("engagement_score","Number","Survey score 0-100","Missing imputed by dept median"),
 ("training_hours","Number","Training hours in review year","Missing imputed by dept median"),
 ("*_imputed","Boolean","TRUE when the value was imputed","Lets analysts exclude imputed values"),
 ("last_review_date","Date","Latest performance review","Must be >= hire_date"),
 ("dq_flags","Text","Semicolon-separated data-quality issues found","Audit trail"),
 ("needs_review","Boolean","TRUE if any dq_flag exists","Manual follow-up queue"),
], columns=["Column","Type","Description","Rule / Treatment"])

validation = pd.DataFrame({"Check": list(s["checks"]), "Result": ["PASS" if v else "FAIL" for v in s["checks"].values()]})
numeric = pd.DataFrame(s["numeric_summary"]).reset_index().rename(columns={"index":"statistic"})
missing = pd.DataFrame({"column": list(s["raw_missing"]),
                        "missing_raw": list(s["raw_missing"].values()),
                        "missing_clean": [s["clean_missing"].get(c,0) for c in s["raw_missing"]]})

with pd.ExcelWriter("outputs/hr_cleaned_dataset.xlsx", engine="openpyxl") as xw:
    clean.to_excel(xw, sheet_name="Cleaned_Data", index=False)
    dictionary.to_excel(xw, sheet_name="Data_Dictionary", index=False)
    log.to_excel(xw, sheet_name="Cleaning_Log", index=False)
    validation.to_excel(xw, sheet_name="Validation_Checks", index=False)
    numeric.to_excel(xw, sheet_name="Summary_Statistics", index=False)
    missing.to_excel(xw, sheet_name="Missing_Before_After", index=False)
    for ws in xw.book.worksheets:                       # basic formatting
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or "")) for c in col[:60]) + 2, 60)
        for c in ws[1]:
            c.font = openpyxl.styles.Font(bold=True)

# ---------------- charts for the report
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
m = missing[((missing.missing_raw > 0) | (missing.missing_clean > 0)) & (missing.column != "termination_date")]
m = m.sort_values("missing_raw").reset_index(drop=True)   # termination_date excluded: blank by design for current staff
import numpy as np; y = np.arange(len(m)); h = .38
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.barh(y + h/2, m.missing_raw, h, color="#9aa5b1", label="Raw (placeholders converted to null)")
ax.barh(y - h/2, m.missing_clean, h, color="#1f5fa8", label="Cleaned (unimputed + invalid values nulled)")
ax.set_yticks(y); ax.set_yticklabels(m.column); ax.set_xlabel("Null values"); ax.legend(frameon=False, loc="lower right")
ax.set_title("Missing values before vs after cleaning")
plt.tight_layout(); plt.savefig("outputs/chart_missing.png", dpi=200); plt.close()

f = pd.Series(s["flag_counts"]).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.barh(f.index, f.values, color="#c0562b"); ax.set_xlabel("Records"); ax.set_title("Records by data-quality flag (rule violations corrected)")
for i, v in enumerate(f.values): ax.text(v + .2, i, str(v), va="center")
plt.tight_layout(); plt.savefig("outputs/chart_flags.png", dpi=200); plt.close()
print("workbook + charts written")
