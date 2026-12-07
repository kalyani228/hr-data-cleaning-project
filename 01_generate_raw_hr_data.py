"""
01_generate_raw_hr_data.py
--------------------------
Simulates a realistic but deliberately "dirty" HR extract (as if exported from an
HRIS, merged with spreadsheets kept by managers). A fixed random seed makes the
raw file fully reproducible. Every defect injected here is later detected and
handled in 02_clean_hr_data.py.

Output: data/raw_hr_data.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # reproducible
N = 1000                                 # genuine employees before duplicates

# ---------------------------------------------------------------- reference data
first_names = ["Aarav","Priya","Rohan","Ananya","Vikram","Neha","Arjun","Kavya","Rahul","Sneha",
               "Emma","Liam","Olivia","Noah","Sophia","James","Ava","Lucas","Mia","Ethan",
               "Wei","Mei","Hiro","Yuki","Fatima","Omar","Layla","Carlos","Sofia","Diego"]
last_names  = ["Sharma","Patel","Reddy","Iyer","Nair","Gupta","Singh","Rao","Kumar","Menon",
               "Smith","Johnson","Brown","Davis","Wilson","Taylor","Chen","Wang","Tanaka","Khan",
               "Garcia","Martinez","Lopez","Silva","Kim"]
departments = {   # dept: (titles, base salary in USD)
    "Human Resources":   (["HR Generalist","Recruiter","HR Manager","HRBP"], 62000),
    "Engineering":       (["Software Engineer","Senior Engineer","QA Engineer","Tech Lead"], 95000),
    "Sales":             (["Sales Executive","Account Manager","Sales Manager"], 70000),
    "Marketing":         (["Marketing Analyst","Content Strategist","Brand Manager"], 65000),
    "Finance":           (["Accountant","Financial Analyst","Finance Manager"], 72000),
    "Operations":        (["Operations Associate","Operations Manager","Logistics Coordinator"], 58000),
    "Customer Support":  (["Support Agent","Support Lead","Customer Success Manager"], 48000),
}
locations = ["Bengaluru","Hyderabad","Mumbai","London","New York","Singapore"]

dept_list = list(departments)
dept = rng.choice(dept_list, N, p=[.08,.30,.16,.10,.10,.12,.14])
title = [rng.choice(departments[d][0]) for d in dept]
base  = np.array([departments[d][1] for d in dept])
salary = (base * rng.normal(1.0, 0.18, N)).round(-2).clip(30000)

hire = pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 365*13, N), unit="D")
age_at_hire = rng.integers(21, 50, N)
dob  = hire - pd.to_timedelta((age_at_hire*365.25).astype(int), unit="D") - pd.to_timedelta(rng.integers(0,365,N), unit="D")

status = rng.choice(["Active","Terminated","On Leave"], N, p=[.80,.16,.04])
term = pd.Series([pd.NaT]*N, dtype="datetime64[ns]")
for i in np.where(status == "Terminated")[0]:
    term[i] = min(hire[i] + pd.Timedelta(days=int(rng.integers(90, 2500))), pd.Timestamp("2025-06-30"))

fn = rng.choice(first_names, N); ln = rng.choice(last_names, N)
df = pd.DataFrame({
    "employee_id": [f"E{1000+i}" for i in range(N)],
    "first_name": fn, "last_name": ln,
    "email": [f"{a.lower()}.{b.lower()}{i}@acmecorp.com" for i,(a,b) in enumerate(zip(fn,ln))],
    "gender": rng.choice(["Male","Female","Non-binary"], N, p=[.50,.47,.03]),
    "date_of_birth": dob, "hire_date": hire, "termination_date": term,
    "department": dept, "job_title": title,
    "employment_status": status,
    "location": rng.choice(locations, N),
    "salary_usd": salary,
    "performance_rating": rng.choice([1,2,3,4,5], N, p=[.05,.15,.45,.25,.10]).astype(float),
    "engagement_score": rng.normal(72, 12, N).round(1).clip(20, 100),
    "training_hours": rng.integers(0, 80, N).astype(float),
    "last_review_date": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 540, N), unit="D"),
    "phone": [f"+91-9{rng.integers(100000000,999999999)}" for _ in range(N)],
}).astype(object)

# ---------------------------------------------------------------- inject defects
def idx(frac): return rng.choice(N, int(N*frac), replace=False)

# 1. Mixed date formats (stored as strings)
fmts = ["%Y-%m-%d","%d/%m/%Y","%m-%d-%Y","%d %b %Y","%B %d, %Y"]
for col in ["date_of_birth","hire_date","termination_date","last_review_date"]:
    out = []
    for v in df[col]:
        out.append(None if pd.isna(v) else pd.Timestamp(v).strftime(rng.choice(fmts, p=[.45,.2,.1,.15,.1])))
    df[col] = out

# 2. Inconsistent department labels
variants = {"Human Resources":["HR","H.R.","human resources","Human Resources "],
            "Engineering":["Eng","engineering","ENGINEERING","Engg."],
            "Sales":["sales","SALES","Sales Dept"],
            "Customer Support":["Support","customer support","Cust. Support"],
            "Marketing":["marketing","MKTG"], "Finance":["finance","Fin"], "Operations":["Ops","operations"]}
for i in idx(.25):
    df.at[i,"department"] = rng.choice(variants[df.at[i,"department"]])

# 3. Inconsistent gender coding
gmap = {"Male":["M","male","MALE","m"], "Female":["F","female","FEMALE","f"], "Non-binary":["NB","non binary","Non-Binary"]}
for i in idx(.30):
    df.at[i,"gender"] = rng.choice(gmap[df.at[i,"gender"]])

# 4. Inconsistent status coding
smap = {"Active":["active","ACTIVE","Actv"], "Terminated":["terminated","Term","TERMINATED"], "On Leave":["on leave","LOA","On-Leave"]}
for i in idx(.15):
    df.at[i,"employment_status"] = rng.choice(smap[df.at[i,"employment_status"]])

# 5. Whitespace / casing in names, location
for i in idx(.12):
    df.at[i,"first_name"] = "  " + str(df.at[i,"first_name"]).upper() + " "
for i in idx(.12):
    df.at[i,"last_name"]  = str(df.at[i,"last_name"]).lower() + "  "
for i in idx(.08):
    df.at[i,"location"] = str(df.at[i,"location"]).lower()

# 6. Salary stored as text in mixed formats; outliers; negatives
for i in idx(.20):
    s = df.at[i,"salary_usd"]
    df.at[i,"salary_usd"] = rng.choice([f"${s:,.0f}", f"{s:,.0f} USD", f"{s/1000:.0f}k", f"USD {s:.0f}"])
for i in idx(.006): df.at[i,"salary_usd"] = float(df.at[i,"salary_usd"]) if not isinstance(df.at[i,"salary_usd"],str) else df.at[i,"salary_usd"]
bad = idx(.01)
for i in bad[:4]: df.at[i,"salary_usd"] = -abs(float(rng.integers(40000,90000)))      # negative
for i in bad[4:7]: df.at[i,"salary_usd"] = 9_500_000.0                                # extreme outlier
for i in bad[7:]:  df.at[i,"salary_usd"] = 0.0                                        # zero

# 7. Invalid performance ratings + text ratings
for i in idx(.015): df.at[i,"performance_rating"] = rng.choice([0, 6, 9, 99])
txt = {1:"Poor",2:"Needs Improvement",3:"Meets Expectations",4:"Exceeds Expectations",5:"Outstanding"}
for i in idx(.06):
    r = df.at[i,"performance_rating"]
    if r in txt: df.at[i,"performance_rating"] = txt[r]

# 8. Illogical dates
for i in idx(.015):  df.at[i,"hire_date"] = "2031-03-15"                              # future hire
for i in idx(.012):  df.at[i,"date_of_birth"] = "2015-06-01"                           # age < 16
for i in np.where(df["employment_status"].astype(str).str.lower().str.startswith("term"))[0][:10]:
    df.at[i,"termination_date"] = "2009-01-01"                                         # term before hire
for i in idx(.02):   df.at[i,"termination_date"] = "2024-12-31"                        # active w/ term date (some collide)

# 9. Malformed emails
for i in idx(.03): df.at[i,"email"] = str(df.at[i,"email"]).replace("@","")
for i in idx(.02): df.at[i,"email"] = str(df.at[i,"email"]).replace(".com",".con")
for i in idx(.02): df.at[i,"email"] = str(df.at[i,"email"]).upper()

# 10. Missing values (true NaN and placeholder strings)
placeholders = ["N/A","n/a","NA","-","null","?","", "Unknown"]
miss = {"performance_rating":.07,"engagement_score":.06,"training_hours":.05,"salary_usd":.03,
        "gender":.04,"location":.03,"phone":.08,"job_title":.02,"last_review_date":.05,"email":.02,"date_of_birth":.01}
for col,p in miss.items():
    for i in idx(p):
        df.at[i,col] = rng.choice(placeholders) if rng.random() < .6 else np.nan

# 11. Duplicate records (exact + near-duplicates with formatting drift)
exact = df.sample(25, random_state=1)
near  = df.sample(20, random_state=2).copy()
near["first_name"] = near["first_name"].astype(str).str.upper()
near["email"] = near["email"].astype(str).str.upper()
raw = pd.concat([df, exact, near], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)

raw.to_csv("data/raw_hr_data.csv", index=False)
print(f"Raw file written: {raw.shape[0]} rows x {raw.shape[1]} columns")
