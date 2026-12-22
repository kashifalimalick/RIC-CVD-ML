#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Machine Learning-Based Classification and Visualization of Cardiovascular
Disease Data from Rawalpindi Institute of Cardiology (RIC)
BS Bioinformatics - Group 4, Quaid-i-Azam University

SIMPLE VERSION. One script that:
  1. loads both Excel files and replaces MR numbers with coded IDs (P0001..., D0001...)
  2. cleans the data (spellings, age text -> years, impossible zeros, diagnosis groups)
  3. draws one easy graph for every feature (age group, gender, city, chest pain, BP, ...)
  4. runs a small classification (MI vs non-MI) and compares it with a "always guess MI" baseline
  5. saves the cleaned anonymized CSVs and a short PDF report

HOW TO RUN (Python 3.10+)
  pip install pandas numpy openpyxl matplotlib scikit-learn reportlab
  python ric_cvd_simple.py --research Research_Data.xlsx --death Data_of_Death.xlsx --out outputs

  Optional: --uci heart_disease_uci.csv   public UCI file for the data-origin check
            (if not given, the script tries to download it; if that fails the check is skipped)
  Optional: --no-ml                       skip the classification section

Outputs (in the --out folder):
  RIC_CVD_Report_Group4.pdf
  research_data_clean_anonymized.csv
  death_data_clean_anonymized.csv
  figures/*.png
"""

import argparse
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
UCI_URL = ("https://raw.githubusercontent.com/wala/graph4code/master/"
           "dataRinse/data/heart_disease_uci.csv")
BLUE, ORANGE, GREEN, GREY = "#2a6f97", "#e07a5f", "#81b29a", "#9e9e9e"

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170, "font.size": 10,
                     "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25})

NOTES = []        # short sentences describing the cleaning (go into the report)
FACTS = {}        # small numbers used in the report


def note(msg):
    NOTES.append(msg)
    print("  -", msg)


# ============================================================================
# 1. CLEANING HELPERS
# ============================================================================
def parse_age(text):
    """'67y 7m 20d' -> 67.64 (years)."""
    if pd.isna(text):
        return np.nan
    s = str(text).strip()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(?:(\d+)\s*y)?\s*(?:(\d+)\s*m)?\s*(?:(\d+)\s*d)?", s, re.I)
    if not m or not any(m.groups()):
        return np.nan
    y, mo, d = (int(g) if g else 0 for g in m.groups())
    return round(y + mo / 12 + d / 365.25, 2)


CITY_FIX = {"jehlum": "Jhelum", "punch": "Poonch", "muzafarabad": "Muzaffarabad",
            "muzzafargarh": "Muzaffargarh", "gujarnwala": "Gujranwala", "neelam": "Neelum",
            "batagram": "Battagram", "haveelian": "Havelian", "unknown": "Unknown",
            "unclear / not specified": "Unknown", "pak pattan": "Pakpattan"}


def clean_place(x):
    if pd.isna(x) or not str(x).strip():
        return "Unknown"
    s = re.sub(r"\s+", " ", str(x).strip())
    return CITY_FIX.get(s.lower(), s.title() if s.islower() else s)


def group_rare(series, min_n, other="Other", keep_unknown=False):
    vc = series.value_counts()
    keep = set(vc[vc >= min_n].index)
    if not keep_unknown:
        keep -= {"Unknown"}
    return series.where(series.isin(keep), other)


AGE_BINS = [0, 18, 30, 40, 50, 60, 70, 80, 200]
AGE_LABELS = ["Under 18", "18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]


def age_group(age):
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False)


DIAG_RULES = [
    (r"\bIWMI\b|INFERIOR", "Inferior wall MI (IWMI)", "MI"),
    (r"\bAWMI\b|ANTERIOR|PPCI\s+TO\s+LAD", "Anterior wall MI (AWMI)", "MI"),
    (r"DIABET", "Diabetes mellitus", "Diabetes"),
    (r"HYPERLIPID|DYSLIPID", "Hyperlipidemia", "Hyperlipidemia"),
    (r"FLUTTER|BIGEMINY|ECTOPIC|\bCHB\b|HEART BLOCK|FIBRILLATION",
     "Arrhythmia / ECG finding", "Arrhythmia/ECG"),
]


def map_diagnosis(text):
    s = str(text).upper()
    for rx, fine, cls in DIAG_RULES:
        if re.search(rx, s):
            return fine, cls
    return "Other (CAD, PCI advised)", "Other"


DOA_RX = (r"\b(REC\w*|BROUGH\w*)\s+(IN\s+)?(DEAD|EXPIRED?)\b|\bBROUGHT\s+DEAD"
          r"|DEAD ON ARRIVAL|\bDOA\b")
ARREST_ON_ARRIVAL_RX = (r"(REC\w*|BROUGH\w*|PRESENTED|PT\s+REC\w*)\s+(IN\s+)?"
                        r"(A\s+)?(COLLAPS\w*|GASPING|PULSE?LESS|CARDIAC ARREST)"
                        r"|COULDN'?T REVIVE|COULD NOT BE RESUSCITATED")
CAUSE_RULES = [
    ("Brought in dead / received dead", DOA_RX),
    ("Arrived collapsed / gasping, not revived", ARREST_ON_ARRIVAL_RX),
    ("Congenital heart disease",
     r"TETR\w*|FALLOT|\b(TOF|VSD|ASD|PDA|TGA|BDG|ASO|CAVSD|AVSD|DORV|CHD)\b|EIS+ENMENGER|"
     r"FONTAN|ATRESIA|CONGENITAL"),
    ("Myocardial infarction / ACS",
     r"\b(A?[AILPS]?[AILPS]?WMI|STEMI|NSTEMI|NSTE-?ACS|ACS|MI|AMI|ASMI|"
     r"MYOCARDIAL INFARCTION|UNSTABLE ANGINA)\b|WALL MI|LATE FOR (SK|LYSIS)"),
    ("Heart failure / LVF / cardiogenic shock",
     r"\b(LVF|ADHF|DHF|CHF|HF|HFREF|HFPEF|HFMREF|CCF|CGS|ICMP|DCM|DCMP|"
     r"CARDIOMYOPATHY|ACPE|ALVF)\b|HEART FAILURE|CARDIOGENIC|PULMONARY O?EDEMA|"
     r"\bL?V?EF\s*[:=]?\s*\d|DYSFUNCTION"),
    ("Coronary artery disease (chronic)",
     r"\b(TVCAD|DVCAD|SVCAD|CAD|IHD|LMS|LMSD|CABG|PCI|LCX|LAD|RCA)\b|CORONARY|LEFT MAIN"),
    ("Other cardiovascular / cerebrovascular",
     r"\b(AS|AR|MR|MS|RHD|PE|CVA|TR|ICB|ICH|MCA|ICA|PH|AVR|MVR|DVR|TVR)\b|VALV|STENOSIS|"
     r"REGURG|AORTIC|DISSECTION|EMBOLISM|ENDOCARDITIS|TAMPONADE|PERICARD|STROKE|BASILAR|"
     r"CEREBR|INTRACRANIAL|THROMBECTOMY|PULMONARY HYPERTENSION|PUL\.? HTN|RV FAILURE"),
    ("Non-cardiac (sepsis, renal, respiratory, other)",
     r"SEPSIS|SEPTIC|\b(AKI|CKD|ESRD|LRTI|ARDS|COPD|MOF|DKA|UGIB|GI BLEED)\b|"
     r"PNEUMONIA|RENAL|RESPIRATORY FAILURE|CARCINOMA|MALIGNAN|CANCER|"
     r"MULTI ?ORGAN|HEPATIC|LIVER|BLEED|HAEMORRHAGE|HEMORRHAGE|COVID"),
    ("Cardiac arrest / arrhythmia (PEA, asystole, VF/VT, block)",
     r"\b(PEA|VF|VT|VFIB|CHB|AF|AFIB|SVT|CPR|ROSC)\b|ASYS\w*|\bBRAD\w*|"
     r"ARR+EST|ARRHYTHM|FIBRILLATION|TACHYCARDIA|AV BLOCK|HEART BLOCK|"
     r"PULSE?LESS|LOSS OF CAPTURE"),
]
CAUSE_ORDER = [c for c, _ in CAUSE_RULES] + ["Other / unclear"]


def first_rule(text):
    s = str(text).upper().replace("&AMP;", "&")
    if not s.strip() or s.strip() == "NAN":
        return None
    for cat, rx in CAUSE_RULES:
        if re.search(rx, s):
            return cat
    return None


def map_cause(primary, secondary, immediate):
    for t in (primary, secondary, immediate):
        if pd.notna(t):
            c = first_rule(t)
            if c:
                return c
    return "Other / unclear"


def arrival_status(primary, immediate, secondary):
    txt = " | ".join(str(t).upper() for t in (primary, immediate, secondary) if pd.notna(t))
    if re.search(DOA_RX, txt):
        return "Dead on arrival"
    if re.search(ARREST_ON_ARRIVAL_RX, txt):
        return "Arrived in arrest, not revived"
    return "Died after arrival / treatment"


# ============================================================================
# 2. LOAD + ANONYMIZE + CLEAN
# ============================================================================
def mr_column(df):
    return [c for c in df.columns if re.sub(r"\W", "", c.lower()) == "mrno"][0]


def load_and_clean_research(path):
    raw = pd.read_excel(path)
    FACTS["research_rows"] = len(raw)
    mr = mr_column(raw)
    codes = {m: f"P{i + 1:04d}" for i, m in enumerate(pd.unique(raw[mr]))}
    raw.insert(0, "patient_id", raw[mr].map(codes))
    raw = raw.drop(columns=[mr])
    del codes                                    # the MR -> code table is never saved
    df = raw
    FACTS["patients"] = int(df.patient_id.nunique())
    note(f"Admission file: {len(df)} rows from {FACTS['patients']} patients. MR numbers were replaced by "
         f"coded IDs (P0001 to P{FACTS['patients']:04d}).")
    rep = df.patient_id.value_counts()
    note(f"{int((rep > 1).sum())} patients appear in more than one row (all rows were kept).")

    df["admission_month"] = pd.to_datetime(df["Date"]).dt.to_period("M").astype(str)
    df = df.drop(columns=["Date"])
    df["age_years"] = df["Age"].map(parse_age)
    df = df.drop(columns=["Age"])
    note(f"Age was converted from text such as '67y 7m 20d' to years ({int(df.age_years.isna().sum())} missing).")
    df["gender"] = df["Gender"].str.strip().str.title().replace({"M": "Male", "F": "Female"})
    df = df.drop(columns=["Gender"])

    before = df["City"].nunique()
    df["city"] = df["City"].map(clean_place)
    df["city_group"] = group_rare(df["city"], 15)
    df = df.drop(columns=["City"])
    note(f"City spellings were fixed ({before} spellings became {df.city.nunique()} cities); cities with fewer "
         f"than 15 records are grouped as 'Other'.")

    df["cp"] = df["cp"].str.strip().str.lower()
    sl = df["slope"].str.strip().str.lower()
    df["slope"] = sl.replace({"upslope": "upsloping", "downslope": "downsloping"})

    n_chol0, n_bp0 = int((df.chol == 0).sum()), int((df.trestbps == 0).sum())
    df.loc[df.chol == 0, "chol"] = np.nan
    df.loc[df.trestbps == 0, "trestbps"] = np.nan
    note(f"Impossible zero values were set to missing: cholesterol {n_chol0} rows, resting BP {n_bp0} row(s).")
    FACTS["chol_zero"] = n_chol0

    m = df["Diagnosis"].map(map_diagnosis)
    df["diagnosis_raw"] = df["Diagnosis"].str.strip()
    df["diagnosis_group"] = [a for a, b in m]
    df["target_B_raw"] = [b for a, b in m]
    df["target_A_MI"] = (df.target_B_raw == "MI").astype(int)
    df = df.drop(columns=["Diagnosis"])
    note(f"Free-text diagnoses ({df.diagnosis_raw.nunique()} different spellings) were grouped into "
         f"{df.diagnosis_group.nunique()} diagnosis groups.")
    vc = df.target_B_raw.value_counts()
    small = vc[vc < 20]
    df["target_B"] = df.target_B_raw.where(~df.target_B_raw.isin(small.index), np.nan)
    return df


def data_origin_check(df, uci_path, outdir):
    """Compares the first rows with the public UCI Heart Disease file (optional)."""
    df["uci_block"] = np.nan
    FACTS["uci_done"] = False
    if uci_path is None or not os.path.exists(uci_path):
        try:
            import urllib.request
            uci_path = os.path.join(outdir, "heart_disease_uci.csv")
            urllib.request.urlretrieve(UCI_URL, uci_path)
        except Exception:
            note("Data-origin check skipped (public UCI file not available).")
            return df
    u = pd.read_csv(uci_path)
    n = min(len(u), len(df))
    a, uu = df.iloc[:n], u.iloc[:n].copy()
    uu.loc[uu.chol == 0, "chol"] = np.nan
    uu.loc[uu.trestbps == 0, "trestbps"] = np.nan

    def same(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return np.isclose(x, y) | (np.isnan(x) & np.isnan(y))

    m3 = same(a.trestbps, uu.trestbps) & same(a.chol, uu.chol) & same(a.oldpeak, uu.oldpeak)
    df["uci_block"] = 0
    df.loc[df.index[:n][m3], "uci_block"] = 1
    FACTS.update(uci_done=True, uci_n=int(n), uci_match=int(m3.sum()),
                 uci_other=int(len(df) - m3.sum()))
    note(f"Data-origin check: in {int(m3.sum())} of the first {n} rows, resting BP, cholesterol and ST depression "
         f"are identical to the public UCI Heart Disease dataset at the same row position.")
    return df


def load_and_clean_death(path):
    raw = pd.read_excel(path)
    FACTS["death_rows"] = len(raw)
    empty = [c for c in raw.columns if raw[c].isna().all()]
    mr = mr_column(raw)
    codes = {m: f"D{i + 1:04d}" for i, m in enumerate(pd.unique(raw[mr]))}
    raw.insert(0, "death_id", raw[mr].map(codes))
    del codes
    d = raw.drop(columns=[mr] + empty)
    note(f"Death file: {len(d)} rows. MR numbers were replaced by coded IDs; empty columns removed "
         f"({', '.join(empty) if empty else 'none'}).")
    d["age_years"] = d.Age.map(parse_age)
    d["district"] = d.District.map(clean_place)
    d["district_group"] = group_rare(d.district, 15, keep_unknown=True)
    dt = pd.to_datetime(d.DeathDateTime)
    d["death_year_month"] = dt.dt.to_period("M").astype(str)
    d["death_month"] = dt.dt.month
    d["death_weekday"] = dt.dt.day_name()
    d["death_hour"] = dt.dt.hour
    FACTS["death_period"] = (str(dt.min().to_period("M")), str(dt.max().to_period("M")))
    d["cause_category"] = [map_cause(p, s, i) for p, s, i in
                           zip(d.PrimaryCause, d.SecondryCause, d.ImmediateCause)]
    d["arrival_status"] = [arrival_status(p, i, s) for p, i, s in
                           zip(d.PrimaryCause, d.ImmediateCause, d.SecondryCause)]
    note("Free-text causes of death were grouped into simple categories using keywords.")
    txt = (d[["PrimaryCause", "SecondryCause", "ImmediateCause", "UnderlyingCause"]]
           .fillna("").agg(" | ".join, axis=1).str.upper())
    d["mentions_DM"] = txt.str.contains(r"\bDM\b|DIABET|\bT2DM\b").astype(int)
    d["mentions_HTN"] = txt.str.contains(r"\bHTN\b|HYPERTENS").astype(int)
    d["mentions_smoker"] = txt.str.contains(r"SMOK").astype(int)
    d["mentions_CKD_AKI"] = txt.str.contains(r"\bCKD\b|\bAKI\b|RENAL|ESRD").astype(int)
    ef = txt.str.extract(r"\bL?V?EF\s*(?:OF|IS|=|:|-)?\s*(\d{1,2})\s*(?:-\s*(\d{1,2}))?\s*(?:%|PERCENT)?")
    efv = ef[0].astype(float)
    efv = np.where(ef[1].notna(), (efv + ef[1].astype(float)) / 2, efv)
    d["documented_EF_percent"] = pd.Series(efv).where(lambda s: (s >= 5) & (s <= 80))
    return d


# ============================================================================
# 3. SIMPLE GRAPHS  (each function saves one PNG and returns a one-line finding)
# ============================================================================
def _save(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return name


def bar(counts, title, xlabel, ylabel, figdir, name, horizontal=False, color=BLUE, size=(7, 3.6)):
    """Simple bar chart with the count and % written on every bar."""
    counts = counts[counts.index.notna()]
    total = counts.sum()
    fig, ax = plt.subplots(figsize=size)
    labels = [str(i) for i in counts.index]
    if horizontal:
        ax.barh(labels[::-1], counts.values[::-1], color=color)
        for i, v in enumerate(counts.values[::-1]):
            ax.text(v, i, f" {int(v)} ({v / total * 100:.1f}%)", va="center", fontsize=8)
        ax.set_xlim(0, counts.max() * 1.25)
        ax.set_xlabel(ylabel)
        ax.grid(axis="y", visible=False)
    else:
        ax.bar(labels, counts.values, color=color)
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{int(v)}\n({v / total * 100:.1f}%)", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, counts.max() * 1.2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        if max(len(s) for s in labels) > 9 and len(labels) > 4:
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_title(title)
    return _save(fig, figdir, name)


def hist(values, title, xlabel, figdir, name, bins=20, unit=""):
    v = values.dropna()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(v, bins=bins, color=BLUE, edgecolor="white")
    ax.axvline(v.median(), color=ORANGE, ls="--", lw=1.5, label=f"Median = {v.median():.0f}{unit}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of patients")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="x", visible=False)
    return _save(fig, figdir, name)


def grouped_pct(ct, title, xlabel, figdir, name, colors=(BLUE, ORANGE)):
    """Grouped bars: % within each column group (ct = counts, rows = x axis, columns = groups)."""
    pct = ct / ct.sum() * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = .8 / pct.shape[1]
    x = np.arange(len(pct))
    for k, col in enumerate(pct.columns):
        ax.bar(x + k * w - .4 + w / 2, pct[col].values, w, label=f"{col} (n={int(ct[col].sum())})",
               color=colors[k % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in pct.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("% of patients in the group")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="x", visible=False)
    return _save(fig, figdir, name)


def top_text(counts, what):
    counts = counts[counts.index.notna()]
    return f"The most common {what} is {counts.index[0]} ({counts.iloc[0]} records, {counts.iloc[0] / counts.sum() * 100:.1f}%)."


def admission_graphs(df, figdir):
    """Returns a list of (section title, figure file, caption sentence)."""
    out = []
    d = df.copy()
    d["age_group"] = age_group(d.age_years)
    d["MI status"] = np.where(d.target_A_MI == 1, "MI", "Non-MI")

    c = d.age_group.value_counts().reindex(AGE_LABELS)
    f = bar(c, "Patients by age group", "Age group (years)", "Number of patients", figdir, "adm_age_group.png")
    out.append(("Age group of patients", f,
                f"Median age is {d.age_years.median():.0f} years. {top_text(c.sort_values(ascending=False), 'age group')}"))
    f = hist(d.age_years, "Age distribution", "Age (years)", figdir, "adm_age_hist.png", bins=range(10, 100, 5), unit=" y")
    out.append(("Age distribution", f, f"Ages range from {d.age_years.min():.0f} to {d.age_years.max():.0f} years."))

    c = d.gender.value_counts()
    f = bar(c, "Patients by gender", "Gender", "Number of patients", figdir, "adm_gender.png",
            color=GREEN, size=(4.5, 3.4))
    out.append(("Gender", f, top_text(c, "gender")))

    c = d.city.value_counts().head(10)
    f = bar(c, "Top 10 cities of residence", "", "Number of patients", figdir, "adm_city.png", horizontal=True)
    out.append(("City of residence", f, top_text(d.city.value_counts(), "city")))

    c = d.diagnosis_group.value_counts()
    f = bar(c, "Diagnosis groups", "", "Number of patients", figdir, "adm_diagnosis.png", horizontal=True)
    out.append(("Diagnosis group", f, top_text(c, "diagnosis group")))

    c = d["MI status"].value_counts()
    f = bar(c, "MI vs non-MI", "", "Number of patients", figdir, "adm_mi.png", color=ORANGE, size=(4.5, 3.4))
    out.append(("MI vs non-MI", f,
                f"{c.get('MI', 0)} records are MI (anterior or inferior wall) and {c.get('Non-MI', 0)} are non-MI."))

    ct = pd.crosstab(d.age_group, d["MI status"]).reindex(AGE_LABELS).fillna(0)
    f = grouped_pct(ct, "Age group: MI vs non-MI", "Age group (years)", figdir, "adm_age_by_mi.png")
    out.append(("Age group by MI status", f,
                f"Median age: MI {d.loc[d.target_A_MI == 1, 'age_years'].median():.0f} years, "
                f"non-MI {d.loc[d.target_A_MI == 0, 'age_years'].median():.0f} years."))

    ct = pd.crosstab(d.gender, d["MI status"])
    f = grouped_pct(ct, "Gender: MI vs non-MI", "Gender", figdir, "adm_gender_by_mi.png")
    out.append(("Gender by MI status", f,
                f"Men are {(d.loc[d.target_A_MI == 1, 'gender'] == 'Male').mean() * 100:.0f}% of MI records and "
                f"{(d.loc[d.target_A_MI == 0, 'gender'] == 'Male').mean() * 100:.0f}% of non-MI records."))

    c = d.cp.value_counts()
    f = bar(c, "Chest-pain type", "", "Number of patients", figdir, "adm_cp.png")
    out.append(("Chest-pain type", f, top_text(c, "chest-pain type")))

    c = d.slope.value_counts()
    f = bar(c, "ST slope", "", "Number of patients", figdir, "adm_slope.png", size=(5.5, 3.4))
    out.append(("ST slope", f, top_text(c, "ST slope") + f" {int(d.slope.isna().sum())} records have no slope."))

    f = hist(d.trestbps, "Resting blood pressure", "Resting BP (mmHg)", figdir, "adm_bp.png", unit=" mmHg")
    out.append(("Resting blood pressure", f, f"Median resting BP is {d.trestbps.median():.0f} mmHg."))
    f = hist(d.chol, "Cholesterol", "Cholesterol (mg/dL)", figdir, "adm_chol.png", unit=" mg/dL")
    out.append(("Cholesterol", f, f"Median cholesterol is {d.chol.median():.0f} mg/dL; "
                                  f"{int(d.chol.isna().sum())} values are missing."))
    f = hist(d.oldpeak, "ST depression (oldpeak)", "Oldpeak (mm)", figdir, "adm_oldpeak.png", unit=" mm")
    out.append(("ST depression (oldpeak)", f, f"Median oldpeak is {d.oldpeak.median():.1f} mm."))

    c = d.admission_month.value_counts().sort_index()
    f = bar(c, "Records per admission month", "Month", "Number of records", figdir, "adm_month.png")
    extra = (" Most records come from one month, so trends over time cannot be studied."
             if c.max() / c.sum() > 0.5 else "")
    out.append(("Admission month", f, top_text(c.sort_values(ascending=False), "month") + extra))
    return out


def death_graphs(d, figdir):
    out = []
    x = d.copy()
    x["age_group"] = age_group(x.age_years)

    c = x.age_group.value_counts().reindex(AGE_LABELS)
    f = bar(c, "Deaths by age group", "Age group (years)", "Number of deaths", figdir, "dth_age_group.png", color=ORANGE)
    out.append(("Age group at death", f, f"Median age at death is {x.age_years.median():.0f} years. "
                                         + top_text(c.sort_values(ascending=False), "age group")))
    c = x.district.value_counts().head(10)
    f = bar(c, "Top 10 districts of residence", "", "Number of deaths", figdir, "dth_district.png",
            horizontal=True, color=ORANGE)
    out.append(("District", f, top_text(x.district.value_counts(), "district")))

    c = x.death_year_month.value_counts().sort_index()
    f = bar(c, "Deaths per month", "Month", "Number of deaths", figdir, "dth_month.png", color=ORANGE, size=(8, 3.6))
    out.append(("Deaths per month", f, f"On average {c.mean():.0f} deaths per month."))

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    c = x.death_weekday.value_counts().reindex(days)
    f = bar(pd.Series(c.values, index=[s[:3] for s in days]), "Deaths by weekday", "Weekday", "Number of deaths",
            figdir, "dth_weekday.png", color=ORANGE)
    out.append(("Weekday", f, top_text(c.sort_values(ascending=False), "weekday")))

    c = x.death_hour.value_counts().reindex(range(24), fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar(c.index, c.values, color=ORANGE)
    ax.set_xlabel("Hour of day (recorded time)")
    ax.set_ylabel("Number of deaths")
    ax.set_title("Deaths by hour of day")
    ax.grid(axis="x", visible=False)
    f = _save(fig, figdir, "dth_hour.png")
    out.append(("Hour of day", f, "Recorded times are often rounded, so exact timing should not be over-interpreted."))

    c = x.cause_category.value_counts().reindex(CAUSE_ORDER).fillna(0)
    f = bar(c, "Cause-of-death category", "", "Number of deaths", figdir, "dth_cause.png", horizontal=True,
            color=ORANGE, size=(8, 3.9))
    out.append(("Cause of death", f, top_text(c.sort_values(ascending=False), "cause category")))

    c = x.arrival_status.value_counts()
    f = bar(c, "Arrival status", "", "Number of deaths", figdir, "dth_arrival.png", color=ORANGE, size=(7, 3.4))
    n = len(x)
    doa = int((x.arrival_status == "Dead on arrival").sum())
    arr = int((x.arrival_status == "Arrived in arrest, not revived").sum())
    out.append(("Dead on arrival vs died after arrival", f,
                f"{doa} deaths ({doa / n * 100:.1f}%) were dead on arrival and {arr} ({arr / n * 100:.1f}%) "
                f"arrived in cardiac arrest and could not be revived."))
    FACTS["doa_arr_pct"] = (doa + arr) / n * 100

    c = pd.Series({"Diabetes": x.mentions_DM.sum(), "Hypertension": x.mentions_HTN.sum(),
                   "Kidney injury / disease": x.mentions_CKD_AKI.sum(), "Smoking": x.mentions_smoker.sum()})
    f = bar(c, "Conditions mentioned in the cause-of-death text", "", "Number of deaths", figdir, "dth_conditions.png",
            color=ORANGE, size=(7, 3.4))
    out.append(("Conditions mentioned", f,
                "These are minimum numbers: a condition is only counted when someone wrote it in the text."))

    ef = x.documented_EF_percent.dropna()
    if len(ef) >= 10:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.hist(ef, bins=np.arange(5, 85, 5), color=GREEN, edgecolor="white")
        ax.set_xlabel("Ejection fraction written in the text (%)")
        ax.set_ylabel("Number of deaths")
        ax.set_title(f"Ejection fraction (written for {len(ef)} deaths)")
        ax.grid(axis="x", visible=False)
        f = _save(fig, figdir, "dth_ef.png")
        out.append(("Ejection fraction", f, f"Median written EF is {ef.median():.0f}%; {int((ef <= 40).sum())} of "
                                            f"{len(ef)} are 40% or lower."))
    return out


# ============================================================================
# 4. SMALL CLASSIFICATION: MI vs non-MI
# ============================================================================
def simple_classification(df, figdir):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import StratifiedGroupKFold, cross_validate

    num = ["age_years", "trestbps", "chol", "oldpeak"]
    cat = ["gender", "city_group", "cp", "slope"]
    X, y, groups = df[num + cat], df.target_A_MI.values, df.patient_id.values
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    models = {"Always guess MI (baseline)": DummyClassifier(strategy="most_frequent"),
              "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000, C=0.3),
              "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5,
                                                      class_weight="balanced_subsample", random_state=SEED)}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, plot_vals = [], {}
    for name, est in models.items():
        r = cross_validate(Pipeline([("pre", pre), ("clf", est)]), X, y, groups=groups, cv=cv,
                           scoring={"acc": "accuracy", "bal": "balanced_accuracy", "auc": "roc_auc"})
        m = {k: (r[f"test_{k}"].mean(), r[f"test_{k}"].std()) for k in ("acc", "bal", "auc")}
        plot_vals[name] = m
        rows.append([name] + [f"{m[k][0]:.2f} (SD {m[k][1]:.2f})" for k in ("acc", "bal", "auc")])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = list(plot_vals)
    w = .26
    for k, (key, lab, col) in enumerate([("acc", "Accuracy", GREY), ("bal", "Balanced accuracy", BLUE),
                                         ("auc", "ROC-AUC", ORANGE)]):
        ax.bar(np.arange(3) + k * w - w, [plot_vals[n][key][0] for n in names], w, label=lab, color=col)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n.replace(" (baseline)", "\n(baseline)").replace("Always guess", "Always guess") for n in names])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (average of 5 folds)")
    ax.set_title("MI vs non-MI: models compared with the baseline")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False)
    ax.grid(axis="x", visible=False)
    f = _save(fig, figdir, "ml_comparison.png")
    return rows, f, plot_vals


# ============================================================================
# 5. SAVE CSVs  (same columns as before)
# ============================================================================
def save_csvs(df, dd, out, research_path, death_path):
    rcols = ["patient_id", "admission_month", "age_years", "gender", "city", "city_group", "cp", "trestbps",
             "chol", "oldpeak", "slope", "diagnosis_raw", "diagnosis_group", "target_A_MI", "target_B",
             "uci_block"]
    df[rcols].rename(columns={"uci_block": "uci_identical_row"}).to_csv(
        os.path.join(out, "research_data_clean_anonymized.csv"), index=False)
    dcols = ["death_id", "death_year_month", "death_weekday", "age_years", "district", "district_group",
             "cause_category", "arrival_status", "mentions_DM", "mentions_HTN", "mentions_smoker",
             "mentions_CKD_AKI", "documented_EF_percent"]
    dd[dcols].to_csv(os.path.join(out, "death_data_clean_anonymized.csv"), index=False)
    # privacy check: no MR number may appear in the outputs
    mrs = set()
    for p in (research_path, death_path):
        raw = pd.read_excel(p)
        mrs |= set(raw[mr_column(raw)].astype(str))
    for fn in ("research_data_clean_anonymized.csv", "death_data_clean_anonymized.csv"):
        txt = open(os.path.join(out, fn), encoding="utf-8").read()
        assert not any(m in txt for m in mrs if len(m) >= 5), f"MR number found in {fn}!"
    print("  - privacy check passed: no MR numbers in the CSV files")


# ============================================================================
# 6. SIMPLE PDF REPORT
# ============================================================================
def build_pdf(out, figdir, df, dd, adm, dth, ml):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                    PageBreak, KeepTogether)
    from PIL import Image as PILImage

    NAVY = colors.HexColor("#1f3b57")
    body = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=15, spaceAfter=6)
    bullet = ParagraphStyle("bl", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)
    h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY,
                        spaceBefore=6, spaceAfter=10)
    h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=colors.HexColor("#2a6f97"),
                        spaceBefore=8, spaceAfter=4)
    cap = ParagraphStyle("c", fontName="Helvetica-Oblique", fontSize=9, leading=12, spaceAfter=10,
                         textColor=colors.HexColor("#333333"))
    tstyle = ParagraphStyle("t", fontName="Helvetica", fontSize=9, leading=11)
    thead = ParagraphStyle("th", parent=tstyle, fontName="Helvetica-Bold", textColor=colors.white)
    center = ParagraphStyle("ct", fontName="Helvetica", fontSize=12, leading=18, alignment=TA_CENTER)
    ctitle = ParagraphStyle("cti", fontName="Helvetica-Bold", fontSize=21, leading=27, alignment=TA_CENTER,
                            textColor=NAVY)
    story = []
    fig_no = [0]

    def P(t, st=body):
        story.append(Paragraph(t, st))

    def BL(items):
        for it in items:
            story.append(Paragraph(it, bullet, bulletText="-"))
        story.append(Spacer(1, 4))

    def FIG(file, title, text):
        path = os.path.join(figdir, file)
        w, h = PILImage.open(path).size
        W = min(15 * cm, 15 * cm)
        H = W * h / w
        if H > 9 * cm:
            H = 9 * cm
            W = H * w / h
        fig_no[0] += 1
        story.append(KeepTogether([Paragraph(title, h2), Image(path, width=W, height=H),
                                   Paragraph(f"Figure {fig_no[0]}. {text}", cap)]))

    def TABLE(rows, header, widths):
        data = [[Paragraph(h, thead) for h in header]] + [[Paragraph(str(c), tstyle) for c in r] for r in rows]
        t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#b8c4ce")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f7")])]))
        story.append(t)
        story.append(Spacer(1, 10))

    # ---- title page ----
    story += [Spacer(1, 3 * cm),
              Paragraph("Machine Learning-Based Classification and Visualization of Cardiovascular Disease "
                        "Data from Rawalpindi Institute of Cardiology (RIC)", ctitle),
              Spacer(1, .8 * cm), Paragraph("Final-year project report - BS Bioinformatics", center),
              Spacer(1, 1.5 * cm), Paragraph("<b>Group 4</b>", center)]
    for nm in ["Afshan Shabbir", "Ahsan Habib", "Kashif Ali", "Urouje Shereen", "Waqas Ahmed"]:
        story.append(Paragraph(nm, center))
    story += [Spacer(1, 1 * cm), Paragraph("Supervisor: ______________________________", center),
              Spacer(1, 1.3 * cm), Paragraph("Quaid-i-Azam University, Islamabad, Pakistan", center),
              Spacer(1, .4 * cm), Paragraph("Data source: Rawalpindi Institute of Cardiology", center),
              Spacer(1, 1.2 * cm), Paragraph(time.strftime("%B %Y"), center), Spacer(1, 1 * cm),
              Paragraph("<i>Academic study only. Not for clinical use.</i>", center), PageBreak()]

    # ---- 1. about ----
    P("1. About this report", h1)
    P("Cardiovascular disease is a leading cause of death in Pakistan. This report presents locally collected "
      "data from the Rawalpindi Institute of Cardiology (RIC) in a simple, visual way: who the patients are, "
      "where they come from, what their diagnoses and test values look like, and how in-hospital deaths are "
      "distributed. A small machine-learning section at the end checks whether the available columns can "
      "separate MI from non-MI patients.")
    P("Two files were used: <b>Research_Data.xlsx</b> (%d admission records, %d patients) and "
      "<b>Data_of_Death.xlsx</b> (%d in-hospital death records). All patient identifiers were replaced by coded IDs; "
      "no names, MR numbers or exact dates appear in this report or in the cleaned CSV files." %
      (FACTS["research_rows"], FACTS["patients"], FACTS["death_rows"]))

    # ---- 2. cleaning ----
    P("2. Data cleaning in short", h1)
    BL([n.replace("<", "&lt;") for n in NOTES])
    if FACTS.get("uci_done"):
        P("<b>Important note on the clinical columns.</b> In %d of the first %d rows, resting blood pressure, "
          "cholesterol and ST depression are identical to the public UCI Heart Disease dataset (1988) at the same "
          "row position. These values therefore may not be real measurements of the RIC patients in those rows. "
          "Age, gender, city, diagnosis and month look like genuine RIC data. The charts of blood pressure, "
          "cholesterol and ST depression below, and the classification in Section 5, should be read with this "
          "in mind. We recommend checking these columns against the original RIC patient files." %
          (FACTS["uci_match"], FACTS["uci_n"]))

    # ---- 3. admission graphs ----
    story.append(PageBreak())
    P("3. Admission data (Research_Data)", h1)
    for title, f, text in adm:
        FIG(f, title, text)

    # ---- 4. death graphs ----
    story.append(PageBreak())
    P("4. In-hospital death data (Data_of_Death)", h1)
    P("The death file holds %d deaths from %s to %s." % (len(dd), *FACTS["death_period"]))
    for title, f, text in dth:
        FIG(f, title, text)

    # ---- 5. ML ----
    if ml is not None:
        rows, f, vals = ml
        story.append(PageBreak())
        P("5. Simple classification: MI vs non-MI", h1)
        n_mi, n_non = int((df.target_A_MI == 1).sum()), int((df.target_A_MI == 0).sum())
        P("<b>Goal.</b> Predict whether a record is MI (%d records) or non-MI (%d records: diabetes, "
          "hyperlipidemia, arrhythmia/ECG finding, other) from age, gender, city, chest-pain type, resting BP, "
          "cholesterol, ST depression and ST slope." % (n_mi, n_non))
        P("<b>Method.</b> Two models were used, Logistic Regression and Random Forest, with class weights because "
          "MI records are the large majority. Results come from 5-fold cross-validation in which all rows of the "
          "same patient stay together (so a patient is never in both training and test data). A baseline that "
          "always guesses MI is shown for comparison.")
        TABLE(rows, ["Model", "Accuracy", "Balanced accuracy", "ROC-AUC"], [6, 3.4, 3.8, 3.4])
        FIG(f, "Model comparison", "Average scores over the 5 test folds.")
        base_acc = vals["Always guess MI (baseline)"]["acc"][0]
        best = max([k for k in vals if "baseline" not in k], key=lambda k: vals[k]["bal"][0])
        P("<b>What it shows.</b> The baseline looks accurate (%.0f%%) only because most records are MI; it finds no "
          "non-MI patient and its balanced accuracy is 0.50. The best model (%s) reaches a balanced accuracy of "
          "%.2f and ROC-AUC of %.2f, so it is somewhat better than guessing but far from reliable. Because of the "
          "data-origin note in Section 2 and the small number of non-MI records, this result demonstrates the method; "
          "it is not evidence about how well clinical features predict MI in RIC patients." %
          (base_acc * 100, best, vals[best]["bal"][0], vals[best]["auc"][0]))

    # ---- 6. summary ----
    P("6. Summary and limitations", h1)
    BL(["Most admission records are men in their fifties and sixties; MI is the largest diagnosis group.",
        "Deaths are dominated by MI/ACS and heart failure; about %.0f%% of deaths were dead on arrival or arrived "
        "in cardiac arrest." % FACTS.get("doa_arr_pct", 0),
        "Limitations: the admission file has no ejection fraction, troponin, ECG or angiography, so the proposed "
        "targets (CAD, MI type, heart-failure severity, risk level) could not be built; most records are from "
        "a single month; the diagnosis is free text; the clinical columns may not be genuine RIC measurements.",
        "Next step: collect the missing clinical variables directly from RIC patient files and re-run this script."])

    def footer(c, d):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#666666"))
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.restoreState()

    pdf = os.path.join(out, "RIC_CVD_Report_Group4.pdf")
    SimpleDocTemplate(pdf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title="CVD Data from RIC - Group 4", author="Group 4, QAU"
                      ).build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
    return pdf


# ============================================================================
# MAIN
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", default="Research_Data.xlsx")
    ap.add_argument("--death", default="Data_of_Death.xlsx")
    ap.add_argument("--uci", default=None, help="public heart_disease_uci.csv (optional)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-ml", action="store_true", help="skip the classification section")
    a = ap.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    np.random.seed(SEED)

    print("[1] Loading and cleaning")
    df = load_and_clean_research(a.research)
    df = data_origin_check(df, a.uci, a.out)
    dd = load_and_clean_death(a.death)
    print("[2] Saving cleaned anonymized CSVs")
    save_csvs(df, dd, a.out, a.research, a.death)
    print("[3] Drawing graphs")
    adm = admission_graphs(df, figdir)
    dth = death_graphs(dd, figdir)
    ml = None
    if not a.no_ml:
        print("[4] Classification")
        ml = simple_classification(df, figdir)
    print("[5] Building PDF report")
    pdf = build_pdf(a.out, figdir, df, dd, adm, dth, ml)
    print("Done:", os.path.abspath(pdf))


if __name__ == "__main__":
    main()