# -*- coding: utf-8 -*-
"""Step 1. Clean the DURUM workbook into one analysis table.

Each record becomes an INTERVAL label [y_lo, y_hi] on the particles/L scale:
  - point value          -> y_lo = y_hi = value
  - range-reported value -> y_lo, y_hi = reported bounds
  - below detection / 0  -> left-censored: (0, LOD], LOD = one-particle resolution
No target value is imputed. Raw file is never modified.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Urban_Runoff_MP_Database (2018-2024).xlsx"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_excel(RAW)
df.columns = [c.strip() for c in df.columns]


def clean_txt(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def nums(s):
    """All numbers in a string (handles '1,750,000' and '2. 5')."""
    s = clean_txt(s).replace("−", "-")
    s = re.sub(r"(?<=\d),\s?(?=\d{3}\b)", "", s)
    return [float(v) for v in re.findall(r"\d+\.?\d*", s)]


d = pd.DataFrame({"ID": df["ID"]})
d["study"] = df["Author (s) and Publication Year"].map(clean_txt)
d["doi"] = df["DOI"].map(clean_txt)
d["location"] = df["Location"].map(clean_txt).replace(
    {"San Francisco Bay Area, California": "San Francisco Bay, California",
     "Suzhou Creek, Shanghai City": "Suzhou Creek",
     "Kongju National University, Cheonan City": "Cheonan City",
     "Cheonan-daero National Highway, Cheonan City": "Cheonan City"})
d["region"] = df["Region"].map(clean_txt)
country_map = {
    "California": "USA", "New Jersey": "USA", "Ontario": "Canada", "Alberta": "Canada",
    "Queensland": "Australia", "Shanghai City": "China", "Wuhan": "China",
    "Victoria Harbor": "Hong Kong SAR", "Sundsvall": "Sweden", "Gothenburg": "Sweden",
    "Bushehr": "Iran", "Gumi": "South Korea", "Daejeon": "South Korea",
    "Cheonan City": "South Korea", "Tijuana": "Mexico", "Aarhus": "Denmark",
    "Silkeborg": "Denmark", "Viborg": "Denmark", "Vanice": "Italy", "Paris": "France",
    "Pathum Thani province": "Thailand", "Tokyo": "Japan", "Berlin-Halensee": "Germany"}
d["country"] = d["region"].map(country_map)
continent = {"USA": "North America", "Canada": "North America", "Mexico": "North America",
             "Australia": "Oceania", "China": "Asia", "Hong Kong SAR": "Asia", "Iran": "Asia",
             "South Korea": "Asia", "Thailand": "Asia", "Japan": "Asia", "Sweden": "Europe",
             "Denmark": "Europe", "Italy": "Europe", "France": "Europe", "Germany": "Europe"}
d["continent"] = d["country"].map(continent)
d["site"] = df["Sampling location"].map(clean_txt)
d["land_use"] = df["Land Use Tags"].map(clean_txt)
d["sampling"] = df["Sampling method (standardized)"].map(clean_txt)
d["quant"] = df["Quantification method (standardized)"].map(clean_txt)
d["lat"] = df["Decimal Latitude"]
d["lon"] = df["Decimal Longitude"]
d["x1_um"] = df["x1M_um"].astype(float)
d["x2_um"] = df["x2M_um"].astype(float)
d["cf_durum"] = df["CF_1_5000µm"]
d["conc_durum_1_5000"] = df["Conc_1_5000µm (particles/L)"]
d["conc_std"] = df["Standardized Concentration (particles/L)"]
d["vol_L"] = df["Sample volume (L)"]
d["dom_size_um"] = df["Numeric Size (µm)"]

# ---------------- hydrometeorology (event scale; often study-level averages) -------------
def parse_rain(s):
    s0 = clean_txt(s)
    if "Not reported" in s0:
        return np.nan
    v = nums(s0)
    if not v:
        return np.nan
    m = float(np.mean(v))
    return m * 10 if "cm" in s0 else m


def parse_add(s):
    s0 = clean_txt(s)
    if "Not reported" in s0:
        return np.nan
    v = nums(s0)
    return float(np.mean(v)) if v else np.nan


def parse_area_km2(s):
    s0 = clean_txt(s)
    if s0 in ("nan", "Not reported"):
        return np.nan
    s1 = re.sub(r"(?<=\d),\s?(?=\d)", "", s0)          # 53, 607 -> 53607
    s1 = re.sub(r"(m|km)\s?[2²]", r"\1", s1)             # drop the exponent digit
    v = re.findall(r"\d+\.?\d*", s1)
    if not v:
        return np.nan
    x = float(v[0])
    return x if "km" in s0 else x / 1e6


d["rain_mm"] = df["Total rainfall"].map(parse_rain)
d["add_days"] = df["Antecedent dry days"].map(parse_add)
d["area_km2"] = df["Area"].map(parse_area_km2)
yr = df["Date"].astype(str).str.extract(r"((?:19|20)\d{2})")[0].astype(float)
pub = d["study"].str.extract(r"((?:19|20)\d{2})")[0].astype(float)
d["pub_year"] = pub
d["sample_year"] = np.where(yr.notna() & (yr <= pub), yr, np.nan)   # drop impossible dates (e.g. 2026)

# ---------------- QA/QC descriptors -------------------------------------------------------
ctrl = df["Controls"].map(clean_txt).str.lower()
d["qc_field_blank"] = ctrl.str.contains("field|travel|bottle").astype(int)
d["qc_lab_blank"] = ctrl.str.contains("lab|procedural").astype(int)
d["qc_recovery"] = ctrl.str.contains("recovery|spike").astype(int)
d["qc_reported"] = (~ctrl.str.contains("not reported")).astype(int)

# ---------------- co-measured particle descriptors (NOT pre-measurement predictors) ------
shp = df["Dominant shape"].map(clean_txt).str.lower()


def shape_cls(s):
    if s.startswith("not"):
        return "Not reported"
    if "tire" in s or "rubber" in s or "epdm" in s:
        return "Tyre/rubber"
    fib, frag = "fiber" in s, "fragment" in s
    if fib and not frag and "granule" not in s and "film" not in s:
        return "Fibre"
    if frag and not fib and "film" not in s:
        return "Fragment"
    return "Mixed/other"


d["shape"] = shp.map(shape_cls)
pol = df["Dominant polymer (s)"].map(clean_txt).str.lower()


def poly_cls(s):
    if s.startswith("not"):
        return "Not reported"
    if "rubber" in s or "sbr" in s or "bitum" in s or "epdm" in s or "tire" in s:
        return "Rubber/bitumen"
    pe = "polyethylene" in s.replace("polyethylene tere", "").replace("polyethylence tere", "") or "(pe)" in s
    pp = "polypropylene" in s or "pp-pe" in s
    if pe or pp:
        return "PE/PP"
    if "tere" in s or "polyester" in s or "(pes" in s:
        return "PET/PES"
    return "Other"


d["polymer"] = pol.map(poly_cls)

# ---------------- interval-valued target --------------------------------------------------
raw = df["MP concentration"].map(clean_txt)
unit = df["Unit.1"].map(clean_txt)
to_L = np.where(unit.str.contains("m3|m³"), 1e-3, 1.0)
y = d["conc_std"].astype(float).to_numpy()
y_lo, y_hi, label = y.copy(), y.copy(), np.array(["point"] * len(d), dtype=object)
sd = np.full(len(d), np.nan)

for i, s in enumerate(raw):
    if unit[i] == "mg/g":                       # mass per mass: not a number concentration
        label[i] = "excluded_unit"; y_lo[i] = y_hi[i] = np.nan
        continue
    if "±" in s:
        v = nums(s.split("(")[0])
        if len(v) >= 2:
            sd[i] = v[1] * to_L[i]
    is_range = bool(re.search(r"\d\s?(–|-|to)\s?~?\d", s)) and "±" not in s
    if is_range:
        v = nums(s)
        lo, hi = min(v[0], v[1]) * to_L[i], max(v[0], v[1]) * to_L[i]
        y_lo[i], y_hi[i], label[i] = lo, hi, "interval"

# left-censoring: one-particle resolution = concentration equivalent of a single counted particle
meas = pd.to_numeric(df["Measured MPs"], errors="coerce")
per_particle = (d["conc_std"] / meas).where((meas > 0) & (d["conc_std"] > 0))
lod_study = per_particle.groupby(d["study"]).transform("median")
lod = np.where(d["vol_L"].notna(), 1.0 / d["vol_L"], np.nan)
lod = np.where(np.isnan(lod), lod_study, lod)
zero = (y == 0)
for i in np.where(zero)[0]:
    y_lo[i], y_hi[i], label[i] = 0.0, float(lod[i]), "left_censored"

d["y_lo"], d["y_hi"], d["label_type"], d["y_sd_reported"] = y_lo, y_hi, label, sd
d["lod_one_particle"] = lod
# point summary used ONLY by conventional regressors (geometric midpoint; LOD/sqrt(2) for censored)
mid = np.sqrt(np.clip(y_lo, 1e-12, None) * y_hi)
mid = np.where(label == "left_censored", y_hi / np.sqrt(2), mid)
mid = np.where(label == "point", y, mid)
d["y_point"] = mid
d["log10_y"] = np.log10(d["y_point"])

# pseudo-replicates: one study-level value copied onto several rows
dup = d.groupby(["study", "conc_std"])["ID"].transform("size")
d["n_identical_in_study"] = dup
d["w_row"] = 1.0 / dup                          # each distinct measurement gets unit weight

d = d[d["label_type"] != "excluded_unit"].reset_index(drop=True)

# ---------------- audit flags (nothing is deleted; `in_main` selects the main analysis set) ----------
# Zhu et al. 2021 re-reports the 12 San Francisco Bay stormwater samples of Werbowski et al. 2021
# (11 of 12 values agree within 1-9%); the twelfth (17084 vs 18.0 particles/L) is ~949x larger,
# consistent with a decimal/thousands slip (17.084). Inferred from internal consistency only:
# confirm against the source paper before stating it as an error in a manuscript.
d["audit_flag"] = ""
zhu = d["study"].str.startswith("Zhu et al")
d.loc[zhu, "audit_flag"] = "duplicate_of_Werbowski2021"
d.loc[zhu & (d["conc_std"] > 1000), "audit_flag"] = "duplicate_of_Werbowski2021;suspected_x1000"
d.loc[d["study"].str.startswith(("Hajiouni", "Bailey")), "audit_flag"] = "one_study_value_copied_to_all_rows"
d["in_main"] = ~zhu
d["study_id"] = pd.factorize(d["study"])[0]
d.to_csv(OUT / "durum_clean.csv", index=False, encoding="utf-8-sig")

print(d["audit_flag"].replace("", "none").value_counts().to_string())
print("main set: %d rows, %d studies" % (d["in_main"].sum(), d.loc[d["in_main"], "study"].nunique()))
print("rows kept:", len(d), "| studies:", d["study"].nunique(), "| locations:", d["location"].nunique(),
      "| countries:", d["country"].nunique())
print(d["label_type"].value_counts().to_string())
print("effective distinct measurements (sum of weights): %.1f" % d["w_row"].sum())
print("missing fraction:\n", d[["vol_L", "rain_mm", "add_days", "area_km2", "sample_year", "lat"]].isna().mean().round(3).to_string())
print(d[["rain_mm", "add_days", "area_km2", "vol_L", "y_point"]].describe().T.round(3).to_string())
print(d.loc[d.label_type != "point", ["study", "site", "y_lo", "y_hi", "label_type", "y_point"]].to_string())
