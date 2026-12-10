import re
import numpy as np
import pandas as pd


REFERENCE_YEAR = 2026

MAKES = ["toyota", "honda", "ford", "chevrolet", "chevy", "bmw", "mercedes", "nissan", "hyundai",
         "kia", "jeep", "dodge", "ram", "gmc", "subaru", "volkswagen", "vw", "lexus", "audi",
         "mazda", "volvo", "tesla", "cadillac", "buick", "chrysler", "infiniti", "acura",
         "porsche", "land rover", "mini", "mitsubishi", "lincoln", "genesis", "suzuki",
         "pontiac", "saturn", "scion", "fiat", "jaguar", "mercury", "isuzu"]
ALIAS = {"chevy": "chevrolet", "vw": "volkswagen"}
LUXURY_MAKES = {"bmw", "mercedes", "lexus", "audi", "porsche", "tesla", "cadillac", "infiniti",
                "acura", "land rover", "jaguar", "genesis", "lincoln", "volvo"}
KEYWORDS = ["4x4", "v8", "diesel", "turbo", "limited", "awd", "hybrid", "sport", "xdrive"]
TYPE_WORDS = {"suv": "SUV", "truck": "truck", "pickup": "pickup", "sedan": "sedan", "coupe": "coupe",
              "convertible": "convertible", "van": "van", "hatchback": "hatchback",
              "minivan": "minivan", "wagon": "wagon"}

NON_CAR_PATTERN = (r"excavator|\bbike\b|trailer|tractor|forklift|motorcycle|scooter|golf cart|\bbus\b|"
                   r"limousine|\bhino\b|flatbed|stakebed|freightliner|daycab|dump|camper|street rod")

INPUT_COLUMNS = ["title", "odometer", "image_count", "condition", "cylinders",
                 "drive", "fuel", "transmission", "type", "title_status"]


def clean_title(title):
    return str(title).lower().encode("ascii", "ignore").decode("ascii")


def extract_age(tc):
    m = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", tc)
    if m:
        year = int(m.group(1))
    else:
        m = re.match(r"^\W*(\d{2})\s", tc)
        if not m:
            return np.nan
        yy = int(m.group(1))
        year = 2000 + yy if yy <= 26 else 1900 + yy
    return REFERENCE_YEAR - year if 1950 <= year <= REFERENCE_YEAR else np.nan


def miles_from_title(tc):
    m = re.search(r"(\d{1,3}(?:,\d{3})+|\d{2,3})\s*(k)?\s*\.?\s*(?:miles?|mi\b)", tc)
    if not m:
        return np.nan
    v = float(m.group(1).replace(",", ""))
    return v * 1000 if (m.group(2) and v < 1000) else v


def get_make_model(tc):
    for m in MAKES:
        r = re.search(r"\b" + m + r"\b[\s\-]*([a-z0-9\-]+)?", tc)
        if r:
            make = ALIAS.get(m, m)
            nxt = re.sub(r"[^a-z0-9]", "", r.group(1) or "")
            return make, (make + " " + nxt) if nxt else make
    return "unknown", "unknown"


def fill_type(type_value, tc):
    if pd.notna(type_value):
        return type_value
    for word, label in TYPE_WORDS.items():
        if re.search(r"\b" + word + r"\b", tc):
            return label
    return np.nan


def is_non_car(df):
    tc = df["title"].map(clean_title)
    return tc.str.contains(NON_CAR_PATTERN, regex=True)


def build_features(df):
    out = df.copy()
    for col in INPUT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out["title"] = out["title"].astype(str)
    out["tc"] = out["title"].map(clean_title)

    out["age"] = out["tc"].map(extract_age)
    out["age2"] = out["age"] ** 2

    odo = pd.to_numeric(out["odometer"], errors="coerce")
    odo = odo.where(odo.between(1000, 500000))
    title_miles = out["tc"].map(miles_from_title)
    odo = odo.fillna(title_miles.where(title_miles.between(1000, 500000)))
    out["odo"] = odo
    out["log_odo"] = np.log1p(odo)
    out["has_odo"] = odo.notna().astype(int)
    out["image_count"] = pd.to_numeric(out["image_count"], errors="coerce")

    mm = out["tc"].map(get_make_model)
    out["make"] = mm.str[0]
    out["model_tok"] = mm.str[1]
    out["lux"] = out["make"].isin(LUXURY_MAKES).astype(int)
    out["type2"] = [fill_type(t, tc) for t, tc in zip(out["type"], out["tc"])]
    out["title_len"] = out["title"].str.len()
    for kw in KEYWORDS:
        out["kw_" + kw] = out["tc"].str.contains(kw, regex=False).astype(int)
    return out