"""
Test 3 inputs for the unmet-need project, by hurricane x county:
  (1) FEMA NFIP flood-insurance claims and (2) CDC/ATSDR Social Vulnerability Index (SVI).

Rules fixed BEFORE any model result with these inputs is seen:
  Source:      OpenFEMA FimaNfipClaims (v2), National Flood Insurance Program redacted claims.
  Storm match: a claim counts for a hurricane if its state and county are in that hurricane's rows of
               unmet_county/county_table.csv AND its dateOfLoss is inside the hurricane's IBTrACS active period
               +/- 3 days (the same window as the NOAA inputs and the audited NOAA harm check).
  Inputs made: nfip_claims (number of claims) and nfip_paid (building + contents payments, $).
  A county with no matching claim gets 0.
  SVI:         the CDC/ATSDR SVI county file of the edition nearest the storm year (2014, 2016, 2018, 2020, 2022;
               a tie goes to the earlier edition). Inputs: svi_overall (RPL_THEMES), svi_socioeconomic (RPL_THEME1),
               svi_pct_65plus (EP_AGE65), svi_pct_mobile_homes (EP_MOBILE). -999 means missing. The US county files
               do not cover Puerto Rico or the Virgin Islands, so those counties are left missing (not 0).

Usage (needs internet access to fema.gov):
    pip install pandas requests
    cd data
    python3 build_nfip_county.py
Saves progress as it goes; if it stops, run it again and it continues.
Writes unmet_county/nfip_county.csv and unmet_county/svi_county.csv, and unmet_county/test3_inputs_log.txt.
Send back: unmet_county/nfip_county.csv, unmet_county/svi_county.csv and unmet_county/test3_inputs_log.txt
"""
import hashlib, os, time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "unmet_county")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
URLS = ["https://www.fema.gov/api/open/v3/FimaNfipClaims", "https://www.fema.gov/api/open/v2/FimaNfipClaims"]
URL = URLS[0]
S = requests.Session()
S.headers["User-Agent"] = "MBHS-T-unmet-need-project/1.0 (student science project)"
PAD = pd.Timedelta(days=3)
NEED = ["state", "countyCode", "dateOfLoss", "amountPaidOnBuildingClaim", "amountPaidOnContentsClaim"]
LOG = []


def log(m):
    print(m); LOG.append(m)


def get(params, tries=6):
    for a in range(tries):
        try:
            r = S.get(URL, params=params, timeout=300); r.raise_for_status(); time.sleep(0.3); return r.json()
        except Exception as e:
            if a == tries - 1 or "404" in str(e):
                raise
            w = min(10 * (a + 1), 60); print(f"   FEMA server busy ({str(e)[:50]}), waiting {w}s"); time.sleep(w)


# NFIP is an optional after-the-fact check (not a Test 3 input): if it fails, skip it and go on to SVI.
def run_nfip():
    global URL
    first = None
    for u in URLS:
        URL = u
        try:
            first = get({"$top": 1})["FimaNfipClaims"][0]; break
        except Exception as e:
            print(f"   {u}: {str(e)[:80]}")
    if first is None:
        log("NFIP: could not reach FimaNfipClaims (v3 or v2); skipped. Test 3 does not need it.")
        return
    log(f"NFIP: using {URL}")
    missing = [f for f in NEED if f not in first]
    if missing:
        log(f"NFIP: no field(s) {missing}; its fields are {sorted(first)}; skipped. Send this line to Claude.")
        return
    nfip_body()

def nfip_body():
    parts = []
    for (s, y, st), g in keys.groupby(["storm", "year", "state"]):
        path = os.path.join(RAW, f"nfip_{s}_{y}_{st}.csv")
        a, b = W[(s, y)][0] - PAD, W[(s, y)][1] + PAD
        if not os.path.exists(path):
            flt = (f"state eq '{st}' and dateOfLoss ge '{a:%Y-%m-%d}T00:00:00.000Z' "
                   f"and dateOfLoss le '{b:%Y-%m-%d}T23:59:59.999Z'")
            rows, skip = [], 0
            while True:
                j = get({"$filter": flt, "$select": ",".join(NEED), "$top": 10000, "$skip": skip})["FimaNfipClaims"]
                rows += j
                if len(j) < 10000:
                    break
                skip += 10000
            pd.DataFrame(rows, columns=NEED).to_csv(path + ".part", index=False)
            os.replace(path + ".part", path)
        c = pd.read_csv(path, dtype={"countyCode": str})
        print(f"{s} {y} {st}: {len(c):,} claims in the storm window")
        c["county_fips"] = c.countyCode.str.zfill(5)
        c["paid"] = pd.to_numeric(c.amountPaidOnBuildingClaim, errors="coerce").fillna(0) + \
                    pd.to_numeric(c.amountPaidOnContentsClaim, errors="coerce").fillna(0)
        agg = c.groupby("county_fips").agg(nfip_claims=("paid", "size"), nfip_paid=("paid", "sum")).reset_index()
        outside = agg[~agg.county_fips.isin(g.county_fips)]
        if len(outside):
            log(f"   {s} {y} {st}: {int(outside.nfip_claims.sum()):,} claims in {len(outside)} counties not in the FEMA table (not used)")
        agg["storm"], agg["year"], agg["state"] = s, y, st
        parts.append(agg)

    nf = pd.concat(parts, ignore_index=True)
    out = keys.merge(nf, on=["storm", "year", "state", "county_fips"], how="left")
    out[["nfip_claims", "nfip_paid"]] = out[["nfip_claims", "nfip_paid"]].fillna(0)
    path = os.path.join(OUT, "nfip_county.csv")
    out.to_csv(path, index=False)
    log(f"NFIP: {int(out.nfip_claims.sum()):,} claims, ${out.nfip_paid.sum():,.0f} paid, in {int((out.nfip_claims > 0).sum())} of {len(out)} counties")
    log("Per hurricane, NFIP paid: " + ", ".join(f"{s} {y}: ${g.nfip_paid.sum()/1e6:,.0f}M"
                                                 for (s, y), g in out.groupby(["storm", "year"])))
    log(f"nfip_county.csv SHA-256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")


tab = pd.read_csv(os.path.join(OUT, "county_table.csv"), dtype={"county_fips": str})
tab["county_fips"] = tab.county_fips.str.zfill(5)
keys = tab[["storm", "year", "state", "county_fips"]].drop_duplicates()
win = pd.read_csv(os.path.join(HERE, "raw", "ibtracs_storm_windows.csv"))
win["storm"] = win.storm.str.upper()
W = {(r.storm, int(r.year)): (pd.Timestamp(r.first_iso_time).normalize(), pd.Timestamp(r.last_iso_time).normalize())
     for r in win.itertuples()}

run_nfip()

# ------------------------------------------------------------------ CDC/ATSDR SVI
# CDC retired svi.cdc.gov; the ATSDR download page now serves files from svi2.cdc.gov (checked Dec 2026).
NEW = "https://svi2.cdc.gov/webapi/Documents/download?year={y}&type=csv&category=states_counties&name=SVI_{y}_US_COUNTY"
SVI_URLS = {
    2014: [NEW.format(y=2014), "https://svi.cdc.gov/Documents/Data/2014_SVI_Data/CSV/SVI2014_US_CNTY.csv"],
    2016: [NEW.format(y=2016), "https://svi.cdc.gov/Documents/Data/2016_SVI_Data/CSV/SVI2016_US_CNTY.csv"],
    2018: [NEW.format(y=2018), "https://svi.cdc.gov/Documents/Data/2018_SVI_Data/CSV/SVI2018_US_COUNTY.csv"],
    2020: [NEW.format(y=2020), "https://svi.cdc.gov/Documents/Data/2020_SVI_Data/CSV/SVI2020_US_COUNTY.csv"],
    2022: [NEW.format(y=2022), "https://svi.cdc.gov/Documents/Data/2022/csv/states_counties/SVI_2022_US_county.csv"],
}
COLS = {"RPL_THEMES": "svi_overall", "RPL_THEME1": "svi_socioeconomic", "EP_AGE65": "svi_pct_65plus", "EP_MOBILE": "svi_pct_mobile_homes"}
def edition(y):
    return min(SVI_URLS, key=lambda e: (abs(e - y), e))
svi_parts = []
for ed in sorted({edition(int(y)) for y in keys.year.unique()}):
    path = os.path.join(RAW, f"svi_{ed}_county.csv")
    if not os.path.exists(path):
        for u in SVI_URLS[ed]:
            try:
                r = S.get(u, timeout=300)
                if r.status_code == 200 and r.content[:200].upper().count(b"FIPS"):
                    open(path, "wb").write(r.content); break
            except Exception as e:
                print(f"   {u}: {e}")
    if not os.path.exists(path):
        raise SystemExit(f"Could not download the SVI {ed} county file. On https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html "
                         f"choose Year {ed}, Geography 'United States', Geography Type 'Counties', CSV, press Go, save the file as {path}, and run again.")
    d = pd.read_csv(path, dtype={"FIPS": str}, low_memory=False)
    miss = [c for c in COLS if c not in d.columns]
    if miss:
        raise SystemExit(f"SVI {ed} file lacks {miss}; its columns start {list(d.columns)[:30]}. Send this message to Claude.")
    d = d[["FIPS"] + list(COLS)].rename(columns=COLS)
    d["county_fips"] = d.FIPS.str.zfill(5)
    for c in COLS.values():
        d[c] = pd.to_numeric(d[c], errors="coerce").where(lambda v: v > -999)
    d["svi_edition"] = ed
    svi_parts.append(d.drop(columns="FIPS"))
    print(f"SVI {ed}: {len(d)} counties")
svi = pd.concat(svi_parts)
k2 = keys.copy(); k2["svi_edition"] = k2.year.astype(int).map(edition)
sv = k2.merge(svi, on=["county_fips", "svi_edition"], how="left")
path = os.path.join(OUT, "svi_county.csv")
sv.to_csv(path, index=False)
log(f"SVI: editions used {sorted(sv.svi_edition.unique())}; counties with no SVI value: {int(sv.svi_overall.isna().sum())} of {len(sv)} "
    f"(Puerto Rico and Virgin Islands: {int(sv.state.isin(['PR', 'VI']).sum())})")
log(f"svi_county.csv SHA-256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
open(os.path.join(OUT, "test3_inputs_log.txt"), "w").write("\n".join(LOG) + "\n")
print("\nDone. Send back unmet_county/nfip_county.csv, unmet_county/svi_county.csv and unmet_county/test3_inputs_log.txt")
