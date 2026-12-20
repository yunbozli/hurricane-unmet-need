"""
Build the county-level table for the unmet-need project (one row per hurricane x county).

For every hurricane storm-state 2012-2022 that has BOTH a FEMA survivor program and a Hazus Loss
Library run, this script:
  1. downloads the Hazus run's tract-level Results.csv and sums it by county (first 5 digits of the tract code);
  2. downloads FEMA Housing Assistance Program data (owners and renters, by zip code) for the storm's
     disasters and sums it by county;
  3. matches the two by county FIPS code (FEMA county names are turned into FIPS codes with the
     disaster's own declaration list).

Target (fixed before any model is run):
  owner_unmet_need = FEMA-inspected owner home damage (totalDamage) - FEMA repair/replace aid (repairReplaceAmount),
  the same definition as the state-level file. Owners only: FEMA records damage dollars for owners, not renters.

Usage (needs internet access to fema.gov and hazards.fema.gov):
    pip install pandas requests
    cd data
    python3 build_unmet_county.py
Saves progress as it goes; if it stops, run it again and it continues.
Writes data/unmet_county/  (raw caches, county_table.csv, build_log.txt with SHA-256 of every output)
Then send back:  unmet_county/county_table.csv  and  unmet_county/build_log.txt
"""
import hashlib, io, json, os, sys, time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "unmet_county")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
FEMA = "https://www.fema.gov/api/open"
HLL = "https://hazards.fema.gov/hazus-loss-library/api"
S = requests.Session()
S.headers["User-Agent"] = "MBHS-T-unmet-need-project/1.0 (student science project)"
HZ_COLS = ["EconLoss", "Affected", "Minor", "Major", "Destroyed", "ShelterNeeds", "DisplacedHouseholds",
           "DebrisTotal", "Population", "Households"]
LOG = []


def log(msg):
    print(msg); LOG.append(msg)


def get(url, params=None, tries=6):
    for attempt in range(tries):
        try:
            r = S.get(url, params=params, timeout=300)
            r.raise_for_status()
            time.sleep(0.3)
            return r
        except Exception as e:
            if attempt == tries - 1:
                raise
            wait = min(10 * (attempt + 1), 60)
            print(f"   server busy ({str(e)[:50]}), waiting {wait}s")
            time.sleep(wait)


def openfema(entity, version, flt, select=None):
    rows, skip = [], 0
    while True:
        p = {"$filter": flt, "$top": 10000, "$skip": skip}
        if select:
            p["$select"] = select
        j = get(f"{FEMA}/{version}/{entity}", p).json()
        key = [k for k in j if k != "metadata"][0]
        rows += j[key]
        if len(j[key]) < 10000:
            return pd.DataFrame(rows)
        skip += 10000


def cached(name, fn):
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        df = fn()
        if df.empty:
            open(path, "w").close()          # empty marker: nothing at FEMA for this query
        else:
            df.to_csv(path, index=False)
    if os.path.getsize(path) == 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str)


def num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0)


# ------------------------------------------------------------------ which storm-states
m = pd.read_csv(os.path.join(HERE, "master_storm_state.csv"))
hz = pd.read_csv(os.path.join(HERE, "hazus_storm_state.csv"), dtype={"state_fips": str})
m["storm"] = m.storm.str.upper(); hz["storm"] = hz.storm.str.upper()
hz["state_fips"] = hz.state_fips.str.zfill(2)
ss = m[m.ia_program == 1].merge(hz[["storm", "year", "state", "state_fips", "analysis_id", "run"]],
                                on=["storm", "year", "state"], how="inner")
log(f"Storm-states with a FEMA survivor program and a Hazus run: {len(ss)} "
    f"({ss.storm.str.cat(ss.year.astype(str), '-').nunique()} hurricanes)")

# ------------------------------------------------------------------ 1. Hazus tract -> county
need = set(ss.analysis_id.astype(int))
hz_path = os.path.join(RAW, "hazus_county.csv")
if os.path.exists(hz_path):
    hzc = pd.read_csv(hz_path, dtype={"county_fips": str})
else:
    res = get(f"{HLL}/results").json()
    hur = [r for r in res if "hurricane" in (r.get("hazard") or []) and "historic" in (r.get("analysisType") or [])
           and str(r.get("date")).isdigit() and 2012 <= int(r["date"]) <= 2022]
    parts, seen = [], set()
    for r in hur:
        for a in get(f"{HLL}/results/{r['id']}/analyses").json():
            aid = a.get("pk", a.get("id"))
            for d in get(f"{HLL}/analyses/{aid}/downloads").json():
                if d.get("name") != "Results.csv":
                    continue
                folder = d["file"].split("/")[2]
                fid = int(folder.replace("analysis_", ""))
                if fid not in need or fid in seen:
                    continue
                seen.add(fid)
                print(f"Hazus analysis {fid}")
                t = pd.read_csv(io.StringIO(get(f"{HLL}/{d['file']}").text), dtype={"tract": str})
                t["county_fips"] = t.tract.str.zfill(11).str[:5]
                agg = t.groupby("county_fips")[[c for c in HZ_COLS if c in t.columns]].sum().reset_index()
                agg["tracts"] = t.groupby("county_fips").size().values
                agg["analysis_id"] = fid
                parts.append(agg)
    hzc = pd.concat(parts, ignore_index=True)
    hzc.to_csv(hz_path, index=False)
    missing = need - seen
    log(f"Hazus: {len(seen)} of {len(need)} needed analyses downloaded" + (f"; missing {sorted(missing)}" if missing else ""))
hzc["county_fips"] = hzc.county_fips.str.zfill(5)

# ------------------------------------------------------------------ 2. FEMA housing assistance by county
rows = []
for _, s in ss.iterrows():
    for d in [int(x) for x in str(s.disaster_numbers).split(";") if x.strip()]:
        own = cached(f"owners_{d}.csv", lambda: openfema("HousingAssistanceOwners", "v2", f"disasterNumber eq {d}"))
        if own.empty:
            continue                       # emergency declarations have no housing program
        ren = cached(f"renters_{d}.csv", lambda: openfema("HousingAssistanceRenters", "v2", f"disasterNumber eq {d}"))
        dec = cached(f"declarations_{d}.csv", lambda: openfema(
            "DisasterDeclarationsSummaries", "v2", f"disasterNumber eq {d}",
            "disasterNumber,fipsStateCode,fipsCountyCode,designatedArea"))
        print(f"{s.storm} {s.year} {s.state}: disaster {d}, {len(own)} owner rows")
        dec["county_fips"] = dec.fipsStateCode.str.zfill(2) + dec.fipsCountyCode.str.zfill(3)
        name2fips = {str(a).strip().lower(): f for a, f in zip(dec.designatedArea, dec.county_fips)}
        ccol = next((c for c in ["county", "countyName", "designatedArea"] if c in own.columns), None)
        if ccol is None:
            sys.exit(f"Could not find a county column in HousingAssistanceOwners; columns are: {list(own.columns)}")
        for kind, df in [("owner", own), ("renter", ren)]:
            if df.empty:
                continue
            df = df.copy()
            df["county_fips"] = df[ccol].astype(str).str.strip().str.lower().map(name2fips)
            unmatched = df[df.county_fips.isna()][ccol].unique()
            if len(unmatched):
                log(f"   {kind} {d}: {len(unmatched)} county names not in the declaration list "
                    f"({', '.join(map(str, unmatched[:5]))}{'...' if len(unmatched) > 5 else ''}); "
                    f"{int(num(df[df.county_fips.isna()].get('validRegistrations', pd.Series(dtype=str))).sum())} registrations dropped")
            df = df[df.county_fips.notna()]
            cols = {"owner": ["validRegistrations", "totalInspected", "totalDamage", "repairReplaceAmount",
                              "totalApprovedIhpAmount", "femaInspectedDamageGreaterThan30000"],
                    "renter": ["validRegistrations", "totalInspected", "totalWithMajorDamage",
                               "totalWithSubstantialDamage", "totalApprovedIhpAmount"]}[kind]
            g = pd.DataFrame({c: num(df[c]) if c in df.columns else 0 for c in cols})
            g["county_fips"] = df.county_fips.values
            g = g.groupby("county_fips").sum().add_prefix(kind + "_").reset_index()
            g["storm"], g["year"], g["state"], g["disaster_number"] = s.storm, s.year, s.state, d
            rows.append(g)
fe = pd.concat(rows, ignore_index=True)
fe = fe.groupby(["storm", "year", "state", "county_fips"]).sum(numeric_only=True).reset_index().drop(columns="disaster_number")

# ------------------------------------------------------------------ 3. match and save
tab = fe.merge(ss[["storm", "year", "state", "state_fips", "analysis_id", "run", "near_land_max_wind_kt"]],
               on=["storm", "year", "state"], how="left")
tab = tab.merge(hzc.rename(columns={c: "hazus_" + c for c in HZ_COLS + ["tracts"]}),
                on=["analysis_id", "county_fips"], how="left")
no_hz = tab.hazus_EconLoss.isna()
log(f"FEMA counties: {len(tab)}; with no Hazus result (outside the Hazus study area): {int(no_hz.sum())} "
    f"(holding {int(tab[no_hz].owner_validRegistrations.sum()):,} owner registrations); these are kept but marked")
tab["in_hazus_area"] = (~no_hz).astype(int)
tab["owner_unmet_need"] = (tab.owner_totalDamage - tab.owner_repairReplaceAmount).clip(lower=0)
tab = tab.sort_values(["year", "storm", "state", "county_fips"])
path = os.path.join(OUT, "county_table.csv")
tab.to_csv(path, index=False)
use = tab[tab.in_hazus_area == 1]
log(f"Usable rows (FEMA + Hazus): {len(use)} counties, {use.groupby(['storm', 'year']).ngroups} hurricanes, "
    f"{use.groupby(['storm', 'year', 'state']).ngroups} storm-states")
log(f"Owner unmet need in usable rows: ${use.owner_unmet_need.sum():,.0f}; counties with $0: {int((use.owner_unmet_need == 0).sum())}")
log(f"county_table.csv SHA-256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
open(os.path.join(OUT, "build_log.txt"), "w").write("\n".join(LOG) + "\n")
print("\nDone. Send back unmet_county/county_table.csv and unmet_county/build_log.txt")
