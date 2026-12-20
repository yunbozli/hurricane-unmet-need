"""
Flood inputs for the unmet-need project (Test 2): NOAA Storm Events flooding, by hurricane x county.

Rules fixed BEFORE any model result with these inputs is seen:
  Event types:  flood  = Flood, Flash Flood, Heavy Rain           (recorded by county)
                surge  = Storm Surge/Tide, Coastal Flood            (recorded by NWS forecast zone)
  Storm match:  an event counts for a hurricane if its state and county are in that hurricane's rows of
                unmet_county/county_table.csv AND it began inside the hurricane's IBTrACS active period +/- 3 days
                (the same window as the audited NOAA harm check, fix C2).
  Zones:        zone events are turned into counties with NWS's zone-county correlation file; an event in a zone
                that covers several counties counts once in each, and its damage is split evenly among them.
  Inputs made:  n_flood_events, noaa_flood_damage, n_surge_events, noaa_surge_damage (NOAA property damage, $).
  A county with no matching event gets 0 (NOAA recorded no flooding there for that storm).

Usage (needs internet access to ncei.noaa.gov and weather.gov):
    pip install pandas requests
    cd data
    python3 build_noaa_flood_county.py
Writes unmet_county/noaa_flood_county.csv and adds lines to unmet_county/build_log.txt.
Send back: unmet_county/noaa_flood_county.csv and unmet_county/build_log.txt
"""
import gzip, hashlib, io, os, re, time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "unmet_county")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
SE = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
ZC_PAGE = "https://www.weather.gov/gis/ZoneCounty"
ZC_BASE = "https://www.weather.gov/source/gis/Shapefiles/County/"
S = requests.Session()
S.headers["User-Agent"] = "MBHS-T-unmet-need-project/1.0 (student science project)"
FLOOD = {"Flood", "Flash Flood", "Heavy Rain"}
SURGE = {"Storm Surge/Tide", "Coastal Flood"}
STATE_FIPS = {"ALABAMA": "01", "CONNECTICUT": "09", "FLORIDA": "12", "GEORGIA": "13", "LOUISIANA": "22",
              "MARYLAND": "24", "MISSISSIPPI": "28", "NORTH CAROLINA": "37", "NEW JERSEY": "34", "NEW YORK": "36",
              "PUERTO RICO": "72", "RHODE ISLAND": "44", "SOUTH CAROLINA": "45", "TEXAS": "48", "VIRGINIA": "51",
              "VIRGIN ISLANDS": "78"}
PAD = pd.Timedelta(days=3)
LOG = []


def log(m):
    print(m); LOG.append(m)


def get(url, tries=6):
    for a in range(tries):
        try:
            r = S.get(url, timeout=300); r.raise_for_status(); return r
        except Exception as e:
            if a == tries - 1:
                raise
            w = min(10 * (a + 1), 60); print(f"   server busy ({str(e)[:50]}), waiting {w}s"); time.sleep(w)


def money(x):
    x = str(x).strip().upper()
    if x in ("", "NAN", "NONE"):
        return 0.0
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(x[-1], 1)
    try:
        return float(x[:-1] if x[-1] in "KMB" else x) * mult
    except ValueError:
        return 0.0


tab = pd.read_csv(os.path.join(OUT, "county_table.csv"), dtype={"county_fips": str})
tab["county_fips"] = tab.county_fips.str.zfill(5)
keys = tab[["storm", "year", "state", "county_fips"]].drop_duplicates()
win = pd.read_csv(os.path.join(HERE, "raw", "ibtracs_storm_windows.csv"))
win["storm"] = win.storm.str.upper()
W = {(r.storm, int(r.year)): (pd.Timestamp(r.first_iso_time).normalize(), pd.Timestamp(r.last_iso_time).normalize())
     for r in win.itertuples()}
missing_w = {(s, y) for s, y in zip(keys.storm, keys.year) if (s, y) not in W}
if missing_w:
    raise SystemExit(f"No IBTrACS window for {missing_w}")

# ------------------------------------------------------------------ NWS zone -> county file
zc_path = os.path.join(RAW, "nws_zone_county.dbx")
if not os.path.exists(zc_path):
    try:
        names = sorted(set(re.findall(r"bp\d{2}[a-z]{2}\d{2}\.dbx", get(ZC_PAGE).text)))
        if not names:
            raise RuntimeError("no bp*.dbx link on the page")
        # newest by date in the name: bpDDmmYY
        mon = {m: i for i, m in enumerate(["ja", "fe", "mr", "ap", "my", "jn", "jl", "au", "se", "oc", "no", "de"])}
        names.sort(key=lambda n: (int(n[6:8]), mon.get(n[4:6], 0), int(n[2:4])))
        open(zc_path, "wb").write(get(ZC_BASE + names[-1]).content)
        log(f"NWS zone-county file: {names[-1]}")
    except Exception as e:
        log(f"WARNING: could not download the NWS zone-county file ({e}). Download the newest bp*.dbx from "
            f"{ZC_PAGE}, save it as {zc_path}, and run again. Surge inputs are left out until then.")
zone = {}
if os.path.exists(zc_path):
    zc = pd.read_csv(zc_path, sep="|", header=None, dtype=str,
                     names=["STATE", "ZONE", "CWA", "NAME", "STATE_ZONE", "COUNTY", "FIPS", "TIME_ZONE", "FE_AREA", "LAT", "LON"])
    for r in zc.itertuples():
        fips = str(r.FIPS).zfill(5)
        zone.setdefault((fips[:2], str(r.ZONE).zfill(3)), set()).add(fips)

# ------------------------------------------------------------------ Storm Events, 2012-2022
listing = get(SE).text
want = keys.set_index(["storm", "year", "state", "county_fips"]).index
st_of = {f[:2]: s for s, f in zip(tab.state, tab.county_fips)}
recs, unmatched_zones = [], 0
for y in sorted(keys.year.unique()):
    f = sorted(set(re.findall(rf"StormEvents_details-ftp_v1\.0_d{y}_c\d+\.csv\.gz", listing)))[-1]
    cache = os.path.join(RAW, f)
    if not os.path.exists(cache) or os.path.getsize(cache) == 0:
        open(cache + ".part", "wb").write(get(SE + f).content)
        os.replace(cache + ".part", cache)          # never leave a half-written file behind
    df = pd.read_csv(io.BytesIO(gzip.decompress(open(cache, "rb").read())), low_memory=False)
    df = df[df.EVENT_TYPE.isin(FLOOD | SURGE) & df.STATE.isin(STATE_FIPS)].copy()
    df["date"] = pd.to_datetime(df.BEGIN_YEARMONTH.astype(str) + df.BEGIN_DAY.astype(str).str.zfill(2), format="%Y%m%d")
    df["sf"] = df.STATE.map(STATE_FIPS)
    df["damage"] = df.DAMAGE_PROPERTY.map(money)
    df["kind"] = df.EVENT_TYPE.map(lambda t: "flood" if t in FLOOD else "surge")
    storms_y = keys[keys.year == y].storm.unique()
    df = df[pd.to_numeric(df.CZ_FIPS, errors="coerce").notna()]
    for r in df.itertuples():
        if r.CZ_TYPE == "C":
            counties = [r.sf + str(int(r.CZ_FIPS)).zfill(3)]
        else:
            counties = sorted(zone.get((r.sf, str(int(r.CZ_FIPS)).zfill(3)), []))
            if not counties:
                unmatched_zones += 1
                continue
        for s in storms_y:
            a, b = W[(s, y)]
            if not (a - PAD <= r.date <= b + PAD):
                continue
            for c in counties:
                k = (s, y, st_of.get(c[:2], ""), c)
                if k in want:
                    recs.append({"storm": s, "year": y, "state": k[2], "county_fips": c, "kind": r.kind,
                                 "damage": r.damage / len(counties), "event_id": r.EVENT_ID})
    print(f"{y}: {f}")

ev = pd.DataFrame(recs)
log(f"Flood/surge events matched to a hurricane county: {ev.event_id.nunique() if len(ev) else 0}; "
    f"zone events with no county in the NWS file: {unmatched_zones}")
dup = ev.groupby("event_id").storm.nunique() if len(ev) else pd.Series(dtype=int)
log(f"Events matched to more than one hurricane (overlapping windows): {int((dup > 1).sum())}")
out = keys.copy()
for kind in ["flood", "surge"]:
    g = ev[ev.kind == kind].groupby(["storm", "year", "state", "county_fips"]).agg(
        n=("event_id", "nunique"), dmg=("damage", "sum")).reset_index() if len(ev) else pd.DataFrame(
        columns=["storm", "year", "state", "county_fips", "n", "dmg"])
    g = g.rename(columns={"n": f"n_{kind}_events", "dmg": f"noaa_{kind}_damage"})
    out = out.merge(g, on=["storm", "year", "state", "county_fips"], how="left")
for c in ["n_flood_events", "noaa_flood_damage", "n_surge_events", "noaa_surge_damage"]:
    out[c] = out[c].fillna(0)
path = os.path.join(OUT, "noaa_flood_county.csv")
out.to_csv(path, index=False)
log(f"Counties with any NOAA flooding: {int((out.n_flood_events > 0).sum())}; with surge: {int((out.n_surge_events > 0).sum())} "
    f"of {len(out)}")
log("Per hurricane, counties with flooding or surge: " + ", ".join(
    f"{s} {y}: {int(((g.n_flood_events + g.n_surge_events) > 0).sum())}/{len(g)}"
    for (s, y), g in out.groupby(["storm", "year"])))
log(f"noaa_flood_county.csv SHA-256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
open(os.path.join(OUT, "build_log.txt"), "a").write("\n--- NOAA flood inputs ---\n" + "\n".join(LOG) + "\n")
print("\nDone. Send back unmet_county/noaa_flood_county.csv and unmet_county/build_log.txt")
