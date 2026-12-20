"""
Test 3 input: slosh_surge_ft, the SLOSH-based storm surge forecast for each hurricane x county.

Source: NHC's P-Surge GIS archive (https://www.nhc.noaa.gov/gis/archive_psurge.php). P-Surge runs the SLOSH
storm-surge model many times on each NHC forecast. Its "esurge10" files are maps of the surge height (feet) that
had a 10% chance of being exceeded: the "plan for this" height NHC uses for its surge flooding maps.

Rules fixed BEFORE any model result with this input is seen:
  Files:   every esurge10 forecast for the storm's ATCF id issued inside its IBTrACS window +/- 3 days
           (all of these were public in real time, while the storm was active).
  County:  slosh_surge_ft = the highest esurge10 height of any forecast polygon touching the county
           (2020 Census county boundaries), over all those forecasts. A county no polygon touches gets 0.
  Missing: a storm with no esurge10 files in the archive gets missing (blank), not 0, for all its counties.
           Puerto Rico and Virgin Islands counties are always missing: P-Surge's grid covers the US mainland
           coast only (found on the first run: Maria 2017 had 12 forecasts but none reached Puerto Rico).
  Heights are as NHC published them (feet; the reference level changed across P-Surge versions, see the log).

Usage:
    cd data
    python3 build_psurge_county.py
Writes unmet_county/psurge_county.csv and unmet_county/psurge_log.txt. Send back both.
Takes about 10-30 minutes (several hundred small files). If it stops, run it again; it reuses what it downloaded.
"""
import hashlib, io, os, re, time, zipfile
import pandas as pd
import requests
import geopandas as gpd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "unmet_county")
RAW = os.path.join(OUT, "raw", "psurge")
os.makedirs(RAW, exist_ok=True)
LIST = "https://www.nhc.noaa.gov/gis/archive_psurge_results.php"
GIS = "https://www.nhc.noaa.gov/gis/"
COUNTIES = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip"
ATCF = {("DEBBY", 2012): "al042012", ("ISAAC", 2012): "al092012", ("SANDY", 2012): "al182012",
        ("HERMINE", 2016): "al092016", ("MATTHEW", 2016): "al142016", ("HARVEY", 2017): "al092017",
        ("IRMA", 2017): "al112017", ("MARIA", 2017): "al152017", ("FLORENCE", 2018): "al062018",
        ("MICHAEL", 2018): "al142018", ("LAURA", 2020): "al132020", ("SALLY", 2020): "al192020",
        ("DELTA", 2020): "al262020", ("ZETA", 2020): "al282020", ("IDA", 2021): "al092021",
        ("FIONA", 2022): "al072022", ("IAN", 2022): "al092022"}
PAD = pd.Timedelta(days=3)
S = requests.Session()
S.headers["User-Agent"] = "MBHS-T-unmet-need-project/1.0 (student science project)"
LOG = []


def log(m):
    print(m); LOG.append(m)


def get(url, tries=6):
    for a in range(tries):
        try:
            r = S.get(url, timeout=300); r.raise_for_status(); time.sleep(0.2); return r
        except Exception as e:
            if a == tries - 1:
                raise
            w = min(10 * (a + 1), 60); print(f"   server busy ({str(e)[:50]}), waiting {w}s"); time.sleep(w)


tab = pd.read_csv(os.path.join(OUT, "county_table.csv"), dtype={"county_fips": str})
tab["county_fips"] = tab.county_fips.str.zfill(5)
keys = tab[["storm", "year", "state", "county_fips"]].drop_duplicates()
win = pd.read_csv(os.path.join(HERE, "raw", "ibtracs_storm_windows.csv"))
win["storm"] = win.storm.str.upper()
W = {(r.storm, int(r.year)): (pd.Timestamp(r.first_iso_time).normalize() - PAD,
                              pd.Timestamp(r.last_iso_time).normalize() + PAD + pd.Timedelta(hours=23)) for r in win.itertuples()}

listing_path = os.path.join(RAW, "archive_listing.html")
if not os.path.exists(listing_path):
    open(listing_path, "w").write(get(LIST).text)
links = set(re.findall(r'href="([^"]*_esurge10_\d{10}\.zip)"', open(listing_path).read(), flags=re.I))
log(f"P-Surge archive: {len(links)} esurge10 files listed in all")

cpath = os.path.join(RAW, "cb_2020_us_county_500k.zip")
if not os.path.exists(cpath):
    open(cpath, "wb").write(get(COUNTIES).content)
cty = gpd.read_file(f"zip://{cpath}")[["GEOID", "geometry"]].rename(columns={"GEOID": "county_fips"}).to_crs(4326)

rows, col_seen = [], set()
for (storm, year), g in keys.groupby(["storm", "year"]):
    sid = ATCF[(storm, int(year))]
    a, b = W[(storm, int(year))]
    mine = sorted(l for l in links if os.path.basename(l).lower().startswith(sid + "_esurge10_"))
    inwin = [l for l in mine if a <= pd.to_datetime(re.search(r"(\d{10})\.zip", l).group(1), format="%Y%m%d%H") <= b]
    log(f"{storm} {year} ({sid}): {len(mine)} esurge10 files, {len(inwin)} inside the storm window")
    best = pd.Series(dtype=float)
    for l in inwin:
        f = os.path.join(RAW, os.path.basename(l))
        if not os.path.exists(f):
            open(f + ".part", "wb").write(get(requests.compat.urljoin(GIS, l)).content); os.replace(f + ".part", f)
        z = zipfile.ZipFile(f)
        shp = [n for n in z.namelist() if n.lower().endswith(".shp")]
        if not shp:
            continue
        s = gpd.read_file(f"zip://{f}!{shp[0]}")
        num = [c for c in s.columns if c != "geometry" and c.upper() != "POINTID" and s[c].dtype.kind in "if"]
        if len(num) != 1:
            raise SystemExit(f"{os.path.basename(f)}: expected one height column, found {num} in {list(s.columns)}. Send this to Claude.")
        if num[0] not in col_seen:
            col_seen.add(num[0])
            log(f"   height column '{num[0]}' (first seen in {os.path.basename(f)}): min {s[num[0]].min()}, max {s[num[0]].max()}")
            txt = [n for n in z.namelist() if n.lower().endswith(".txt")]
            if txt:
                log("   readme: " + " ".join(z.read(txt[0]).decode(errors="ignore").split())[:300])
        s = s.set_crs(4326, allow_override=True)[[num[0], "geometry"]].rename(columns={num[0]: "h"})
        c = cty[cty.county_fips.isin(g.county_fips)]
        j = gpd.sjoin(c, s, predicate="intersects")
        if len(j):
            best = pd.concat([best, j.groupby("county_fips").h.max()]).groupby(level=0).max()
    for _, r in g.iterrows():
        val = (float(best.get(r.county_fips, 0.0)) if inwin and r.state not in ("PR", "VI") else float("nan"))
        rows.append({"storm": storm, "year": year, "state": r.state, "county_fips": r.county_fips, "slosh_surge_ft": val})
    if inwin:
        log(f"   counties with forecast surge: {int((best > 0).sum())} of {len(g)}; highest {best.max() if len(best) else 0:.1f} ft")

out = pd.DataFrame(rows)
path = os.path.join(OUT, "psurge_county.csv")
out.to_csv(path, index=False)
log(f"psurge_county.csv: {len(out)} rows; missing (storm not in archive): {int(out.slosh_surge_ft.isna().sum())}")
log(f"psurge_county.csv SHA-256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")
open(os.path.join(OUT, "psurge_log.txt"), "w").write("\n".join(LOG) + "\n")
print("\nDone. Send back unmet_county/psurge_county.csv and unmet_county/psurge_log.txt")
