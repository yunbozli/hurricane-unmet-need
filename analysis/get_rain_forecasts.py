"""
Download NOAA rainfall forecasts (QPF) issued about one day before each hurricane's
first U.S. landfall, for the NeedCast data tester.

Rule (fixed before looking at any results): for each storm, take the forecast issued
at 12:00 UTC on the day before first U.S. landfall (Matthew: the day before it reached
Florida). Only the forecast files are kept; everything is written to rain_forecasts/
and zipped into rain_forecasts.zip.

Sources (both public NOAA archives):
  - 2016-2017 storms: WPC QPF monthly archive, https://ftp-wpc.ncep.noaa.gov/qpf_archive/
  - 2018-2022 storms: NDFD rainfall grids (YIUZ98, CONUS), NCEI THREDDS archive
Not available: Debby, Isaac, Sandy (2012) and Maria, Fiona (Puerto Rico).

Run:  python3 get_rain_forecasts.py      (needs only standard Python 3)
Downloads about 450 MB for the 2016-2017 monthly archives (only a few files are kept)
and about 4 MB per storm for 2018-2022.
"""
import io, os, re, subprocess, sys, tarfile, tempfile, zipfile

STORMS = {  # storm: issuance (YYYYMMDDHH, UTC)
    "HERMINE": "2016090112", "MATTHEW": "2016100612", "HARVEY": "2017082512", "IRMA": "2017090912",
    "FLORENCE": "2018091312", "MICHAEL": "2018100912", "LAURA": "2020082612", "SALLY": "2020091512",
    "DELTA": "2020100812", "ZETA": "2020102712", "IDA": "2021082812", "IAN": "2022092712",
}
OUT = "rain_forecasts"
UA = {"User-Agent": "NeedCast student project (python urllib)"}
os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, "download_log.txt"), "w")

def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); log.write(s + "\n"); log.flush()

def get(url, timeout=600):
    """Download with the Mac's own curl (uses the system certificates)."""
    r = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", str(timeout), "-A", UA["User-Agent"], url],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl exit {r.returncode}: {r.stderr.decode(errors='replace').strip()[:300]}")
    return r.stdout

def get_to_file(url, path, timeout=1800):
    r = subprocess.run(["curl", "-fSL", "--retry", "3", "--max-time", str(timeout), "-A", UA["User-Agent"], "-o", path, url])
    if r.returncode != 0:
        raise RuntimeError(f"curl exit {r.returncode}")

# ---- 2016-2017: WPC monthly tar archives (streamed; only matching files kept) ----
wpc = {}
for storm, iss in STORMS.items():
    if iss < "2018":
        wpc.setdefault(iss[:6], []).append((storm, iss))
for month, items in sorted(wpc.items()):
    url = f"https://ftp-wpc.ncep.noaa.gov/qpf_archive/{month}.tar"
    say(f"WPC {month}: downloading {url} (large, please wait) ...")
    keys = {iss: storm for storm, iss in items}
    found = {iss: 0 for iss in keys}
    names_seen = []
    try:
        tmp = os.path.join(tempfile.gettempdir(), f"wpc_{month}.tar")
        get_to_file(url, tmp)
        with tarfile.open(tmp, mode="r|*") as tf:
            for m in tf:
                if len(names_seen) < 300:
                    names_seen.append(m.name)
                if not m.isfile():
                    continue
                for iss, storm in keys.items():
                    if iss in os.path.basename(m.name):
                        data = tf.extractfile(m).read()
                        fn = f"{storm}__wpc__{os.path.basename(m.name)}"
                        open(os.path.join(OUT, fn), "wb").write(data)
                        found[iss] += 1
        os.remove(tmp)
        for iss, n in found.items():
            say(f"  {keys[iss]} {iss}: kept {n} files")
    except Exception as e:
        say(f"  FAILED {month}: {type(e).__name__}: {e}")
    with open(os.path.join(OUT, f"wpc_{month}_names.txt"), "w") as f:
        f.write("\n".join(names_seen))

# ---- 2018-2022: NDFD rainfall grids from NCEI THREDDS ----
for storm, iss in STORMS.items():
    if iss < "2018":
        continue
    ym, day = iss[:6], iss[:8]
    path = f"model-ndfd-file_kwbn-old/{ym}/{day}" if iss < "2020060100" else f"model-ndfd-file_kwbn/access/{ym}/{day}"
    cat = f"https://www.ncei.noaa.gov/thredds/catalog/{path}/catalog.xml"
    try:
        xml = get(cat).decode("utf-8", "replace")
        names = sorted(set(re.findall(r"YIUZ98_KWBN_(\d{12})", xml)))
        # latest issuance at or before 13:00 UTC on that day
        ok = [n for n in names if n[:8] == day and n[8:12] <= "1300"]
        if not ok:
            say(f"{storm}: no YIUZ98 file before 13:00 UTC on {day} (found {names[:6]})")
            continue
        pick = ok[-1]
        url = f"https://www.ncei.noaa.gov/thredds/fileServer/{path}/YIUZ98_KWBN_{pick}"
        data = get(url)
        open(os.path.join(OUT, f"{storm}__ndfd__YIUZ98_KWBN_{pick}.grb2"), "wb").write(data)
        say(f"{storm}: kept NDFD YIUZ98 issued {pick} ({len(data)/1e6:.1f} MB)")
    except Exception as e:
        say(f"{storm}: FAILED {type(e).__name__}: {e}")

# ---- County boundaries (2020 Census, the same file build_psurge_county.py uses) ----
try:
    cz = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip"
    data = get(cz)
    open(os.path.join(OUT, "cb_2020_us_county_500k.zip"), "wb").write(data)
    say(f"County boundaries: {len(data)/1e6:.1f} MB")
except Exception as e:
    say(f"County boundaries FAILED {type(e).__name__}: {e}")

log.close()
with zipfile.ZipFile("rain_forecasts.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for fn in sorted(os.listdir(OUT)):
        z.write(os.path.join(OUT, fn), fn)
print("\nDone. Upload rain_forecasts.zip to the chat.",
      f"({os.path.getsize('rain_forecasts.zip')/1e6:.1f} MB)")
