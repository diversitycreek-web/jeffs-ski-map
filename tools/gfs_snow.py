#!/usr/bin/env python3
"""
Snowfall forecast overlays for Jeff's Ski Map, built from NOAA's free public GFS model.

Data: NOAA GFS 0.25 degree, from NOAA's open-data bucket (no key, public domain).
For every 6-hour step out to 16 days it reads three fields (precipitation, the
fraction of that period falling as snow, 2 m temperature), turns them into new snow
in cm, then adds the steps up into windows: a 3-day total plus one window per local
day out to the end of the model's 16-day range. Each window is drawn as a colour-banded PNG in Web Mercator, ready
to sit on the map as an image layer, with the same colour bands snow-forecast.com uses.

Run:   python3 gfs_snow.py [output_dir]      (default: snow/; needs numpy, scipy, pillow, requests, eccodes)
Output: <output_dir>/meta.json and w00.png ... w17.png  (about 1 MB in all)
"""
import concurrent.futures as cf
import datetime as dt
import json
import math
import os
import re
import sys
import time

import eccodes
import numpy as np
import requests
from PIL import Image
from scipy.ndimage import map_coordinates

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
import tempfile
OUT = sys.argv[1] if len(sys.argv) > 1 else "snow"
CACHE = os.path.join(tempfile.gettempdir(), "gfs_snow_cache")   # downloaded fields, safe to delete
LAST_FH = 384
LAT_MAX = 72.0           # overlay covers 72N .. -60S
LAT_MIN = -60.0
UPSAMPLE = 2             # 0.25 deg -> 0.125 deg for smoother contours
VERSION = 3              # bump when the output format or method changes, so an unchanged run is rebuilt

# snow-forecast.com bands (cm): daily windows and multi-day totals, same colours
BANDS = {
    "short": [0.5, 5, 10, 15, 25, 40],
    "sum": [1, 10, 25, 50, 100, 150],
}
COLORS = [(0x24, 0xF0, 0x4D), (0xFF, 0x96, 0x00), (0x64, 0xFF, 0xC8), (0xFF, 0x64, 0xFF), (0xFF, 0xFF, 0x00), (0xFF, 0x00, 0x00)]

S = requests.Session()


def get(url, headers=None, tries=4):
    for i in range(tries):
        try:
            r = S.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    raise RuntimeError("failed: " + url)


def run_url(run, fh):
    d = run.strftime("%Y%m%d")
    h = run.strftime("%H")
    return "%s/gfs.%s/%s/atmos/gfs.t%sz.pgrb2.0p25.f%03d" % (BASE, d, h, h, fh)


def latest_complete_run():
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    t = now - dt.timedelta(hours=now.hour % 6)
    for _ in range(8):
        r = S.head(run_url(t, LAST_FH) + ".idx", timeout=30)
        if r.status_code == 200:
            return t
        t -= dt.timedelta(hours=6)
    raise RuntimeError("no complete GFS run found")


def read_idx(run, fh):
    r = get(run_url(run, fh) + ".idx")
    if r is None:
        raise RuntimeError("no idx for f%03d" % fh)
    rows = []
    for line in r.text.strip().splitlines():
        p = line.split(":")
        rows.append((int(p[1]), p[3], p[4], p[5]))   # start, var, level, forecast label
    return rows


def fetch_field(run, fh, var, level, label):
    path = os.path.join(CACHE, "%s_f%03d_%s.grib2" % (run.strftime("%Y%m%d%H"), fh, var))
    if os.path.exists(path):
        return open(path, "rb").read()
    rows = read_idx(run, fh)
    for i, (start, v, lv, lab) in enumerate(rows):
        if v == var and lv == level and lab == label:
            end = rows[i + 1][0] - 1 if i + 1 < len(rows) else ""
            r = get(run_url(run, fh), headers={"Range": "bytes=%d-%s" % (start, end)})
            data = r.content
            with open(path, "wb") as f:
                f.write(data)
            return data
    raise RuntimeError("field not found: f%03d %s %s %s" % (fh, var, level, label))


def decode(data):
    gid = eccodes.codes_new_from_message(data)
    try:
        ni = eccodes.codes_get(gid, "Ni")
        nj = eccodes.codes_get(gid, "Nj")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
        return vals.astype(np.float32)
    finally:
        eccodes.codes_release(gid)


def snow_ratio(tk):
    """Snow-to-liquid ratio from 2 m temperature (K): wetter near 0 C, fluffier when cold."""
    tc = tk - 273.15
    return np.interp(tc, [-20, -12, -6, -2, 0.5], [20, 16, 12, 9, 7]).astype(np.float32)


def step_snow(run, steps):
    """New snow (cm) for each 6-hour step of one model run: list of (721, 1440) arrays."""
    jobs = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for fh in steps:
            lab = "%d-%d hour acc fcst" % (fh - 6, fh)
            labc = "%d-%d hour ave fcst" % (fh - 6, fh)
            jobs[("apcp", fh)] = ex.submit(fetch_field, run, fh, "APCP", "surface", lab)
            jobs[("csnow", fh)] = ex.submit(fetch_field, run, fh, "CSNOW", "surface", labc)
        for fh in [0] + steps:
            jobs[("tmp", fh)] = ex.submit(fetch_field, run, fh, "TMP", "2 m above ground", "anl" if fh == 0 else "%d hour fcst" % fh)
        raw = {k: j.result() for k, j in jobs.items()}
    tmp = {fh: decode(raw[("tmp", fh)]) for fh in [0] + steps}
    out = []
    for fh in steps:
        apcp = decode(raw[("apcp", fh)])
        cs = np.clip(decode(raw[("csnow", fh)]), 0, 1)
        t = 0.5 * (tmp[fh - 6] + tmp[fh])
        out.append(apcp * cs * snow_ratio(t) / 10.0)   # mm of water -> cm of snow
    return out


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    run = latest_complete_run()
    print("model run:", run.isoformat())
    run_str = run.strftime("%Y-%m-%dT%H:00:00Z")
    try:   # nothing to do when the images on disk already come from this run (GFS_SNOW_FORCE=1 rebuilds anyway)
        have = json.load(open(os.path.join(OUT, "meta.json")))
        if have.get("run") == run_str and have.get("v") == VERSION and not os.environ.get("GFS_SNOW_FORCE"):
            print("already up to date")
            return
    except (OSError, ValueError):
        pass
    steps = list(range(6, LAST_FH + 1, 6))
    snow = step_snow(run, steps)
    # The first local day began before this run did (up to 24 h before, depending on longitude), so the
    # hours between that midnight and the run come from the run exactly a day earlier (its first 24 h).
    prev = run - dt.timedelta(hours=24)
    snow = step_snow(prev, [6, 12, 18, 24]) + snow
    print("downloaded", len(snow), "six-hour steps")
    snow = np.stack(snow)          # (n_steps, 721, 1440), lat 90 -> -90, lon 0 -> 359.75
    nb, nj, ni = snow.shape
    lons = np.arange(ni) * 0.25    # 0..359.75

    # time windows. Each column of the grid has its own local-solar day (midnight shifts with longitude),
    # so "Wed 16" means Wednesday where you are looking, anywhere in the world.
    bucket_start = -24.0 + np.arange(nb) * 6.0           # hours after run time; bucket b covers [start, start+6]
    lon_signed = np.where(lons > 180, lons - 360, lons)
    run_local = run.hour + lon_signed / 15.0             # local solar clock hour at run time, per column
    windows = [{"label": "3-day total", "palette": "sum", "start": np.zeros(ni), "end": np.full(ni, 72.0)}]
    for k in range(17):      # the 17th (last) day is only partly inside the model's 384 h range
        # hours (after run) until the next local midnight, per column; day k is [k*24 + rem - 24, k*24 + rem]
        # (day 0 starts at the local midnight before the run, up to 24 h back)
        rem = (24.0 - (run_local % 24.0))
        s = k * 24.0 + rem - 24.0
        e = k * 24.0 + rem
        cover = np.clip((np.minimum(e, LAST_FH) - s) / 24.0, 0, 1)      # share of this local day the model reaches
        windows.append({"label": "day%d" % k, "palette": "short", "start": s, "end": np.minimum(e, LAST_FH),
                        "partial": bool(cover.min() < 0.999)})

    # mercator output grid
    w_px = ni * UPSAMPLE
    mx = np.linspace(-180, 180, w_px, endpoint=False) + 180.0 / w_px
    def lat_of(y):
        return math.degrees(2 * math.atan(math.exp(y)) - math.pi / 2)
    y_max = math.log(math.tan(math.pi / 4 + math.radians(LAT_MAX) / 2))
    y_min = math.log(math.tan(math.pi / 4 + math.radians(LAT_MIN) / 2))
    h_px = int(round((y_max - y_min) / (2 * math.pi) * w_px))
    ys = y_max - (np.arange(h_px) + 0.5) / h_px * (y_max - y_min)
    lats = np.array([lat_of(y) for y in ys])
    # source coordinates (row, col) in the 0.25 degree grid
    src_row = (90.0 - lats) / 0.25
    src_col = ((mx % 360.0) / 0.25)
    rr, cc = np.meshgrid(src_row, src_col, indexing="ij")

    meta = {"run": run_str, "v": VERSION, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": "NOAA GFS 0.25 deg", "lastHour": LAST_FH,
            "bounds": [-180, LAT_MIN, 180, LAT_MAX], "size": [w_px, h_px], "windows": []}
    stats = {}
    for wi, w in enumerate(windows):
        # weight of each 6-hour bucket in each column's window
        lo = np.maximum(bucket_start[:, None], w["start"][None, :])
        hi = np.minimum(bucket_start[:, None] + 6.0, w["end"][None, :])
        wt = np.clip(hi - lo, 0, None) / 6.0                    # (nb, ni)
        total = np.einsum("bij,bj->ij", snow, wt)               # cm
        stats[wi] = total
        field = map_coordinates(total, [rr, cc], order=1, mode="grid-wrap")
        mins = BANDS[w["palette"]]
        idx = np.zeros(field.shape, dtype=np.uint8)
        for bi, m in enumerate(mins):
            idx[field >= m] = bi + 1
        pal = [0, 0, 0] + [c for rgb in COLORS for c in rgb]
        img = Image.fromarray(idx, mode="P")
        img.putpalette(pal + [0] * (768 - len(pal)))
        img.save(os.path.join(OUT, "w%02d.png" % wi), transparency=0, optimize=True)
        entry = {"i": wi, "label": w["label"], "palette": w["palette"], "mins": mins}
        if w.get("partial"):
            entry["partial"] = True
        meta["windows"].append(entry)
        print("w%02d %-10s max %.0f cm  file %d KB" % (wi, w["label"], float(total.max()), os.path.getsize(os.path.join(OUT, "w%02d.png" % wi)) // 1024))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"))
    if os.environ.get("GFS_SNOW_DEBUG"):   # raw window totals, for checking against other sources
        np.savez_compressed(os.path.join(OUT, "_totals.npz"), **{"w%02d" % k: v.astype(np.float16) for k, v in stats.items()})
    print("done ->", OUT)


if __name__ == "__main__":
    main()
