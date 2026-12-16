#!/usr/bin/env python3
"""
Maco Explorer – radar SHMÚ pre appku.

Každých 5 minút (GitHub Actions alebo VPS cez cron):
  1. nájde HDF5 súbory kompozitu SHMÚ (CAPPI 2 km) za posledné 2 hodiny, ktoré ešte nie sú v manifeste
     (v2, 11. 12. 2026: dopĺňa aj vynechané snímky, takže aj keď GitHub beh na hodinu vynechá,
     ďalší beh doplní celú hodinu a animácia v appke má vždy čo prehrať),
  2. prečíta odrazivosť (dBZ) cez h5py, vyfarbí ju (pod 10 dBZ priehľadné),
  3. prepočíta obrázok do EPSG:3857 (Web Mercator, ako mapy v telefóne) a uloží ako WebP,
  4. nahrá ho na Cloudflare R2, zmaže obrázky staršie ako 3 hodiny,
  5. zapíše manifest.json s poslednými 24 snímkami (čas, URL) a ohraničením (bbox).

v3 (15. 12. 2026): server SHMÚ občas na chvíľu neodpovie. Skript to skúsi znova a krátky výpadok neohlási ako
chybu (ďalší beh o 5 minút snímky doplní). Chybou (e-mail z GitHubu) skončí až vtedy, keď je posledná snímka
staršia ako ALARM_AFTER_MIN, a potom najviac raz za ALARM_REPEAT_MIN.

Radarové dáta: SHMÚ OpenData (https://opendata.shmu.sk).

Premenné prostredia (v GitHub Actions ako Secrets):
  R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET,
  R2_PUBLIC_BASE   napr. https://radar.macoexplorer.sk  (verejná adresa bucketu, bez lomky na konci)

Lokálny test bez R2:   python shmu_radar.py --local out/      (alebo --file stiahnuty.hdf)
"""
import argparse, datetime as dt, io, json, os, re, sys, time, urllib.error, urllib.request

import h5py
import numpy as np
from PIL import Image
from pyproj import CRS, Transformer

BASE = "https://opendata.shmu.sk/meteorology/weather/radar/composite/skcomp/cappi2km/"
KEEP_FRAMES = 24          # v manifeste (2 hodiny)
BACKFILL_H = 2            # koľko hodín dozadu dopĺňať chýbajúce snímky
MAX_NEW_PER_RUN = 24      # najviac nových snímok v jednom behu (aby beh stihol limit GitHubu)
DELETE_AFTER_H = 3        # obrázky staršie ako toto sa zmažú
TRIES = 3                 # koľkokrát skúsiť server SHMÚ, kým to v tomto behu vzdáme
TRY_PAUSE_S = 5           # pauza medzi pokusmi (druhá je dvojnásobná)
WORK_LIMIT_S = 150        # po tomto čase už nezačíname sťahovať ďalšiu snímku (beh má limit 8 minút)
ALARM_AFTER_MIN = 60      # chyba až keď je posledná snímka staršia ako toto
ALARM_REPEAT_MIN = 360    # a pri dlhom výpadku najviac raz za toto
ALARM_WINDOW_MIN = 5      # behy idú každých 5 minút, takže do okna trafí jeden
UA = "MacoExplorerRadar/1.0 (+https://macoexplorer.sk)"

# Farby podľa dBZ (od, R, G, B, A). Pod 10 dBZ nič (priehľadné).
COLORS = [
    (10, 126, 200, 242, 150),   # slabý dážď
    (20, 46, 123, 214, 190),
    (28, 46, 184, 75, 210),
    (35, 244, 208, 63, 225),    # mierny
    (42, 230, 126, 34, 235),
    (48, 192, 57, 43, 245),     # silný
    (55, 142, 68, 173, 250),    # búrka, krupobitie
]


def http_get(url, timeout=20):
    """Stiahne adresu. Pri výpadku (timeout, spojenie, 5xx, 429) skúsi znova, pri 404 a podobne hneď skončí."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for n in range(1, TRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if n == TRIES or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                raise
            print(f"pokus {n} z {TRIES} nevyšiel ({e}), skúšam znova", file=sys.stderr)
            time.sleep(TRY_PAUSE_S * n)


def parse_iso(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def give_up(reason, old, now):
    """Nie je čo nové spracovať. Krátky výpadok = pokojný koniec, dlhý = chyba (GitHub pošle e-mail)."""
    frames = (old or {}).get("frames") or []
    if not frames:
        raise SystemExit(f"{reason} V manifeste nie je žiadna snímka.")
    age = (now - parse_iso(frames[-1]["time"])).total_seconds() / 60
    if age >= ALARM_AFTER_MIN and (age - ALARM_AFTER_MIN) % ALARM_REPEAT_MIN < ALARM_WINDOW_MIN:
        raise SystemExit(f"{reason} Posledná snímka je stará {age:.0f} minút.")
    print(f"::warning::{reason} Posledná snímka je stará {age:.0f} minút, ďalší beh to skúsi znova.")


def file_time(name):
    """Čas merania z názvu, napr. T_PANV22_C_LZIB_20261211223500.hdf -> 2026-12-11 22:35 UTC."""
    m = re.search(r"(\d{12})(\d{2})?\.(?:hdf5?|h5)$", name, re.I)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=dt.timezone.utc)


def recent_files(now=None, hours=BACKFILL_H):
    """[(čas, url)] súborov za posledných `hours` hodín, od najstaršieho (dnešný aj včerajší priečinok)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cutoff = now - dt.timedelta(hours=hours)
    out = {}
    for day in (now - dt.timedelta(days=1), now):
        if day.date() < cutoff.date():
            continue
        folder = BASE + day.strftime("%Y%m%d") + "/"
        try:
            html = http_get(folder).decode("utf-8", "replace")
        except Exception as e:  # priečinok ešte nemusí existovať
            print(f"priečinok {folder}: {e}", file=sys.stderr)
            continue
        for name in set(re.findall(r'href="([^"?/]+\.(?:hdf5?|h5))"', html, re.I)):
            t = file_time(name)
            if t and t >= cutoff:
                out[t] = folder + name
    return sorted(out.items())


def attr(group, name, default=None):
    v = group.attrs.get(name, default) if group is not None else default
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.item()
        if isinstance(v, bytes):
            v = v.decode()
    return v


def read_odim(raw: bytes):
    """Vráti (dBZ ako float pole s NaN, CRS zdroja, x0, y0, xscale, yscale, čas UTC)."""
    with h5py.File(io.BytesIO(raw), "r") as f:
        ds = f["dataset1"]
        data_grp = ds["data1"] if "data1" in ds else ds
        raw_arr = data_grp["data"][()]
        arr = raw_arr.astype(np.float64)
        w_data = data_grp.get("what")
        w_ds = ds.get("what")
        def what(name, default):
            v = attr(w_data, name, None)
            if v is None:
                v = attr(w_ds, name, None)
            return default if v is None else v
        gain, offset = float(what("gain", 1.0)), float(what("offset", 0.0))
        nodata, undetect = what("nodata", None), what("undetect", None)
        mask = np.zeros(arr.shape, bool)
        if nodata is not None:
            mask |= arr == float(nodata)
        if undetect is not None:
            mask |= arr == float(undetect)
        # Mimo dosahu radarov má SHMÚ najvyššiu hodnotu typu (napr. 255). Nie vždy je uvedená ako nodata,
        # preto ju skryjeme vždy, aj všetko nad 80 dBZ (to v prírode nebýva).
        if np.issubdtype(raw_arr.dtype, np.integer):
            mask |= raw_arr == np.iinfo(raw_arr.dtype).max
        dbz = arr * gain + offset
        mask |= (dbz > 80) | ~np.isfinite(dbz)
        dbz[mask] = np.nan

        where = f["where"]
        crs = CRS.from_proj4(attr(where, "projdef"))
        ysize, xsize = arr.shape
        to_src = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        ul = to_src.transform(float(attr(where, "UL_lon")), float(attr(where, "UL_lat")))
        lr_lon, lr_lat = attr(where, "LR_lon"), attr(where, "LR_lat")
        if lr_lon is not None:
            lr = to_src.transform(float(lr_lon), float(lr_lat))
            xscale, yscale = (lr[0] - ul[0]) / xsize, (ul[1] - lr[1]) / ysize
        else:
            xscale, yscale = float(attr(where, "xscale")), float(attr(where, "yscale"))

        what_root = f["what"]
        d, t = str(attr(what_root, "date")), str(attr(what_root, "time")).ljust(6, "0")
        when = dt.datetime.strptime(d + t[:6], "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)
    return dbz, crs, ul[0], ul[1], xscale, yscale, when


def colorize(dbz):
    rgba = np.zeros(dbz.shape + (4,), np.uint8)
    valid = ~np.isnan(dbz)
    for lo, r, g, b, a in COLORS:
        m = valid & (dbz >= lo)
        rgba[m] = (r, g, b, a)
    return rgba


def to_web_mercator(dbz, crs, x0, y0, xs, ys):
    """Nearest-neighbour prevzorkovanie do EPSG:3857. Vráti (RGBA obrázok, bbox [W, S, E, N])."""
    h, w = dbz.shape
    src_to_merc = Transformer.from_crs(crs, "EPSG:3857", always_xy=True)
    # okraj zdroja (husto), aby sa zachytilo zakrivenie
    t = np.linspace(0, 1, 200)
    xs_edge = np.concatenate([x0 + t * w * xs, np.full_like(t, x0 + w * xs), x0 + t * w * xs, np.full_like(t, x0)])
    ys_edge = np.concatenate([np.full_like(t, y0), y0 - t * h * ys, np.full_like(t, y0 - h * ys), y0 - t * h * ys])
    mx, my = src_to_merc.transform(xs_edge, ys_edge)
    minx, maxx, miny, maxy = mx.min(), mx.max(), my.min(), my.max()
    out_w = w
    out_h = max(1, int(round(out_w * (maxy - miny) / (maxx - minx))))
    gx = minx + (np.arange(out_w) + 0.5) * (maxx - minx) / out_w
    gy = maxy - (np.arange(out_h) + 0.5) * (maxy - miny) / out_h
    GX, GY = np.meshgrid(gx, gy)
    merc_to_src = Transformer.from_crs("EPSG:3857", crs, always_xy=True)
    sx, sy = merc_to_src.transform(GX, GY)
    col = np.floor((sx - x0) / xs).astype(np.int64)
    row = np.floor((y0 - sy) / ys).astype(np.int64)
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    out = np.full((out_h, out_w), np.nan)
    out[inside] = dbz[row[inside], col[inside]]
    merc_to_ll = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    west, south = merc_to_ll.transform(minx, miny)
    east, north = merc_to_ll.transform(maxx, maxy)
    img = Image.fromarray(colorize(out))  # RGBA z tvaru (h, w, 4)
    return img, [round(west, 5), round(south, 5), round(east, 5), round(north, 5)]


def encode(img, fmt):
    buf = io.BytesIO()
    if fmt == "webp":
        img.save(buf, "WEBP", lossless=True, method=4)
    else:
        img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def update_manifest(old, new_frames, bbox, now):
    added = {f["time"] for f in new_frames}
    frames = [f for f in (old or {}).get("frames", []) if f.get("time") not in added] + list(new_frames)
    cutoff = now - dt.timedelta(hours=DELETE_AFTER_H)
    frames = [f for f in frames if parse_iso(f["time"]) >= cutoff]
    frames.sort(key=lambda f: f["time"])
    return {
        "source": "SHMÚ OpenData",
        "attribution": "Radarové dáta: SHMÚ OpenData",
        "product": "skcomp cappi2km dBZ",
        "updated": iso(now),
        "bbox": bbox or (old or {}).get("bbox"),
        "frames": frames[-KEEP_FRAMES:],
    }


def render(raw, fmt):
    dbz, crs, x0, y0, xs, ys, when = read_odim(raw)
    img, bbox = to_web_mercator(dbz, crs, x0, y0, xs, ys)
    body = encode(img, fmt)
    key = f"frames/{when.strftime('%Y%m%d%H%M')}.{fmt}"
    print(f"čas merania {iso(when)}, obrázok {img.size[0]}×{img.size[1]}, {len(body)//1024} kB, bbox {bbox}")
    return when, key, body, bbox


def missing(files, old):
    """Súbory, ktorých čas ešte nie je v manifeste; najnovšie najprv, najviac MAX_NEW_PER_RUN."""
    have = {f.get("time") for f in (old or {}).get("frames", [])}
    todo = [(t, u) for t, u in files if iso(t) not in have]
    return sorted(todo, reverse=True)[:MAX_NEW_PER_RUN]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="lokálny HDF5 súbor namiesto sťahovania")
    ap.add_argument("--local", help="zapísať do priečinka namiesto R2")
    ap.add_argument("--format", default="webp", choices=["webp", "png"])
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    ctype = "image/webp" if a.format == "webp" else "image/png"

    # --- úložisko: lokálny priečinok alebo Cloudflare R2 ---
    if a.local:
        os.makedirs(os.path.join(a.local, "frames"), exist_ok=True)
        mpath = os.path.join(a.local, "manifest.json")
        base = os.environ.get("R2_PUBLIC_BASE", "https://radar.example.sk").rstrip("/")
        old = json.load(open(mpath)) if os.path.exists(mpath) else None
        def put(key, body, ct, cc):
            open(os.path.join(a.local, key), "wb").write(body)
    else:
        import boto3
        s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )
        bucket, base = os.environ["R2_BUCKET"], os.environ["R2_PUBLIC_BASE"].rstrip("/")
        try:
            old = json.loads(s3.get_object(Bucket=bucket, Key="manifest.json")["Body"].read())
        except Exception:
            old = None
        def put(key, body, ct, cc):
            s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType=ct, CacheControl=cc)

    # --- ktoré snímky spracovať ---
    if a.file:
        jobs = [(None, a.file)]
    else:
        files = recent_files(now)
        if not files:
            return give_up("Server SHMÚ neodpovedá alebo nemá nové snímky.", old, now)
        jobs = missing(files, old)
        if not jobs:
            print("manifest je aktuálny, nič nové")
    new_frames, bbox, newest = [], None, now
    started = time.monotonic()
    for t, src in jobs:
        if time.monotonic() - started > WORK_LIMIT_S:
            print("čas na tento beh sa minul, zvyšné snímky doplní ďalší", file=sys.stderr)
            break
        try:
            raw = open(src, "rb").read() if a.file else http_get(src, timeout=30)
            when, key, body, bbox = render(raw, a.format)
        except Exception as e:  # jeden pokazený súbor nesmie zastaviť ostatné
            print(f"preskakujem {src}: {e}", file=sys.stderr)
            continue
        put(key, body, ctype, "public, max-age=86400, immutable")
        new_frames.append({"time": iso(when), "url": f"{base}/{key}"})
        newest = max(newest, when)
    if jobs and not new_frames:
        if a.file:
            raise SystemExit("Snímku sa nepodarilo spracovať.")
        return give_up("Žiadnu novú snímku sa nepodarilo spracovať.", old, now)

    m = update_manifest(old, new_frames, bbox, newest)
    if new_frames or old is None:
        body = json.dumps(m, ensure_ascii=False, indent=1 if a.local else None).encode()
        put("manifest.json", body, "application/json; charset=utf-8", "public, max-age=60")
    print(f"nových snímok {len(new_frames)}, v manifeste {len(m['frames'])}")
    if a.local:
        print("zapísané do", a.local)
        return

    # upratanie: obrázky staršie ako DELETE_AFTER_H hodín
    cutoff = now - dt.timedelta(hours=DELETE_AFTER_H)
    keep = {f["url"].rsplit("/", 2)[-2] + "/" + f["url"].rsplit("/", 1)[-1] for f in m["frames"]}
    old_keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="frames/"):
        for o in page.get("Contents", []):
            if o["Key"] not in keep and o["LastModified"] < cutoff:
                old_keys.append({"Key": o["Key"]})
    for i in range(0, len(old_keys), 1000):
        s3.delete_objects(Bucket=bucket, Delete={"Objects": old_keys[i:i + 1000]})
    print(f"zmazaných starých obrázkov {len(old_keys)}")


if __name__ == "__main__":
    main()
