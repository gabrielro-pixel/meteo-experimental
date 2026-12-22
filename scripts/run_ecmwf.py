#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import shutil
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cfgrib
import metpy.calc as mpcalc
from metpy.plots import SkewT
from metpy.units import units
import numpy as np
from ecmwf.opendata import Client
from scipy.ndimage import gaussian_filter

# Recorte Centro-Sul: RS, SC, PR, SP, RJ, MG, ES, MS, GO e DF + margem sinótica
LON_MIN, LON_MAX = -63.0, -37.5
LAT_MIN, LAT_MAX = -36.0, -11.5
PAD = 1.5

PL_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
PL_PARAMS = ["gh", "t", "q", "u", "v"]
SFC_PARAMS_BASE = ["msl", "sp", "2t", "2d", "10u", "10v", "cape"]

CITIES = [
    ("laguna", "Laguna (SC)", -28.48, -48.78),
    ("chapeco", "Chapecó (SC)", -27.10, -52.61),
    ("florianopolis", "Florianópolis (SC)", -27.59, -48.55),
    ("curitiba", "Curitiba (PR)", -25.43, -49.27),
    ("cascavel", "Cascavel / Oeste (PR)", -24.96, -53.46),
    ("porto_alegre", "Porto Alegre (RS)", -30.03, -51.23),
    ("sao_paulo", "São Paulo (SP)", -23.55, -46.63),
    ("campo_grande", "Campo Grande (MS)", -20.47, -54.62),
    ("belo_horizonte", "Belo Horizonte (MG)", -19.92, -43.94),
    ("rio_de_janeiro", "Rio de Janeiro (RJ)", -22.91, -43.17),
    ("vitoria", "Vitória (ES)", -20.32, -40.34),
    ("goiania_df", "Goiânia / DF", -16.68, -49.26),
]

MAP_DEFS = [
    ("mslp_prec", "MSLP + Chuva"),
    ("h500_vort", "500 hPa Cavado & Vort"),
    ("jet200", "200 hPa Jato"),
    ("jbn850", "850 hPa JBN & θe"),
    ("cape_shear", "MUCAPE + Shear 0–6km"),
    ("scp_srh", "SCP (HS) + SRH 0–3km"),
]

BRT = timezone(timedelta(hours=-3))


import signal

MIRRORS = ("azure", "google", "aws", "ecmwf")


class MirrorTimeout(BaseException):
    pass


def _on_alarm(signum, frame):
    raise MirrorTimeout("Tempo limite excedido no espelho")


def get_latest_with_mirrors(latest_req, timeout_s=30):
    signal.signal(signal.SIGALRM, _on_alarm)
    last_err = None
    for src in MIRRORS:
        signal.alarm(timeout_s)
        try:
            c = Client(source=src, model="ifs", resol="0p25")
            dt = c.latest(**latest_req)
            signal.alarm(0)
            return dt, src
        except (Exception, MirrorTimeout) as exc:
            signal.alarm(0)
            print(f"  [Aviso] latest() falhou em {src}: {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"Nenhum espelho ECMWF respondeu a latest(): {last_err}")

def extract_grib_dict(path):
    out = {}
    alias = {"t2m": "2t", "d2m": "2d", "u10": "10u", "v10": "10v"}
    dsets = cfgrib.open_datasets(path, backend_kwargs={"indexpath": ""})
    for ds in dsets:
        lat = np.asarray(ds["latitude"].values, dtype=float)
        lon = np.asarray(ds["longitude"].values, dtype=float)
        lon = ((lon + 180.0) % 360.0) - 180.0
        lon_order = np.argsort(lon)
        lon_s = lon[lon_order]
        lat_order = np.argsort(lat)
        lat_s = lat[lat_order]

        lat_mask = (lat_s >= LAT_MIN - PAD) & (lat_s <= LAT_MAX + PAD)
        lon_mask = (lon_s >= LON_MIN - PAD) & (lon_s <= LON_MAX + PAD)

        lat_sub = lat_s[lat_mask]
        lon_sub = lon_s[lon_mask]

        for vname, da in ds.data_vars.items():
            short = str(da.attrs.get("GRIB_shortName", vname)).strip()
            short = alias.get(short, short)
            arr = np.asarray(da.values, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[lat_order, :][:, lon_order]
                arr = arr[np.ix_(lat_mask, lon_mask)]
                out[short] = (lat_sub, lon_sub, arr)
            elif arr.ndim == 3 and "isobaricInhPa" in da.dims:
                levs = np.asarray(ds["isobaricInhPa"].values, dtype=float)
                lev_order = np.argsort(levs)[::-1]  # 1000 -> 100 hPa
                arr = arr[lev_order][:, lat_order, :][:, :, lon_order]
                arr = arr[:, lat_mask, :][:, :, lon_mask]
                out[short] = (levs[lev_order], lat_sub, lon_sub, arr)
        ds.close()
    return out


import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import requests

ECMWF_MIRRORS = (
    ("google", "https://storage.googleapis.com/ecmwf-open-data"),
    ("azure",  "https://ai4edataeuwest.blob.core.windows.net/ecmwf"),
    ("aws",    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"),
    ("ecmwf",  "https://data.ecmwf.int/forecasts"),
)

_HTTP_HEADERS = {"User-Agent": "meteo-experimental/1.0"}
_MIRROR_LOCK = threading.Lock()
_MIRROR_FAILS = {}


def _ecmwf_url(base, date_str, hh_str, step, ext):
    return f"{base}/{date_str}/{hh_str}z/ifs/0p25/oper/{date_str}{hh_str}0000-{step}h-oper-fc.{ext}"


def _record_mirror_fail(name):
    with _MIRROR_LOCK:
        _MIRROR_FAILS[name] = _MIRROR_FAILS.get(name, 0) + 1


def _record_mirror_ok(name):
    with _MIRROR_LOCK:
        _MIRROR_FAILS[name] = 0


def _ordered_mirrors(preferred=None):
    with _MIRROR_LOCK:
        healthy = [(n, u) for n, u in ECMWF_MIRRORS if _MIRROR_FAILS.get(n, 0) < 3]
    if not healthy:
        healthy = list(ECMWF_MIRRORS)
    if preferred:
        healthy.sort(key=lambda x: 0 if x[0] == preferred else 1)
    return healthy


def _parse_index(text):
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def _select_index_entries(entries, levtype, params, levels=None):
    wanted_params = {str(x) for x in params}
    wanted_levels = {str(x) for x in levels} if levels is not None else None
    selected = []
    seen = set()
    for e in entries:
        if e.get("levtype") != levtype:
            continue
        if e.get("stream") not in (None, "oper"):
            continue
        if e.get("type") not in (None, "fc"):
            continue
        par = str(e.get("param", ""))
        if par not in wanted_params:
            continue
        lev = str(e.get("levelist", "")) if wanted_levels is not None else ""
        if wanted_levels is not None and lev not in wanted_levels:
            continue
        if "_offset" not in e or "_length" not in e:
            continue
        key = (par, lev)
        if key in seen:
            continue
        seen.add(key)
        selected.append((int(e["_offset"]), int(e["_length"]), par, lev))
    selected.sort(key=lambda x: x[0])
    return selected


def _group_ranges(selected, max_gap=262144, max_group_bytes=12 * 1024 * 1024):
    groups = []
    for off, length, par, lev in selected:
        end = off + length
        if not groups:
            groups.append([off, end, [(off, length)]])
        else:
            g_start, g_end, items = groups[-1]
            if off <= g_end + max_gap and (end - g_start) <= max_group_bytes:
                groups[-1][1] = max(g_end, end)
                items.append((off, length))
            else:
                groups.append([off, end, [(off, length)]])
    return groups


def _fetch_range_bytes(session, url, start, end, max_secs=35.0, min_bps=30000.0):
    expected = end - start
    headers = dict(_HTTP_HEADERS)
    headers["Range"] = f"bytes={start}-{end - 1}"
    t0 = time.monotonic()
    with session.get(url, headers=headers, stream=True, timeout=(8, 15)) as r:
        if r.status_code != 206:
            raise RuntimeError(f"HTTP {r.status_code} (esperava 206)")
        buf = bytearray()
        for chunk in r.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            elapsed = time.monotonic() - t0
            if elapsed > max_secs:
                raise RuntimeError(f"Tempo limite {elapsed:.1f}s excedido")
            if elapsed > 6.0 and (len(buf) / elapsed) < min_bps:
                raise RuntimeError(f"Taxa baixa ({len(buf) / elapsed / 1024:.1f} kB/s)")
    if len(buf) != expected:
        raise RuntimeError(f"Bloco incompleto ({len(buf)}/{expected})")
    return bytes(buf)


def _find_latest_cycle(cycle_opt, max_step):
    now = datetime.now(timezone.utc)
    base_dt = now.replace(minute=0, second=0, microsecond=0)
    base_dt = base_dt - timedelta(hours=base_dt.hour % 12)
    candidates = []
    for k in range(0, 6):
        dt = base_dt - timedelta(hours=12 * k)
        if cycle_opt in ("00", "12") and dt.hour != int(cycle_opt):
            continue
        candidates.append(dt)

    status_log = []
    session = requests.Session()
    session.headers.update(_HTTP_HEADERS)

    for dt in candidates:
        date_str = dt.strftime("%Y%m%d")
        hh_str = f"{dt.hour:02d}"
        for name, base in ECMWF_MIRRORS:
            idx_max = _ecmwf_url(base, date_str, hh_str, max_step, "index")
            idx_0 = _ecmwf_url(base, date_str, hh_str, 0, "index")
            try:
                r = session.get(idx_max, timeout=(6, 10))
                if r.status_code != 200:
                    status_log.append(f"{date_str} {hh_str}Z [{name}]: HTTP {r.status_code}")
                    continue
                entries = _parse_index(r.text)
                has_sfc = any(e.get("levtype") == "sfc" for e in entries)
                has_pl = any(e.get("levtype") == "pl" for e in entries)
                if not (has_sfc and has_pl):
                    status_log.append(f"{date_str} {hh_str}Z [{name}]: index incompleto")
                    continue
                r0 = session.get(idx_0, timeout=(6, 10))
                if r0.status_code != 200:
                    status_log.append(f"{date_str} {hh_str}Z [{name}]: f000 HTTP {r0.status_code}")
                    continue
                print(f"[ECMWF-HTTP] Ciclo completo encontrado: {date_str} {hh_str}Z via {name}", flush=True)
                return dt, name
            except Exception as exc:
                status_log.append(f"{date_str} {hh_str}Z [{name}]: {exc}")

    detalhe = "\n  ".join(status_log[:20])
    raise RuntimeError(f"Nenhum espelho ECMWF respondeu com ciclo completo:\n  {detalhe}")


def _download_step_gribs(step, date_str, hh_str, preferred_src, cache_dir):
    sfc_grib = os.path.join(cache_dir, f"sfc_{step:03d}.grib2")
    pl_grib = os.path.join(cache_dir, f"pl_{step:03d}.grib2")
    sfc_params = list(SFC_PARAMS_BASE) + (["tp"] if step > 0 else [])

    session = requests.Session()
    session.headers.update(_HTTP_HEADERS)
    last_errors = []

    for name, base in _ordered_mirrors(preferred_src):
        idx_url = _ecmwf_url(base, date_str, hh_str, step, "index")
        grib_url = _ecmwf_url(base, date_str, hh_str, step, "grib2")
        try:
            ri = session.get(idx_url, timeout=(6, 12))
            if ri.status_code != 200:
                raise RuntimeError(f"index HTTP {ri.status_code}")
            entries = _parse_index(ri.text)
            sel_sfc = _select_index_entries(entries, "sfc", sfc_params)
            sel_pl = _select_index_entries(entries, "pl", PL_PARAMS, PL_LEVELS)
            if not sel_sfc or not sel_pl:
                raise RuntimeError(f"campos ausentes no index (sfc={len(sel_sfc)}, pl={len(sel_pl)})")

            for out_path, sel in ((sfc_grib, sel_sfc), (pl_grib, sel_pl)):
                groups = _group_ranges(sel)
                with open(out_path, "wb") as fout:
                    for g_start, g_end, items in groups:
                        blob = _fetch_range_bytes(session, grib_url, g_start, g_end)
                        for off, length in items:
                            fout.write(blob[off - g_start : off - g_start + length])

            _record_mirror_ok(name)
            return step, sfc_grib, pl_grib, name
        except Exception as exc:
            _record_mirror_fail(name)
            last_errors.append(f"{name}: {exc}")
            print(f"  [Aviso] f{step:03d} falhou em {name} ({exc}); trocando espelho...", flush=True)
            for tmp_p in (sfc_grib, pl_grib):
                if os.path.exists(tmp_p):
                    try:
                        os.remove(tmp_p)
                    except OSError:
                        pass

    raise RuntimeError(f"f{step:03d} falhou em todos os espelhos: {' | '.join(last_errors)}")


def _gribs_to_npz(step, sfc_grib, pl_grib, cache_dir):
    sfc = extract_grib_dict(sfc_grib)
    pl = extract_grib_dict(pl_grib)
    for tmp_p in (sfc_grib, pl_grib):
        if os.path.exists(tmp_p):
            os.remove(tmp_p)

    lat, lon, msl = sfc["msl"]
    sp = sfc["sp"][2]
    t2 = sfc["2t"][2]
    d2 = sfc["2d"][2]
    u10 = sfc["10u"][2]
    v10 = sfc["10v"][2]
    mucape = sfc["cape"][2] if "cape" in sfc else np.zeros_like(msl)
    tp_mm = np.maximum(sfc["tp"][2] * 1000.0, 0.0) if (step > 0 and "tp" in sfc) else np.zeros_like(msl)

    levs, _, _, gh = pl["gh"]
    t_pl = pl["t"][3]
    q_pl = pl["q"][3]
    u_pl = pl["u"][3]
    v_pl = pl["v"][3]

    npz_path = os.path.join(cache_dir, f"f{step:03d}.npz")
    np.savez(
        npz_path,
        lat=lat, lon=lon, levs=levs,
        msl=msl, sp=sp, t2=t2, d2=d2, u10=u10, v10=v10,
        mucape=mucape, tp_mm=tp_mm,
        gh=gh, t_pl=t_pl, q_pl=q_pl, u_pl=u_pl, v_pl=v_pl,
    )
    return npz_path


def download_and_cache(cycle_opt, max_step, step_h, cache_dir, workers=4):
    os.makedirs(cache_dir, exist_ok=True)
    init_dt, active_src = _find_latest_cycle(cycle_opt, max_step)
    date_str = init_dt.strftime("%Y%m%d")
    hh_str = f"{init_dt.hour:02d}"
    if step_h == 3:
        steps = list(range(0, min(max_step, 144) + 1, 3))
        if max_step > 144:
            steps.extend(range(150, max_step + 1, 6))
    else:
        steps = list(range(0, max_step + 1, step_h))

    print(f"[ECMWF-HTTP] 0.25° | Ciclo={date_str} {hh_str}Z | 0..{max_step}h (passo {step_h}h) | sem multiurl", flush=True)

    # Valida velocidade real no f000 antes de baixar o restante
    s0, sfc0, pl0, active_src = _download_step_gribs(steps[0], date_str, hh_str, active_src, cache_dir)
    npz0 = _gribs_to_npz(s0, sfc0, pl0, cache_dir)
    print(f"  -> f{s0:03d} OK via {active_src}", flush=True)
    step_files = [(s0, npz0)]

    # Baixa os demais com 2 threads (compartilha disjuntor) e extrai GRIB na thread principal
    dl_workers = max(1, min(int(workers), 3))
    with ThreadPoolExecutor(max_workers=dl_workers) as ex:
        futs = [
            ex.submit(_download_step_gribs, st, date_str, hh_str, active_src, cache_dir)
            for st in steps[1:]
        ]
        for fut in as_completed(futs):
            st, sfc_p, pl_p, used_src = fut.result()
            npz_p = _gribs_to_npz(st, sfc_p, pl_p, cache_dir)
            active_src = used_src
            print(f"  -> f{st:03d} OK via {used_src}", flush=True)
            step_files.append((st, npz_p))

    step_files.sort(key=lambda x: x[0])
    return init_dt, step_files

def interp_height_3d(z_stack, var_stack, target_z):
    K, Y, X = z_stack.shape
    out = np.full((Y, X), np.nan, dtype=np.float32)
    below = target_z <= z_stack[0]
    out[below] = var_stack[0][below]
    above = target_z >= z_stack[-1]
    out[above] = var_stack[-1][above]
    for k in range(K - 1):
        z0, z1 = z_stack[k], z_stack[k + 1]
        m = (target_z >= z0) & (target_z <= z1) & np.isnan(out)
        if np.any(m):
            w = (target_z - z0[m]) / np.maximum(z1[m] - z0[m], 1e-3)
            out[m] = var_stack[k][m] + w * (var_stack[k + 1][m] - var_stack[k][m])
    return out


def compute_severe_2d(levs, sp_pa, u10, v10, gh, u_pl, v_pl, mucape):
    sp_hpa = sp_pa / 100.0
    Y, X = sp_hpa.shape
    K = len(levs)

    h_sfc = np.full((Y, X), np.nan, dtype=np.float32)
    m0 = sp_hpa >= levs[0]
    h_sfc[m0] = gh[0][m0] - (sp_hpa[m0] - levs[0]) * 8.5
    for k in range(K - 1):
        p0, p1 = levs[k], levs[k + 1]
        m = (sp_hpa <= p0) & (sp_hpa >= p1) & np.isnan(h_sfc)
        if np.any(m):
            w = (p0 - sp_hpa[m]) / max(p0 - p1, 1e-3)
            h_sfc[m] = gh[k][m] + w * (gh[k + 1][m] - gh[k][m])
    h_sfc = np.where(np.isnan(h_sfc), 0.0, np.maximum(h_sfc, 0.0))

    z_agl_pl = gh - h_sfc[None, :, :]
    z_list = [np.full((Y, X), 10.0, dtype=np.float32)]
    u_list = [u10.astype(np.float32)]
    v_list = [v10.astype(np.float32)]
    for k in range(K):
        zk = np.maximum(z_agl_pl[k], 10.0 + (k + 1) * 0.5)
        above = z_agl_pl[k] > 25.0
        z_list.append(zk)
        u_list.append(np.where(above, u_pl[k], u10))
        v_list.append(np.where(above, v_pl[k], v10))

    z_stack = np.stack(z_list, axis=0)
    u_stack = np.stack(u_list, axis=0)
    v_stack = np.stack(v_list, axis=0)

    hs = np.arange(0.0, 6001.0, 500.0)
    u_h = np.stack([u10 if h == 0 else interp_height_3d(z_stack, u_stack, h) for h in hs], axis=0)
    v_h = np.stack([v10 if h == 0 else interp_height_3d(z_stack, v_stack, h) for h in hs], axis=0)

    du6 = u_h[-1] - u_h[0]
    dv6 = v_h[-1] - v_h[0]
    shr6_ms = np.hypot(du6, dv6)
    shr6_kt = shr6_ms * 1.94384

    u_mean = np.mean(u_h, axis=0)
    v_mean = np.mean(v_h, axis=0)
    mag = np.maximum(shr6_ms, 1e-3)
    # Hemisfério Sul: Left-Mover (LM) desvia 7.5 m/s para a ESQUERDA do cisalhamento
    lm_u = u_mean - (dv6 / mag) * 7.5
    lm_v = v_mean + (du6 / mag) * 7.5

    srh3 = np.zeros((Y, X), dtype=np.float32)
    for i in range(6):
        srh3 += (u_h[i + 1] - lm_u) * (v_h[i] - lm_v) - (u_h[i] - lm_u) * (v_h[i + 1] - lm_v)

    srh3_hs = np.maximum(-srh3, 0.0)
    shr_term = np.where(shr6_ms < 10.0, 0.0, np.minimum(shr6_ms / 20.0, 1.0))
    scp_hs = (np.maximum(mucape, 0.0) / 1000.0) * (srh3_hs / 50.0) * shr_term

    return shr6_kt, du6 * 1.94384, dv6 * 1.94384, srh3, scp_hs, h_sfc


_GEOMS = None


import subprocess
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable

BRAND_TITLE = "Meteo Experimental • ECMWF IFS 0.25°"
BRAND_WATERMARK = "meteo-experimental • ECMWF IFS"

DIAS_PT = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
MESES_PT = ["", "JAN", "FEV", "MAR", "ABR", "MAI", "JUN", "JUL", "AGO", "SET", "OUT", "NOV", "DEZ"]

CITY_OFFSETS = {
    "laguna": (0.24, -0.22, "left"),
    "florianopolis": (0.24, 0.16, "left"),
    "chapeco": (-0.24, 0.10, "right"),
    "curitiba": (-0.24, 0.14, "right"),
    "cascavel": (-0.24, 0.14, "right"),
    "porto_alegre": (-0.24, -0.22, "right"),
    "sao_paulo": (-0.24, 0.16, "right"),
    "campo_grande": (0.24, 0.12, "left"),
    "belo_horizonte": (-0.24, 0.16, "right"),
    "rio_de_janeiro": (0.24, -0.20, "left"),
    "vitoria": (0.24, 0.08, "left"),
    "goiania_df": (0.24, 0.12, "left"),
}


def fmt_sigma_utc(dt):
    return f"{dt:%H}Z {DIAS_PT[dt.weekday()]} {dt:%d}{MESES_PT[dt.month]}{dt:%Y}"


def build_smooth_scale(anchors, anchor_colors, sub=4):
    levels = []
    colors = []
    rgb = [np.array(mcolors.to_rgb(c)) for c in anchor_colors]
    for i in range(len(anchors) - 1):
        a0, a1 = anchors[i], anchors[i + 1]
        c0, c1 = rgb[i], rgb[i + 1]
        for j in range(sub):
            levels.append(a0 + (a1 - a0) * (j / sub))
            t = (j + 0.5) / sub
            colors.append(tuple(c0 + (c1 - c0) * t))
    levels.append(anchors[-1])
    cmap = ListedColormap(colors)
    cmap.set_over(anchor_colors[-1])
    cmap.set_under(anchor_colors[0])
    norm = BoundaryNorm(levels, len(colors))
    return levels, cmap, norm


# Mesmas paletas base do wrf-sc
RAIN_TICKS = [0.5, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150]
RAIN_ANCHOR_COLS = [
    "#cfe8fc", "#8cc8fa", "#469cf5", "#1c66e6", "#1bc954", "#0e9933",
    "#f2e229", "#f59e1d", "#ed5118", "#cc1424", "#8f1266", "#4f0840",
]
RAIN_LVLS, RAIN_CMAP, RAIN_NORM = build_smooth_scale(RAIN_TICKS, RAIN_ANCHOR_COLS, sub=4)

CAPE_TICKS = [500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4000, 5000]
CAPE_ANCHOR_COLS = [
    "#93c5fd", "#38bdf8", "#34d399", "#a3e635", "#facc15",
    "#fb923c", "#f97316", "#ef4444", "#b91c1c", "#a855f7", "#701a75",
]
CAPE_LVLS, CAPE_CMAP, CAPE_NORM = build_smooth_scale(CAPE_TICKS, CAPE_ANCHOR_COLS, sub=4)

VORT_TICKS = [2, 4, 6, 8, 10, 12, 16, 20, 24]
VORT_ANCHOR_COLS = [
    "#fef08a", "#fde047", "#facc15", "#fb923c", "#f97316",
    "#ef4444", "#dc2626", "#991b1b", "#6b21a8",
]
VORT_LVLS, VORT_CMAP, VORT_NORM = build_smooth_scale(VORT_TICKS, VORT_ANCHOR_COLS, sub=4)

JET_TICKS = [50, 65, 80, 95, 110, 125, 140, 160, 180]
JET_ANCHOR_COLS = [
    "#bae6fd", "#38bdf8", "#2563eb", "#4f46e5", "#7c3aed",
    "#a855f7", "#d946ef", "#e11d48", "#881337",
]
JET_LVLS, JET_CMAP, JET_NORM = build_smooth_scale(JET_TICKS, JET_ANCHOR_COLS, sub=4)

JBN_TICKS = [20, 25, 30, 35, 40, 45, 50, 60, 70]
JBN_ANCHOR_COLS = [
    "#d1fae5", "#6ee7b7", "#2dd4bf", "#0ea5e9", "#2563eb",
    "#4f46e5", "#7c3aed", "#9333ea", "#581c87",
]
JBN_LVLS, JBN_CMAP, JBN_NORM = build_smooth_scale(JBN_TICKS, JBN_ANCHOR_COLS, sub=4)

SCP_TICKS = [0.5, 1, 2, 4, 6, 8, 10, 12, 16]
SCP_ANCHOR_COLS = [
    "#fef08a", "#facc15", "#fb923c", "#f97316", "#ef4444",
    "#dc2626", "#be123c", "#9333ea", "#4c1d95",
]
SCP_LVLS, SCP_CMAP, SCP_NORM = build_smooth_scale(SCP_TICKS, SCP_ANCHOR_COLS, sub=4)

# === Paleta Severa Profissional (unificada com WRF-SC) ===
def _build_severe_scale(ticks, sub=8):
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
    stops = [
        (0.00, "#cccccc"),
        (0.07, "#828282"),
        (0.11, "#626e75"),
        (0.14, "#00d4ff"),
        (0.18, "#00d98b"),
        (0.23, "#30e61c"),
        (0.30, "#f5f500"),
        (0.38, "#ff9900"),
        (0.47, "#e60000"),
        (0.56, "#8c0000"),
        (0.64, "#4f000e"),
        (0.73, "#6e008f"),
        (0.82, "#b800e6"),
        (0.90, "#ff3df5"),
        (0.96, "#ffadff"),
        (1.00, "#ffffff"),
    ]
    base = LinearSegmentedColormap.from_list("severe_pro", stops, N=512)
    n_seg = len(ticks) - 1
    levels, colors = [], []
    for i in range(n_seg):
        a0, a1 = float(ticks[i]), float(ticks[i + 1])
        for j in range(sub):
            levels.append(a0 + (a1 - a0) * (j / sub))
            pos = (i + (j + 0.5) / sub) / n_seg
            colors.append(base(pos))
    levels.append(float(ticks[-1]))
    cmap = ListedColormap(colors)
    cmap.set_over("#ffffff")
    cmap.set_under("#cccccc")
    norm = BoundaryNorm(levels, len(colors))
    return levels, cmap, norm


CAPE_TICKS = [250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4250, 5000]
CAPE_LVLS, CAPE_CMAP, CAPE_NORM = _build_severe_scale(CAPE_TICKS, sub=8)

SCP_TICKS = [0.1, 0.5, 1, 2, 4, 6, 8, 12, 16, 20, 26, 32]
SCP_LVLS, SCP_CMAP, SCP_NORM = _build_severe_scale(SCP_TICKS, sub=8)



def get_geoms():
    global _GEOMS
    if _GEOMS is None:
        from shapely.geometry import box
        bbox = box(LON_MIN - 2.0, LAT_MIN - 2.0, LON_MAX + 2.0, LAT_MAX + 2.0)

        def clip_feat(feat):
            res = []
            for g in feat.geometries():
                if g.intersects(bbox):
                    try:
                        cg = g.intersection(bbox)
                        if not cg.is_empty:
                            res.append(cg)
                    except Exception:
                        res.append(g)
            return res

        states_feat = cfeature.NaturalEarthFeature(
            "cultural", "admin_1_states_provinces_lines", "10m", facecolor="none"
        )
        _GEOMS = {
            "lakes": clip_feat(cfeature.LAKES.with_scale("50m")),
            "coast": clip_feat(cfeature.COASTLINE.with_scale("50m")),
            "borders": clip_feat(cfeature.BORDERS.with_scale("50m")),
            "states": clip_feat(states_feat),
        }
    return _GEOMS


def _safe_clabel(ax, cs, fmt="%d", fontsize=7.6, color="#0f172a"):
    try:
        labels = ax.clabel(cs, fmt=fmt, fontsize=fontsize, colors=color, inline=True, inline_spacing=3)
        for t in labels:
            t.set_fontweight("bold")
            t.set_path_effects([pe.withStroke(linewidth=2.3, foreground="#ffffff", alpha=0.92)])
    except Exception:
        pass


def render_sigma_ecmwf_map(
    draw_fn,
    path,
    cmap,
    norm,
    ticks,
    var_label,
    init_dt,
    valid_brt,
    valid_utc,
    step,
    min_str,
    max_str,
):
    g = get_geoms()
    fig = plt.figure(figsize=(9.4, 9.8), facecolor="#ffffff")
    ax = fig.add_axes([0.075, 0.135, 0.87, 0.765], projection=ccrs.PlateCarree())
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.set_facecolor("#ffffff")

    ax.add_geometries(g["lakes"], ccrs.PlateCarree(), facecolor="#eef6ff", edgecolor="#94a3b8", linewidth=0.4, zorder=1.0)

    # Desenho do campo principal, contornos e barbelas
    draw_fn(ax)

    # Divisas limpas por cima do preenchimento
    ax.add_geometries(g["states"], ccrs.PlateCarree(), facecolor="none", edgecolor="#64748b", linewidth=0.65, zorder=6.0)
    ax.add_geometries(g["coast"], ccrs.PlateCarree(), facecolor="none", edgecolor="#334155", linewidth=0.95, zorder=6.2)
    ax.add_geometries(g["borders"], ccrs.PlateCarree(), facecolor="none", edgecolor="#1e293b", linewidth=1.15, zorder=6.4)

    gl = ax.gridlines(draw_labels=True, linewidth=0.45, color="#cbd5e1", alpha=0.85, linestyle="--", zorder=5.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8.2, "color": "#475569"}
    gl.ylabel_style = {"size": 8.2, "color": "#475569"}

    for cid, cname, clat, clon in CITIES:
        short_c = cname.split("(")[0].split("/")[0].strip()
        dlon, dlat, ha = CITY_OFFSETS.get(cid, (0.22, 0.10, "left"))
        ax.plot(clon, clat, "o", markersize=3.2, color="#111827", mec="#ffffff", mew=0.8, zorder=8.0)
        ax.text(
            clon + dlon, clat + dlat, short_c,
            fontsize=7.3, fontweight="semibold", color="#111827", ha=ha, va="center", zorder=8.2,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="#ffffff", alpha=0.95)],
        )

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(0.95)

    # Marca d'água discreta no canto inferior esquerdo do mapa
    ax.text(
        0.012, 0.014, BRAND_WATERMARK, transform=ax.transAxes,
        fontsize=7.5, fontweight="bold", color="#334155", alpha=0.58, zorder=9.0,
        path_effects=[pe.withStroke(linewidth=2.0, foreground="#ffffff", alpha=0.85)],
    )

    fig.canvas.draw()
    pos = ax.get_position()

    # Cabeçalho limpo estilo Sigma alinhado com a borda do mapa
    fig.text(pos.x0, pos.y1 + 0.052, BRAND_TITLE, ha="left", va="bottom", fontsize=11.4, fontweight="bold", color="#0f172a")
    fig.text(pos.x0, pos.y1 + 0.020, var_label, ha="left", va="bottom", fontsize=9.1, fontweight="semibold", color="#334155")

    fig.text(pos.x1, pos.y1 + 0.052, f"Rodada: {fmt_sigma_utc(init_dt)}", ha="right", va="bottom", fontsize=8.8, color="#334155")
    fig.text(
        pos.x1, pos.y1 + 0.020,
        f"Válido: {valid_brt:%d/%m/%Y %H:%M} BRT ({valid_utc:%H}Z)  •  F+{step:03d}h",
        ha="right", va="bottom", fontsize=9.1, fontweight="bold", color="#0f172a",
    )

    # Barra de cores horizontal na base + blocos MIN/MAX
    cax = fig.add_axes([pos.x0, 0.044, pos.width * 0.80, 0.022])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks, spacing="uniform", extend="max")
    cb.outline.set_edgecolor("#475569")
    cb.outline.set_linewidth(0.7)
    cb.ax.tick_params(labelsize=7.8, colors="#1e293b", length=3, width=0.7, pad=2)
    tick_labels = [f"{t:g}" for t in ticks]
    cb.ax.set_xticklabels(tick_labels)

    fig.text(pos.x1, 0.065, f"MIN: {min_str}", ha="right", va="center", fontsize=8.9, fontweight="bold", color="#111827")
    fig.text(pos.x1, 0.041, f"MAX: {max_str}", ha="right", va="center", fontsize=8.9, fontweight="bold", color="#111827")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="#ffffff")
    plt.close(fig)


def plot_sounding_city(data, h_sfc_grid, cid, cname, clat, clon, step, out_dir, valid_brt, valid_utc):
    BG = "#060912"
    CARD_BG = "#0f172a"
    CARD_EC = "#1e293b"
    TXT = "#f1f5f9"
    MUTED = "#94a3b8"
    HALO = [pe.withStroke(linewidth=2.4, foreground=BG)]

    lat, lon, levs = data["lat"], data["lon"], data["levs"]
    iy = int(np.argmin(np.abs(lat - clat)))
    ix = int(np.argmin(np.abs(lon - clon)))

    sp_hpa = float(data["sp"][iy, ix]) / 100.0
    t2_c = float(data["t2"][iy, ix]) - 273.15
    td2_c = min(float(data["d2"][iy, ix]) - 273.15, t2_c)
    u10_kt = float(data["u10"][iy, ix]) * 1.94384
    v10_kt = float(data["v10"][iy, ix]) * 1.94384
    h_pt = float(h_sfc_grid[iy, ix])
    mucape_ec = float(data["mucape"][iy, ix])

    gh_col = np.asarray(data["gh"][:, iy, ix], dtype=float)
    t_col = np.asarray(data["t_pl"][:, iy, ix], dtype=float) - 273.15
    q_col = np.maximum(np.asarray(data["q_pl"][:, iy, ix], dtype=float), 1e-7)
    u_col = np.asarray(data["u_pl"][:, iy, ix], dtype=float) * 1.94384
    v_col = np.asarray(data["v_pl"][:, iy, ix], dtype=float) * 1.94384

    e_col = (levs * q_col) / (0.622 + 0.378 * q_col)
    td_col = np.minimum(mpcalc.dewpoint(e_col * units.hPa).to("degC").magnitude, t_col)

    keep = (levs < sp_hpa - 8.0) & (gh_col > h_pt + 35.0)
    p_hpa = np.concatenate([[sp_hpa], levs[keep]])
    t_c = np.concatenate([[t2_c], t_col[keep]])
    td_c = np.concatenate([[td2_c], td_col[keep]])
    z_agl = np.concatenate([[10.0], gh_col[keep] - h_pt])
    uk = np.concatenate([[u10_kt], u_col[keep]])
    vk = np.concatenate([[v10_kt], v_col[keep]])

    for k in range(1, len(z_agl)):
        if z_agl[k] <= z_agl[k - 1]:
            z_agl[k] = z_agl[k - 1] + 50.0

    p_u, T_u, Td_u = p_hpa * units.hPa, t_c * units.degC, td_c * units.degC
    z_u, u_u, v_u = z_agl * units.meter, uk * units.knots, vk * units.knots

    fig = plt.figure(figsize=(13.6, 8.9), dpi=116, facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.42, 1.18], height_ratios=[1.02, 1.06], wspace=0.14, hspace=0.14)

    skew = SkewT(fig, rotation=45, subplot=gs[:, 0])
    skew.ax.set_facecolor(BG)
    for sp_s in skew.ax.spines.values():
        sp_s.set_edgecolor("#334155")
    skew.ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    skew.ax.grid(True, color="#1e293b", linewidth=0.65, alpha=0.85)

    skew.plot_dry_adiabats(color="#7f1d1d", alpha=0.38, linewidth=0.7)
    skew.plot_moist_adiabats(color="#14532d", alpha=0.38, linewidth=0.7)
    skew.plot_mixing_lines(color="#15803d", alpha=0.32, linewidth=0.7, linestyle="--")
    skew.ax.axvline(0, color="#38bdf8", linestyle="--", linewidth=1.0, alpha=0.78)
    skew.ax.axvline(-20, color="#60a5fa", linestyle=":", linewidth=1.0, alpha=0.72)

    skew.plot(p_u, T_u, "#ef4444", linewidth=2.3)
    skew.plot(p_u, Td_u, "#22c55e", linewidth=2.3)
    skew.plot_barbs(p_u, u_u, v_u, length=5.6, linewidth=0.85, xloc=1.0, barbcolor="#e2e8f0", flagcolor="#e2e8f0")

    skew.ax.set_ylim(1020, 100)
    skew.ax.set_xlim(-35, 42)
    skew.ax.set_xlabel("Temperatura (°C)", fontsize=9.5, color="#cbd5e1")
    skew.ax.set_ylabel("Pressão (hPa)", fontsize=9.5, color="#cbd5e1")

    trans_y = skew.ax.get_yaxis_transform()
    for h_km in (1, 3, 6, 9, 12):
        hm = h_km * 1000.0
        if z_agl[0] <= hm <= z_agl[-1]:
            p_hm = float(np.interp(hm, z_agl, p_hpa))
            if 105.0 <= p_hm <= 990.0:
                skew.ax.plot([0.0, 0.025], [p_hm, p_hm], color="#f87171", lw=1.0, transform=trans_y, alpha=0.85)
                skew.ax.text(0.032, p_hm, f"{h_km} km", color="#f87171", fontsize=7.6, fontweight="bold",
                             va="center", ha="left", transform=trans_y, path_effects=HALO)

    sbcape = sbcin = mlcape = mlcin = mucape = mucin = np.nan
    mllcl_m = lfc_m = el_m = pwat_mm = np.nan
    mllcl_p_val = lfc_p_val = el_p_val = np.nan
    shr01 = shr03 = shr06 = srh1_lm = srh3_lm = crit_ang = np.nan
    scp_val = stp_val = 0.0
    lm = rm = None

    try:
        prof = mpcalc.parcel_profile(p_u, T_u[0], Td_u[0]).to("degC")
        skew.plot(p_u, prof, color="#f8fafc", linestyle="--", linewidth=1.35, alpha=0.92)
        skew.shade_cape(p_u, T_u, prof, facecolor="#ef4444", alpha=0.22)
        skew.shade_cin(p_u, T_u, prof, facecolor="#38bdf8", alpha=0.18)
        c, ci = mpcalc.surface_based_cape_cin(p_u, T_u, Td_u)
        sbcape, sbcin = float(c.magnitude), float(ci.magnitude)
    except Exception:
        pass

    try:
        c, ci = mpcalc.mixed_layer_cape_cin(p_u, T_u, Td_u, depth=100 * units.hPa)
        mlcape, mlcin = float(c.magnitude), float(ci.magnitude)
        ml_t, ml_td = mpcalc.mixed_layer(p_u, T_u, Td_u, depth=100 * units.hPa)
        mllcl_p, _ = mpcalc.lcl(p_u[0], ml_t, ml_td)
        mllcl_p_val = float(mllcl_p.magnitude)
        mllcl_m = float(np.interp(-mllcl_p_val, -p_hpa, z_agl))
    except Exception:
        pass

    try:
        c, ci = mpcalc.most_unstable_cape_cin(p_u, T_u, Td_u)
        mucape, mucin = float(c.magnitude), float(ci.magnitude)
    except Exception:
        mucape = mucape_ec

    try:
        lfc_p, _ = mpcalc.lfc(p_u, T_u, Td_u)
        if np.isfinite(lfc_p.magnitude):
            lfc_p_val = float(lfc_p.magnitude)
            lfc_m = float(np.interp(-lfc_p_val, -p_hpa, z_agl))
    except Exception:
        pass

    try:
        el_p, _ = mpcalc.el(p_u, T_u, Td_u)
        if np.isfinite(el_p.magnitude):
            el_p_val = float(el_p.magnitude)
            el_m = float(np.interp(-el_p_val, -p_hpa, z_agl))
    except Exception:
        pass

    try:
        pwat_mm = float(mpcalc.precipitable_water(p_u, Td_u).to("mm").magnitude)
    except Exception:
        pass

    t_0km, t_3km = np.interp([10.0, 3000.0], z_agl, t_c)
    lr03 = (t_0km - t_3km) / 3.0
    t_700, t_500 = np.interp([-700.0, -500.0], -p_hpa, t_c)
    z_700, z_500 = np.interp([-700.0, -500.0], -p_hpa, z_agl)
    lr75 = (t_700 - t_500) / max((z_500 - z_700) / 1000.0, 0.1)

    idx_0 = np.where(t_c <= 0.0)[0]
    z_0c = float(z_agl[idx_0[0]]) if len(idx_0) else np.nan
    p_0c = float(p_hpa[idx_0[0]]) if len(idx_0) else np.nan
    idx_m20 = np.where(t_c <= -20.0)[0]
    z_m20c = float(z_agl[idx_m20[0]]) if len(idx_m20) else np.nan
    p_m20c = float(p_hpa[idx_m20[0]]) if len(idx_m20) else np.nan

    for p_lvl, lbl, cor in (
        (mllcl_p_val, "MLLCL", "#4ade80"),
        (lfc_p_val, "LFC", "#facc15"),
        (el_p_val, "EL", "#e879f9"),
        (p_0c, f"0°C ({z_0c/1000:.1f} km)" if np.isfinite(z_0c) else "0°C", "#38bdf8"),
        (p_m20c, f"-20°C ({z_m20c/1000:.1f} km)" if np.isfinite(z_m20c) else "-20°C", "#60a5fa"),
    ):
        if np.isfinite(p_lvl) and 110.0 <= p_lvl <= 995.0:
            skew.ax.plot([0.85, 0.90], [p_lvl, p_lvl], color=cor, lw=1.1, transform=trans_y, alpha=0.9)
            skew.ax.text(0.84, p_lvl, lbl, color=cor, fontsize=7.5, fontweight="bold",
                         va="center", ha="right", transform=trans_y, path_effects=HALO)

    u850, v850 = np.interp(-850.0, -p_hpa, uk), np.interp(-850.0, -p_hpa, vk)
    u500, v500 = np.interp(-500.0, -p_hpa, uk), np.interp(-500.0, -p_hpa, vk)
    w850 = float(np.hypot(u850, v850))
    w500 = float(np.hypot(u500, v500))

    try:
        su1, sv1 = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=1 * units.km)
        su3, sv3 = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=3 * units.km)
        su6, sv6 = mpcalc.bulk_shear(p_u, u_u, v_u, height=z_u, depth=6 * units.km)
        shr01 = float(np.hypot(su1.magnitude, sv1.magnitude))
        shr03 = float(np.hypot(su3.magnitude, sv3.magnitude))
        shr06 = float(np.hypot(su6.magnitude, sv6.magnitude))
        rm, lm, _ = mpcalc.bunkers_storm_motion(p_u, u_u, v_u, z_u)
        _, _, s1 = mpcalc.storm_relative_helicity(z_u, u_u, v_u, 1 * units.km, storm_u=lm[0], storm_v=lm[1])
        _, _, s3 = mpcalc.storm_relative_helicity(z_u, u_u, v_u, 3 * units.km, storm_u=lm[0], storm_v=lm[1])
        srh1_lm, srh3_lm = float(s1.magnitude), float(s3.magnitude)
        try:
            crit_ang = float(mpcalc.critical_angle(p_u, u_u, v_u, z_u, lm[0], lm[1]).to("degree").magnitude)
        except Exception:
            pass

        mu_use = mucape_ec if np.isfinite(mucape_ec) and mucape_ec > 0 else (mucape if np.isfinite(mucape) else 0.0)
        if np.isfinite(shr06):
            shr6_ms = shr06 * 0.514444
            srh3_hs = max(-srh3_lm, 0.0)
            shr_scp = 0.0 if shr6_ms < 10.0 else min(shr6_ms / 20.0, 1.0)
            scp_val = (mu_use / 1000.0) * (srh3_hs / 50.0) * shr_scp
        if np.isfinite(mlcape) and np.isfinite(mllcl_m) and np.isfinite(shr06):
            shr6_ms = shr06 * 0.514444
            srh1_hs = max(-srh1_lm, 0.0)
            lcl_t = 1.0 if mllcl_m <= 1000.0 else (0.0 if mllcl_m >= 2000.0 else (2000.0 - mllcl_m) / 1000.0)
            shr_t = 0.0 if shr6_ms < 12.5 else (1.5 if shr6_ms > 30.0 else shr6_ms / 20.0)
            c_val = mlcin if np.isfinite(mlcin) else 0.0
            cin_t = 1.0 if c_val >= -50.0 else (0.0 if c_val <= -200.0 else (200.0 + c_val) / 150.0)
            stp_val = (mlcape / 1500.0) * lcl_t * (srh1_hs / 150.0) * shr_t * cin_t
    except Exception:
        pass

    # --- Hodógrafo escuro ---
    ax_h = fig.add_subplot(gs[0, 1])
    ax_h.set_facecolor(BG)
    for sp_s in ax_h.spines.values():
        sp_s.set_edgecolor("#334155")
    ax_h.set_xticks([])
    ax_h.set_yticks([])

    z_fine = np.arange(10.0, 10001.0, 100.0)
    uf = np.interp(z_fine, z_agl, uk)
    vf = np.interp(z_fine, z_agl, vk)

    pts_u = [0.0, float(np.min(uf)), float(np.max(uf))]
    pts_v = [0.0, float(np.min(vf)), float(np.max(vf))]
    if lm is not None:
        pts_u.append(float(lm[0].magnitude))
        pts_v.append(float(lm[1].magnitude))
    if rm is not None:
        pts_u.append(float(rm[0].magnitude))
        pts_v.append(float(rm[1].magnitude))

    cx = 0.5 * (min(pts_u) + max(pts_u))
    cy = 0.5 * (min(pts_v) + max(pts_v))
    half = max((max(pts_u) - min(pts_u)) * 0.62, (max(pts_v) - min(pts_v)) * 0.62, 28.0)

    ax_h.set_aspect("equal", adjustable="datalim")
    ax_h.set_xlim(cx - half, cx + half)
    ax_h.set_ylim(cy - half, cy + half)

    ax_h.axhline(0, color="#64748b", linewidth=1.0, zorder=2)
    ax_h.axvline(0, color="#64748b", linewidth=1.0, zorder=2)
    for r in range(10, 140, 10):
        ax_h.add_patch(Circle((0, 0), r, fill=False, edgecolor="#334155", linestyle=":", linewidth=0.85, zorder=1))
        for rx, ry, ha, va in ((r, -1.8, "center", "top"), (-r, -1.8, "center", "top"),
                               (1.6, r, "left", "center"), (1.6, -r, "left", "center")):
            ax_h.text(rx, ry, str(r), fontsize=7.0, color="#94a3b8", ha=ha, va=va,
                      clip_on=True, zorder=2, path_effects=HALO)

    lm_txt = "--"
    if lm is not None:
        lm_u_kt, lm_v_kt = float(lm[0].magnitude), float(lm[1].magnitude)
        lm_spd = float(np.hypot(lm_u_kt, lm_v_kt))
        lm_dir = (270.0 - np.degrees(np.arctan2(lm_v_kt, lm_u_kt))) % 360.0
        lm_txt = f"{lm_dir:03.0f}° / {lm_spd:.0f} kt"

        m01 = z_fine <= 1000.0
        ax_h.fill(np.concatenate([[lm_u_kt], uf[m01], [lm_u_kt]]),
                  np.concatenate([[lm_v_kt], vf[m01], [lm_v_kt]]),
                  color="#ec4899", alpha=0.18, zorder=3)
        ax_h.plot([lm_u_kt, uf[0]], [lm_v_kt, vf[0]], color="#f472b6", ls="--", lw=1.05, alpha=0.85, zorder=4)
        u_1k, v_1k = float(np.interp(1000.0, z_fine, uf)), float(np.interp(1000.0, z_fine, vf))
        ax_h.plot([lm_u_kt, u_1k], [lm_v_kt, v_1k], color="#f472b6", ls="--", lw=1.05, alpha=0.85, zorder=4)
        u_3k, v_3k = float(np.interp(3000.0, z_fine, uf)), float(np.interp(3000.0, z_fine, vf))
        ax_h.plot([lm_u_kt, u_3k], [lm_v_kt, v_3k], color="#94a3b8", ls=":", lw=0.85, alpha=0.65, zorder=4)

        ax_h.plot(lm_u_kt, lm_v_kt, "o", mfc="none", mec="#f8fafc", mew=1.6, markersize=6.8, zorder=8)
        ax_h.text(lm_u_kt + 2.2, lm_v_kt + 2.0, f"{lm_dir:03.0f}/{lm_spd:.0f} LM",
                  fontsize=7.8, fontweight="bold", color="#f8fafc", zorder=9, path_effects=HALO)

    if rm is not None:
        rm_u_kt, rm_v_kt = float(rm[0].magnitude), float(rm[1].magnitude)
        rm_spd = float(np.hypot(rm_u_kt, rm_v_kt))
        rm_dir = (270.0 - np.degrees(np.arctan2(rm_v_kt, rm_u_kt))) % 360.0
        ax_h.plot(rm_u_kt, rm_v_kt, "o", mfc="none", mec="#94a3b8", mew=1.2, markersize=5.2, zorder=7)
        ax_h.text(rm_u_kt + 2.0, rm_v_kt - 2.6, f"{rm_dir:03.0f}/{rm_spd:.0f} RM",
                  fontsize=7.2, color="#94a3b8", zorder=8, path_effects=HALO)

    for zmin, zmax, cor, lbl, lw in (
        (0, 1000, "#ff2a85", "0–1 km", 2.8),
        (1000, 3000, "#f97316", "1–3 km", 2.6),
        (3000, 6000, "#22c55e", "3–6 km", 2.4),
        (6000, 10000, "#38bdf8", "6–10 km", 2.1),
    ):
        mc = (z_fine >= zmin) & (z_fine <= zmax)
        ax_h.plot(uf[mc], vf[mc], color=cor, linewidth=lw, label=lbl, zorder=5)

    for h_km in (1, 2, 3, 5, 6, 8):
        uh, vh = float(np.interp(h_km * 1000.0, z_fine, uf)), float(np.interp(h_km * 1000.0, z_fine, vf))
        ax_h.plot(uh, vh, "o", mfc=BG, mec="#f8fafc", mew=1.0, markersize=4.6, zorder=7)
        ax_h.text(uh + 1.4, vh + 1.4, str(h_km), fontsize=6.9, fontweight="bold", color="#f8fafc", zorder=8, path_effects=HALO)

    if np.isfinite(crit_ang):
        ca_col = "#4ade80" if 70.0 <= crit_ang <= 110.0 else "#38bdf8"
        ax_h.text(0.03, 0.04, f"Ângulo Crítico (LM) = {crit_ang:.0f}°", transform=ax_h.transAxes,
                  fontsize=8.2, fontweight="bold", color=ca_col, va="bottom", ha="left", path_effects=HALO)

    leg = ax_h.legend(loc="upper right", fontsize=7.0, ncol=2, frameon=True,
                      facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", handlelength=1.4, columnspacing=0.9)
    leg.get_frame().set_alpha(0.88)
    ax_h.set_title("Hodógrafo 0–10 km (kt) • Bunkers LM & SRH 0–1 km (HS)", fontsize=9.2, fontweight="bold", color=TXT, pad=6)

    # --- 3 Cartões ---
    ax_p = fig.add_subplot(gs[1, 1])
    ax_p.set_facecolor(BG)
    ax_p.set_xlim(0, 1)
    ax_p.set_ylim(0, 1)
    ax_p.axis("off")

    def fmt(v, dec=0, suf=""):
        return f"{v:.{dec}f}{suf}" if np.isfinite(v) else "--"

    def card(y0, y1):
        ax_p.add_patch(FancyBboxPatch((0.02, y0), 0.96, y1 - y0,
                                      boxstyle="round,pad=0.012,rounding_size=0.022",
                                      facecolor=CARD_BG, edgecolor=CARD_EC, linewidth=1.0))

    def kv(x_lbl, x_val, y, lbl, val, val_color=TXT):
        ax_p.text(x_lbl, y, lbl, fontsize=8.1, color=MUTED, va="center", ha="left")
        ax_p.text(x_val, y, val, fontsize=8.3, color=val_color, fontweight="bold", va="center", ha="right")

    es2 = 6.112 * np.exp((17.67 * t2_c) / (t2_c + 243.5))
    e2 = 6.112 * np.exp((17.67 * td2_c) / (td2_c + 243.5))
    rh2 = float(np.clip(100.0 * e2 / es2, 0.0, 100.0))
    w10_kmh = float(np.hypot(u10_kt, v10_kt)) * 1.852
    z0_txt = f"{z_0c / 1000.0:.1f}" if np.isfinite(z_0c) else "--"
    zm20_txt = f"{z_m20c / 1000.0:.1f}" if np.isfinite(z_m20c) else "--"

    card(0.855, 0.985)
    ax_p.text(0.04, 0.962, f"SUPERFÍCIE  •  Elevação aprox.: {h_pt:.0f} m", fontsize=8.4, fontweight="bold", color="#38bdf8", va="center")
    kv(0.04, 0.32, 0.912, "Temp 2m", f"{t2_c:.1f} °C")
    kv(0.37, 0.66, 0.912, "Orvalho 2m", f"{td2_c:.1f} °C")
    kv(0.71, 0.96, 0.912, "UR", f"{rh2:.0f}%")
    kv(0.04, 0.47, 0.870, "Vento 10m", f"{w10_kmh:.1f} km/h")
    kv(0.53, 0.96, 0.870, "PWAT", fmt(pwat_mm, 1, " mm"))

    card(0.425, 0.815)
    ax_p.text(0.04, 0.796, f"TERMODINÂMICA  •  MUCAPE ECMWF: {mucape_ec:.0f} J/kg", fontsize=8.2, fontweight="bold", color="#38bdf8", va="center")
    ax_p.text(0.04, 0.752, "Parcela (perfil)", fontsize=7.8, fontweight="bold", color=MUTED, va="center")
    ax_p.text(0.66, 0.752, "CAPE (J/kg)", fontsize=7.8, fontweight="bold", color=MUTED, va="center", ha="right")
    ax_p.text(0.96, 0.752, "CIN (J/kg)", fontsize=7.8, fontweight="bold", color=MUTED, va="center", ha="right")

    for yp, nome_p, vcape, vcin in (
        (0.710, "Superfície (SB)", sbcape, sbcin),
        (0.668, "Camada Mista (ML 100 hPa)", mlcape, mlcin),
        (0.626, "Mais Instável (MU)", mucape, mucin),
    ):
        c_col = "#f87171" if (np.isfinite(vcape) and vcape >= 2000) else ("#fb923c" if (np.isfinite(vcape) and vcape >= 1000) else TXT)
        ax_p.text(0.04, yp, nome_p, fontsize=8.2, color="#cbd5e1", va="center")
        ax_p.text(0.66, yp, fmt(vcape, 0), fontsize=8.4, fontweight="bold", color=c_col, va="center", ha="right")
        ax_p.text(0.96, yp, fmt(vcin, 0), fontsize=8.3, color="#cbd5e1", va="center", ha="right")

    ax_p.plot([0.04, 0.96], [0.594, 0.594], color="#1e293b", linewidth=0.9)
    kv(0.04, 0.47, 0.556, "MLLCL", fmt(mllcl_m, 0, " m"))
    kv(0.53, 0.96, 0.556, "LR 0–3 km", fmt(lr03, 1, " °C/km"))
    kv(0.04, 0.47, 0.506, "LFC", fmt(lfc_m, 0, " m"))
    kv(0.53, 0.96, 0.506, "LR 700–500", fmt(lr75, 1, " °C/km"))
    kv(0.04, 0.47, 0.456, "Equilíbrio (EL)", fmt(el_m, 0, " m"))
    kv(0.53, 0.96, 0.456, "0°C / -20°C", f"{z0_txt} / {zm20_txt} km")

    card(0.020, 0.385)
    ax_p.text(0.04, 0.366, "CINEMÁTICA & COMPOSTOS  •  Hemisfério Sul (LM)", fontsize=8.4, fontweight="bold", color="#38bdf8", va="center")
    shr6_col = "#f87171" if (np.isfinite(shr06) and shr06 >= 45) else ("#fb923c" if (np.isfinite(shr06) and shr06 >= 35) else TXT)
    srh1_col = "#f87171" if (np.isfinite(srh1_lm) and srh1_lm <= -150) else ("#fb923c" if (np.isfinite(srh1_lm) and srh1_lm <= -100) else TXT)
    srh3_col = "#f87171" if (np.isfinite(srh3_lm) and srh3_lm <= -200) else ("#fb923c" if (np.isfinite(srh3_lm) and srh3_lm <= -150) else TXT)

    kv(0.04, 0.47, 0.312, "Shear 0–1 km", fmt(shr01, 0, " kt"))
    kv(0.53, 0.96, 0.312, "SRH 0–1 km (LM)", fmt(srh1_lm, 0, " m²/s²"), val_color=srh1_col)
    kv(0.04, 0.47, 0.264, "Shear 0–3 km", fmt(shr03, 0, " kt"))
    kv(0.53, 0.96, 0.264, "SRH 0–3 km (LM)", fmt(srh3_lm, 0, " m²/s²"), val_color=srh3_col)
    kv(0.04, 0.47, 0.216, "Shear 0–6 km", fmt(shr06, 0, " kt"), val_color=shr6_col)
    kv(0.53, 0.96, 0.216, "Vento 850 hPa", f"{w850:.0f} kt")
    kv(0.04, 0.47, 0.168, "Vento 500 hPa", f"{w500:.0f} kt")
    kv(0.53, 0.96, 0.168, "Bunkers LM", lm_txt)

    ax_p.plot([0.04, 0.96], [0.132, 0.132], color="#1e293b", linewidth=0.9)

    scp_bg, scp_fg = ("#7f1d1d", "#fca5a5") if scp_val >= 4.0 else (("#7c2d12", "#fdba74") if scp_val >= 1.0 else ("#1e293b", "#f1f5f9"))
    stp_bg, stp_fg = ("#7f1d1d", "#fca5a5") if stp_val >= 1.0 else (("#7c2d12", "#fdba74") if stp_val >= 0.5 else ("#1e293b", "#f1f5f9"))

    ax_p.add_patch(FancyBboxPatch((0.04, 0.042), 0.43, 0.068, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=scp_bg, edgecolor="none"))
    ax_p.text(0.255, 0.076, f"SCP (HS):  {scp_val:.2f}", fontsize=9.2, fontweight="bold", color=scp_fg, va="center", ha="center")

    ax_p.add_patch(FancyBboxPatch((0.53, 0.042), 0.43, 0.068, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=stp_bg, edgecolor="none"))
    ax_p.text(0.745, 0.076, f"STP (HS):  {stp_val:.2f}", fontsize=9.2, fontweight="bold", color=stp_fg, va="center", ha="center")

    fig.suptitle(
        f"Meteo Experimental • ECMWF IFS (0.25°) — {cname} | {valid_brt:%d/%m %H:%M} BRT ({valid_utc:%H}Z • +{step:03d}h)",
        fontsize=11.2, fontweight="bold", color=TXT, y=0.968
    )

    spath = os.path.join(out_dir, "soundings", cid, f"f{step:03d}.png")
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    fig.savefig(spath, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def render_step_task(args):
    step, prev_step, npz_path, prev_npz, out_dir, init_iso, make_sounding = args
    init_dt = datetime.fromisoformat(init_iso)
    valid_utc = init_dt + timedelta(hours=step)
    valid_brt = valid_utc.astimezone(BRT)
    dt_h = (step - prev_step) if (prev_step is not None and step > prev_step) else 3

    with np.load(npz_path) as d_in:
        data = {k: d_in[k] for k in d_in.files}

    lat, lon, levs = data["lat"], data["lon"], data["levs"]
    LON, LAT = np.meshgrid(lon, lat)
    in_dom = (LAT >= LAT_MIN) & (LAT <= LAT_MAX) & (LON >= LON_MIN) & (LON <= LON_MAX)
    dx = abs(float(lon[1] - lon[0]))
    st = max(1, int(round(1.85 / dx)))

    def idx_lev(target):
        return int(np.argmin(np.abs(levs - target)))

    def dom_minmax(arr, fmt="{:.1f}"):
        vals = arr[in_dom]
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return "--", "--"
        return fmt.format(float(np.min(vals))), fmt.format(float(np.max(vals)))

    i850, i500, i200 = idx_lev(850), idx_lev(500), idx_lev(200)

    msl_hpa = gaussian_filter(data["msl"] / 100.0, sigma=1.1)
    if step > 0 and prev_npz:
        with np.load(prev_npz) as prev_d:
            rain = np.maximum(data["tp_mm"] - prev_d["tp_mm"], 0.0)
    else:
        rain = np.zeros_like(data["tp_mm"])

    u10_kt, v10_kt = data["u10"] * 1.94384, data["v10"] * 1.94384
    mucape = data["mucape"]

    shr6_kt, du6_kt, dv6_kt, srh3_lm, scp_hs, h_sfc = compute_severe_2d(
        levs, data["sp"], data["u10"], data["v10"], data["gh"], data["u_pl"], data["v_pl"], mucape
    )

    # 1) MSLP + Chuva + Vento 10m
    def draw_mslp_prec(ax):
        if step > 0:
            ax.contourf(LON, LAT, rain, levels=RAIN_LVLS, cmap=RAIN_CMAP, norm=RAIN_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, msl_hpa, levels=np.arange(960, 1044, 2), colors="#1e293b", linewidths=1.05, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.6, color="#0f172a")
        ax.barbs(
            LON[::st, ::st], LAT[::st, ::st], u10_kt[::st, ::st], v10_kt[::st, ::st],
            length=4.7, linewidth=0.6, color="#334155", zorder=4.8,
        )

    r_min, r_max = dom_minmax(rain, "{:.1f}")
    render_sigma_ecmwf_map(
        draw_mslp_prec,
        os.path.join(out_dir, "maps", "mslp_prec", f"f{step:03d}.png"),
        RAIN_CMAP, RAIN_NORM, RAIN_TICKS,
        f"Chuva {dt_h}h [mm], Pressão MSLP [hPa] e Vento 10m [kt]",
        init_dt, valid_brt, valid_utc, step, r_min, r_max,
    )

    # 2) 500 hPa Geopotencial + Vorticidade Ciclônica (HS) + Vento
    gh500 = gaussian_filter(data["gh"][i500] / 10.0, sigma=1.0)
    u500_ms, v500_ms = data["u_pl"][i500], data["v_pl"][i500]
    R_earth = 6371000.0
    dlat_rad = np.deg2rad(np.gradient(lat))[:, None]
    dlon_rad = np.deg2rad(np.gradient(lon))[None, :]
    cos_lat = np.maximum(np.cos(np.deg2rad(LAT)), 0.1)
    dv_dx = np.gradient(v500_ms, axis=1) / (R_earth * cos_lat * dlon_rad)
    du_dy = np.gradient(u500_ms, axis=0) / (R_earth * dlat_rad)
    vort_cyc = gaussian_filter(-(dv_dx - du_dy) * 1e5, sigma=0.9)
    u500_kt, v500_kt = u500_ms * 1.94384, v500_ms * 1.94384

    def draw_h500(ax):
        ax.contourf(LON, LAT, vort_cyc, levels=VORT_LVLS, cmap=VORT_CMAP, norm=VORT_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, gh500, levels=np.arange(510, 606, 3), colors="#111827", linewidths=1.15, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.8, color="#0f172a")
        ax.barbs(
            LON[::st, ::st], LAT[::st, ::st], u500_kt[::st, ::st], v500_kt[::st, ::st],
            length=4.8, linewidth=0.6, color="#1e293b", zorder=4.8,
        )

    v_min, v_max = dom_minmax(np.maximum(vort_cyc, 0.0), "{:.1f}")
    render_sigma_ecmwf_map(
        draw_h500,
        os.path.join(out_dir, "maps", "h500_vort", f"f{step:03d}.png"),
        VORT_CMAP, VORT_NORM, VORT_TICKS,
        "500 hPa: Vorticidade Ciclônica [×10⁻⁵ s⁻¹], Geopotencial [dam] e Vento [kt]",
        init_dt, valid_brt, valid_utc, step, v_min, v_max,
    )

    # 3) 200 hPa Jato + Geopotencial
    u200_kt, v200_kt = data["u_pl"][i200] * 1.94384, data["v_pl"][i200] * 1.94384
    spd200 = np.hypot(u200_kt, v200_kt)
    gh200 = gaussian_filter(data["gh"][i200] / 10.0, sigma=1.1)

    def draw_jet200(ax):
        ax.contourf(LON, LAT, spd200, levels=JET_LVLS, cmap=JET_CMAP, norm=JET_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, gh200, levels=np.arange(1100, 1280, 6), colors="#111827", linewidths=1.05, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.6, color="#0f172a")
        ax.barbs(
            LON[::st, ::st], LAT[::st, ::st], u200_kt[::st, ::st], v200_kt[::st, ::st],
            length=4.8, linewidth=0.6, color="#1e293b", zorder=4.8,
        )

    j2_min, j2_max = dom_minmax(spd200, "{:.0f}")
    render_sigma_ecmwf_map(
        draw_jet200,
        os.path.join(out_dir, "maps", "jet200", f"f{step:03d}.png"),
        JET_CMAP, JET_NORM, JET_TICKS,
        "200 hPa: Jato de Altos Níveis [kt] e Altura Geopotencial [dam]",
        init_dt, valid_brt, valid_utc, step, j2_min, j2_max,
    )

    # 4) 850 hPa JBN + Theta-e
    u850_kt, v850_kt = data["u_pl"][i850] * 1.94384, data["v_pl"][i850] * 1.94384
    spd850 = np.hypot(u850_kt, v850_kt)
    t850 = data["t_pl"][i850]
    q850 = np.maximum(data["q_pl"][i850], 1e-6)
    rm850 = q850 / np.maximum(1.0 - q850, 1e-6)
    e850 = (850.0 * q850) / (0.622 + 0.378 * q850)
    td850 = (243.5 * np.log(np.maximum(e850, 1e-4) / 6.112)) / (17.67 - np.log(np.maximum(e850, 1e-4) / 6.112)) + 273.15
    tl850 = 1.0 / (1.0 / np.maximum(td850 - 56.0, 10.0) + np.log(np.maximum(t850 / td850, 1.0)) / 800.0) + 56.0
    theta_e = t850 * (1000.0 / 850.0) ** (0.2854 * (1.0 - 0.28 * rm850)) * np.exp((3.376 / tl850 - 0.00254) * rm850 * 1000.0 * (1.0 + 0.81 * rm850))
    theta_e_s = gaussian_filter(theta_e, sigma=0.9)

    def draw_jbn850(ax):
        ax.contourf(LON, LAT, spd850, levels=JBN_LVLS, cmap=JBN_CMAP, norm=JBN_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, theta_e_s, levels=np.arange(296, 368, 4), colors="#c2410c", linewidths=1.1, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%dK", fontsize=7.5, color="#9a3412")
        ax.barbs(
            LON[::st, ::st], LAT[::st, ::st], u850_kt[::st, ::st], v850_kt[::st, ::st],
            length=4.7, linewidth=0.6, color="#1e293b", zorder=4.8,
        )

    j8_min, j8_max = dom_minmax(spd850, "{:.0f}")
    render_sigma_ecmwf_map(
        draw_jbn850,
        os.path.join(out_dir, "maps", "jbn850", f"f{step:03d}.png"),
        JBN_CMAP, JBN_NORM, JBN_TICKS,
        "850 hPa: Jato de Baixos Níveis [kt] e Temperatura Potencial Equivalente θe [K]",
        init_dt, valid_brt, valid_utc, step, j8_min, j8_max,
    )

    # 5) MUCAPE + Shear 0-6 km
    shr_s = gaussian_filter(shr6_kt, sigma=0.8)

    def draw_cape_shear(ax):
        ax.contourf(LON, LAT, mucape, levels=CAPE_LVLS, cmap=CAPE_CMAP, norm=CAPE_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, shr_s, levels=[30, 40, 50, 60, 75], colors="#0f172a", linewidths=1.2, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%dkt", fontsize=7.7, color="#0f172a")
        ax.barbs(
            LON[::st, ::st], LAT[::st, ::st], du6_kt[::st, ::st], dv6_kt[::st, ::st],
            length=4.6, linewidth=0.6, color="#1e293b", zorder=4.8,
        )

    c_min, c_max = dom_minmax(mucape, "{:.0f}")
    render_sigma_ecmwf_map(
        draw_cape_shear,
        os.path.join(out_dir, "maps", "cape_shear", f"f{step:03d}.png"),
        CAPE_CMAP, CAPE_NORM, CAPE_TICKS,
        "MUCAPE [J/kg] e Cisalhamento Profundo 0–6 km [contornos e vetores em kt]",
        init_dt, valid_brt, valid_utc, step, c_min, c_max,
    )

    # 6) SCP (HS) + SRH 0-3 km (LM)
    scp_s = gaussian_filter(scp_hs, sigma=0.7)
    srh_cyc = gaussian_filter(np.maximum(-srh3_lm, 0.0), sigma=0.9)

    def draw_scp_srh(ax):
        ax.contourf(LON, LAT, scp_s, levels=SCP_LVLS, cmap=SCP_CMAP, norm=SCP_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, srh_cyc, levels=[100, 150, 200, 300, 400], colors="#1d4ed8", linewidths=1.15, zorder=4.2)
        _safe_clabel(ax, cs, fmt="-%d", fontsize=7.7, color="#1e3a8a")

    s_min, s_max = dom_minmax(scp_s, "{:.1f}")
    render_sigma_ecmwf_map(
        draw_scp_srh,
        os.path.join(out_dir, "maps", "scp_srh", f"f{step:03d}.png"),
        SCP_CMAP, SCP_NORM, SCP_TICKS,
        "SCP (Hemisfério Sul) e SRH 0–3 km Ciclônica [Bunkers LM, contornos em m²/s²]",
        init_dt, valid_brt, valid_utc, step, s_min, s_max,
    )

    # Sondagens das 12 cidades (a cada 6h para manter desempenho e tamanho enxuto)
    if make_sounding:
        for cid, cname, clat, clon in CITIES:
            plot_sounding_city(data, h_sfc, cid, cname, clat, clon, step, out_dir, valid_brt, valid_utc)

    return step


def gerar_mp4_var(var_id, steps, out_dir):
    if not shutil.which("ffmpeg"):
        print(f"[AVISO] ffmpeg não encontrado; pulando MP4 de {var_id}.", flush=True)
        return None
    frames = []
    for st in steps:
        fp = os.path.abspath(os.path.join(out_dir, "maps", var_id, f"f{st:03d}.png"))
        if os.path.exists(fp):
            frames.append(fp)
    if len(frames) < 2:
        return None

    list_path = f"/tmp/ecmwf_concat_{var_id}.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for i, fp in enumerate(frames):
            dur = 1.0 if i == len(frames) - 1 else 0.40
            f.write(f"file '{fp}'\n")
            f.write(f"duration {dur:.2f}\n")
        f.write(f"file '{frames[-1]}'\n")

    out_mp4 = os.path.join(out_dir, "maps", f"{var_id}.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", list_path,
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-crf", "23", "-r", "24",
        out_mp4,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        os.remove(list_path)
    except OSError:
        pass
    if res.returncode != 0 or not os.path.exists(out_mp4) or os.path.getsize(out_mp4) < 1000:
        print(f"[AVISO] Erro ffmpeg em {var_id}: {res.stderr[-300:]}", flush=True)
        return None
    return f"maps/{var_id}.mp4"


def write_site(out_dir, init_dt, steps, mp4_map, sound_steps_set):
    updated_brt = datetime.now(BRT).strftime("%d/%m/%Y %H:%M BRT")
    step_objs = []
    for st in steps:
        v_utc = init_dt + timedelta(hours=st)
        v_brt = v_utc.astimezone(BRT)
        step_objs.append({
            "idx": st,
            "code": f"f{st:03d}",
            "brt": f"{DIAS_PT[v_brt.weekday()]} {v_brt:%d/%m %H:%M} BRT",
            "utc": f"{v_utc:%d/%m %H}Z",
            "has_sounding": (st in sound_steps_set),
        })

    meta = {
        "model": "ECMWF IFS 0.25°",
        "cycle_utc": init_dt.strftime("%d/%m/%Y %HZ"),
        "updated_brt": updated_brt,
        "disclaimer": "Produto experimental baseado nos dados abertos ECMWF IFS 0.25° (CC-BY-4.0). Não substitui alertas oficiais da Defesa Civil ou órgãos meteorológicos.",
        "variables": [
            {"id": vid, "name": vname, "mp4": mp4_map.get(vid)}
            for vid, vname in MAP_DEFS
        ],
        "cities": [
            {"id": cid, "name": cname}
            for cid, cname, _, _ in CITIES
        ],
        "steps": step_objs,
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    tpl = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index_template.html")
    shutil.copyfile(tpl, os.path.join(out_dir, "index.html"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7, choices=[5, 6, 7])
    ap.add_argument("--step", type=int, default=3, choices=[3, 6])
    ap.add_argument("--cycle", default="auto", choices=["auto", "00", "12"])
    ap.add_argument("--out", default="site")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    max_step = args.days * 24
    if args.step == 3 and max_step > 144:
        print("[ECMWF] Passo 3h de 0h a 144h (6 dias) + passo 6h de 150h a 168h (dia 7).", flush=True)

    cache_dir = "/tmp/ecmwf_meteo_exp"
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    print("[Mapas] A pré-carregar geometrias Cartopy...", flush=True)
    get_geoms()
    init_dt, step_files = download_and_cache(args.cycle, max_step, args.step, cache_dir, args.workers)

    sound_steps_set = {st for st, _ in step_files if st % 6 == 0}
    tasks = []
    for i, (st, npz_p) in enumerate(step_files):
        prev_st, prev_p = step_files[i - 1] if i > 0 else (None, None)
        tasks.append((st, prev_st, npz_p, prev_p, args.out, init_dt.isoformat(), st in sound_steps_set))

    print(f"[Render] A gerar mapas (3h) e sondagens (6h) para {len(tasks)} horários em {args.workers} núcleos...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done_step in ex.map(render_step_task, tasks):
            print(f"  ✓ f{done_step:03d} renderizado", flush=True)

    steps = [st for st, _ in step_files]
    print("[Vídeo] A gerar animações MP4...", flush=True)
    mp4_map = {}
    for vid, _ in MAP_DEFS:
        mp4_rel = gerar_mp4_var(vid, steps, args.out)
        if mp4_rel:
            mp4_map[vid] = mp4_rel
            print(f"  ✓ {mp4_rel} pronto", flush=True)

    write_site(args.out, init_dt, steps, mp4_map, sound_steps_set)
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"[OK] Site gerado em {args.out}/ ({len(steps)} quadros, {len(mp4_map)} vídeos MP4).", flush=True)


if __name__ == "__main__":
    main()
