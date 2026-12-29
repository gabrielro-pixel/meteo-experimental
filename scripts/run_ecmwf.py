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
    ("imarui", "Imaruí (SC)", -28.34, -48.82),
    ("florianopolis", "Florianópolis (SC)", -27.59, -48.55),
    ("laguna", "Laguna (SC)", -28.48, -48.78),
    ("criciuma", "Criciúma (SC)", -28.68, -49.37),
    ("lages", "Lages (SC)", -27.82, -50.33),
    ("sao_joaquim", "São Joaquim (SC)", -28.29, -49.93),
    ("blumenau", "Blumenau (SC)", -26.92, -49.07),
    ("joinville", "Joinville (SC)", -26.30, -48.85),
    ("chapeco", "Chapecó (SC)", -27.10, -52.61),
    ("sao_miguel_oeste", "S. M. do Oeste (SC)", -26.73, -53.52),
    ("cacador", "Caçador (SC)", -26.78, -51.01),
    ("porto_alegre", "Porto Alegre (RS)", -30.03, -51.23),
    ("santa_maria", "Santa Maria (RS)", -29.68, -53.81),
    ("passo_fundo", "Passo Fundo (RS)", -28.26, -52.41),
    ("caxias_sul", "Caxias do Sul (RS)", -29.17, -51.18),
    ("pelotas", "Pelotas (RS)", -31.77, -52.34),
    ("uruguaiana", "Uruguaiana (RS)", -29.75, -57.09),
    ("santo_angelo", "Santo Ângelo (RS)", -28.30, -54.26),
    ("curitiba", "Curitiba (PR)", -25.43, -49.27),
    ("cascavel", "Cascavel (PR)", -24.96, -53.46),
    ("foz_iguacu", "Foz do Iguaçu (PR)", -25.55, -54.59),
    ("pato_branco", "Pato Branco (PR)", -26.23, -52.67),
    ("guarapuava", "Guarapuava (PR)", -25.39, -51.46),
    ("londrina", "Londrina (PR)", -23.31, -51.16),
]

MAP_DEFS = [
    ("t2", "Temp. 2m (°C)"),
    ("td2", "Orvalho 2m (°C)"),
    ("rain3h", "Chuva 3h (mm)"),
    ("rainacc", "Chuva Acumulada"),
    ("mslp_wind", "MSLP + Vento 10m"),
    ("gust10m", "Rajada Máx. 10m"),
    ("pwat", "PWAT (Água Precip.)"),
    ("tcc", "Nuvens (%)"),
    ("mlcape", "MLCAPE"),
    ("sbcape", "SBCAPE"),
    ("mucape", "MUCAPE"),
    ("cin", "CIN (Tampa)"),
    ("dcape", "DCAPE (Downburst)"),
    ("mllcl", "MLLCL (Base Nuvem)"),
    ("lr03", "Lapse Rate 0–3 km"),
    ("lr75", "Lapse Rate 700–500"),
    ("lr85", "Lapse Rate 850–500"),
    ("shear01", "Shear 0–1 km"),
    ("shear03", "Shear 0–3 km"),
    ("shear06", "Shear 0–6 km"),
    ("cape_shear", "CAPE × Shear"),
    ("srh01", "SRH 0–1 km"),
    ("srh03", "SRH 0–3 km"),
    ("scp", "SCP (HS)"),
    ("stp", "STP (HS)"),
    ("ship", "SHIP (Granizo)"),
    ("t850_thk", "850 hPa T + Espess."),
    ("jbn850", "850 hPa JBN"),
    ("rh700", "700 hPa UR (%)"),
    ("omega500", "500 hPa Ômega"),
    ("h500_vort", "500 hPa Vort"),
    ("jet200", "200 hPa Jato"),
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
    sfc_opt = ["tcwv", "tcc"] + (["10fg3", "10fg"] if step > 0 else [])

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

            # Campos opcionais (não falham o passo se algum espelho não listar)
            try:
                sel_sfc_opt = _select_index_entries(entries, "sfc", sfc_opt)
                seen_sfc = {(o, l) for o, l in sel_sfc}
                for item in sel_sfc_opt:
                    if item not in seen_sfc:
                        sel_sfc.append(item)
                        seen_sfc.add(item)
            except Exception:
                pass
            try:
                sel_w500 = _select_index_entries(entries, "pl", ["w"], [500])
                seen_pl = {(o, l) for o, l in sel_pl}
                for item in sel_w500:
                    if item not in seen_pl:
                        sel_pl.append(item)
                        seen_pl.add(item)
            except Exception:
                pass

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


def _extract_opt_2d(d, keys, target_shape):
    for k in keys:
        if k in d:
            item = d[k]
            arr = item[2] if len(item) == 3 else item[3][0]
            arr = np.asarray(arr, dtype=np.float32)
            if arr.shape == target_shape:
                return arr
    return np.full(target_shape, np.nan, dtype=np.float32)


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

    tcwv = _extract_opt_2d(sfc, ("tcwv",), msl.shape)
    tcc = _extract_opt_2d(sfc, ("tcc",), msl.shape)
    gust10 = _extract_opt_2d(sfc, ("fg310", "fg10", "i10fg", "10fg3", "10fg"), msl.shape)

    levs, _, _, gh = pl["gh"]
    t_pl = pl["t"][3]
    q_pl = pl["q"][3]
    u_pl = pl["u"][3]
    v_pl = pl["v"][3]

    w500 = np.full(msl.shape, np.nan, dtype=np.float32)
    if "w" in pl:
        w_item = pl["w"]
        if len(w_item) == 3 and np.asarray(w_item[2]).shape == msl.shape:
            w500 = np.asarray(w_item[2], dtype=np.float32)
        elif len(w_item) == 4:
            w_levs, _, _, w_arr = w_item
            iw = int(np.argmin(np.abs(np.asarray(w_levs) - 500.0)))
            if w_arr[iw].shape == msl.shape:
                w500 = np.asarray(w_arr[iw], dtype=np.float32)

    npz_path = os.path.join(cache_dir, f"f{step:03d}.npz")
    np.savez(
        npz_path,
        lat=lat, lon=lon, levs=levs,
        msl=msl, sp=sp, t2=t2, d2=d2, u10=u10, v10=v10,
        mucape=mucape, tp_mm=tp_mm,
        tcwv=tcwv, tcc=tcc, gust10=gust10, w500=w500,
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


def _es_hpa(t_k):
    tc = np.clip(t_k - 273.15, -90.0, 60.0)
    return 6.112 * np.exp((17.67 * tc) / (tc + 243.5))


def _rs_kgkg(p_hpa, t_k):
    es = _es_hpa(t_k)
    return 0.622 * es / np.maximum(p_hpa - es, 1.0)


def _moist_dTdp(p_hpa, t_k):
    rd, cp, lv, eps = 287.05, 1004.0, 2.501e6, 0.622
    rs = _rs_kgkg(p_hpa, t_k)
    num = (rd / cp) * t_k + (lv / cp) * rs
    den = 1.0 + (lv * lv * eps * rs) / (cp * rd * np.maximum(t_k * t_k, 1e4))
    return num / (np.maximum(p_hpa, 10.0) * den)


def _lcl_bolton(p0_hpa, t0_k, r0):
    e = np.maximum((p0_hpa * r0) / (0.622 + r0), 1e-4)
    ln_e = np.log(e / 6.112)
    td_k = np.minimum((243.5 * ln_e) / (17.67 - ln_e) + 273.15, t0_k)
    t_lcl = 1.0 / (1.0 / np.maximum(td_k - 56.0, 10.0) + np.log(np.maximum(t0_k / td_k, 1.0)) / 800.0) + 56.0
    t_lcl = np.clip(t_lcl, 180.0, t0_k)
    p_lcl = p0_hpa * (t_lcl / t0_k) ** (1004.0 / 287.05)
    return t_lcl, p_lcl


def _wetbulb_stull_k(t_k, p_hpa, r_kgkg):
    tc = t_k - 273.15
    es = _es_hpa(t_k)
    e = (p_hpa * r_kgkg) / (0.622 + r_kgkg)
    rh = np.clip(100.0 * e / np.maximum(es, 1e-4), 1.0, 100.0)
    tw_c = (
        tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(tc + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return np.minimum(tw_c + 273.15, t_k)


def _lift_parcel_2d(p0_hpa, t0_k, r0, tv_e0, p_grid, tv_env_g):
    kappa = 287.05 / 1004.0
    t_lcl, p_lcl = _lcl_bolton(p0_hpa, t0_k, r0)
    N = len(p_grid)
    Y, X = p0_hpa.shape

    p_cur = p0_hpa.astype(np.float32).copy()
    t_cur = t0_k.astype(np.float32).copy()
    tv_p_cur = (t0_k * (1.0 + 0.61 * r0)).astype(np.float32)
    tv_e_cur = tv_e0.astype(np.float32).copy()
    dB = np.zeros((N, Y, X), dtype=np.float32)

    for k in range(N):
        pk = float(p_grid[k])
        active = pk < p_cur
        if not np.any(active):
            continue

        t_dry = t0_k * (pk / np.maximum(p0_hpa, 10.0)) ** kappa
        dp_b = pk - p_lcl
        k1_b = _moist_dTdp(p_lcl, t_lcl)
        t_mid_b = t_lcl + 0.5 * dp_b * k1_b
        k2_b = _moist_dTdp(0.5 * (p_lcl + pk), t_mid_b)
        t_cross = t_lcl + dp_b * k2_b

        dp_c = pk - p_cur
        k1_c = _moist_dTdp(p_cur, t_cur)
        t_mid_c = t_cur + 0.5 * dp_c * k1_c
        k2_c = _moist_dTdp(0.5 * (p_cur + pk), t_mid_c)
        t_sat = t_cur + dp_c * k2_c

        is_dry = pk >= p_lcl
        is_cross = (~is_dry) & (p_cur > p_lcl)
        t_next = np.where(is_dry, t_dry, np.where(is_cross, t_cross, t_sat))
        r_next = np.where(is_dry, r0, _rs_kgkg(pk, t_next))

        tv_p_next = t_next * (1.0 + 0.61 * r_next)
        tv_e_next = tv_env_g[k]
        buoy_avg = 0.5 * ((tv_p_cur - tv_e_cur) + (tv_p_next - tv_e_next))
        db_k = 287.05 * buoy_avg * np.log(np.maximum(p_cur / pk, 1.0))

        dB[k] = np.where(active, db_k, 0.0)
        p_cur = np.where(active, pk, p_cur)
        t_cur = np.where(active, t_next, t_cur)
        tv_p_cur = np.where(active, tv_p_next, tv_p_cur)
        tv_e_cur = np.where(active, tv_e_next, tv_e_cur)

    cape = np.sum(np.maximum(dB, 0.0), axis=0)
    cum_pos = np.cumsum(np.maximum(dB, 0.0), axis=0)
    cin = np.sum(np.where(cum_pos < 25.0, np.minimum(dB, 0.0), 0.0), axis=0)
    cin = np.where(cape >= 25.0, cin, 0.0)
    return cape.astype(np.float32), cin.astype(np.float32)


def _compute_dcape_2d(sp_hpa, tv_sfc, p_grid, t_env_g, r_env_g, tv_env_g):
    Y, X = sp_hpa.shape
    def _the(p_c, t_c, r_c):
        tl, _ = _lcl_bolton(p_c, t_c, r_c)
        return t_c * (1000.0 / p_c) ** (0.2854 * (1.0 - 0.28 * r_c)) * np.exp(
            (3.376 / tl - 0.00254) * r_c * 1000.0 * (1.0 + 0.81 * r_c)
        )

    best_the = np.full((Y, X), 1e9, dtype=np.float32)
    p0 = np.clip(sp_hpa - 250.0, 450.0, 850.0).astype(np.float32)
    t0 = np.full((Y, X), 275.0, dtype=np.float32)
    r0 = np.full((Y, X), 0.004, dtype=np.float32)
    tve0 = np.full((Y, X), 275.5, dtype=np.float32)

    for k, pk in enumerate(p_grid):
        m = (pk <= sp_hpa - 100.0) & (pk >= sp_hpa - 450.0) & (pk >= 450.0)
        if not np.any(m):
            continue
        p_arr = np.full((Y, X), float(pk), dtype=np.float32)
        the_k = _the(p_arr, t_env_g[k], r_env_g[k])
        better = m & (the_k < best_the)
        if np.any(better):
            best_the[better] = the_k[better]
            p0[better] = float(pk)
            t0[better] = t_env_g[k][better]
            r0[better] = r_env_g[k][better]
            tve0[better] = tv_env_g[k][better]

    tw0 = _wetbulb_stull_k(t0, p0, r0)
    rw0 = _rs_kgkg(p0, tw0)
    p_cur = p0.copy()
    t_cur = tw0.astype(np.float32)
    tv_p_cur = (t_cur * (1.0 + 0.61 * rw0)).astype(np.float32)
    tv_e_cur = tve0.copy()
    dcape = np.zeros((Y, X), dtype=np.float32)

    # Descer pseudoadiabaticamente em direção à superfície (p crescendo)
    for k in range(len(p_grid) - 1, -1, -1):
        pk = float(p_grid[k])
        active = (pk > p_cur) & (pk < sp_hpa)
        if not np.any(active):
            continue
        dp = pk - p_cur
        k1 = _moist_dTdp(p_cur, t_cur)
        t_mid = t_cur + 0.5 * dp * k1
        k2 = _moist_dTdp(0.5 * (p_cur + pk), t_mid)
        t_next = t_cur + dp * k2
        r_next = _rs_kgkg(pk, t_next)
        tv_p_next = t_next * (1.0 + 0.61 * r_next)
        tv_e_next = tv_env_g[k]
        neg_b = 0.5 * ((tv_e_cur - tv_p_cur) + (tv_e_next - tv_p_next))
        d_dc = 287.05 * np.maximum(neg_b, 0.0) * np.log(np.maximum(pk / p_cur, 1.0))
        dcape += np.where(active, d_dc, 0.0)
        p_cur = np.where(active, pk, p_cur)
        t_cur = np.where(active, t_next, t_cur)
        tv_p_cur = np.where(active, tv_p_next, tv_p_cur)
        tv_e_cur = np.where(active, tv_e_next, tv_e_cur)

    # Passo final até sp_hpa
    active = sp_hpa > p_cur
    if np.any(active):
        dp = sp_hpa - p_cur
        k1 = _moist_dTdp(p_cur, t_cur)
        t_mid = t_cur + 0.5 * dp * k1
        k2 = _moist_dTdp(0.5 * (p_cur + sp_hpa), t_mid)
        t_next = t_cur + dp * k2
        r_next = _rs_kgkg(sp_hpa, t_next)
        tv_p_next = t_next * (1.0 + 0.61 * r_next)
        neg_b = 0.5 * ((tv_e_cur - tv_p_cur) + (tv_sfc - tv_p_next))
        dcape += np.where(active, 287.05 * np.maximum(neg_b, 0.0) * np.log(np.maximum(sp_hpa / p_cur, 1.0)), 0.0)

    return np.clip(dcape, 0.0, 3000.0).astype(np.float32)


def compute_thermo_2d(levs, sp_pa, t2_k, d2_k, t_pl, q_pl):
    kappa = 287.05 / 1004.0
    levs_arr = np.asarray(levs, dtype=np.float32)
    order = np.argsort(levs_arr)[::-1]
    levs_s = levs_arr[order]
    t_s = t_pl[order].astype(np.float32)
    q_s = np.maximum(q_pl[order].astype(np.float32), 1e-7)
    r_s = q_s / np.maximum(1.0 - q_s, 1e-6)

    sp_hpa = np.clip(sp_pa.astype(np.float32) / 100.0, 500.0, 1050.0)
    t2 = t2_k.astype(np.float32)
    d2 = np.minimum(d2_k.astype(np.float32), t2)
    e_sfc = _es_hpa(d2)
    r_sfc = 0.622 * e_sfc / np.maximum(sp_hpa - e_sfc, 1.0)
    tv_sfc = t2 * (1.0 + 0.61 * r_sfc)

    p_grid = np.arange(1025.0, 99.0, -25.0, dtype=np.float32)
    N = len(p_grid)
    Y, X = sp_hpa.shape
    t_env_g = np.empty((N, Y, X), dtype=np.float32)
    r_env_g = np.empty((N, Y, X), dtype=np.float32)

    ln_levs = np.log(levs_s)
    ln_sp = np.log(sp_hpa)

    for k, pk in enumerate(p_grid):
        ln_pk = float(np.log(pk))
        if pk >= levs_s[0]:
            tk = t2.copy()
            rk = r_sfc.copy()
        elif pk <= levs_s[-1]:
            tk = t_s[-1].copy()
            rk = r_s[-1].copy()
        else:
            j = int(np.searchsorted(-levs_s, -pk) - 1)
            j = max(0, min(j, len(levs_s) - 2))
            p_lo = float(levs_s[j])
            w_pl = (float(ln_levs[j]) - ln_pk) / max(float(ln_levs[j] - ln_levs[j + 1]), 1e-5)
            tk = t_s[j] + w_pl * (t_s[j + 1] - t_s[j])
            rk = r_s[j] + w_pl * (r_s[j + 1] - r_s[j])
            near_sfc = (sp_hpa < p_lo) & (sp_hpa > pk)
            if np.any(near_sfc):
                w_s = (ln_sp[near_sfc] - ln_pk) / np.maximum(ln_sp[near_sfc] - float(ln_levs[j + 1]), 1e-5)
                w_s = np.clip(w_s, 0.0, 1.0)
                tk[near_sfc] = t2[near_sfc] + w_s * (t_s[j + 1][near_sfc] - t2[near_sfc])
                rk[near_sfc] = r_sfc[near_sfc] + w_s * (r_s[j + 1][near_sfc] - r_sfc[near_sfc])
        t_env_g[k] = tk
        r_env_g[k] = np.maximum(rk, 1e-7)

    tv_env_g = t_env_g * (1.0 + 0.61 * r_env_g)

    # PWAT integrado na coluna (fallback exato para tcwv)
    pwat_calc = np.zeros((Y, X), dtype=np.float32)
    for k in range(N - 1):
        p_lo, p_hi = float(p_grid[k]), float(p_grid[k + 1])
        dp_pa = np.clip(np.minimum(sp_hpa, p_lo) - p_hi, 0.0, 25.0) * 100.0
        q_mid = 0.5 * (r_env_g[k] / (1.0 + r_env_g[k]) + r_env_g[k + 1] / (1.0 + r_env_g[k + 1]))
        pwat_calc += (q_mid * dp_pa) / 9.80665

    # Estimativa de cobertura de nuvens (%) via RH (fallback se tcc não vier do GRIB)
    cc_est = np.zeros((Y, X), dtype=np.float32)
    for k, pk in enumerate(p_grid):
        if pk > 950.0 or pk < 250.0:
            continue
        es_k = _es_hpa(t_env_g[k])
        e_k = (pk * r_env_g[k]) / (0.622 + r_env_g[k])
        rh_k = np.clip(e_k / np.maximum(es_k, 1e-4), 0.0, 1.0)
        rh_crit = 0.72 if pk >= 750.0 else (0.64 if pk >= 450.0 else 0.55)
        ck = np.where(rh_k > rh_crit, 1.0 - np.sqrt(np.clip((1.0 - rh_k) / (1.0 - rh_crit), 0.0, 1.0)), 0.0)
        ck = np.where(pk < sp_hpa - 20.0, ck, 0.0)
        cc_est = np.maximum(cc_est, ck)
    tcc_est_pct = np.clip(cc_est * 100.0, 0.0, 100.0).astype(np.float32)

    # 1) SBCAPE / SBCIN
    sbcape, sbcin = _lift_parcel_2d(sp_hpa, t2, r_sfc, tv_sfc, p_grid, tv_env_g)

    # 2) MLCAPE / MLCIN (100 hPa) + MLLCL
    th_sum = t2 * (1000.0 / sp_hpa) ** kappa
    r_sum = r_sfc.copy()
    cnt = np.ones((Y, X), dtype=np.float32)
    for k, pk in enumerate(p_grid):
        m_ml = (pk < sp_hpa) & (pk >= sp_hpa - 100.0)
        if np.any(m_ml):
            th_sum[m_ml] += t_env_g[k][m_ml] * (1000.0 / float(pk)) ** kappa
            r_sum[m_ml] += r_env_g[k][m_ml]
            cnt[m_ml] += 1.0
    t_ml0 = (th_sum / cnt) * (sp_hpa / 1000.0) ** kappa
    r_ml0 = np.maximum(r_sum / cnt, 1e-7)
    mlcape, mlcin = _lift_parcel_2d(sp_hpa, t_ml0, r_ml0, tv_sfc, p_grid, tv_env_g)

    t_mllcl, p_mllcl = _lcl_bolton(sp_hpa, t_ml0, r_ml0)
    tv_ml0 = t_ml0 * (1.0 + 0.61 * r_ml0)
    tv_mllcl = t_mllcl * (1.0 + 0.61 * r_ml0)
    mllcl_m = np.maximum((287.05 * 0.5 * (tv_ml0 + tv_mllcl) / 9.80665) * np.log(np.maximum(sp_hpa / p_mllcl, 1.0)), 0.0)

    # 3) MUCAPE / MUCIN (0–300 hPa)
    def _theta_e(p_c, t_c, r_c):
        tl, _ = _lcl_bolton(p_c, t_c, r_c)
        return t_c * (1000.0 / p_c) ** (0.2854 * (1.0 - 0.28 * r_c)) * np.exp(
            (3.376 / tl - 0.00254) * r_c * 1000.0 * (1.0 + 0.81 * r_c)
        )

    best_the = _theta_e(sp_hpa, t2, r_sfc)
    p_mu0 = sp_hpa.copy()
    t_mu0 = t2.copy()
    r_mu0 = r_sfc.copy()
    tve_mu0 = tv_sfc.copy()

    for k, pk in enumerate(p_grid):
        m_mu = (pk < sp_hpa) & (pk >= sp_hpa - 300.0)
        if not np.any(m_mu):
            continue
        p_arr = np.full((Y, X), float(pk), dtype=np.float32)
        the_k = _theta_e(p_arr, t_env_g[k], r_env_g[k])
        better = m_mu & (the_k > best_the)
        if np.any(better):
            best_the[better] = the_k[better]
            p_mu0[better] = float(pk)
            t_mu0[better] = t_env_g[k][better]
            r_mu0[better] = r_env_g[k][better]
            tve_mu0[better] = tv_env_g[k][better]

    mucape, mucin = _lift_parcel_2d(p_mu0, t_mu0, r_mu0, tve_mu0, p_grid, tv_env_g)
    mucape = np.maximum(mucape, np.maximum(sbcape, mlcape))
    mr_mu_gkg = (r_mu0 * 1000.0).astype(np.float32)

    # 4) DCAPE (Downbursts / rajadas convectivas)
    dcape = _compute_dcape_2d(sp_hpa, tv_sfc, p_grid, t_env_g, r_env_g, tv_env_g)

    return {
        "sbcape": sbcape,
        "sbcin": sbcin,
        "mlcape": mlcape,
        "mlcin": mlcin,
        "mucape": mucape,
        "mucin": mucin,
        "mr_mu_gkg": mr_mu_gkg,
        "mllcl_m": mllcl_m.astype(np.float32),
        "dcape": dcape,
        "pwat_calc": pwat_calc,
        "tcc_est_pct": tcc_est_pct,
    }


def compute_severe_2d(levs, sp_pa, t2_k, d2_k, u10, v10, gh, t_pl, q_pl, u_pl, v_pl):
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
    t_list = [t2_k.astype(np.float32)]
    for k in range(K):
        zk = np.maximum(z_agl_pl[k], 10.0 + (k + 1) * 0.5)
        above = z_agl_pl[k] > 25.0
        z_list.append(zk)
        u_list.append(np.where(above, u_pl[k], u10))
        v_list.append(np.where(above, v_pl[k], v10))
        t_list.append(np.where(above, t_pl[k], t2_k))

    z_stack = np.stack(z_list, axis=0)
    u_stack = np.stack(u_list, axis=0)
    v_stack = np.stack(v_list, axis=0)
    t_stack = np.stack(t_list, axis=0)

    hs = np.arange(0.0, 6001.0, 500.0)
    u_h = np.stack([u10 if h == 0 else interp_height_3d(z_stack, u_stack, h) for h in hs], axis=0)
    v_h = np.stack([v10 if h == 0 else interp_height_3d(z_stack, v_stack, h) for h in hs], axis=0)

    du1, dv1 = u_h[2] - u_h[0], v_h[2] - v_h[0]
    du3, dv3 = u_h[6] - u_h[0], v_h[6] - v_h[0]
    du6, dv6 = u_h[-1] - u_h[0], v_h[-1] - v_h[0]

    shr1_kt = np.hypot(du1, dv1) * 1.94384
    shr3_kt = np.hypot(du3, dv3) * 1.94384
    shr6_ms = np.hypot(du6, dv6)
    shr6_kt = shr6_ms * 1.94384

    u_mean = np.mean(u_h, axis=0)
    v_mean = np.mean(v_h, axis=0)
    mag = np.maximum(shr6_ms, 1e-3)
    # Hemisfério Sul: Left-Mover (LM) desvia 7.5 m/s para a ESQUERDA do cisalhamento
    lm_u = u_mean - (dv6 / mag) * 7.5
    lm_v = v_mean + (du6 / mag) * 7.5

    srh1 = np.zeros((Y, X), dtype=np.float32)
    for i in range(2):
        srh1 += (u_h[i + 1] - lm_u) * (v_h[i] - lm_v) - (u_h[i] - lm_u) * (v_h[i + 1] - lm_v)

    srh3 = np.zeros((Y, X), dtype=np.float32)
    for i in range(6):
        srh3 += (u_h[i + 1] - lm_u) * (v_h[i] - lm_v) - (u_h[i] - lm_u) * (v_h[i + 1] - lm_v)

    # Taxas de variação vertical da temperatura (Lapse Rates em °C/km)
    t_3km = interp_height_3d(z_stack, t_stack, 3000.0)
    lr03 = (t2_k - t_3km) / 3.0

    def _ilev(p_t):
        return int(np.argmin(np.abs(np.asarray(levs) - p_t)))
    i850, i700, i500 = _ilev(850), _ilev(700), _ilev(500)
    lr75 = (t_pl[i700] - t_pl[i500]) / np.maximum((gh[i500] - gh[i700]) / 1000.0, 0.5)
    lr85 = (t_pl[i850] - t_pl[i500]) / np.maximum((gh[i500] - gh[i850]) / 1000.0, 0.5)

    # Umidade Relativa 700 hPa (%)
    q700 = np.maximum(q_pl[i700], 1e-7)
    e700 = (700.0 * q700) / (0.622 + 0.378 * q700)
    rh700 = np.clip(100.0 * e700 / np.maximum(_es_hpa(t_pl[i700]), 1e-4), 0.0, 100.0)

    thermo = compute_thermo_2d(levs, sp_pa, t2_k, d2_k, t_pl, q_pl)
    mlcape = thermo["mlcape"]
    mlcin = thermo["mlcin"]
    mucape = thermo["mucape"]
    mllcl_m = thermo["mllcl_m"]

    srh1_hs = np.maximum(-srh1, 0.0)
    srh3_hs = np.maximum(-srh3, 0.0)

    shr_scp = np.where(shr6_ms < 10.0, 0.0, np.minimum(shr6_ms / 20.0, 1.0))
    scp_hs = (np.maximum(mucape, 0.0) / 1000.0) * (srh3_hs / 50.0) * shr_scp

    lcl_t = np.where(mllcl_m > 2000.0, 0.0, np.where(mllcl_m < 1000.0, 1.0, (2000.0 - mllcl_m) / 1000.0))
    shr_stp = np.where(shr6_ms < 12.5, 0.0, np.minimum(shr6_ms / 20.0, 1.5))
    cin_t = np.where(mlcin < -200.0, 0.0, np.where(mlcin > -50.0, 1.0, (200.0 + mlcin) / 150.0))
    stp_hs = (np.maximum(mlcape, 0.0) / 1500.0) * lcl_t * (srh1_hs / 150.0) * shr_stp * cin_t

    # Sobreposição CAPE x Shear (Craven-Brooks em x10^3 m^3/s^3)
    shr_gate = np.clip((shr6_ms - 8.5) / 4.0, 0.0, 1.0)
    cape_shear_k = (np.maximum(mlcape, 0.0) * shr6_ms * shr_gate) / 1000.0

    # SHIP (Significant Hail Parameter — SPC/NOAA)
    t500_c = t_pl[i500] - 273.15
    neg_t500 = np.maximum(-t500_c, 5.5)
    shr_ship = np.clip(shr6_ms, 7.0, 27.0)
    mr_mu = np.clip(thermo["mr_mu_gkg"], 11.0, 18.0)
    ship = (np.maximum(mucape, 0.0) * mr_mu * np.maximum(lr75, 0.0) * neg_t500 * shr_ship) / 42000000.0
    ship = np.where(mucape < 1300.0, ship * (mucape / 1300.0), ship)
    ship = np.where(lr75 < 5.8, ship * (np.maximum(lr75, 0.0) / 5.8), ship)
    ship = np.where((mucape < 400.0) | (shr6_ms < 8.0), 0.0, ship)

    thermo.update({
        "shr1_kt": shr1_kt.astype(np.float32),
        "du1_kt": (du1 * 1.94384).astype(np.float32),
        "dv1_kt": (dv1 * 1.94384).astype(np.float32),
        "shr3_kt": shr3_kt.astype(np.float32),
        "du3_kt": (du3 * 1.94384).astype(np.float32),
        "dv3_kt": (dv3 * 1.94384).astype(np.float32),
        "shr6_kt": shr6_kt.astype(np.float32),
        "du6_kt": (du6 * 1.94384).astype(np.float32),
        "dv6_kt": (dv6 * 1.94384).astype(np.float32),
        "srh1_lm": srh1,
        "srh1_hs": srh1_hs,
        "srh3_lm": srh3,
        "srh3_hs": srh3_hs,
        "lr03": lr03.astype(np.float32),
        "lr75": lr75.astype(np.float32),
        "lr85": lr85.astype(np.float32),
        "rh700": rh700.astype(np.float32),
        "scp_hs": scp_hs.astype(np.float32),
        "stp_hs": stp_hs.astype(np.float32),
        "ship": ship.astype(np.float32),
        "cape_shear_k": cape_shear_k.astype(np.float32),
        "h_sfc": h_sfc,
    })
    return thermo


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




# === Paletas completas e vibrantes ===
TEMP_TICKS = [-2, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42]
TEMP_COLS = [
    "#312e81", "#1d4ed8", "#0284c7", "#06b6d4", "#10b981", "#84cc16",
    "#facc15", "#fb923c", "#ef4444", "#b91c1c", "#701a75", "#ec4899",
]
TEMP_LVLS, TEMP_CMAP, TEMP_NORM = build_smooth_scale(TEMP_TICKS, TEMP_COLS, sub=6)

TD_TICKS = [0, 4, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
TD_COLS = [
    "#78350f", "#a16207", "#ca8a04", "#d9f99d", "#86efac", "#22c55e",
    "#15803d", "#0d9488", "#06b6d4", "#0284c7", "#1d4ed8", "#6d28d9", "#c026d3",
]
TD_LVLS, TD_CMAP, TD_NORM = build_smooth_scale(TD_TICKS, TD_COLS, sub=5)

RAIN3H_TICKS = [0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100]
RAIN3H_COLS = [
    "#bae6fd", "#60a5fa", "#2563eb", "#1d4ed8", "#22c55e", "#15803d",
    "#facc15", "#f97316", "#ef4444", "#b91c1c", "#a21caf", "#4a044e",
]
RAIN3H_LVLS, RAIN3H_CMAP, RAIN3H_NORM = build_smooth_scale(RAIN3H_TICKS, RAIN3H_COLS, sub=6)

RAINACC_TICKS = [1, 5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 350]
RAINACC_LVLS, RAINACC_CMAP, RAINACC_NORM = build_smooth_scale(RAINACC_TICKS, RAIN3H_COLS, sub=6)

WIND10_TICKS = [10, 15, 20, 25, 30, 40, 50, 60, 75, 90]
WIND10_COLS = [
    "#cffafe", "#67e8f9", "#34d399", "#a3e635", "#facc15",
    "#fb923c", "#ef4444", "#b91c1c", "#9333ea", "#ec4899",
]
WIND10_LVLS, WIND10_CMAP, WIND10_NORM = build_smooth_scale(WIND10_TICKS, WIND10_COLS, sub=5)

CIN_TICKS = [10, 25, 50, 75, 100, 150, 200, 250, 300, 400]
CIN_LABELS = ["-10", "-25", "-50", "-75", "-100", "-150", "-200", "-250", "-300", "-400"]
CIN_COLS = [
    "#dbeafe", "#93c5fd", "#60a5fa", "#3b82f6", "#2563eb",
    "#1d4ed8", "#4338ca", "#6d28d9", "#9333ea", "#d946ef",
]
CIN_LVLS, CIN_CMAP, CIN_NORM = build_smooth_scale(CIN_TICKS, CIN_COLS, sub=6)

SHEAR_TICKS = [15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 85]
SHEAR_COLS = [
    "#bae6fd", "#38bdf8", "#34d399", "#a3e635", "#facc15",
    "#fb923c", "#f97316", "#ef4444", "#b91c1c", "#7e22ce", "#ec4899",
]
SHEAR_LVLS, SHEAR_CMAP, SHEAR_NORM = build_smooth_scale(SHEAR_TICKS, SHEAR_COLS, sub=6)

CAPESHEAR_TICKS = [5, 10, 15, 20, 25, 30, 40, 50, 65, 80, 100, 125]
CAPESHEAR_LVLS, CAPESHEAR_CMAP, CAPESHEAR_NORM = _build_severe_scale(CAPESHEAR_TICKS, sub=8)

SRH3_TICKS = [25, 50, 100, 150, 200, 250, 300, 400, 500, 600, 750, 900]
SRH3_LVLS, SRH3_CMAP, SRH3_NORM = _build_severe_scale(SRH3_TICKS, sub=8)

STP_TICKS = [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 14]
STP_LVLS, STP_CMAP, STP_NORM = _build_severe_scale(STP_TICKS, sub=8)

GUST_TICKS = [25, 35, 45, 55, 65, 75, 85, 100, 115, 130, 150]
GUST_COLS = [
    "#cffafe", "#38bdf8", "#34d399", "#a3e635", "#facc15",
    "#fb923c", "#f97316", "#ef4444", "#b91c1c", "#7e22ce", "#ec4899",
]
GUST_LVLS, GUST_CMAP, GUST_NORM = build_smooth_scale(GUST_TICKS, GUST_COLS, sub=6)

PWAT_TICKS = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70]
PWAT_COLS = [
    "#fef3c7", "#fde68a", "#d9f99d", "#86efac", "#22c55e", "#15803d",
    "#0d9488", "#06b6d4", "#0284c7", "#1d4ed8", "#6d28d9", "#c026d3",
]
PWAT_LVLS, PWAT_CMAP, PWAT_NORM = build_smooth_scale(PWAT_TICKS, PWAT_COLS, sub=6)

TCC_TICKS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
TCC_COLS = [
    "#f8fafc", "#e2e8f0", "#cbd5e1", "#94a3b8", "#64748b",
    "#475569", "#334155", "#1e293b", "#0f172a", "#020617",
]
TCC_LVLS, TCC_CMAP, TCC_NORM = build_smooth_scale(TCC_TICKS, TCC_COLS, sub=5)

DCAPE_TICKS = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2400]
DCAPE_LVLS, DCAPE_CMAP, DCAPE_NORM = _build_severe_scale(DCAPE_TICKS, sub=8)

LCL_TICKS = [200, 400, 600, 800, 1000, 1250, 1500, 1750, 2000, 2500, 3000]
LCL_COLS = [
    "#7e22ce", "#be185d", "#dc2626", "#f97316", "#facc15",
    "#84cc16", "#22c55e", "#14b8a6", "#38bdf8", "#93c5fd", "#e2e8f0",
]
LCL_LVLS, LCL_CMAP, LCL_NORM = build_smooth_scale(LCL_TICKS, LCL_COLS, sub=6)

LR_TICKS = [4.5, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0]
LR_COLS = [
    "#bae6fd", "#67e8f9", "#86efac", "#bef264", "#fde047",
    "#fb923c", "#f97316", "#ef4444", "#b91c1c", "#9333ea", "#ec4899",
]
LR_LVLS, LR_CMAP, LR_NORM = build_smooth_scale(LR_TICKS, LR_COLS, sub=6)

SHEAR1_TICKS = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60]
SHEAR1_LVLS, SHEAR1_CMAP, SHEAR1_NORM = _build_severe_scale(SHEAR1_TICKS, sub=8)

SHEAR3_TICKS = [10, 15, 20, 25, 30, 35, 40, 50, 60, 75]
SHEAR3_LVLS, SHEAR3_CMAP, SHEAR3_NORM = _build_severe_scale(SHEAR3_TICKS, sub=8)

SRH1_TICKS = [25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 650]
SRH1_LVLS, SRH1_CMAP, SRH1_NORM = _build_severe_scale(SRH1_TICKS, sub=8)

SHIP_TICKS = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
SHIP_LVLS, SHIP_CMAP, SHIP_NORM = _build_severe_scale(SHIP_TICKS, sub=8)

T850_TICKS = [-6, -2, 2, 6, 10, 14, 18, 22, 26, 30]
T850_COLS = [
    "#312e81", "#1d4ed8", "#0284c7", "#06b6d4", "#10b981",
    "#84cc16", "#facc15", "#fb923c", "#ef4444", "#991b1b",
]
T850_LVLS, T850_CMAP, T850_NORM = build_smooth_scale(T850_TICKS, T850_COLS, sub=6)

RH700_TICKS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
RH700_COLS = [
    "#78350f", "#b45309", "#d97706", "#f59e0b", "#fef08a",
    "#bbf7d0", "#4ade80", "#16a34a", "#0d9488", "#0284c7",
]
RH700_LVLS, RH700_CMAP, RH700_NORM = build_smooth_scale(RH700_TICKS, RH700_COLS, sub=5)

OMEGA_TICKS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
OMEGA_LVLS, OMEGA_CMAP, OMEGA_NORM = _build_severe_scale(OMEGA_TICKS, sub=8)

# Posições escalonadas para as 24 cidades do Sul (zero encavalamento, Imaruí em destaque)
SUL_LABEL_LAYOUT = {
    "londrina": (0.25, 0.25, "left", False),
    "curitiba": (1.60, 0.22, "left", True),
    "guarapuava": (0.18, 0.30, "left", False),
    "cascavel": (0.00, 0.42, "center", False),
    "foz_iguacu": (-0.30, 0.15, "right", False),
    "pato_branco": (-0.28, 0.18, "right", False),
    "joinville": (1.85, 0.38, "left", True),
    "blumenau": (1.95, 0.05, "left", True),
    "florianopolis": (1.55, -0.18, "left", True),
    "imarui": (2.25, -0.60, "left", True),
    "laguna": (1.95, -1.35, "left", True),
    "criciuma": (1.45, -1.95, "left", True),
    "cacador": (0.05, 0.32, "center", False),
    "lages": (0.22, 0.12, "left", False),
    "sao_joaquim": (-0.18, -0.38, "right", False),
    "chapeco": (-0.15, -0.36, "right", False),
    "sao_miguel_oeste": (-0.32, 0.05, "right", False),
    "passo_fundo": (0.00, -0.45, "center", False),
    "santo_angelo": (-0.28, 0.18, "right", False),
    "caxias_sul": (0.35, -0.05, "left", False),
    "porto_alegre": (0.38, -0.35, "left", False),
    "santa_maria": (-0.28, -0.25, "right", False),
    "pelotas": (0.25, -0.25, "left", False),
    "uruguaiana": (-0.28, 0.05, "right", False),
}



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
            "ocean": clip_feat(cfeature.OCEAN.with_scale("50m")),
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
    extend="max",
    tick_labels=None,
):
    g = get_geoms()
    fig = plt.figure(figsize=(9.4, 9.9), dpi=120, facecolor="#ffffff")
    ax = fig.add_axes([0.075, 0.125, 0.87, 0.750], projection=ccrs.PlateCarree())
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.set_facecolor("#f8fafc")

    ax.add_geometries(g["ocean"], ccrs.PlateCarree(), facecolor="#eaf3fa", edgecolor="none", zorder=0.5)
    ax.add_geometries(g["lakes"], ccrs.PlateCarree(), facecolor="#dbeafe", edgecolor="#94a3b8", linewidth=0.4, zorder=1.0)

    draw_fn(ax)

    ax.add_geometries(g["states"], ccrs.PlateCarree(), facecolor="none", edgecolor="#475569", linewidth=0.65, zorder=6.0)
    ax.add_geometries(g["coast"], ccrs.PlateCarree(), facecolor="none", edgecolor="#1e293b", linewidth=0.95, zorder=6.2)
    ax.add_geometries(g["borders"], ccrs.PlateCarree(), facecolor="none", edgecolor="#0f172a", linewidth=1.2, zorder=6.4)

    gl = ax.gridlines(draw_labels=True, linewidth=0.45, color="#cbd5e1", alpha=0.8, linestyle="--", zorder=5.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 8.0, "color": "#475569"}
    gl.ylabel_style = {"size": 8.0, "color": "#475569"}

    for cid, cname, clat, clon in CITIES:
        short_c = cname.split("(")[0].split("/")[0].strip()
        dlon, dlat, ha, use_arrow = SUL_LABEL_LAYOUT.get(cid, (0.22, 0.10, "left", False))
        is_hl = (cid == "imarui")
        if is_hl:
            ax.plot(clon, clat, "*", markersize=7.8, color="#dc2626", mec="#ffffff", mew=0.85, zorder=8.6)
        else:
            ax.plot(clon, clat, "o", markersize=2.6, color="#111827", mec="#ffffff", mew=0.65, zorder=8.0)
        lbl_txt = f"★ {short_c}" if is_hl else short_c
        fsize = 7.4 if is_hl else 6.1
        fcol = "#b91c1c" if is_hl else "#111827"
        fwt = "bold" if is_hl else "semibold"
        if use_arrow:
            ax.annotate(
                lbl_txt,
                xy=(clon, clat),
                xytext=(clon + dlon, clat + dlat),
                fontsize=fsize, fontweight=fwt, color=fcol, ha=ha, va="center", zorder=8.8 if is_hl else 8.2,
                arrowprops=dict(arrowstyle="-", color="#dc2626" if is_hl else "#475569", lw=0.9 if is_hl else 0.55, shrinkA=1, shrinkB=2),
                path_effects=[pe.withStroke(linewidth=2.3, foreground="#ffffff", alpha=0.95)],
            )
        else:
            ax.text(
                clon + dlon, clat + dlat, lbl_txt,
                fontsize=fsize, fontweight=fwt, color=fcol, ha=ha, va="center", zorder=8.8 if is_hl else 8.2,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="#ffffff", alpha=0.95)],
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#1e293b")
        spine.set_linewidth(0.95)

    ax.text(
        0.012, 0.012, BRAND_WATERMARK, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=7.8, fontweight="bold", color="#334155", alpha=0.78, zorder=9.0,
        path_effects=[pe.withStroke(linewidth=2.2, foreground="#ffffff", alpha=0.92)],
    )

    fig.canvas.draw()
    pos = ax.get_position()

    # Cabeçalho em 3 linhas limpas (impossível encavalar)
    fig.text(pos.x0, pos.y1 + 0.072, BRAND_TITLE, ha="left", va="bottom", fontsize=11.6, fontweight="bold", color="#0f172a")
    fig.text(pos.x1, pos.y1 + 0.072, f"Rodada: {fmt_sigma_utc(init_dt)}", ha="right", va="bottom", fontsize=9.0, fontweight="semibold", color="#475569")
    fig.text(pos.x0, pos.y1 + 0.042, var_label, ha="left", va="bottom", fontsize=9.8, fontweight="bold", color="#0369a1")
    fig.text(
        pos.x0, pos.y1 + 0.015,
        f"Válido: {valid_brt:%d/%m/%Y %H:%M} BRT ({valid_utc:%H}Z)  •  F+{step:03d}h",
        ha="left", va="bottom", fontsize=8.8, fontweight="semibold", color="#1e293b",
    )
    fig.text(pos.x1, pos.y1 + 0.015, "Grade 0.25° (~25 km)", ha="right", va="bottom", fontsize=8.2, color="#64748b")

    cax = fig.add_axes([pos.x0, 0.046, pos.width * 0.82, 0.024])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=ticks, spacing="uniform", extend=extend)
    cb.outline.set_edgecolor("#475569")
    cb.outline.set_linewidth(0.75)
    cb.ax.tick_params(labelsize=7.7, colors="#1e293b", length=3, width=0.7, pad=2)
    cb.ax.set_xticklabels(tick_labels if tick_labels is not None else [f"{t:g}" for t in ticks])

    fig.text(pos.x1, 0.068, f"MIN: {min_str}", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#111827")
    fig.text(pos.x1, 0.044, f"MAX: {max_str}", ha="right", va="center", fontsize=8.8, fontweight="bold", color="#111827")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="#ffffff")
    plt.close(fig)


def _lr_color(val):
    if not np.isfinite(val):
        return "#475569", "#cbd5e1"
    if val >= 8.5:
        return "#7e22ce", "#f5d0fe"
    if val >= 7.5:
        return "#b91c1c", "#fecaca"
    if val >= 6.8:
        return "#c2410c", "#fed7aa"
    if val >= 6.0:
        return "#a16207", "#fef08a"
    if val >= 5.0:
        return "#15803d", "#bbf7d0"
    return "#1e3a8a", "#bfdbfe"


def plot_sounding_city(data, h_sfc_grid, cid, cname, clat, clon, step, out_dir, valid_brt, valid_utc):
    lat, lon, levs = data["lat"], data["lon"], data["levs"]
    iy = int(np.argmin(np.abs(lat - clat)))
    ix = int(np.argmin(np.abs(lon - clon)))

    sp_hpa = float(data["sp"][iy, ix]) / 100.0
    t2_c = float(data["t2"][iy, ix]) - 273.15
    td2_c = min(float(data["d2"][iy, ix]) - 273.15, t2_c)
    u10_ms, v10_ms = float(data["u10"][iy, ix]), float(data["v10"][iy, ix])
    h_sfc = float(h_sfc_grid[iy, ix])

    order = np.argsort(levs)[::-1]
    levs_s = levs[order].astype(float)
    gh_s = data["gh"][order, iy, ix].astype(float)
    t_s = data["t_pl"][order, iy, ix].astype(float) - 273.15
    q_s = np.maximum(data["q_pl"][order, iy, ix].astype(float), 1e-7)
    u_s = data["u_pl"][order, iy, ix].astype(float)
    v_s = data["v_pl"][order, iy, ix].astype(float)

    e_s = (levs_s * q_s) / (0.622 + 0.378 * q_s)
    td_s = np.minimum((243.5 * np.log(np.maximum(e_s, 1e-4) / 6.112)) / (17.67 - np.log(np.maximum(e_s, 1e-4) / 6.112)), t_s)

    above = levs_s < (sp_hpa - 5.0)
    p_arr = np.concatenate([[sp_hpa], levs_s[above]])
    z_agl = np.concatenate([[2.0], np.maximum(gh_s[above] - h_sfc, 15.0)])
    T_arr = np.concatenate([[t2_c], t_s[above]])
    Td_arr = np.concatenate([[td2_c], td_s[above]])
    u_arr = np.concatenate([[u10_ms], u_s[above]])
    v_arr = np.concatenate([[v10_ms], v_s[above]])

    # Garantir altura monotonicamente crescente
    for i in range(1, len(z_agl)):
        if z_agl[i] <= z_agl[i - 1]:
            z_agl[i] = z_agl[i - 1] + 5.0

    p_u = p_arr * units.hPa
    T_u = T_arr * units.degC
    Td_u = Td_arr * units.degC
    u_kt = (u_arr * 1.94384) * units.knots
    v_kt = (v_arr * 1.94384) * units.knots

    # Termodinâmica via MetPy
    sbcape = sbcin = mlcape = mlcin = mucape = mucin = np.nan
    mllcl_m = lfc_m = el_m = np.nan
    prof = None
    try:
        prof = mpcalc.parcel_profile(p_u, T_u[0], Td_u[0]).to("degC")
        c, ci = mpcalc.surface_based_cape_cin(p_u, T_u, Td_u)
        sbcape, sbcin = float(c.magnitude), float(ci.magnitude)
    except Exception:
        pass
    try:
        c, ci = mpcalc.mixed_layer_cape_cin(p_u, T_u, Td_u, depth=100 * units.hPa)
        mlcape, mlcin = float(c.magnitude), float(ci.magnitude)
        t_ml, td_ml = mpcalc.mixed_layer(p_u, T_u, Td_u, depth=100 * units.hPa)
        p_lcl, _ = mpcalc.lcl(p_u[0], t_ml, td_ml)
        mllcl_m = float(np.interp(float(p_lcl.magnitude), p_arr[::-1], z_agl[::-1]))
    except Exception:
        pass
    try:
        c, ci = mpcalc.most_unstable_cape_cin(p_u, T_u, Td_u)
        mucape, mucin = float(c.magnitude), float(ci.magnitude)
    except Exception:
        pass
    try:
        p_lfc, _ = mpcalc.lfc(p_u, T_u, Td_u)
        if np.isfinite(p_lfc.magnitude):
            lfc_m = float(np.interp(float(p_lfc.magnitude), p_arr[::-1], z_agl[::-1]))
    except Exception:
        pass
    try:
        p_el, _ = mpcalc.el(p_u, T_u, Td_u)
        if np.isfinite(p_el.magnitude):
            el_m = float(np.interp(float(p_el.magnitude), p_arr[::-1], z_agl[::-1]))
    except Exception:
        pass

    # PWAT e DCAPE pontual
    try:
        pwat_mm = float(mpcalc.precipitable_water(p_u, Td_u).to("mm").magnitude)
    except Exception:
        pwat_mm = np.nan
    try:
        dcape_val = float(mpcalc.downdraft_cape(p_u, T_u, Td_u)[0].magnitude)
    except Exception:
        dcape_val = np.nan

    # Taxas de variação vertical da temperatura (Lapse Rates em °C/km)
    def lr_z(z0, z1):
        if z_agl[-1] < z1:
            return np.nan
        t0 = float(np.interp(z0, z_agl, T_arr))
        t1 = float(np.interp(z1, z_agl, T_arr))
        return (t0 - t1) / ((z1 - z0) / 1000.0)

    def lr_p(p0, p1):
        if p_arr[0] < p0 or p_arr[-1] > p1:
            return np.nan
        t0 = float(np.interp(p0, p_arr[::-1], T_arr[::-1]))
        t1 = float(np.interp(p1, p_arr[::-1], T_arr[::-1]))
        z0 = float(np.interp(p0, p_arr[::-1], z_agl[::-1]))
        z1 = float(np.interp(p1, p_arr[::-1], z_agl[::-1]))
        return (t0 - t1) / max((z1 - z0) / 1000.0, 0.3)

    lr01 = lr_z(0.0, 1000.0)
    lr13 = lr_z(1000.0, 3000.0)
    lr03 = lr_z(0.0, 3000.0)
    lr36 = lr_z(3000.0, 6000.0)
    lr69 = lr_z(6000.0, 9000.0)
    lr85 = lr_p(850.0, 500.0)
    lr75 = lr_p(700.0, 500.0)

    # Níveis de 0°C e -20°C
    def z_iso(target_t):
        for i in range(len(T_arr) - 1):
            if (T_arr[i] >= target_t and T_arr[i + 1] <= target_t) or (T_arr[i] <= target_t and T_arr[i + 1] >= target_t):
                if abs(T_arr[i] - T_arr[i + 1]) > 1e-4:
                    w = (T_arr[i] - target_t) / (T_arr[i] - T_arr[i + 1])
                    return (z_agl[i] + w * (z_agl[i + 1] - z_agl[i])) / 1000.0
        return np.nan

    z0_km, zm20_km = z_iso(0.0), z_iso(-20.0)

    # Cinemática (HS — Bunkers Left-Mover)
    hs = np.arange(0.0, 6001.0, 500.0)
    uh = np.interp(hs, z_agl, u_arr)
    vh = np.interp(hs, z_agl, v_arr)
    du1, dv1 = uh[2] - uh[0], vh[2] - vh[0]
    du3, dv3 = uh[6] - uh[0], vh[6] - vh[0]
    du6, dv6 = uh[-1] - uh[0], vh[-1] - vh[0]
    shr01 = float(np.hypot(du1, dv1) * 1.94384)
    shr03 = float(np.hypot(du3, dv3) * 1.94384)
    shr06_ms = float(np.hypot(du6, dv6))
    shr06 = shr06_ms * 1.94384

    u_mean, v_mean = float(np.mean(uh)), float(np.mean(vh))
    mag6 = max(shr06_ms, 1e-3)
    lm_u = u_mean - (dv6 / mag6) * 7.5
    lm_v = v_mean + (du6 / mag6) * 7.5
    lm_spd = float(np.hypot(lm_u, lm_v) * 1.94384)
    lm_dir = float((np.degrees(np.arctan2(-lm_u, -lm_v)) + 360.0) % 360.0)

    srh1_lm = float(sum((uh[i + 1] - lm_u) * (vh[i] - lm_v) - (uh[i] - lm_u) * (vh[i + 1] - lm_v) for i in range(2)))
    srh3_lm = float(sum((uh[i + 1] - lm_u) * (vh[i] - lm_v) - (uh[i] - lm_u) * (vh[i + 1] - lm_v) for i in range(6)))
    srh1_hs, srh3_hs = max(-srh1_lm, 0.0), max(-srh3_lm, 0.0)

    mu_use = mucape if np.isfinite(mucape) else (sbcape if np.isfinite(sbcape) else 0.0)
    ml_use = mlcape if np.isfinite(mlcape) else 0.0
    mlc_use = mlcin if np.isfinite(mlcin) else 0.0

    shr_scp = 0.0 if shr06_ms < 10.0 else min(shr06_ms / 20.0, 1.0)
    scp_val = (max(mu_use, 0.0) / 1000.0) * (srh3_hs / 50.0) * shr_scp

    lcl_t = 0.0 if (not np.isfinite(mllcl_m) or mllcl_m > 2000.0) else (1.0 if mllcl_m < 1000.0 else (2000.0 - mllcl_m) / 1000.0)
    shr_stp = 0.0 if shr06_ms < 12.5 else min(shr06_ms / 20.0, 1.5)
    cin_t = 0.0 if mlc_use < -200.0 else (1.0 if mlc_use > -50.0 else (200.0 + mlc_use) / 150.0)
    stp_val = (max(ml_use, 0.0) / 1500.0) * lcl_t * (srh1_hs / 150.0) * shr_stp * cin_t

    t500_c = float(np.interp(500.0, p_arr[::-1], T_arr[::-1]))
    e_sfc = 6.112 * np.exp((17.67 * td2_c) / (td2_c + 243.5))
    mr_sfc_gkg = min(max((0.622 * e_sfc / max(sp_hpa - e_sfc, 1.0)) * 1000.0, 11.0), 18.0)
    lr75_use = lr75 if np.isfinite(lr75) else 0.0
    ship_val = (max(mu_use, 0.0) * mr_sfc_gkg * max(lr75_use, 0.0) * max(-t500_c, 5.5) * min(max(shr06_ms, 7.0), 27.0)) / 42000000.0
    if mu_use < 1300.0:
        ship_val *= max(mu_use, 0.0) / 1300.0
    if lr75_use < 5.8:
        ship_val *= max(lr75_use, 0.0) / 5.8
    if mu_use < 400.0 or shr06_ms < 8.0:
        ship_val = 0.0

    # === Figura estilo Pivotal Weather ===
    BG, CARD, TXT, MUT = "#0b1220", "#111827", "#f8fafc", "#94a3b8"
    fig = plt.figure(figsize=(13.6, 8.6), dpi=115, facecolor=BG)

    # 1) Skew-T (esquerda)
    skew = SkewT(fig, rotation=42, rect=(0.055, 0.075, 0.485, 0.845))
    ax_s = skew.ax
    ax_s.set_facecolor("#0f172a")
    skew.plot_dry_adiabats(t0=np.arange(-30, 160, 10) * units.degC, color="#475569", alpha=0.35, lw=0.7)
    skew.plot_moist_adiabats(color="#0ea5e9", alpha=0.30, lw=0.75)
    skew.plot_mixing_lines(color="#22c55e", alpha=0.25, lw=0.7, linestyle="--")
    ax_s.axvline(0, color="#38bdf8", ls="--", lw=1.1, alpha=0.85)
    ax_s.axvline(-20, color="#60a5fa", ls=":", lw=1.0, alpha=0.75)

    skew.plot(p_u, T_u, "#ef4444", lw=2.3)
    skew.plot(p_u, Td_u, "#22c55e", lw=2.1)
    if prof is not None:
        skew.plot(p_u, prof, "#facc15", ls="--", lw=1.5, alpha=0.92)
        try:
            skew.shade_cape(p_u, T_u, prof, facecolor="#ef4444", alpha=0.20)
            skew.shade_cin(p_u, T_u, prof, facecolor="#3b82f6", alpha=0.22)
        except Exception:
            pass
    skew.plot_barbs(p_u, u_kt, v_kt, barbcolor="#e2e8f0", flagcolor="#e2e8f0", length=5.5, lw=0.75)
    ax_s.set_ylim(1020, 100)
    ax_s.set_xlim(-35, 42)
    ax_s.set_xlabel("Temperatura (°C)", color=TXT, fontsize=9, fontweight="bold")
    ax_s.set_ylabel("Pressão (hPa)", color=TXT, fontsize=9, fontweight="bold")
    ax_s.tick_params(colors="#cbd5e1", labelsize=8)
    for sp_k in ax_s.spines.values():
        sp_k.set_edgecolor("#334155")

    # 2) Coluna vertical de Lapse Rates estilo Pivotal (encostada ao Skew-T)
    ax_lr = fig.add_axes([0.553, 0.075, 0.068, 0.845], facecolor="#0f172a")
    ax_lr.set_yscale("log")
    ax_lr.set_ylim(1020, 100)
    ax_lr.set_xlim(0, 1)
    ax_lr.set_xticks([])
    ax_lr.set_yticks([])
    for sp_k in ax_lr.spines.values():
        sp_k.set_edgecolor("#334155")
    ax_lr.set_title("Lapse\n(°C/km)", color="#38bdf8", fontsize=7.8, fontweight="bold", pad=4)

    layers_pivotal = [
        (0.0, 1000.0, lr01, "0–1k"),
        (1000.0, 3000.0, lr13, "1–3k"),
        (3000.0, 6000.0, lr36, "3–6k"),
        (6000.0, 9000.0, lr69, "6–9k"),
    ]
    for z_bot, z_top, lr_v, tag in layers_pivotal:
        if z_agl[-1] < z_top:
            continue
        p_bot = float(np.interp(z_bot, z_agl, p_arr))
        p_top = float(np.interp(z_top, z_agl, p_arr))
        bg_c, fg_c = _lr_color(lr_v)
        ax_lr.axhspan(p_top, p_bot, facecolor=bg_c, edgecolor="#0b1220", linewidth=1.2, alpha=0.88)
        p_mid = np.sqrt(p_bot * p_top)
        txt_lr = f"{tag}\n{lr_v:.1f}" if np.isfinite(lr_v) else f"{tag}\n--"
        ax_lr.text(0.5, p_mid, txt_lr, ha="center", va="center", color=fg_c, fontsize=7.1, fontweight="bold")

    # 3) Hodógrafa (topo direito)
    ax_h = fig.add_axes([0.642, 0.565, 0.335, 0.355], facecolor="#0f172a")
    u_k_arr, v_k_arr = u_arr * 1.94384, v_arr * 1.94384
    m9 = z_agl <= 9500.0
    max_r = max(45.0, float(np.nanmax(np.hypot(u_k_arr[m9], v_k_arr[m9])) * 1.18) if np.any(m9) else 50.0)
    max_r = min(max_r, 95.0)
    for r in (20, 40, 60, 80):
        if r <= max_r + 5:
            ax_h.add_patch(Circle((0, 0), r, fill=False, edgecolor="#334155", ls="--", lw=0.75))
            ax_h.text(r * 0.72, -r * 0.72, f"{r}", color="#64748b", fontsize=6.8)
    ax_h.axhline(0, color="#334155", lw=0.8)
    ax_h.axvline(0, color="#334155", lw=0.8)

    # Plotar hodógrafa colorida por camada
    z_fine = np.arange(0.0, min(9000.0, float(z_agl[-1])) + 1.0, 250.0)
    uf_k = np.interp(z_fine, z_agl, u_k_arr)
    vf_k = np.interp(z_fine, z_agl, v_k_arr)
    seg_cols = [(0, 1000, "#ef4444"), (1000, 3000, "#22c55e"), (3000, 6000, "#facc15"), (6000, 9000, "#38bdf8")]
    for z0, z1, col in seg_cols:
        ms = (z_fine >= z0) & (z_fine <= z1)
        if np.sum(ms) >= 2:
            ax_h.plot(uf_k[ms], vf_k[ms], color=col, lw=2.3)

    # Bunkers LM + área SRH 0–3 km
    lm_uk, lm_vk = lm_u * 1.94384, lm_v * 1.94384
    m3 = z_fine <= 3000.0
    if np.sum(m3) >= 2:
        poly_x = np.concatenate([[lm_uk], uf_k[m3], [lm_uk]])
        poly_y = np.concatenate([[lm_vk], vf_k[m3], [lm_vk]])
        ax_h.fill(poly_x, poly_y, color="#38bdf8", alpha=0.14)
    ax_h.plot(lm_uk, lm_vk, "o", color="#f43f5e", mec="#ffffff", ms=6.0, zorder=6)
    ax_h.text(lm_uk + 2.0, lm_vk + 2.0, "LM", color="#fda4af", fontsize=7.5, fontweight="bold")
    ax_h.set_xlim(-max_r, max_r)
    ax_h.set_ylim(-max_r, max_r)
    ax_h.set_aspect("equal", "box")
    ax_h.set_xticks([])
    ax_h.set_yticks([])
    ax_h.set_title("Hodógrafa (kt) • 0–1 / 1–3 / 3–6 / 6–9 km • Bunkers LM (HS)", color="#38bdf8", fontsize=8.0, fontweight="bold", pad=4)
    for sp_k in ax_h.spines.values():
        sp_k.set_edgecolor("#334155")

    # 4) Painel de índices + Tabela de Lapse Rates estilo Pivotal (inferior direito)
    ax_p = fig.add_axes([0.642, 0.055, 0.335, 0.495], facecolor=BG)
    ax_p.axis("off")
    ax_p.set_xlim(0, 1)
    ax_p.set_ylim(0, 1)

    def fmt(v, dec=0, suf=""):
        return "--" if not np.isfinite(v) else f"{v:.{dec}f}{suf}"

    def card(y0, y1):
        ax_p.add_patch(FancyBboxPatch((0.01, y0), 0.98, y1 - y0, boxstyle="round,pad=0.008,rounding_size=0.016", facecolor=CARD, edgecolor="#1e293b", lw=0.9))

    # Card A: Termodinâmica
    card(0.60, 0.985)
    ax_p.text(0.035, 0.952, f"TERMODINÂMICA   •   PWAT: {fmt(pwat_mm, 1, ' mm')}   •   DCAPE: {fmt(dcape_val, 0, ' J/kg')}", fontsize=7.8, fontweight="bold", color="#38bdf8", va="center")
    ax_p.text(0.035, 0.896, "Parcela", fontsize=7.3, color=MUT, fontweight="bold")
    ax_p.text(0.49, 0.896, "CAPE", fontsize=7.3, color=MUT, fontweight="bold", ha="right")
    ax_p.text(0.69, 0.896, "CIN", fontsize=7.3, color=MUT, fontweight="bold", ha="right")
    ax_p.text(0.96, 0.896, "Níveis", fontsize=7.3, color=MUT, fontweight="bold", ha="right")

    rows_th = [
        (0.840, "Superfície (SB)", sbcape, sbcin, f"MLLCL: {fmt(mllcl_m, 0, ' m')}"),
        (0.778, "Camada Mista (ML)", mlcape, mlcin, f"LFC: {fmt(lfc_m, 0, ' m')}"),
        (0.716, "Mais Instável (MU)", mucape, mucin, f"EL: {fmt(el_m, 0, ' m')}"),
    ]
    for yp, lbl, vc, vci, extra_t in rows_th:
        cc = "#f87171" if (np.isfinite(vc) and vc >= 2000) else ("#fb923c" if (np.isfinite(vc) and vc >= 1000) else TXT)
        ax_p.text(0.035, yp, lbl, fontsize=7.6, color="#e2e8f0", va="center")
        ax_p.text(0.49, yp, fmt(vc, 0), fontsize=7.9, fontweight="bold", color=cc, ha="right", va="center")
        ax_p.text(0.69, yp, fmt(vci, 0), fontsize=7.6, color="#93c5fd", ha="right", va="center")
        ax_p.text(0.96, yp, extra_t, fontsize=7.4, color="#cbd5e1", ha="right", va="center")

    ax_p.text(0.035, 0.642, f"T2m / Td2m: {t2_c:.1f}°C / {td2_c:.1f}°C   •   0°C / -20°C: {fmt(z0_km, 1)} / {fmt(zm20_km, 1)} km", fontsize=7.4, color="#cbd5e1", va="center")

    # Card B: Taxas de Variação Vertical da Temperatura (estilo Pivotal)
    card(0.375, 0.575)
    ax_p.text(0.035, 0.542, "TAXA DE VARIAÇÃO VERTICAL DA TEMPERATURA (LAPSE RATES — °C/km)", fontsize=7.4, fontweight="bold", color="#38bdf8", va="center")
    lr_items = [
        ("0–1 km", lr01),
        ("0–3 km", lr03),
        ("3–6 km", lr36),
        ("850–500", lr85),
        ("700–500", lr75),
    ]
    bw = 0.178
    for idx_l, (lbl, lrv) in enumerate(lr_items):
        x0 = 0.03 + idx_l * 0.19
        bg_c, fg_c = _lr_color(lrv)
        ax_p.add_patch(FancyBboxPatch((x0, 0.402), bw, 0.105, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor=bg_c, edgecolor="#0b1220", lw=0.8))
        ax_p.text(x0 + bw / 2, 0.482, lbl, ha="center", va="center", fontsize=6.7, color=fg_c, fontweight="semibold")
        ax_p.text(x0 + bw / 2, 0.432, fmt(lrv, 1), ha="center", va="center", fontsize=8.6, color="#ffffff", fontweight="bold")

    # Card C: Cinemática & Compostos (HS)
    card(0.015, 0.350)
    ax_p.text(0.035, 0.318, f"CINEMÁTICA (HS - LM)   •   Bunkers LM: {lm_dir:03.0f}° / {lm_spd:.0f} kt", fontsize=7.7, fontweight="bold", color="#38bdf8", va="center")

    cin_rows = [
        (0.258, f"Shear 0–1 km: {shr01:.0f} kt", f"SRH 0–1 km: {srh1_lm:.0f} m²/s²"),
        (0.200, f"Shear 0–3 km: {shr03:.0f} kt", f"SRH 0–3 km: {srh3_lm:.0f} m²/s²"),
        (0.142, f"Shear 0–6 km: {shr06:.0f} kt", f"T500: {t500_c:.1f} °C"),
    ]
    for yp, left_t, right_t in cin_rows:
        ax_p.text(0.035, yp, left_t, fontsize=7.6, color="#e2e8f0", va="center", fontweight="semibold")
        ax_p.text(0.53, yp, right_t, fontsize=7.6, color="#e2e8f0", va="center", fontweight="semibold")

    # Badges SCP / STP / SHIP
    scp_bg, scp_fg = ("#7f1d1d", "#fca5a5") if scp_val >= 4.0 else (("#7c2d12", "#fdba74") if scp_val >= 1.0 else ("#1e293b", "#f1f5f9"))
    stp_bg, stp_fg = ("#7f1d1d", "#fca5a5") if stp_val >= 1.0 else (("#7c2d12", "#fdba74") if stp_val >= 0.5 else ("#1e293b", "#f1f5f9"))
    shp_bg, shp_fg = ("#7f1d1d", "#fca5a5") if ship_val >= 1.5 else (("#7c2d12", "#fdba74") if ship_val >= 0.8 else ("#1e293b", "#f1f5f9"))

    for x0, lbl, val, bgc, fgc in (
        (0.035, "SCP", f"{scp_val:.2f}", scp_bg, scp_fg),
        (0.355, "STP", f"{stp_val:.2f}", stp_bg, stp_fg),
        (0.675, "SHIP", f"{ship_val:.2f}", shp_bg, shp_fg),
    ):
        ax_p.add_patch(FancyBboxPatch((x0, 0.035), 0.29, 0.072, boxstyle="round,pad=0.005,rounding_size=0.015", facecolor=bgc, edgecolor="none"))
        ax_p.text(x0 + 0.145, 0.071, f"{lbl}: {val}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=fgc)

    fig.suptitle(
        f"Meteo Experimental • ECMWF IFS 0.25° — {cname} | {valid_brt:%d/%m/%Y %H:%M} BRT ({valid_utc:%H}Z • +{step:03d}h)",
        fontsize=11.4, fontweight="bold", color=TXT, y=0.968,
    )

    spath = os.path.join(out_dir, "soundings", cid, f"f{step:03d}.png")
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    fig.savefig(spath, dpi=115, facecolor=BG)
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
    st = max(1, int(round(1.95 / dx)))

    def idx_lev(target):
        return int(np.argmin(np.abs(levs - target)))

    def dom_minmax(arr, fmt="{:.1f}"):
        vals = arr[in_dom]
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return "--", "--"
        return fmt.format(float(np.min(vals))), fmt.format(float(np.max(vals)))

    i1000, i850, i500, i200 = idx_lev(1000), idx_lev(850), idx_lev(500), idx_lev(200)

    t2_c = data["t2"] - 273.15
    td2_c = np.minimum(data["d2"] - 273.15, t2_c)
    msl_hpa = gaussian_filter(data["msl"] / 100.0, sigma=1.1)
    rain_acc = np.maximum(data["tp_mm"], 0.0)
    if step > 0 and prev_npz:
        with np.load(prev_npz) as prev_d:
            rain_3h = np.maximum(rain_acc - prev_d["tp_mm"], 0.0)
    else:
        rain_3h = np.zeros_like(rain_acc)

    u10_kt, v10_kt = data["u10"] * 1.94384, data["v10"] * 1.94384
    wspd10_kmh = np.hypot(data["u10"], data["v10"]) * 3.6

    sev = compute_severe_2d(
        levs, data["sp"], data["t2"], data["d2"], data["u10"], data["v10"],
        data["gh"], data["t_pl"], data["q_pl"], data["u_pl"], data["v_pl"]
    )
    h_sfc = sev["h_sfc"]

    # Opcionais do GRIB com fallback físico seguro
    tcwv_raw = data.get("tcwv", None)
    pwat = tcwv_raw if (tcwv_raw is not None and np.isfinite(tcwv_raw).any()) else sev["pwat_calc"]

    tcc_raw = data.get("tcc", None)
    if tcc_raw is not None and np.isfinite(tcc_raw).any():
        tcc_pct = np.clip(tcc_raw * (100.0 if np.nanmax(tcc_raw) <= 1.5 else 1.0), 0.0, 100.0)
    else:
        tcc_pct = sev["tcc_est_pct"]

    gust_raw = data.get("gust10", None)
    if gust_raw is not None and np.isfinite(gust_raw).any() and step > 0:
        gust_kmh = np.maximum(gust_raw * 3.6, wspd10_kmh)
        gust_tag = "Rajada Máxima 10 m [km/h]"
    else:
        # Estimativa física no F+000h baseada em mistura de baixos níveis (925/850 hPa)
        w850_kmh = np.hypot(data["u_pl"][i850], data["v_pl"][i850]) * 3.6
        gust_kmh = np.maximum(wspd10_kmh * 1.35, 0.55 * wspd10_kmh + 0.45 * w850_kmh)
        gust_tag = "Rajada Estimada 10 m [km/h] (F+000h)"

    w500_raw = data.get("w500", None)
    has_w500 = (w500_raw is not None and np.isfinite(w500_raw).any())
    omega_up = np.maximum(-w500_raw, 0.0) if has_w500 else np.zeros_like(msl_hpa)

    def save_m(var_id, draw_fn, cmap, norm, ticks, label, mn, mx, extend="max", tick_labels=None):
        render_sigma_ecmwf_map(
            draw_fn,
            os.path.join(out_dir, "maps", var_id, f"f{step:03d}.png"),
            cmap, norm, ticks, label,
            init_dt, valid_brt, valid_utc, step, mn, mx,
            extend=extend, tick_labels=tick_labels,
        )

    # 1) Temp. 2m
    t2_s = gaussian_filter(t2_c, sigma=0.45)
    mn, mx = dom_minmax(t2_c, "{:+.1f}")
    save_m("t2", lambda ax: ax.contourf(LON, LAT, t2_s, levels=TEMP_LVLS, cmap=TEMP_CMAP, norm=TEMP_NORM, extend="both", zorder=3.0), TEMP_CMAP, TEMP_NORM, TEMP_TICKS, "Temperatura do Ar a 2 m [°C]", mn, mx, extend="both")

    # 2) Orvalho 2m
    td_s = gaussian_filter(td2_c, sigma=0.45)
    mn, mx = dom_minmax(td2_c, "{:+.1f}")
    save_m("td2", lambda ax: ax.contourf(LON, LAT, td_s, levels=TD_LVLS, cmap=TD_CMAP, norm=TD_NORM, extend="both", zorder=3.0), TD_CMAP, TD_NORM, TD_TICKS, "Ponto de Orvalho a 2 m [°C]", mn, mx, extend="both")

    # 3) Chuva 3h (pura)
    mn, mx = dom_minmax(rain_3h, "{:.1f}")
    save_m("rain3h", lambda ax: ax.contourf(LON, LAT, rain_3h, levels=RAIN3H_LVLS, cmap=RAIN3H_CMAP, norm=RAIN3H_NORM, extend="max", zorder=3.0) if (step > 0 and np.nanmax(rain_3h) >= RAIN3H_TICKS[0]) else None, RAIN3H_CMAP, RAIN3H_NORM, RAIN3H_TICKS, f"Precipitação em {dt_h}h [mm]", mn, mx)

    # 4) Chuva Acumulada (pura)
    mn, mx = dom_minmax(rain_acc, "{:.1f}")
    save_m("rainacc", lambda ax: ax.contourf(LON, LAT, rain_acc, levels=RAINACC_LVLS, cmap=RAINACC_CMAP, norm=RAINACC_NORM, extend="max", zorder=3.0) if (step > 0 and np.nanmax(rain_acc) >= RAINACC_TICKS[0]) else None, RAINACC_CMAP, RAINACC_NORM, RAINACC_TICKS, f"Precipitação Acumulada Total (00–{step:03d}h) [mm]", mn, mx)

    # 5) MSLP + Vento 10m
    mn, mx = dom_minmax(wspd10_kmh, "{:.0f}")
    def draw_mslp_wind(ax):
        ax.contourf(LON, LAT, gaussian_filter(wspd10_kmh, sigma=0.45), levels=WIND10_LVLS, cmap=WIND10_CMAP, norm=WIND10_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, msl_hpa, levels=np.arange(960, 1044, 2), colors="#0f172a", linewidths=1.05, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.5, color="#0f172a")
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], u10_kt[::st, ::st], v10_kt[::st, ::st], length=4.5, linewidth=0.58, color="#1e293b", zorder=4.8)
    save_m("mslp_wind", draw_mslp_wind, WIND10_CMAP, WIND10_NORM, WIND10_TICKS, "Vento 10 m [km/h] e Pressão MSLP [hPa]", mn, mx)

    # 6) Rajada Máx. 10m
    g_s = gaussian_filter(gust_kmh, sigma=0.45)
    mn, mx = dom_minmax(gust_kmh, "{:.0f}")
    save_m("gust10m", lambda ax: ax.contourf(LON, LAT, g_s, levels=GUST_LVLS, cmap=GUST_CMAP, norm=GUST_NORM, extend="max", zorder=3.0) if np.nanmax(g_s) >= GUST_TICKS[0] else None, GUST_CMAP, GUST_NORM, GUST_TICKS, gust_tag, mn, mx)

    # 7) PWAT
    pw_s = gaussian_filter(pwat, sigma=0.5)
    mn, mx = dom_minmax(pwat, "{:.1f}")
    save_m("pwat", lambda ax: ax.contourf(LON, LAT, pw_s, levels=PWAT_LVLS, cmap=PWAT_CMAP, norm=PWAT_NORM, extend="max", zorder=3.0), PWAT_CMAP, PWAT_NORM, PWAT_TICKS, "Água Precipitável Total — PWAT [mm]", mn, mx)

    # 8) Nuvens (%)
    cc_s = gaussian_filter(tcc_pct, sigma=0.5)
    mn, mx = dom_minmax(tcc_pct, "{:.0f}")
    save_m("tcc", lambda ax: ax.contourf(LON, LAT, cc_s, levels=TCC_LVLS, cmap=TCC_CMAP, norm=TCC_NORM, extend="max", zorder=3.0) if np.nanmax(cc_s) >= TCC_TICKS[0] else None, TCC_CMAP, TCC_NORM, TCC_TICKS, "Cobertura Total de Nuvens [%]", mn, mx)

    # 9) MLCAPE
    ml_s = gaussian_filter(sev["mlcape"], sigma=0.5)
    mn, mx = dom_minmax(sev["mlcape"], "{:.0f}")
    save_m("mlcape", lambda ax: ax.contourf(LON, LAT, ml_s, levels=CAPE_LVLS, cmap=CAPE_CMAP, norm=CAPE_NORM, extend="max", zorder=3.0) if np.nanmax(ml_s) >= CAPE_TICKS[0] else None, CAPE_CMAP, CAPE_NORM, CAPE_TICKS, "MLCAPE — Camada Mista 100 hPa [J/kg]", mn, mx)

    # 10) SBCAPE
    sb_s = gaussian_filter(sev["sbcape"], sigma=0.5)
    mn, mx = dom_minmax(sev["sbcape"], "{:.0f}")
    save_m("sbcape", lambda ax: ax.contourf(LON, LAT, sb_s, levels=CAPE_LVLS, cmap=CAPE_CMAP, norm=CAPE_NORM, extend="max", zorder=3.0) if np.nanmax(sb_s) >= CAPE_TICKS[0] else None, CAPE_CMAP, CAPE_NORM, CAPE_TICKS, "SBCAPE — Base de Superfície [J/kg]", mn, mx)

    # 11) MUCAPE
    mu_s = gaussian_filter(sev["mucape"], sigma=0.5)
    mn, mx = dom_minmax(sev["mucape"], "{:.0f}")
    save_m("mucape", lambda ax: ax.contourf(LON, LAT, mu_s, levels=CAPE_LVLS, cmap=CAPE_CMAP, norm=CAPE_NORM, extend="max", zorder=3.0) if np.nanmax(mu_s) >= CAPE_TICKS[0] else None, CAPE_CMAP, CAPE_NORM, CAPE_TICKS, "MUCAPE — Parcela Mais Instável (0–300 hPa) [J/kg]", mn, mx)

    # 12) CIN
    cin_s = gaussian_filter(np.maximum(-sev["mlcin"], 0.0), sigma=0.5)
    mn, mx = dom_minmax(sev["mlcin"], "{:.0f}")
    save_m("cin", lambda ax: ax.contourf(LON, LAT, cin_s, levels=CIN_LVLS, cmap=CIN_CMAP, norm=CIN_NORM, extend="max", zorder=3.0) if np.nanmax(cin_s) >= CIN_TICKS[0] else None, CIN_CMAP, CIN_NORM, CIN_TICKS, "MLCIN — Inibição Convectiva / Tampa [J/kg]", mn, mx, tick_labels=CIN_LABELS)

    # 13) DCAPE
    dc_s = gaussian_filter(sev["dcape"], sigma=0.55)
    mn, mx = dom_minmax(sev["dcape"], "{:.0f}")
    save_m("dcape", lambda ax: ax.contourf(LON, LAT, dc_s, levels=DCAPE_LVLS, cmap=DCAPE_CMAP, norm=DCAPE_NORM, extend="max", zorder=3.0) if np.nanmax(dc_s) >= DCAPE_TICKS[0] else None, DCAPE_CMAP, DCAPE_NORM, DCAPE_TICKS, "DCAPE — Potencial de Downbursts / Rajadas Convectivas [J/kg]", mn, mx)

    # 14) MLLCL
    lcl_s = gaussian_filter(sev["mllcl_m"], sigma=0.55)
    mn, mx = dom_minmax(sev["mllcl_m"], "{:.0f}")
    save_m("mllcl", lambda ax: ax.contourf(LON, LAT, lcl_s, levels=LCL_LVLS, cmap=LCL_CMAP, norm=LCL_NORM, extend="both", zorder=3.0), LCL_CMAP, LCL_NORM, LCL_TICKS, "MLLCL — Altura da Base das Nuvens [m AGL]", mn, mx, extend="both")

    # 15-17) Taxas de Variação Vertical da Temperatura (Lapse Rates)
    for vid, key, lbl in (
        ("lr03", "lr03", "Taxa de Variação Vertical da Temperatura 0–3 km [°C/km]"),
        ("lr75", "lr75", "Taxa de Variação Vertical da Temperatura 700–500 hPa [°C/km]"),
        ("lr85", "lr85", "Taxa de Variação Vertical da Temperatura 850–500 hPa [°C/km]"),
    ):
        arr_s = gaussian_filter(sev[key], sigma=0.55)
        mn, mx = dom_minmax(sev[key], "{:.1f}")
        save_m(vid, lambda ax, _a=arr_s: ax.contourf(LON, LAT, _a, levels=LR_LVLS, cmap=LR_CMAP, norm=LR_NORM, extend="both", zorder=3.0), LR_CMAP, LR_NORM, LR_TICKS, lbl, mn, mx, extend="both")

    # 18) Shear 0-1 km
    s1_s = gaussian_filter(sev["shr1_kt"], sigma=0.55)
    mn, mx = dom_minmax(sev["shr1_kt"], "{:.0f}")
    def draw_s1(ax):
        if np.nanmax(s1_s) >= SHEAR1_TICKS[0]:
            ax.contourf(LON, LAT, s1_s, levels=SHEAR1_LVLS, cmap=SHEAR1_CMAP, norm=SHEAR1_NORM, extend="max", zorder=3.0)
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], sev["du1_kt"][::st, ::st], sev["dv1_kt"][::st, ::st], length=4.3, linewidth=0.55, color="#1e293b", alpha=0.8, zorder=4.5)
    save_m("shear01", draw_s1, SHEAR1_CMAP, SHEAR1_NORM, SHEAR1_TICKS, "Cisalhamento de Baixos Níveis 0–1 km [kt]", mn, mx)

    # 19) Shear 0-3 km
    s3_s = gaussian_filter(sev["shr3_kt"], sigma=0.55)
    mn, mx = dom_minmax(sev["shr3_kt"], "{:.0f}")
    def draw_s3(ax):
        if np.nanmax(s3_s) >= SHEAR3_TICKS[0]:
            ax.contourf(LON, LAT, s3_s, levels=SHEAR3_LVLS, cmap=SHEAR3_CMAP, norm=SHEAR3_NORM, extend="max", zorder=3.0)
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], sev["du3_kt"][::st, ::st], sev["dv3_kt"][::st, ::st], length=4.3, linewidth=0.55, color="#1e293b", alpha=0.8, zorder=4.5)
    save_m("shear03", draw_s3, SHEAR3_CMAP, SHEAR3_NORM, SHEAR3_TICKS, "Cisalhamento 0–3 km (QLCS / Linhas) [kt]", mn, mx)

    # 20) Shear 0-6 km
    s6_s = gaussian_filter(sev["shr6_kt"], sigma=0.55)
    mn, mx = dom_minmax(sev["shr6_kt"], "{:.0f}")
    def draw_s6(ax):
        if np.nanmax(s6_s) >= SHEAR_TICKS[0]:
            ax.contourf(LON, LAT, s6_s, levels=SHEAR_LVLS, cmap=SHEAR_CMAP, norm=SHEAR_NORM, extend="max", zorder=3.0)
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], sev["du6_kt"][::st, ::st], sev["dv6_kt"][::st, ::st], length=4.4, linewidth=0.55, color="#1e293b", alpha=0.82, zorder=4.5)
    save_m("shear06", draw_s6, SHEAR_CMAP, SHEAR_NORM, SHEAR_TICKS, "Cisalhamento Profundo 0–6 km [kt]", mn, mx)

    # 21) CAPE × Shear
    cs_s = gaussian_filter(sev["cape_shear_k"], sigma=0.55)
    mn, mx = dom_minmax(sev["cape_shear_k"], "{:.1f}")
    def draw_cape_shear(ax):
        if np.nanmax(cs_s) >= CAPESHEAR_TICKS[0]:
            ax.contourf(LON, LAT, cs_s, levels=CAPESHEAR_LVLS, cmap=CAPESHEAR_CMAP, norm=CAPESHEAR_NORM, extend="max", zorder=3.0)
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], sev["du6_kt"][::st, ::st], sev["dv6_kt"][::st, ::st], length=4.3, linewidth=0.52, color="#1e293b", alpha=0.68, zorder=4.5)
    save_m("cape_shear", draw_cape_shear, CAPESHEAR_CMAP, CAPESHEAR_NORM, CAPESHEAR_TICKS, "Sobreposição Severa: MLCAPE × Cisalhamento 0–6 km [×10³ m³/s³]", mn, mx)

    # 22) SRH 0-1 km
    srh1_s = gaussian_filter(sev["srh1_hs"], sigma=0.55)
    mn, mx = dom_minmax(sev["srh1_hs"], "{:.0f}")
    save_m("srh01", lambda ax: ax.contourf(LON, LAT, srh1_s, levels=SRH1_LVLS, cmap=SRH1_CMAP, norm=SRH1_NORM, extend="max", zorder=3.0) if np.nanmax(srh1_s) >= SRH1_TICKS[0] else None, SRH1_CMAP, SRH1_NORM, SRH1_TICKS, "|SRH 0–1 km| Ciclônica (Bunkers LM — HS) [m²/s²]", mn, mx)

    # 23) SRH 0-3 km
    srh3_s = gaussian_filter(sev["srh3_hs"], sigma=0.55)
    mn, mx = dom_minmax(sev["srh3_hs"], "{:.0f}")
    save_m("srh03", lambda ax: ax.contourf(LON, LAT, srh3_s, levels=SRH3_LVLS, cmap=SRH3_CMAP, norm=SRH3_NORM, extend="max", zorder=3.0) if np.nanmax(srh3_s) >= SRH3_TICKS[0] else None, SRH3_CMAP, SRH3_NORM, SRH3_TICKS, "|SRH 0–3 km| Ciclônica (Bunkers LM — HS) [m²/s²]", mn, mx)

    # 24) SCP
    scp_s = gaussian_filter(sev["scp_hs"], sigma=0.55)
    mn, mx = dom_minmax(sev["scp_hs"], "{:.1f}")
    save_m("scp", lambda ax: ax.contourf(LON, LAT, scp_s, levels=SCP_LVLS, cmap=SCP_CMAP, norm=SCP_NORM, extend="max", zorder=3.0) if np.nanmax(scp_s) >= SCP_TICKS[0] else None, SCP_CMAP, SCP_NORM, SCP_TICKS, "Supercell Composite Parameter — SCP (Hemisfério Sul)", mn, mx)

    # 25) STP
    stp_s = gaussian_filter(sev["stp_hs"], sigma=0.55)
    mn, mx = dom_minmax(sev["stp_hs"], "{:.2f}")
    save_m("stp", lambda ax: ax.contourf(LON, LAT, stp_s, levels=STP_LVLS, cmap=STP_CMAP, norm=STP_NORM, extend="max", zorder=3.0) if np.nanmax(stp_s) >= STP_TICKS[0] else None, STP_CMAP, STP_NORM, STP_TICKS, "Significant Tornado Parameter — STP (Hemisfério Sul)", mn, mx)

    # 26) SHIP (Granizo)
    sh_s = gaussian_filter(sev["ship"], sigma=0.55)
    mn, mx = dom_minmax(sev["ship"], "{:.2f}")
    save_m("ship", lambda ax: ax.contourf(LON, LAT, sh_s, levels=SHIP_LVLS, cmap=SHIP_CMAP, norm=SHIP_NORM, extend="max", zorder=3.0) if np.nanmax(sh_s) >= SHIP_TICKS[0] else None, SHIP_CMAP, SHIP_NORM, SHIP_TICKS, "Significant Hail Parameter — SHIP (Granizo Grande)", mn, mx)

    # 27) 850 hPa Temperatura + Espessura 1000-500 hPa
    t850_c = gaussian_filter(data["t_pl"][i850] - 273.15, sigma=0.6)
    thk = gaussian_filter((data["gh"][i500] - data["gh"][i1000]) / 10.0, sigma=0.9)
    mn, mx = dom_minmax(t850_c, "{:+.1f}")
    def draw_t850(ax):
        ax.contourf(LON, LAT, t850_c, levels=T850_LVLS, cmap=T850_CMAP, norm=T850_NORM, extend="both", zorder=3.0)
        cs = ax.contour(LON, LAT, thk, levels=np.arange(510, 600, 3), colors="#1e293b", linewidths=1.0, linestyles="--", zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.5, color="#0f172a")
    save_m("t850_thk", draw_t850, T850_CMAP, T850_NORM, T850_TICKS, "850 hPa: Temperatura [°C] e Espessura 1000–500 hPa [dam]", mn, mx, extend="both")

    # 28) 850 hPa JBN + Theta-e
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
    mn, mx = dom_minmax(spd850, "{:.0f}")
    def draw_jbn850(ax):
        ax.contourf(LON, LAT, spd850, levels=JBN_LVLS, cmap=JBN_CMAP, norm=JBN_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, theta_e_s, levels=np.arange(296, 368, 4), colors="#c2410c", linewidths=1.1, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%dK", fontsize=7.5, color="#9a3412")
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], u850_kt[::st, ::st], v850_kt[::st, ::st], length=4.6, linewidth=0.58, color="#1e293b", zorder=4.8)
    save_m("jbn850", draw_jbn850, JBN_CMAP, JBN_NORM, JBN_TICKS, "850 hPa: Jato de Baixos Níveis [kt] e θe [K]", mn, mx)

    # 29) 700 hPa Umidade Relativa (%)
    rh7_s = gaussian_filter(sev["rh700"], sigma=0.55)
    mn, mx = dom_minmax(sev["rh700"], "{:.0f}")
    save_m("rh700", lambda ax: ax.contourf(LON, LAT, rh7_s, levels=RH700_LVLS, cmap=RH700_CMAP, norm=RH700_NORM, extend="both", zorder=3.0), RH700_CMAP, RH700_NORM, RH700_TICKS, "700 hPa: Umidade Relativa [%] (Intrusão Seca vs. Umidade Média)", mn, mx, extend="both")

    # 30) 500 hPa Ômega (Movimento Ascendente)
    om_s = gaussian_filter(omega_up, sigma=0.55)
    mn, mx = dom_minmax(omega_up, "{:.2f}")
    gh500 = gaussian_filter(data["gh"][i500] / 10.0, sigma=1.0)
    def draw_omega(ax):
        if np.nanmax(om_s) >= OMEGA_TICKS[0]:
            ax.contourf(LON, LAT, om_s, levels=OMEGA_LVLS, cmap=OMEGA_CMAP, norm=OMEGA_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, gh500, levels=np.arange(510, 606, 3), colors="#111827", linewidths=1.05, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.5, color="#0f172a")
    save_m("omega500", draw_omega, OMEGA_CMAP, OMEGA_NORM, OMEGA_TICKS, "500 hPa: Movimento Ascendente (-Ômega) [Pa/s] e Geopotencial [dam]", mn, mx)

    # 31) 500 hPa Cavado & Vorticidade
    u500_ms, v500_ms = data["u_pl"][i500], data["v_pl"][i500]
    R_earth = 6371000.0
    dlat_rad = np.deg2rad(np.gradient(lat))[:, None]
    dlon_rad = np.deg2rad(np.gradient(lon))[None, :]
    cos_lat = np.maximum(np.cos(np.deg2rad(LAT)), 0.1)
    dv_dx = np.gradient(v500_ms, axis=1) / (R_earth * cos_lat * dlon_rad)
    du_dy = np.gradient(u500_ms, axis=0) / (R_earth * dlat_rad)
    vort_cyc = gaussian_filter(-(dv_dx - du_dy) * 1e5, sigma=0.9)
    u500_kt, v500_kt = u500_ms * 1.94384, v500_ms * 1.94384
    mn, mx = dom_minmax(np.maximum(vort_cyc, 0.0), "{:.1f}")
    def draw_h500(ax):
        ax.contourf(LON, LAT, vort_cyc, levels=VORT_LVLS, cmap=VORT_CMAP, norm=VORT_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, gh500, levels=np.arange(510, 606, 3), colors="#111827", linewidths=1.15, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.6, color="#0f172a")
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], u500_kt[::st, ::st], v500_kt[::st, ::st], length=4.6, linewidth=0.58, color="#1e293b", zorder=4.8)
    save_m("h500_vort", draw_h500, VORT_CMAP, VORT_NORM, VORT_TICKS, "500 hPa: Vorticidade Ciclônica [×10⁻⁵ s⁻¹] e Geopotencial [dam]", mn, mx)

    # 32) 200 hPa Jato
    u200_kt, v200_kt = data["u_pl"][i200] * 1.94384, data["v_pl"][i200] * 1.94384
    spd200 = np.hypot(u200_kt, v200_kt)
    gh200 = gaussian_filter(data["gh"][i200] / 10.0, sigma=1.1)
    mn, mx = dom_minmax(spd200, "{:.0f}")
    def draw_jet200(ax):
        ax.contourf(LON, LAT, spd200, levels=JET_LVLS, cmap=JET_CMAP, norm=JET_NORM, extend="max", zorder=3.0)
        cs = ax.contour(LON, LAT, gh200, levels=np.arange(1100, 1280, 6), colors="#111827", linewidths=1.05, zorder=4.2)
        _safe_clabel(ax, cs, fmt="%d", fontsize=7.5, color="#0f172a")
        ax.barbs(LON[::st, ::st], LAT[::st, ::st], u200_kt[::st, ::st], v200_kt[::st, ::st], length=4.6, linewidth=0.58, color="#1e293b", zorder=4.8)
    save_m("jet200", draw_jet200, JET_CMAP, JET_NORM, JET_TICKS, "200 hPa: Jato de Altos Níveis [kt] e Geopotencial [dam]", mn, mx)

    # Sondagens de 3 em 3h para todas as 24 cidades do Sul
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

    sound_steps_set = {st for st, _ in step_files}
    tasks = []
    for i, (st, npz_p) in enumerate(step_files):
        prev_st, prev_p = step_files[i - 1] if i > 0 else (None, None)
        tasks.append((st, prev_st, npz_p, prev_p, args.out, init_dt.isoformat(), st in sound_steps_set))

    print(f"[Render] A gerar 32 mapas e 24 sondagens do Sul (3h) para {len(tasks)} horários em {args.workers} núcleos...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for done_step in ex.map(render_step_task, tasks):
            print(f"  ✓ f{done_step:03d} renderizado", flush=True)

    steps = [st for st, _ in step_files]
    print("[Vídeo] A gerar animações MP4...", flush=True)
    mp4_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex_v:
        futs_v = {ex_v.submit(gerar_mp4_var, vid, steps, args.out): vid for vid, _ in MAP_DEFS}
        for fut in concurrent.futures.as_completed(futs_v):
            vid = futs_v[fut]
            mp4_rel = fut.result()
            if mp4_rel:
                mp4_map[vid] = mp4_rel
                print(f"  ✓ {mp4_rel} pronto", flush=True)

    write_site(args.out, init_dt, steps, mp4_map, sound_steps_set)
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"[OK] Site gerado em {args.out}/ ({len(steps)} quadros, {len(mp4_map)} vídeos MP4).", flush=True)


if __name__ == "__main__":
    main()
