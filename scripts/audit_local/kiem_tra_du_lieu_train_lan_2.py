"""Kiem tra CHIRPS 2021-2026 va du lieu demo Vu Gia–Thu Bon.

Khong sua du lieu goc. Neu NetCDF loi duong dan Unicode tren Windows,
script thu tao HARD LINK co duong dan ASCII de doc (khong nhan doi dung luong file).

Chay:
    conda activate ai_env
    python kiem_tra_du_lieu_train_lan_2.py --root C:\\ThucTap

Output:
    %USERPROFILE%\\FloodVietnam_TRAIN_INPUT_DIAG.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_netcdf_meta(path: Path) -> dict:
    import xarray as xr

    attempts = []
    engines = ["netcdf4", "h5netcdf", "scipy"]
    for engine in engines:
        try:
            with xr.open_dataset(str(path), engine=engine, decode_times=True) as ds:
                meta = {
                    "engine": engine,
                    "dims": dict(ds.sizes),
                    "variables": list(ds.data_vars),
                    "coords": list(ds.coords),
                }
                if "time" in ds and ds.sizes.get("time", 0):
                    meta["first_time"] = str(ds["time"].values[0])
                    meta["last_time"] = str(ds["time"].values[-1])
                    meta["time_count"] = ds.sizes["time"]
                return {"ok": True, "meta": meta, "attempts": attempts}
        except Exception as exc:
            attempts.append({"engine": engine, "error": f"{type(exc).__name__}: {exc}"[:500]})
    return {"ok": False, "attempts": attempts}


def check_chirps(root: Path) -> list[dict]:
    base = root / "data" / "raw"
    matches = sorted(base.rglob("chirps-v2.0.*.days_p25.nc"))
    result = []
    cache = root / "_nc_ascii_links"  # ASCII, cung o dia de hard link
    for p in matches:
        info = {"source": str(p), "size_bytes": p.stat().st_size}
        with p.open("rb") as fp:
            info["header_hex"] = fp.read(8).hex(" ")
        direct = read_netcdf_meta(p)
        info["direct"] = direct
        if direct["ok"]:
            result.append(info)
            continue
        year = next((y for y in range(2021, 2027) if f".{y}." in p.name), None)
        if year is None:
            info["alias_error"] = "Khong tim duoc nam trong ten file"
            result.append(info)
            continue
        alias = cache / f"chirps_{year}.nc"
        try:
            cache.mkdir(parents=True, exist_ok=True)
            if alias.exists():
                if not os.path.samefile(p, alias):
                    raise FileExistsError(f"Duong dan alias ton tai nhung KHONG phai cung file: {alias}")
            else:
                os.link(str(p), str(alias))
            info["ascii_hardlink_path"] = str(alias)
            info["ascii_hardlink"] = read_netcdf_meta(alias)
        except Exception as exc:
            info["alias_error"] = f"{type(exc).__name__}: {exc}"
        result.append(info)
    return result


def check_hydropower(root: Path) -> dict:
    import pandas as pd

    p = root / "data" / "processed" / "pilot_2025" / "hydropower_clean_unresolved_flags_2024_2026.csv.gz"
    out = {"source": str(p), "exists": p.exists()}
    if not p.exists():
        return out
    df = pd.read_csv(p, compression="gzip", low_memory=False)
    out["columns"] = list(df.columns)
    out["row_count"] = len(df)
    if "timestamp" in df:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_localize(None)
        out["first_time"] = str(ts.min())
        out["last_time"] = str(ts.max())
        start, end = pd.Timestamp("2025-10-23 00:00"), pd.Timestamp("2025-10-27 23:00")
        target = pd.date_range(start, end, freq="h")
        subset = df.loc[(ts >= start) & (ts <= end)].copy()
        tss = ts.loc[subset.index].dt.floor("h")
        present = pd.DatetimeIndex(tss.dropna().unique()).sort_values()
        out["demo_rows"] = len(subset)
        out["demo_unique_hours"] = len(present)
        out["demo_missing_hours"] = [str(x) for x in target.difference(present)]
        var_cols = [c for c in df if any(x in c for x in ["_Q_den_", "_Q_may_", "_Q_tran_", "_Q_xa_tinh_", "_mucnuoc_"])]
        out["demo_nonmissing_by_feature"] = {c: int(subset[c].notna().sum()) for c in var_cols}
    v = root / "data" / "processed" / "pilot_2025" / "discharge_4_dams_72h_verified.csv"
    if v.exists():
        one = pd.read_csv(v)
        out["verified_72h_rows"] = len(one)
        out["verified_72h_columns"] = list(one.columns)
    out["timestamp_timezone_confirmed"] = False
    return out


def check_excel(root: Path) -> list[dict]:
    files = list((root / "data" / "raw").rglob("vanhanhthuydien.xls"))
    out = []
    for p in files:
        with p.open("rb") as f:
            head = f.read(80)
        out.append({"path": str(p), "size_bytes": p.stat().st_size,
                    "first_80_bytes": head.decode("utf-8", errors="replace"),
                    "sha256": hash_file(p),
                    "is_html_table": head.lstrip().lower().startswith(b"<table")})
    return out


def check_geo(root: Path) -> dict:
    files = [p for p in root.rglob("*") if p.is_file()]
    geo = {
        "geodatabases": [str(p) for p in root.rglob("*.gdb") if p.is_dir()],
        "gpkg": [str(p) for p in files if p.suffix.lower() == ".gpkg"],
        "gdb_zips": [str(p) for p in files if p.name.lower().endswith(".gdb.zip")],
        "hecras_hdf": [str(p) for p in files if p.suffix.lower() in (".hdf", ".h5")],
        "hecras_dss": [str(p) for p in files if p.suffix.lower() == ".dss"],
        "river_dag_cache": [str(p) for p in files if "river_dag" in str(p.relative_to(root)).lower()],
    }
    return geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    args = ap.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    report = {"root": str(root), "note": "Doi chieu metadata; KHONG chung nhan du dieu kien train", "chirps": [],
              "hydropower": {}, "xls": [], "geospatial": {}}
    for key, job in [
        ("chirps", check_chirps),
        ("hydropower", check_hydropower),
        ("xls", check_excel),
        ("geospatial", check_geo),
    ]:
        try:
            report[key] = job(root)
        except Exception as exc:
            report[key] = {"error": f"{type(exc).__name__}: {exc}"}
    output = Path.home() / "FloodVietnam_TRAIN_INPUT_DIAG.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Bao cao:", output)
    if isinstance(report["chirps"], list):
        for x in report["chirps"]:
            ok = x.get("direct", {}).get("ok") or x.get("ascii_hardlink", {}).get("ok")
            print("CHIRPS:", Path(x["source"]).name, "DOC_DUOC" if ok else "CHUA_DOC_DUOC")
    if isinstance(report["hydropower"], dict):
        print("Thieu gio demo (lich su):", report["hydropower"].get("demo_missing_hours"))
    if isinstance(report["geospatial"], dict):
        print("GDB:", len(report["geospatial"].get("geodatabases", [])),
              "HEC-HDF:", len(report["geospatial"].get("hecras_hdf", [])))


if __name__ == "__main__":
    main()
