"""Download and export the IMERG Late Run rainfall for the October 2025 Vu Gia–Thu Bon flood."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "https://stac.dynamical.org/nasa-imerg-analysis-late/collection.json"
VARIABLE = "precipitation_surface"
RAW = ROOT / "data/raw/pilot_2025/imerg/imerg_late_v07_20251025_31_30min.nc"
OUT = ROOT / "outputs/hecras_202510"
START_UTC = np.datetime64("2025-10-24T17:00")
END_UTC = np.datetime64("2025-10-31T17:00")
HALF_HOUR = np.timedelta64(30, "m")
TIMES = np.arange(START_UTC, END_UTC, HALF_HOUR)
LOCAL = timezone(timedelta(hours=7), "ICT")
TZ_ID = "Asia/Ho_Chi_Minh"
RAIN_NAME = "imerg_late_v07_hourly_20251025_31_utm49n"
BASIN = "VU GIA THU BON"
PRODUCT = "IMERG-LATE-V07"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
# This native-degree crop includes the UTM extent of the legacy rain grid and prepared terrain.
BBOX = (107.0, 14.8, 109.2, 16.6)


def validate_half_hours(times, values, units):
    if not np.array_equal(times, TIMES) or values.shape[0] != len(TIMES):
        raise ValueError("IMERG intervals must be complete, unique and in UTC order.")
    if units != "kg m-2 s-1":
        raise ValueError(f"Unexpected precipitation-rate units: {units!r}")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Unexpected missing or negative IMERG rainfall values.")


def download(path):
    import icechunk
    import requests
    import xarray as xr

    reply = requests.get(COLLECTION, timeout=25)
    reply.raise_for_status()
    collection = reply.json()
    href = collection["assets"]["icechunk-https"]["href"]
    repo = icechunk.Repository.open(icechunk.http_storage(href))
    session = repo.readonly_session("main")
    west, south, east, north = BBOX
    with xr.open_zarr(session.store, chunks=None, consolidated=False) as ds:
        src = ds[VARIABLE].sel(time=slice(TIMES[0], TIMES[-1]))
        rain = src.where(
            (src.latitude >= south) & (src.latitude <= north)
            & (src.longitude >= west) & (src.longitude <= east), drop=True
        ).transpose("time", "latitude", "longitude").load()
    validate_half_hours(rain.time.values, rain.values, rain.attrs.get("units"))
    out = rain.drop_encoding().to_dataset()
    for variable in out.variables.values():
        variable.attrs.pop("statistics_approximate", None)
    out.attrs = {
        "source": "NASA GPM IMERG Late Run V07, republished by dynamical.org",
        "source_doi": "10.5067/GPM/IMERG/3B-HH-L/07",
        "collection": COLLECTION, "license": "CC BY 4.0 for dynamical.org distribution",
        "store": href, "snapshot": str(session.snapshot_id),
        "time_convention": "UTC, start of 30-minute interval",
        "spatial_resolution_degrees": 0.1,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    out.to_netcdf(part, engine="scipy", encoding={
        "time": {"units": "minutes since 2025-10-24 17:00:00", "dtype": "int32"},
    })
    part.replace(path)
    print(f"Downloaded {rain.shape} IMERG rates to {path}", flush=True)


def read_native_rain(path):
    from scipy.io import netcdf_file
    from rasterio.transform import from_origin

    with netcdf_file(path, mmap=False) as file:
        vars = file.variables
        rain = vars[VARIABLE]
        if rain.dimensions != ("time", "latitude", "longitude"):
            raise ValueError("Unexpected precipitation dimensions.")
        time = vars["time"]
        unit, base = time.units.decode().split(" since ", maxsplit=1)
        if unit != "minutes":
            raise ValueError("Expected NetCDF time in minutes since a UTC epoch.")
        times = np.datetime64(base) + time[:].astype("timedelta64[m]")
        rates = rain[:].astype("float64")
        validate_half_hours(times, rates, rain.units.decode())
        lat, lon = vars["latitude"][:], vars["longitude"][:]
        np.testing.assert_allclose(np.diff(lat), -0.1, atol=1e-9)
        np.testing.assert_allclose(np.diff(lon), 0.1, atol=1e-9)
        transform = from_origin(lon[0]-0.05, lat[0]+0.05, 0.1, 0.1)
        metadata = {k: getattr(file, k).decode() for k in ("source", "source_doi", "store", "snapshot")}
    return rates, transform, metadata


def to_utm_grid(rates, source_transform):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    legacy = next((ROOT / "data/raw").rglob("chirps_precip_utm49n_20251027_total.tif"))
    terrain = OUT / "terrain_fabdem_30m.tif"
    crs, step = "EPSG:32649", 1000
    with rasterio.open(legacy) as old, rasterio.open(terrain) as dem:
        if old.crs.to_string() != crs or dem.crs != old.crs:
            raise ValueError("The legacy rain and model terrain must use UTM 49N.")
        left = int(np.floor(min(old.bounds.left, dem.bounds.left)/step))*step
        bottom = int(np.floor(min(old.bounds.bottom, dem.bounds.bottom)/step))*step
        right = int(np.ceil(max(old.bounds.right, dem.bounds.right)/step))*step
        top = int(np.ceil(max(old.bounds.top, dem.bounds.top)/step))*step
    transform = from_origin(left, top, step, step)
    shape = ((top-bottom)//step, (right-left)//step)

    def project(grid):
        result = np.full(shape, np.nan, dtype="float32")
        reproject(grid, result, src_transform=source_transform, src_crs="EPSG:4326",
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.nearest)
        if not np.isfinite(result).all():
            raise ValueError("IMERG crop leaves uncovered precipitation pixels on the UTM grid.")
        return result

    # kg m-2 s-1 is mm/s for liquid water. Integrate each 1800 s interval.
    hourly_mm = (rates[::2]+rates[1::2])*1800
    grids = np.stack([project(grid) for grid in hourly_mm])
    event_total = project(rates.sum(axis=0)*1800)
    difference = np.max(np.abs(grids.sum(axis=0, dtype="float64")-event_total))
    if difference > 0.001:
        raise ValueError("Hourly aggregation changes the accumulated precipitation.")
    return grids, transform, [left, bottom, right, top], float(difference)


def dss_time(value, interval_end=False):
    midnight_end = interval_end and value.hour == value.minute == 0
    day = value - timedelta(days=1) if midnight_end else value
    clock = "2400" if midnight_end else value.strftime("%H%M")
    return f"{day.day:02d}{MONTHS[day.month-1]}{day.year}:{clock}"


def export_dss(source, out):
    from pydsstools.core.gridinfo import DataType, SpecifiedInfo
    from pydsstools.heclib.dss import HecDss
    from rasterio.crs import CRS

    rates, source_transform, metadata = read_native_rain(source)
    grids, transform, bounds, difference = to_utm_grid(rates, source_transform)
    crs = CRS.from_epsg(32649)
    gridinfo = SpecifiedInfo(data_type=DataType.per_cum, data_units="MM", cell_size=transform.a,
                             shape=grids.shape[1:], crs=crs.to_wkt(version="WKT1_GDAL"),
                             crs_name="EPSG:32649", nodata=-9999, tzid=TZ_ID, tzoffset=7,
                             coords_cell0=(0, 0),
                             lower_left_cell=(int(bounds[0] / transform.a),
                                              int(bounds[1] / transform.a)))
    first = datetime.fromisoformat(str(START_UTC)).replace(tzinfo=timezone.utc).astimezone(LOCAL)
    rows = []
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        temp = Path(stage)
        dss = temp / f"{RAIN_NAME}.dss"
        with HecDss.Open(str(dss), version=7) as file:
            for i, grid in enumerate(grids):
                start = first+timedelta(hours=i)
                end = start+timedelta(hours=1)
                pathname = f"/UTM49N/{BASIN}/PRECIPITATION/{dss_time(start)}/{dss_time(end, True)}/{PRODUCT}/"
                # RAS 7.0.2 uses the lower-left cell indices when locating a DSS grid.
                # Keep the same UTM bounds by indexing the grid relative to (0, 0).
                file.put_grid(grid, pathname, gridinfo, normalize=False)
                rows.append({"interval_start": start.isoformat(), "interval_end": end.isoformat(),
                             "pathname": pathname, "grid_mean_mm": float(grid.mean(dtype="float64")),
                             "grid_max_mm": float(grid.max())})
        with HecDss.Open(str(dss), mode="r") as file:
            if set(file.search_path()) != {row["pathname"] for row in rows}:
                raise ValueError("DSS pathnames are missing, duplicated or shifted.")
            for row, expected in zip(rows, grids):
                grid = file.read_grid(row["pathname"])
                if (CRS.from_wkt(grid.crs) != crs or grid.transform != transform or
                        grid.tzid != TZ_ID or grid.tzoffset != 7 or grid.data_units != "MM"
                        or grid.data_type != "per-cum" or not grid.is_interval or not grid.time_stamped):
                    raise ValueError(f"Invalid grid metadata for {row['pathname']}")
                np.testing.assert_array_equal(grid.read(), expected)
        with (temp / f"{RAIN_NAME}_catalog.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        audit = {
            **metadata, "source_file": source.name,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "dss_sha256": hashlib.sha256(dss.read_bytes()).hexdigest(),
            "interval_start_local": rows[0]["interval_start"], "interval_end_local": rows[-1]["interval_end"],
            "source_30min_intervals": len(rates), "dss_hourly_intervals_verified": len(rows),
            "source_resolution_degrees": 0.1, "output_grid_resampling": "nearest",
            "crs": crs.to_string(), "grid_resolution_m": transform.a, "grid_bounds_m": bounds,
            "dss_lower_left_cell": list(gridinfo.lower_left_cell),
            "grid_shape": grids.shape[1:], "missing_pixels": int(np.isnan(grids).sum()),
            "duration_sum_max_error_mm": difference,
        }
        (temp / f"{RAIN_NAME}_qa.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
        for file in temp.iterdir():
            file.replace(out / file.name)
    print(f"Exported and verified {len(rows)} hourly precipitation grids in {out / dss.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["download", "export"])
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.step == "download":
        download(args.source)
    else:
        export_dss(args.source, args.out)


if __name__ == "__main__":
    main()
