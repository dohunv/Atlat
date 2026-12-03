"""Export preliminary October 2025 dam inflows and offshore stage references to DSS-7."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from pydsstools.core import HecTime
from pydsstools.heclib.dss import HecDss


ROOT = Path(__file__).resolve().parents[1]
EVENT = ROOT / "outputs/hecras_202510"
PILOT = ROOT / "data/processed/pilot_2025"
SMOC = ROOT / "data/raw/pilot_2025/boundary_202510"
TZ = "Asia/Ho_Chi_Minh"
TIMES = pd.date_range("2025-10-25", "2025-11-01", freq="h", tz=TZ)
WARMUP = pd.date_range(pd.Timestamp("2025-10-24 01:00", tz=TZ), TIMES[0], inclusive="left", freq="h")
CELERITY_MPS = 1.5
MUSKINGUM_X = 0.25
STEP_SECONDS = 3600
DAM_COMPONENTS = {
    "AV_VG": ("AV_to_VG_m3s", ["AV_Q_may_m3s", "AV_Q_tran_m3s"], "VU GIA"),
    "DM_VG": ("DM_spill_to_VG_m3s", ["DM_Q_tran_m3s"], "VU GIA"),
    "SB_VG": ("SB_to_VG_m3s", ["SB_Q_may_m3s", "SB_Q_tran_m3s"], "VU GIA"),
    "ST_TB": ("ST_to_TB_m3s", ["ST_Q_may_m3s", "ST_Q_tran_m3s"], "THU BON"),
}
SMOC_POINTS = {"cua_han": (16.125, 108.20836), "cua_dai": (15.875, 108.45836)}


def read_releases():
    releases = pd.read_csv(EVENT / "dam_releases_at_source.csv")
    releases.index = pd.DatetimeIndex(pd.to_datetime(releases.pop("timestamp"), utc=True)).tz_convert(TZ)
    pd.testing.assert_index_equal(releases.index, TIMES, check_names=False)

    # Use the contiguous hours after the gap at midnight on 24 October.
    history = pd.read_csv(PILOT / "hydropower_clean_unresolved_flags_2024_2026.csv.gz",
                          index_col="timestamp", parse_dates=["timestamp"])
    history.index = history.index.tz_localize(TZ)
    columns = [column for _, sources, _ in DAM_COMPONENTS.values() for column in sources]
    history = history.reindex(index=WARMUP, columns=columns)
    flags = pd.read_csv(PILOT / "hydropower_quality_flags.csv", parse_dates=["timestamp"])
    flagged = flags["timestamp"].dt.tz_localize(TZ).isin(WARMUP) & flags["variable"].isin(columns)
    if flagged.any() or not np.isfinite(history.to_numpy()).all() or (history < 0).any().any():
        raise ValueError("The routing warm-up has missing or suspect source releases.")
    warmup = pd.DataFrame({name: history[sources].sum(axis=1) for name, sources, _ in DAM_COMPONENTS.values()})
    return releases, warmup


def route_muskingum(inflow, length_km):
    travel_hours = length_km * 1000 / CELERITY_MPS / STEP_SECONDS
    subreaches = max(1, round(travel_hours))
    k = travel_hours / subreaches
    x = MUSKINGUM_X
    denominator = 2 * k * (1 - x) + 1
    c0, c1, c2 = (1 - 2 * k * x) / denominator, (1 + 2 * k * x) / denominator, (denominator - 2) / denominator
    if min(c0, c1, c2) < 0 or not np.isclose(c0 + c1 + c2, 1):
        raise ValueError("Muskingum coefficients must be nonnegative and sum to one.")

    peak_balance_error = 0.0
    for _ in range(subreaches):
        outflow = np.empty_like(inflow)
        outflow[0] = inflow[0]
        for hour in range(1, len(inflow)):
            outflow[hour] = c0 * inflow[hour] + c1 * inflow[hour - 1] + c2 * outflow[hour - 1]
        storage = k * STEP_SECONDS * (x * inflow + (1 - x) * outflow)
        net_inflow = inflow - outflow
        balance = np.diff(storage) - 0.5 * STEP_SECONDS * (net_inflow[1:] + net_inflow[:-1])
        peak_balance_error = max(peak_balance_error, float(np.max(np.abs(balance))))
        inflow = outflow
    if not np.isfinite(outflow).all() or np.min(outflow) < 0 or peak_balance_error > 1e-5:
        raise ValueError("Invalid flow or storage balance in the routed reach.")
    return outflow, {"distance_km": length_km, "k_hours": travel_hours, "subreaches": subreaches,
                     "max_subreach_hourly_balance_error_m3": peak_balance_error}


def export_dss(path, series):
    clock = TIMES.tz_localize(None).to_pydatetime().tolist()
    start, end = [HecTime(value).date() + " " + HecTime(value).time() for value in (clock[0], clock[-1])]
    with HecDss.Open(str(path.resolve()), version=7) as dss:
        for pathname, units, values in series:
            dss.put_ts(pathname, start_time=start, values=values, data_units=units, data_type="INST-VAL", tzid=TZ)
    with HecDss.Open(str(path.resolve()), mode="r") as dss:
        for pathname, units, values in series:
            result = dss.read_ts(pathname, window=(start, end))
            if [stamp.datetime() for stamp in result.times] != clock:
                raise ValueError(f"DSS date-time round-trip failed for {pathname}")
            if (result.data_units, result.data_type, result.tzid) != (units, "INST-VAL", TZ):
                raise ValueError(f"DSS metadata round-trip failed for {pathname}")
            np.testing.assert_allclose(result.values, values, rtol=1e-7, atol=1e-7)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_trial(out):
    candidates = pd.read_csv(ROOT / "outputs/downstream_graph/boundary_candidates.csv", index_col="release_id")
    releases, warmup = read_releases()
    trial = pd.DataFrame(index=TIMES)
    routing = {}
    for branch, (name, _, _) in DAM_COMPONENTS.items():
        candidate = candidates.loc[branch]
        length = float(candidate.channel_km)
        source = pd.concat([warmup[name], releases[name]]).to_numpy()
        if candidate.status != "natural_channel_candidate" or not np.isfinite(length) or length <= 0:
            raise ValueError(f"No continuous river length for {branch}")
        if not np.isfinite(source).all() or np.min(source) < 0:
            raise ValueError(f"Invalid source releases for {branch}")
        flow, details = route_muskingum(source, length)
        trial[f"{branch}_routed_m3s"] = flow[len(WARMUP):]
        routing[branch] = {**details, "cell_id": candidate.cell_id,
                           "entry_latitude": candidate.entry_lat, "entry_longitude": candidate.entry_lon}

    flow_records = []
    for boundary in ("VU GIA", "THU BON"):
        branches = [branch for branch, (_, _, river) in DAM_COMPONENTS.items() if boundary == river]
        if len({routing[branch]["cell_id"] for branch in branches}) != 1:
            raise ValueError(f"Source reaches for {boundary} have different boundary cells")
        total = trial[[f"{branch}_routed_m3s" for branch in branches]].sum(axis=1)
        trial[f"{boundary.lower().replace(' ', '_')}_dams_only_m3s"] = total
        flow_records.append((f"/VU GIA-THU BON/{boundary}/FLOW//1HOUR/TRIAL-DAMS-MUSKINGUM/", "CMS", total.to_numpy()))
    trial["DM_TB_unrouted_at_source_m3s"] = releases["DM_turbine_to_TB_m3s"]

    stage_records = []
    for outlet, coordinates in SMOC_POINTS.items():
        raw = json.loads((SMOC / f"smoc_{outlet}_20251025_31.json").read_text(encoding="utf-8"))
        if (raw["latitude"], raw["longitude"]) != coordinates or raw["utc_offset_seconds"] != 25_200:
            raise ValueError(f"Wrong SMOC grid point or timezone for {outlet}")
        if raw["hourly_units"]["sea_level_height_msl"] != "m":
            raise ValueError(f"Wrong SMOC units for {outlet}")
        times = pd.DatetimeIndex(pd.to_datetime(raw["hourly"]["time"])).tz_localize(TZ)
        pd.testing.assert_index_equal(times, TIMES, check_names=False)
        values = np.asarray(raw["hourly"]["sea_level_height_msl"], dtype=float)
        if values.shape != (len(TIMES),) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete SMOC stage series for {outlet}")
        trial[f"{outlet}_smoc_global_msl_m"] = values
        name = outlet.upper().replace("_", " ")
        stage_records.append((f"/VU GIA-THU BON/{name}/STAGE//1HOUR/SMOC-REFERENCE-GLOBAL-MSL/", "M", values))

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        pending = Path(temp)
        checks = []
        for file, records in [("trial_inflow_dams_muskingum_202510.dss", flow_records),
                              ("trial_stage_smoc_reference_202510.dss", stage_records)]:
            sha256 = export_dss(pending / file, records)
            for pathname, units, values in records:
                checks.append({"file": file, "selector_pathname": pathname, "units": units, "type": "INST-VAL",
                               "samples_verified": len(values), "maximum": float(np.max(values)),
                               "time_of_first_maximum": TIMES[np.argmax(values)].isoformat(), "sha256": sha256})
        trial.to_csv(pending / "trial_boundaries_202510_hourly.csv", index_label="timestamp", float_format="%.6f")
        qa = {
            "status": "trial_inputs_only_not_calibrated",
            "start": TIMES[0].isoformat(), "end": TIMES[-1].isoformat(),
            "routing_warmup_start": WARMUP[0].isoformat(), "routing_warmup_hours": len(WARMUP),
            "celerity_mps_assumed": CELERITY_MPS, "muskingum_x_assumed": MUSKINGUM_X, "routing": routing,
            "omitted_flow": ["Dak Mi 4 turbine releases via the unconfirmed 4B/4C route",
                             "upstream lateral inflows and any unreported reservoir release components"],
            "stage": {"source": "Meteo-France SMOC via Open-Meteo", "grid_points_lat_lon": SMOC_POINTS,
                      "vertical_reference": "global mean sea level", "terrain_datum_conversion_applied": False},
            "dss_records": checks,
        }
        (pending / "trial_boundaries_202510_qa.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
        for path in pending.iterdir():
            path.replace(out / path.name)
    print(f"Verified four DSS time series with {len(TIMES)} hourly samples each in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EVENT / "trial_boundaries")
    prepare_trial(parser.parse_args().out)
