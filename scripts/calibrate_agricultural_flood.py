"""Calibration of the 200 m crop and grass forecasts from pre-event inputs."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from prepare_kaggle_flood200m import cell_pixels


def agricultural_features(frame, pilot, channels_path):
    xy = frame[["easting_m", "northing_m"]].to_numpy()
    height = frame.elevation_m.to_numpy()
    tree = cKDTree(xy)
    features = pd.DataFrame({"height_m": height}, index=frame.index)
    for radius in (300, 1000):
        k = (2 * (radius // 200) + 1) ** 2
        _, neighbors = tree.query(xy, k=k, distance_upper_bound=radius + 1)
        h = np.r_[height, np.nan][neighbors]
        low, high = np.nanpercentile(h, [10, 90], axis=1)
        features[f"height_above_low_{radius}m"] = height - low
        features[f"relief_{radius}m"] = high - low
    with rasterio.open(pilot / "spatial/landcover_aligned_to_s1_20m.tif") as src:
        idx, pixels = cell_pixels(src, xy)
    for cover in (30, 40, 50, 80):
        features[f"share_{cover}"] = np.nan
        features.iloc[idx, -1] = (pixels == cover).mean(axis=(1, 2)).filled(np.nan)
    water = features.share_80.to_numpy() >= .5
    if water.any():
        dist, near = cKDTree(xy[water]).query(xy)
        features["distance_to_water_m"] = dist
        features["height_above_nearest_water_m"] = height - height[water][near]
    network = json.loads(channels_path.read_text(encoding="utf8"))
    lines = gpd.GeoDataFrame.from_features(network["features"] + network["branches"]["features"],
                                           crs=4326).to_crs(32649).geometry.array
    points = shapely.points(xy)
    features["distance_to_channel_m"] = shapely.distance(points, lines[shapely.STRtree(lines).nearest(points)])
    with rasterio.open(pilot / "satellite/sentinel1_boundary_pair/20251016_VV_gamma0_20m.tif") as src:
        idx, pixels = cell_pixels(src, xy)
    db = 10 * np.ma.log10(np.ma.masked_less_equal(pixels.astype(float), 0)).filled(np.nan)
    for pct, values in zip((10, 50, 90), np.nanpercentile(db, (10, 50, 90), axis=(1, 2))):
        features[f"vv_p{pct}_db"] = np.nan
        features.iloc[idx, -1] = values
    return features


def calibrate_agriculture(frame, features, scenarios):
    """Fit wet/dry on train. Select attenuation on validation, independently by cover."""
    adjusted = frame.copy()
    validation = []
    diagnostics = pd.DataFrame(index=frame.index, columns=["wet_score", "factor"], dtype=float)
    diagnostics["factor"] = 1.
    for cover in (30, 40):
        group = frame.cover_code.eq(cover)
        train = group & frame.split.eq(0)
        valid = group & frame.split.eq(1)
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              RandomForestClassifier(n_estimators=160, max_depth=8, min_samples_leaf=12,
                                                     class_weight="balanced", random_state=42, n_jobs=1))
        model.fit(features.loc[train], frame.loc[train, "reference_fraction"] >= .1)
        diagnostics.loc[group, "wet_score"] = model.predict_proba(features.loc[group])[:, 1]
        score = diagnostics.loc[valid, "wet_score"].to_numpy()
        reference = frame.loc[valid, "reference_fraction"].to_numpy()
        previous = frame.loc[valid, "historical_adjusted_fraction"].to_numpy()
        wet = reference >= .1
        previous_hits = ((previous >= .1) & wet).sum()
        trials = []
        for cutoff in (.25, .5, .75):
            for strength in (0., .25, .5, .75, 1.):
                factor = 1 - strength * np.maximum(0., 1 - score / cutoff)
                forecast = previous * factor
                hits = ((forecast >= .1) & wet).sum()
                trials.append(dict(cover=cover, cutoff=cutoff, strength=strength,
                                   mae=np.abs(forecast-reference).mean(),
                                   hits=hits, false_alarms=((forecast >= .1) & ~wet).sum(),
                                   eligible=hits >= .95*previous_hits))
        best = min((r for r in trials if r["eligible"]), key=lambda r:(r["mae"],r["strength"],r["cutoff"]))
        for r in trials:
            r["selected"] = r is best
        validation.extend(trials)
        diagnostics.loc[group,"factor"] = 1 - best["strength"] * np.maximum(
            0., 1 - diagnostics.loc[group, "wet_score"] / best["cutoff"])
    for scenario in scenarios:
        col = f"{scenario}_adjusted_fraction"
        adjusted[col] = frame[col] * diagnostics.factor
    return adjusted, diagnostics, pd.DataFrame(validation)
