"""Build the perimeter, four BC lines and terrain for the October 2025 RAS trial."""

from pathlib import Path
import json

import geopandas as gpd
import numpy as np
from pyproj import CRS
import rasterio
from rasterio.features import geometry_mask
from rasterio.fill import fillnodata
from scipy.ndimage import distance_transform_edt
from shapely import contains_xy
from shapely.geometry import LineString, Point, box
from shapely.geometry.polygon import orient


ROOT = Path(__file__).resolve().parents[1]
EVENT = ROOT / "outputs/hecras_202510"
OUTPUT = EVENT / "ras_2d_trial"
AREA = "VGTB 2D"
SPACING = 400
CRS_ID = 32649
OPENINGS = [
    ("VU GIA", 52783077, "g200_162400_1751600", 740),
    ("THU BON", 479692196, "g200_180800_1726600", 740),
    ("CUA HAN", 295002218, None, 950),
    ("CUA DAI", 479692195, None, 950),
]


def build_geometry(bounds):
    reference = EVENT / "geometry_references.gpkg"
    domain = gpd.read_file(reference, layer="copernicus_aoi_reference").geometry.iloc[0].simplify(50)
    inlets = gpd.read_file(reference, layer="inlet_candidates").set_index("cell_id").geometry
    routes = gpd.read_file(ROOT / "assets/dag_4_ho/channel_routes.geojson").to_crs(CRS_ID)
    for inlet in inlets:
        domain = domain.union(inlet.buffer(520, quad_segs=8))
    domain = domain.intersection(box(*bounds).buffer(-90))

    bc_lines = []
    for name, way, cell, width in OPENINGS:
        segments = list(routes.loc[routes.osm_way == way].geometry)
        if cell:
            center = inlets.loc[cell]
            route = min(segments, key=lambda line: line.distance(center))
        else:
            route = segments[-1]
            center = Point(route.coords[-1])
        origin = np.array(center.coords[0])
        station = route.project(center)
        vector = (np.asarray(route.interpolate(min(station + 225, route.length)).coords[0])
                  - np.asarray(route.interpolate(max(station - 225, 0)).coords[0]))
        outward = vector / np.linalg.norm(vector) * (-1 if cell else 1)
        left = np.array([-outward[1], outward[0]])
        cut = LineString([origin, origin + 12_000 * outward]).buffer(width / 2, cap_style="flat")
        domain = domain.difference(cut)
        if domain.geom_type == "MultiPolygon":
            domain = max(domain.geoms, key=lambda polygon: polygon.area)
        section = LineString([origin + left * (width / 2 - 30), origin - left * (width / 2 - 30)])
        if section.difference(domain.boundary.buffer(1)).length > 1:
            raise ValueError(f"The full {name} boundary line must run along the perimeter.")
        # RAS Mapper expects the external line just outside the area, left to right looking downstream.
        order = list(section.coords)[::(-1 if cell else 1)]
        line = LineString([np.asarray(point) + outward * 5 for point in order])
        bc_lines.append({"name": name, "kind": "flow" if cell else "stage", "geometry": line,
                         "easting": origin[0], "northing": origin[1], "surveyed": False})

    if not domain.is_valid or domain.interiors:
        raise ValueError("Trial perimeter must be a valid polygon without islands.")
    return orient(domain, sign=-1), bc_lines


def prepare_terrain(original, profile, domain):
    transform = profile["transform"]
    zone = geometry_mask([domain.buffer(60)], transform=transform, out_shape=original.shape, invert=True)
    missing = original == profile["nodata"]
    target = missing & zone
    with rasterio.open(EVENT / "landcover_worldcover_30m.tif") as cover:
        if cover.shape != original.shape or cover.transform != transform:
            raise ValueError("Land cover and FABDEM have different grids.")
        water = cover.read(1) == 80

    # Water pixels without FABDEM are given a synthetic bed for a software test only.
    water_bed = target & water
    terrain = original.copy()
    terrain[water_bed] = -2.0
    land_holes = target & ~water
    interpolated = fillnodata(terrain, mask=(~(missing & ~water_bed)).astype("uint8"), max_search_distance=14)
    terrain[land_holes] = interpolated[land_holes]
    remaining = (terrain == profile["nodata"]) & zone
    if remaining.any():
        nearest = distance_transform_edt(missing & ~water_bed, return_distances=False, return_indices=True)
        terrain[remaining] = terrain[nearest[0][remaining], nearest[1][remaining]]
    if (terrain[zone] == profile["nodata"]).any():
        raise ValueError("Trial terrain has missing pixels in the buffered perimeter.")

    terrain_path = OUTPUT / "fabdem_trial_fill.tif"
    with rasterio.open(terrain_path, "w", **profile) as destination:
        destination.write(terrain, 1)
    mask_profile = {**profile, "dtype": "uint8", "nodata": 255}
    patch = np.zeros(original.shape, dtype="uint8")
    patch[water_bed] = 1
    patch[land_holes] = 2
    patch[remaining] = 3
    with rasterio.open(OUTPUT / "terrain_trial_fill_mask.tif", "w", **mask_profile) as destination:
        destination.write(patch, 1)
    inside = geometry_mask([domain], transform=transform, out_shape=original.shape, invert=True)
    return {"pixels_in_domain": int(inside.sum()), "original_missing_pixels": int((inside & missing).sum()),
            "synthetic_water_bed_m": -2.0, "synthetic_water_bed_pixels": int((inside & water_bed).sum()),
            "interpolated_other_pixels": int((inside & land_holes & ~remaining).sum()),
            "nearest_filled_pixels": int((inside & remaining).sum())}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(EVENT / "terrain_fabdem_30m.tif") as source:
        domain, bc_lines = build_geometry(source.bounds)
        terrain_report = prepare_terrain(source.read(1), source.profile, domain)

    bounds = domain.bounds
    xs = np.arange(bounds[0] + SPACING / 2, bounds[2], SPACING)
    ys = np.arange(bounds[3] - SPACING / 2, bounds[1], -SPACING)
    x, y = np.meshgrid(xs, ys)
    mask = contains_xy(domain, x, y)
    seeds = np.column_stack((x[mask], y[mask]))
    layers = OUTPUT / "trial_geometry.gpkg"
    gpd.GeoDataFrame({"name": [AREA]}, geometry=[domain], crs=CRS_ID).to_file(layers, layer="perimeter")
    gpd.GeoDataFrame(bc_lines, crs=CRS_ID).to_file(layers, layer="boundary_lines")
    gpd.GeoDataFrame({"seed": np.arange(len(seeds))}, geometry=gpd.points_from_xy(*seeds.T),
                     crs=CRS_ID).to_file(layers, layer="mesh_seeds")
    (OUTPUT / "utm49n.prj").write_text(CRS.from_epsg(CRS_ID).to_wkt(version="WKT1_ESRI"), encoding="ascii")
    report = {"mesh_spacing_m": SPACING, "seed_count": len(seeds), "area_km2": domain.area / 1e6,
              "terrain": terrain_report}
    (OUTPUT / "trial_geometry_qa.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
