"""Build a downstream cell/face graph and attach the four-reservoir release series."""
import argparse
import csv
import json
import math
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.features import bounds, geometry_mask
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom


ROOT = Path(__file__).resolve().parents[1]
CRS = "EPSG:32649"
PILOT = ROOT / "data/processed/pilot_2025"
ARCHIVE = PILOT / "flood_labels/EMSR848_DaNang_product.zip"
HYDRO = ROOT / "data/processed/train_ready_v06/hydrobasins_l10/hydropower_global_hourly_demo.csv"
ROUTES = ROOT / "assets/dag_4_ho/edges.csv"
LANDCOVER = ROOT / "data/raw/pilot_2025/esa_landcover_30m.tif"


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def ids(rows, name):
    values = [r[name].strip() for r in rows]
    if not all(values) or len(values) != len(set(values)):
        raise ValueError(f"Empty or duplicate {name}")
    return np.asarray(values)


def column(rows, name):
    array = np.array([float(r[name]) for r in rows])
    if not np.isfinite(array).all():
        raise ValueError(f"Missing or infinite {name}")
    return array


def native_mesh(cells_path, faces_path):
    cells = read_csv(cells_path, ["cell_id", "x_m", "y_m", "area_m2", "bed_elevation_m", "is_boundary"])
    faces = read_csv(faces_path, ["face_id", "from_cell", "to_cell", "face_length_m"])
    cell_ids = ids(cells, "cell_id")
    index = {cell: i for i, cell in enumerate(cell_ids)}
    try:
        edges = np.array([[index[r[k].strip()] for r in faces] for k in ("from_cell", "to_cell")])
    except KeyError as exc:
        raise ValueError(f"Face references unknown cell {exc}") from exc
    boundary = column(cells, "is_boundary")
    if not np.isin(boundary, [0, 1]).all():
        raise ValueError("is_boundary must be 0 or 1")
    graph = dict(cell_id=cell_ids, pos_m=np.column_stack([column(cells, "x_m"), column(cells, "y_m")]),
                area_m2=column(cells, "area_m2"), elevation_m=column(cells, "bed_elevation_m"),
                is_boundary=boundary.astype(bool), face_id=ids(faces, "face_id"),
                edge_index=edges, face_length_m=column(faces, "face_length_m"))
    if "manning_n" in cells[0]:
        roughness = column(cells, "manning_n")
        if (roughness <= 0).any():
            raise ValueError("Expected positive Manning n")
        graph["manning_n"] = roughness
    return graph


def pilot_mesh(spacing, domain):
    if spacing <= 0:
        raise ValueError("--cell-size must be positive")
    if domain:
        source = json.loads(domain.read_text(encoding="utf-8-sig"))
    else:
        with ZipFile(ARCHIVE) as archive:
            source = json.loads(archive.read("EMSR848_AOI03_DEL_PRODUCT_areaOfInterestA_v1.json"))
    src_crs = source.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
    shapes = [transform_geom(src_crs, CRS, f["geometry"]) for f in source["features"]]
    if not shapes or any(g["type"] not in ("Polygon", "MultiPolygon") for g in shapes):
        raise ValueError("Domain must contain polygons")
    boxes = np.array([bounds(g) for g in shapes])
    left, bottom = np.floor(boxes[:, :2].min(axis=0) / spacing).astype(int) * spacing
    right, top = np.ceil(boxes[:, 2:].max(axis=0) / spacing).astype(int) * spacing
    transform = from_origin(left, top, spacing, spacing)
    shape = ((top - bottom) // spacing, (right - left) // spacing)
    inside = geometry_mask(shapes, shape, transform, invert=True)
    dem = np.full(shape, np.nan, dtype="float32")
    with ExitStack() as stack:
        tiles = []
        for path in sorted((ROOT / "data/raw/DEM").glob("*FABDEM*.tif")):
            tile = stack.enter_context(rasterio.open(path))
            west, south, east, north = transform_bounds(tile.crs, CRS, *tile.bounds)
            if east > left and west < right and north > bottom and south < top:
                tiles.append(tile)
        if not tiles:
            raise ValueError("No FABDEM tile overlaps the requested domain")
        crop = transform_bounds(CRS, tiles[0].crs, left, bottom, right, top)
        mosaic, affine = merge(tiles, bounds=crop, dtype="float32", nodata=np.nan, indexes=[1])
        reproject(mosaic[0], dem, src_transform=affine, src_crs=tiles[0].crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.average)
    active = inside & np.isfinite(dem)
    row, col = np.where(active)
    index = np.full(shape, -1, dtype="int64")
    index[row, col] = np.arange(len(row))
    # Store each interior face once, oriented east or south. Flow uses this sign convention.
    pairs = []
    for first, second in [(index[:, :-1], index[:, 1:]), (index[:-1, :], index[1:, :])]:
        adjacent = (first >= 0) & (second >= 0)
        pairs.append(np.stack([first[adjacent], second[adjacent]]))
    edges = np.concatenate(pairs, axis=1)
    xy = np.column_stack([left + (col + 0.5) * spacing, top - (row + 0.5) * spacing])
    cell_ids = np.asarray([f"g{spacing}_{left+c*spacing}_{top-r*spacing}" for r, c in zip(row, col)])
    cover = np.zeros(shape, dtype="uint8")
    with rasterio.open(LANDCOVER) as src:
        reproject(rasterio.band(src, 1), cover, dst_transform=transform, dst_crs=CRS,
                  src_nodata=src.nodata, dst_nodata=0, resampling=Resampling.mode)
    return dict(cell_id=cell_ids, pos_m=xy, area_m2=np.full(len(row), float(spacing**2)),
                elevation_m=dem[active], is_boundary=np.bincount(edges.ravel(), minlength=len(row)) < 4,
                landcover_code=cover[active], landcover_valid=cover[active] != 0,
                face_id=np.arange(edges.shape[1]).astype(str), edge_index=edges,
                face_length_m=np.full(edges.shape[1], float(spacing)))


def add_geometry(graph):
    src, dst = graph["edge_index"]
    if not len(src) or np.any(src == dst):
        raise ValueError("Mesh has no interior faces or contains self loops")
    delta = graph["pos_m"][dst] - graph["pos_m"][src]
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= 0) or np.any(graph["face_length_m"] <= 0) or np.any(graph["area_m2"] <= 0):
        raise ValueError("Cell area, shared face length and centre distance must be positive")
    slope = (graph["elevation_m"][src] - graph["elevation_m"][dst]) / length
    graph["edge_attr"] = np.column_stack([delta, graph["face_length_m"], length, slope]).astype("float32")
    graph["edge_features"] = ["dx_m", "dy_m", "face_length_m", "centre_distance_m", "bed_drop_per_m"]
    graph["x_static"] = np.column_stack([graph["area_m2"], graph["elevation_m"]]).astype("float32")
    graph["node_features"] = ["area_m2", "elevation_m"]
    if "manning_n" in graph:
        graph["x_static"] = np.column_stack([graph["x_static"], graph["manning_n"]]).astype("float32")
        graph["node_features"].append("manning_n")


def reservoir_series(path):
    routes = read_csv(ROUTES, ["source", "target", "flow_column"])
    flow_columns = [r["flow_column"] for r in routes]
    rows = read_csv(path, ["timestamp", "source_status", *flow_columns])
    times = np.array([r["timestamp"] for r in rows], dtype="datetime64[us]")
    if np.isnat(times).any() or np.any(times != times.astype("datetime64[h]")):
        raise ValueError("Reservoir timestamps must be on the hour")
    times = times.astype("datetime64[h]")
    if np.unique(times).size != len(rows):
        raise ValueError("Duplicate reservoir timestamp")
    # Reindex gaps explicitly so a routing lag in hours cannot skip missing records.
    grid = np.arange(times.min(), times.max() + np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    at = np.searchsorted(grid, times)
    values = np.full((len(grid), len(routes)), np.nan, dtype="float32")
    values[at] = [[float(r[c]) if r[c].strip() else np.nan for c in flow_columns] for r in rows]
    if np.isinf(values).any() or np.any(values < 0):
        raise ValueError("Expected non-negative releases in m3/s or missing values")
    status = np.full(len(grid), "missing", dtype=f"U{max(7, max(len(r['source_status']) for r in rows))}")
    status[at] = [r["source_status"] for r in rows]
    return dict(time_local=grid.astype(str), release_id=[r["source"]+"_"+r["target"] for r in routes],
                release_column=flow_columns, release_m3s=values, release_valid=np.isfinite(values),
                release_source_status=status)


def route_releases(graph, path):
    rows = read_csv(path, ["release_id", "cell_id", "fraction", "lag_hours", "source"])
    branches = graph["release_id"]
    boundary = {cell: i for i, cell in enumerate(graph["cell_id"]) if graph["is_boundary"][i]}
    fraction = column(rows, "fraction")
    lag = column(rows, "lag_hours")
    if (fraction <= 0).any() or (lag < 0).any() or (lag != np.floor(lag)).any():
        raise ValueError("Routing needs positive fractions and non-negative integer hourly lags")
    links = [(r["release_id"].strip(), r["cell_id"].strip()) for r in rows]
    if len(set(links)) != len(links) or any(b not in branches or c not in boundary for b,c in links):
        raise ValueError("Duplicate route, unknown release or target outside mesh boundary")
    if not all(r["source"].strip() for r in rows):
        raise ValueError("Each boundary link needs a location and routing evidence reference")
    for branch in branches:
        if not math.isclose(sum(f for (b,_), f in zip(links, fraction) if b == branch), 1, abs_tol=1e-6):
            raise ValueError(f"Fractions must sum to 1 for branch {branch}")
    targets = sorted({boundary[c] for _,c in links})
    inflow = np.zeros((len(graph["time_local"]), len(targets)), dtype="float64")
    for (b,c), f, delay in zip(links, fraction, lag.astype(int)):
        flow = graph["release_m3s"][:, branches.index(b)]
        delayed = np.full(len(flow), np.nan)
        if delay < len(flow):
            delayed[delay:] = f * flow[:len(flow) - delay]
        inflow[:, targets.index(boundary[c])] += delayed
    graph.update(boundary_cell_index=targets, dam_inflow_m3s=inflow, dam_inflow_valid=np.isfinite(inflow))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, help="HEC-RAS cell table in EPSG:32649")
    parser.add_argument("--faces", type=Path, help="HEC-RAS interior face table")
    parser.add_argument("--domain", type=Path, help="Pilot domain polygon GeoJSON (default EMS AOI03)")
    parser.add_argument("--cell-size", type=int, help="Pilot square cell width in metres (default 200)")
    parser.add_argument("--hydro", type=Path, default=HYDRO)
    parser.add_argument("--routing", type=Path, help="Verified release-to-boundary mapping CSV")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/downstream_graph/graph.npz")
    args = parser.parse_args()
    if bool(args.cells) != bool(args.faces) or (args.cells and (args.domain or args.cell_size is not None)):
        parser.error("Use --cells and --faces together, or use the pilot grid options")
    if args.cells:
        graph = native_mesh(args.cells, args.faces)
        geometry = {"mode": "imported_mesh", "cells": str(args.cells), "faces": str(args.faces)}
    else:
        size = args.cell_size if args.cell_size is not None else 200
        graph = pilot_mesh(size, args.domain)
        geometry = {"mode": "pilot_square_grid", "domain": str(args.domain or ARCHIVE),
                    "cell_size_m": size, "dem": "data/raw/DEM/*FABDEM*.tif", "landcover": str(LANDCOVER)}
    add_geometry(graph)
    graph.update(reservoir_series(args.hydro))
    routing = route_releases(graph, args.routing) if args.routing else []
    metadata = dict(geometry=geometry, crs=CRS, hydro=str(args.hydro), routing=routing,
                    timezone="Asia/Ho_Chi_Minh assumed; verify original records",
                    flow_sign="positive from edge_index[0] to edge_index[1]",
                    has_hydraulic_targets=False, has_routed_dam_forcing=bool(routing))
    graph["metadata_json"] = json.dumps(metadata, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open("wb") as stream:
            np.savez_compressed(stream, **graph)
        os.replace(temp_path, args.output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"{len(graph['cell_id'])} cells, {len(graph['face_id'])} internal faces, "
          f"{len(graph['time_local'])} hourly steps, {len(routing)} boundary links. {args.output}")


if __name__ == "__main__":
    main()
