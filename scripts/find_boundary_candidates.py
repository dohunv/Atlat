"""Locate the first entry of mapped dam channels into the downstream pilot mesh."""
import argparse
import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np
from pyproj import Transformer
from shapely import LineString, Point, STRtree, box

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/dag_4_ho"
OUT = ROOT / "outputs/downstream_graph"
# channel_routes stores natural river lines starting near each *dam*.
# DM_TB starts at a different outlet and has no such route in the source.
NATURAL_ROUTES = {"AV_VG": "AV", "DM_VG": "DM", "SB_VG": "SB", "ST_TB": "ST"}


class PilotGrid:
    def __init__(self, graph):
        meta = json.loads(str(graph["metadata_json"]))
        if meta["geometry"]["mode"] != "pilot_square_grid":
            raise ValueError("Expected the square pilot mesh; native HEC-RAS faces need their own geometry")
        self.size = size = meta["geometry"]["cell_size_m"]
        self.project = Transformer.from_crs(4326, meta["crs"], always_xy=True)
        self.to_lonlat = Transformer.from_crs(meta["crs"], 4326, always_xy=True)
        self.cells = {tuple(np.floor(p / size).astype(int)) for p in graph["pos_m"]}
        boundary = graph["is_boundary"]
        self.ids = graph["cell_id"][boundary]
        self.centres = graph["pos_m"][boundary]
        self.squares = [box(x-size/2, y-size/2, x+size/2, y+size/2) for x, y in self.centres]
        self.tree = STRtree(self.squares)

    def entry_side(self, idx, entry):
        west, south, east, north = self.squares[idx].bounds
        col, row = np.floor(self.centres[idx] / self.size).astype(int)
        faces = [("west", entry.x-west, (col-1, row)), ("east", east-entry.x, (col+1, row)),
                 ("south", entry.y-south, (col, row-1)), ("north", north-entry.y, (col, row+1))]
        exposed = [name for name, distance, other in faces if abs(distance) < 1e-6 and other not in self.cells]
        if not exposed:
            raise ValueError("Entry did not cross an exposed cell face")
        return "+".join(exposed)  # At a corner, retain both possible exposed faces.

    def first_entry(self, path):
        xy = list(zip(*self.project.transform(*zip(*path))))
        if tuple(np.floor(np.asarray(xy[0]) / self.size).astype(int)) in self.cells:
            raise ValueError("Channel starts inside the mesh; there is no upstream entry from outside")
        chainage = 0.0
        for a, b in zip(xy, xy[1:]):
            segment = LineString([a, b])
            crossings = []
            for idx in self.tree.query(segment, predicate="intersects"):
                cell = self.squares[idx]
                part = segment.intersection(cell)
                if part.length == 0:
                    continue  # A single corner touch does not enter a cell.
                if not cell.contains(part.interpolate(0.5, normalized=True)):
                    raise ValueError("Channel follows a grid edge; inspect both adjacent cells")
                offset = min(segment.project(Point(p)) for p in part.coords)
                crossings.append((offset, idx))
            if crossings:
                offset, idx = min(crossings)
                entry = segment.interpolate(offset)
                return idx, entry, chainage + offset
            chainage += segment.length
        raise ValueError("Mapped channel ends before it enters the active mesh")


def river_entries(site, channels, grid):
    network = nx.DiGraph()
    for feature in channels["features"]:
        if site["site"] in feature["properties"]["sites"]:
            line = [tuple(p) for p in feature["geometry"]["coordinates"]]
            network.add_edges_from(zip(line, line[1:]))
    dam = Point(grid.project.transform(float(site["lon"]), float(site["lat"])))
    starts = [(n, dam.distance(Point(grid.project.transform(*n))))
              for n, degree in network.in_degree() if degree == 0]
    starts = [(n, dist) for n, dist in starts if dist <= 900]  # Source extractor's snap radius.
    if len(starts) != 1 or not nx.is_directed_acyclic_graph(network):
        raise ValueError(f"Ambiguous channel origin or direction for {site['site']}")
    start, snap = starts[0]
    results = {}
    for mouth in channels["mouths"]:
        paths = nx.all_simple_paths(network, start, tuple(mouth["coordinates"]))
        found = False
        for path in paths:
            idx, entry, length = grid.first_entry(path)
            lon, lat = grid.to_lonlat.transform(entry.x, entry.y)
            # Two estuary routes commonly share their entire upstream section.
            key = (int(idx), round(entry.x, 3), round(entry.y, 3), round(length, 3))
            results[key] = dict(cell_id=str(grid.ids[idx]), entry_side=grid.entry_side(idx, entry), entry_lon=round(lon, 7),
                                entry_lat=round(lat, 7), channel_km=round(length/1000, 3),
                                dam_snap_m=round(snap, 1))
            found = True
        if not found:
            raise ValueError(f"No directed path from {site['site']} to {mouth['name']}")
    return results.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=OUT / "graph.npz")
    parser.add_argument("--output", type=Path, default=OUT / "boundary_candidates.csv")
    args = parser.parse_args()
    with np.load(args.graph, allow_pickle=False) as graph:
        grid = PilotGrid(graph)
        branches = list(graph["release_id"])
    routes = json.loads((ASSETS / "channel_routes.geojson").read_text(encoding="utf-8"))
    with (ASSETS / "sites.csv").open(encoding="utf-8-sig") as f:
        sites = {s["site"]: s for s in csv.DictReader(f)}
    if set(branches) != set(NATURAL_ROUTES) | {"DM_TB"}:
        raise ValueError("Review outlet coverage for the releases of this graph")
    rows = []
    for branch in branches:
        base = dict(release_id=branch, lag_hours=None, osm_snapshot_utc=routes["snapshot_utc"])
        if branch == "DM_TB":
            rows.append(dict(base, status="missing_tailrace_route"))
        else:
            for entry in river_entries(sites[NATURAL_ROUTES[branch]], routes, grid):
                rows.append(dict(base, **entry, status="natural_channel_candidate"))
    fields = ["release_id", "status", "cell_id", "entry_side", "entry_lon", "entry_lat", "channel_km",
              "dam_snap_m", "lag_hours", "osm_snapshot_utc"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} records written to {args.output}")


if __name__ == "__main__":
    main()
