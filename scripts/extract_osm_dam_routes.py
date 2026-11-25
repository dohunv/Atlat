"""Trace OSM river ways through the reference reaches and the delta to both estuaries."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import networkx as nx
import numpy as np
import osmium
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, mapping, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep


ASSETS = Path(__file__).resolve().parents[1] / "assets/dag_4_ho"
EMS = ASSETS.parents[1] / "data/processed/pilot_2025/flood_labels/EMSR848_DaNang_product.zip"
PROJECT = Transformer.from_crs(4326, 32649, always_xy=True)
# River endpoints shared with natural=coastline in the regional OSM extract.
MOUTHS = {4726124853: "Cửa Hàn", 4281257777: "Cửa Đại"}


def downstream_endpoint(reaches, first):
    reach = reaches[first]
    previous = None
    seen = {first}
    while reach["properties"]["downstream"] in reaches:
        rid = reach["properties"]["downstream"]
        if rid in seen:
            raise ValueError(f"Cycle at HydroRIVERS reach {rid}")
        seen.add(rid)
        previous, reach = reach, reaches[rid]

    def endpoints(feature):
        geom = feature["geometry"]
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        if len(lines) != 1:
            raise ValueError("Reference reach needs a single continuous part")
        return {tuple(lines[0][0]), tuple(lines[0][-1])}

    if previous is None:
        raise ValueError("Missing upstream junction for terminal reach")
    downstream = endpoints(reach) - endpoints(previous)
    if len(downstream) != 1:
        raise ValueError("Ambiguous terminal HydroRIVERS junction")
    return downstream.pop()


def branch_waterways(ways, coords, main_edges, domain):
    """Clip waterways to the EMS survey area, keeping gaps and excluding main route edges."""
    region = prep(domain)
    features = []
    for wid, (name, kind, refs) in ways.items():
        runs = []
        run = []
        for a, b in zip(refs, refs[1:]):
            if a in coords and b in coords and (a, b) not in main_edges and (b, a) not in main_edges:
                if not run:
                    run.append(coords[a])
                run.append(coords[b])
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        parts = []
        for points in runs:
            line = LineString(points)
            if not region.intersects(line):
                continue
            clipped = line.intersection(domain) if not region.covers(line) else line
            pieces = getattr(clipped, "geoms", [clipped])
            parts.extend(g for g in pieces if g.geom_type == "LineString" and g.length > 0)
        if parts:
            features.append({"type": "Feature", "properties": {"osm_way": wid, "name": name, "waterway": kind},
                             "geometry": mapping(parts[0] if len(parts) == 1 else MultiLineString(parts))})
    return {"type": "FeatureCollection", "domain": "EMSR848 AOI03", "features": features}


def extract(pbf, ems=EMS):
    hydro = json.loads((ASSETS / "rivers.json").read_text(encoding="utf-8"))["hydrorivers"]
    reaches = {f["properties"]["reach"]: f for f in hydro["features"]}
    with (ASSETS / "sites.csv").open(encoding="utf-8") as stream:
        sites = list(csv.DictReader(stream))
    coast = {}
    for n in osmium.FileProcessor(str(pbf), osmium.osm.NODE).with_filter(osmium.filter.IdFilter(MOUTHS.keys())):
        coast[n.id] = (n.location.lon, n.location.lat)
    if coast.keys() != MOUTHS.keys():
        raise ValueError("Missing OSM estuary node; verify the shoreline in this extract")
    parts = [part for f in hydro["features"] for part in f["geometry"]["coordinates"]]
    with ZipFile(ems) as z:
        area = json.loads(z.read("EMSR848_AOI03_DEL_PRODUCT_areaOfInterestA_v1.json"))
    to_wgs84 = Transformer.from_crs(area["crs"]["properties"]["name"], 4326, always_xy=True)
    domain = transform(to_wgs84.transform, unary_union([shape(f["geometry"]) for f in area["features"]]))
    geom = np.concatenate(parts + [list(coast.values()), np.asarray(domain.bounds).reshape(2, 2)])
    west, south = geom.min(axis=0) - .06
    east, north = geom.max(axis=0) + .06
    ways = {}
    reader = osmium.FileProcessor(str(pbf), osmium.osm.WAY)
    snapshot = reader.header.get("osmosis_replication_timestamp")
    on_coast = set()
    kinds = ("river", "stream", "canal")
    tags = [("waterway", kind) for kind in kinds] + [("natural", "coastline")]
    for w in reader.with_filter(osmium.filter.TagFilter(*tags)):
        if w.tags.get("natural") == "coastline":
            on_coast.update(n.ref for n in w.nodes if n.ref in MOUTHS)
        kind = w.tags.get("waterway")
        if kind in kinds:
            ways[w.id] = (w.tags.get("name", ""), kind, [n.ref for n in w.nodes])
    if on_coast != set(MOUTHS):
        raise ValueError("River outlets must share nodes with the OSM coastline")
    required = {ref for _, _, refs in ways.values() for ref in refs}
    coords = {}
    for node in osmium.FileProcessor(str(pbf), osmium.osm.NODE).with_filter(osmium.filter.IdFilter(required)):
        x, y = node.location.lon, node.location.lat
        if west <= x <= east and south <= y <= north:
            coords[node.id] = (x, y)
    ids = list(coords)
    xy = np.column_stack(PROJECT.transform(*np.array(list(coords.values())).T))
    tree = cKDTree(xy)
    positions = dict(zip(ids, xy))
    graph = nx.DiGraph()
    for wid, (_, kind, refs) in ways.items():
        if kind != "river":
            continue
        for a, b in zip(refs, refs[1:]):
            if a in coords and b in coords and a != b:
                graph.add_edge(a, b, way=wid, length=float(np.linalg.norm(positions[a]-positions[b])))

    segments = {}
    outlets_by_edge = {}
    lower_edges = set()
    for site in sites:
        dam = PROJECT.transform(float(site["lon"]), float(site["lat"]))
        end = PROJECT.transform(*downstream_endpoint(reaches, int(site["reference_reach"])))
        # Snap endpoints only. Every intervening coordinate and connection must exist in OSM.
        starts = sorted(tree.query_ball_point(dam, 900), key=lambda i: np.linalg.norm(xy[i]-dam))
        ends = {ids[i] for i in tree.query_ball_point(end, 900)}
        for i in starts:
            first = ids[i]
            if first not in graph:
                continue
            reachable = ends & nx.descendants(graph, first)
            if reachable:
                last = min(reachable, key=lambda n: (np.linalg.norm(positions[n]-end), n))
                route = nx.shortest_path(graph, first, last, weight="length")
                break
        else:
            raise ValueError(f"No connected downstream OSM route for {site['site']}")
        for mouth, name in MOUTHS.items():
            try:
                lower = nx.shortest_path(graph, last, mouth, weight="length")
            except nx.NetworkXNoPath as exc:
                raise ValueError(f"No downstream river path from {site['site']} to {name}") from exc
            for part, is_lower in [(route, False), (lower, True)]:
                for a, b in zip(part, part[1:]):
                    key = (graph[a][b]["way"], a, b)
                    segments.setdefault(key, set()).add(site["site"])
                    outlets_by_edge.setdefault(key, set()).add(name)
                    if is_lower:
                        lower_edges.add(key)

    features = []
    # Preserve original OSM vertex order. Draw overlaps and junctions only once.
    for wid in sorted({key[0] for key in segments}):
        name, _, refs = ways[wid]
        feature = None
        for a, b in zip(refs, refs[1:]):
            key = (wid, a, b)
            members = segments.get(key)
            if not members:
                feature = None
                continue
            props = {"osm_way": wid, "name": name, "sites": sorted(members),
                     "mouths": sorted(outlets_by_edge[key]), "downstream": key in lower_edges}
            if feature is None or feature["properties"] != props:
                feature = {"type": "Feature", "properties": props,
                           "geometry": {"type": "LineString", "coordinates": [coords[a]]}}
                features.append(feature)
            feature["geometry"]["coordinates"].append(coords[b])
    return {"type": "FeatureCollection", "snapshot_utc": snapshot, "source": "© OpenStreetMap contributors (ODbL), Geofabrik Vietnam",
            "mouths": [{"name": name, "osm_node": n, "coordinates": coast[n]} for n, name in MOUTHS.items()],
            "features": features,
            "branches": branch_waterways(ways, coords, {(a, b) for _, a, b in segments}, domain)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path)
    parser.add_argument("--ems", type=Path, default=EMS)
    parser.add_argument("--output", type=Path, default=ASSETS / "channel_routes.geojson")
    args = parser.parse_args()
    result = extract(args.pbf, args.ems)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(result['features'])} channel segments from {result['snapshot_utc']}")
