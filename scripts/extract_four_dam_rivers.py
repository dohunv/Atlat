"""Trích nhánh sông tự nhiên tham chiếu từ cache HydroRIVERS và đường thủy OSM quanh đập."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, LineString, mapping, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/dag_4_ho"


def collection(features):
    return {"type": "FeatureCollection", "features": features}


def feature(geometry, **properties):
    return {"type": "Feature", "properties": properties, "geometry": mapping(geometry)}


def extract(river_file, osm_file, ems_zip, destination):
    sites = pd.read_csv(ASSETS / "sites.csv")
    rivers = gpd.read_file(river_file).to_crs(4326).set_index("HYRIV_ID", verify_integrity=True)
    with ZipFile(ems_zip) as archive:
        key = next(k for k in archive.namelist() if k.endswith("areaOfInterestA_v1.json"))
        aoi = unary_union([shape(f["geometry"]) for f in json.loads(archive.read(key))["features"]])
    associations = {}
    for site in sites.itertuples():
        rid = site.reference_reach
        seen = set()
        while rid in rivers.index:
            if rid in seen:
                raise ValueError(f"Chu trình tại {rid}")
            seen.add(rid)
            associations.setdefault(rid, []).append(site.site)
            segment = rivers.loc[rid]
            if segment.geometry.intersects(aoi):
                break
            rid = int(segment.NEXT_DOWN)
    natural = [feature(rivers.loc[r].geometry, reach=int(r), downstream=int(rivers.loc[r].NEXT_DOWN),
                       sites=ids) for r, ids in associations.items()]
    pts = gpd.GeoSeries([Point(s.lon,s.lat) for s in sites.itertuples()], crs=4326)
    local = unary_union(pts.to_crs(32649).buffer(8000).to_crs(4326))
    with gzip.open(osm_file,"rt",encoding="utf8") as stream:
        osm = json.load(stream)
    detail = []
    for way in osm["ways"]:
        line = LineString([osm["nodes"][str(i)] for i in way["nodes"]])
        if line.intersects(local):
            clipped = line.intersection(local)
            if clipped.geom_type in ("LineString","MultiLineString"):
                detail.append(feature(clipped, osm_way=way["id"], name=way.get("name"), waterway=way["waterway"]))
    result = {"hydrorivers":collection(natural),"osm":collection(detail),"osm_date":osm["snapshot_utc"]}
    destination.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":")),encoding="utf8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("hydrorivers","osm","ems"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    extract(a.hydrorivers, a.osm, a.ems, ASSETS/"rivers.json")

