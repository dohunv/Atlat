"""Dựng DAG vận hành bốn hồ, gói đặc trưng và bản đồ HTML dùng được ngoại tuyến."""
import argparse
import base64
import io
import json
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import h5py
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.io import MemoryFile
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform, transform_bounds, transform_geom
from rasterio.transform import from_bounds
from shapely.geometry import Point, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/dag_4_ho"
START = pd.Timestamp("2025-10-23")
HOURS = pd.date_range(START, periods=120, freq="h")
FIELDS = ["mucnuoc_m", "Q_den_m3s", "Q_may_m3s", "Q_tran_m3s", "Q_xa_tinh_m3s"]
SINKS = {"VG": "Vu Gia", "TB": "Thu Bồn"}


def elevations(raw, sites):
    result = {}
    sources = [*sorted((raw/"DEM").glob("*.tif")), raw/"pilot_2025/fabdem_N15E108.tif"]
    for p in sources:
        if not p.is_file():
            continue
        with rasterio.open(p) as ds:
            xs, ys = transform("EPSG:4326", ds.crs, sites.lon, sites.lat)
            for row,x,y in zip(sites.itertuples(),xs,ys):
                if row.site in result or not (ds.bounds.left <= x < ds.bounds.right and ds.bounds.bottom < y <= ds.bounds.top):
                    continue
                val = next(ds.sample([(x,y)], masked=True))[0]
                if not np.ma.is_masked(val) and np.isfinite(val):
                    result[row.site] = (float(val),p.name)
    return result


def rainfall(raw, sites):
    path = next(raw.rglob("chirps-v2.0.2025.days_p25.nc"))
    rows = []
    with h5py.File(path) as f:
        days = pd.to_datetime(f["time"][:],unit="D",origin="1980-01-01")
        for s in sites.itertuples():
            i = np.abs(f["latitude"][:]-s.lat).argmin()
            j = np.abs(f["longitude"][:]-s.lon).argmin()
            values = f["precip"][:,i,j].astype(float)
            values[values < 0] = np.nan
            rain = pd.Series(values,index=days)
            for day in HOURS.normalize().unique():
                obs = day - pd.Timedelta(days=1)
                rows.append((s.site,day,obs,float(f["longitude"][j]),float(f["latitude"][i]),rain.loc[obs]))
    return pd.DataFrame(rows,columns=["site","day","rain_source_day","rain_grid_lon","rain_grid_lat","rain_prev_day_mm"])


def terrain_layer(raw):
    """Ghép DEM cho khung xem bốn hồ và vùng EMS vào một ảnh nền Web Mercator."""
    w,s,e,n = (107.47,15.24,108.58,16.34)
    bounds=transform_bounds("EPSG:4326","EPSG:3857",w,s,e,n)
    size=720
    dst=np.full((size,size),np.nan,"float32")
    affine=from_bounds(*bounds,size,size)
    for path in sorted((raw/"DEM").glob("*.tif")):
        with rasterio.open(path) as src:
            west,south,east,north=transform_bounds(src.crs,"EPSG:4326",*src.bounds)
            if east<w or west>e or north<s or south>n:
                continue
            tile=np.full_like(dst,np.nan)
            reproject(rasterio.band(src,1),tile,src_transform=src.transform,src_crs=src.crs,
                      dst_transform=affine,dst_crs="EPSG:3857",src_nodata=src.nodata,
                      dst_nodata=np.nan,resampling=Resampling.average)
            np.copyto(dst,tile,where=np.isfinite(tile))
    h=np.nan_to_num(dst,nan=0.)
    gy,gx=np.gradient(h,abs(affine.e),affine.a)
    light=np.clip((gy-gx)*38,-32,32)
    height=np.clip(h/1500,0,1)
    rgba=np.zeros((*h.shape,4),dtype=np.uint8)
    for k,(lo,hi) in enumerate([(234,153),(237,172),(220,148)]):
        rgba[:,:,k]=np.clip(lo+(hi-lo)*height+light,0,255)
    rgba[:,:,3]=np.where(np.isfinite(dst),235,0)
    buf=io.BytesIO()
    Image.fromarray(rgba).save(buf,format="PNG")
    return {"bounds":[[s,w],[n,e]],"image":"data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()}


def image_payload(image, bounds):
    buffer=io.BytesIO()
    Image.fromarray(image).save(buffer,format="PNG")
    w,s,e,n=transform_bounds("EPSG:3857","EPSG:4326",*bounds)
    return {"image":"data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode(),"bounds":[[s,w],[n,e]]}


def model_layers(path, original=False, previous_fp=()):
    """Render cell predictions on Leaflet's Web Mercator grid using nearest neighbours."""
    if not path.is_file():
        return None
    cells = pd.read_csv(path)
    fraction = cells.historical_fraction if original else cells.historical_adjusted_fraction
    half = 100
    x, y = cells.easting_m, cells.northing_m
    bounds = (x.min()-half, y.min()-half, x.max()+half, y.max()+half)
    width = int((bounds[2]-bounds[0])/200)
    height = int((bounds[3]-bounds[1])/200)
    affine = from_bounds(*bounds, width, height)
    merc = transform_bounds("EPSG:32649", "EPSG:3857", *bounds)
    cols = ((x-bounds[0])//200).astype(int)
    rows = ((bounds[3]-y)//200).astype(int)
    water = ["#eef2ed","#b2e3e1","#60b8c3","#23799b","#113f6c"]
    error = ["#09629e","#83bddd","#efeee7","#eda66b","#ae401c"]
    fields = {
        "fraction": (fraction*100, [10,25,50,80], water, "Tỷ lệ ngập dự báo (%)"),
        "observed": (cells.reference_fraction*100, [10,25,50,80], water, "Tỷ lệ Copernicus (%)"),
        "difference": ((fraction-cells.reference_fraction)*100, [-25,-5,5,25], error, "Lệch tỷ lệ ngập (điểm %)"),
        "depth": (cells.historical_cell_max_depth_m, [0.05,0.3,1,2], water, "Độ sâu dự báo (m)"),
        "refDepth": (cells.reference_cell_max_depth_m, [0.05,0.3,1,2], water, "Độ sâu Copernicus (m)"),
        "depthDiff": (cells.historical_cell_max_depth_m-cells.reference_cell_max_depth_m, [-1,-0.1,0.1,1], error, "Lệch độ sâu (m)"),
    }
    audit = pd.read_csv(path.with_name("bare_cells_radar.csv"))
    if original:
        audit["after_fraction"] = audit["previous"] = audit.historical_fraction
    result = {"fields": {}, "scopes": {}, "bare": [
        [round(row.latitude, 6), round(row.longitude, 6), row.cell_id,
         row.reference_fraction, row.after_fraction,
         round(row.median_change_db, 2), row.previous]
        for row in audit.itertuples()]}
    scopes = [("all", np.ones(len(cells), dtype=bool)), ("validation", cells.split == 1),
              ("test", cells.split == 2)]
    if "cover_code" in cells:
        high = cells.split.eq(1) & cells.cover_code.eq(40) & cells.reference_fraction.ge(.8)
        if high.any():
            scopes.append(("high", high))
    if len(previous_fp):
        old_alarms = cells.cell_id.isin(previous_fp)
        if old_alarms.sum() == len(previous_fp):
            scopes.append(("fp80", old_alarms))
    for name, selected in scopes:
        group = cells[selected]
        ref = group.reference_fraction.sum()*.04
        pred = fraction[selected].sum()*.04
        w,s,e,n = transform_bounds("EPSG:32649","EPSG:4326", group.easting_m.min()-half,
                                   group.northing_m.min()-half, group.easting_m.max()+half,
                                   group.northing_m.max()+half)
        scope = {"count":len(group), "observed":ref, "predicted":pred, "bias":100*(pred-ref)/ref,
                 "bounds":[[s,w],[n,e]],
                 "images":{}}
        result["scopes"][name] = scope
        if "cover_code" in group:
            farm = group.cover_code.eq(40)
            ref_wet = group.reference_fraction.ge(.8)
            wet = fraction[selected].ge(.8)
            scope["crop80"] = {"hits":int((farm & ref_wet & wet).sum()),"positive":int((farm & ref_wet).sum()),
                               "false":int((farm & ~ref_wet & wet).sum())}
        if name == "fp80":
            lon,lat = transform("EPSG:32649","EPSG:4326",group.easting_m.to_numpy(),group.northing_m.to_numpy())
            scope["cells"] = list(zip(lat,lon,group.cell_id,group.reference_fraction,fraction[selected]))
        for key, (values, cuts, colors, label) in fields.items():
            result["fields"][key] = {"cuts": cuts, "colors": colors, "label": label}
            valid = selected & np.isfinite(values)
            grid = np.zeros((height, width), dtype=np.uint8)
            grid[rows[valid], cols[valid]] = np.digitize(values[valid], cuts) + 1
            warped = np.zeros((height*5, width*5), dtype=np.uint8)
            reproject(grid, warped, src_transform=affine, src_crs="EPSG:32649",
                      dst_transform=from_bounds(*merc, width*5, height*5), dst_crs="EPSG:3857",
                      src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
            palette = np.array([[0,0,0,0]] + [[*bytes.fromhex(c[1:]),255] for c in colors], dtype=np.uint8)
            img = image_payload(palette[warped], merc)
            scope["images"][key] = img["image"]
            result["bounds"] = img["bounds"]
    return result


def sentinel_pair_layer(folder):
    manifest = folder / "pair.json"
    if not manifest.exists():
        return None
    pair = json.loads(manifest.read_text(encoding="utf-8"))
    scenes = []
    for scene in pair["scenes"]:
        with rasterio.open(folder / scene["file"]) as src:
            bounds = transform_bounds(src.crs, "EPSG:3857", *src.bounds, densify_pts=30)
            width = src.width
            height = round(width * (bounds[3]-bounds[1]) / (bounds[2]-bounds[0]))
            gamma = np.full((height, width), np.nan, dtype="float32")
            reproject(rasterio.band(src, 1), gamma, dst_transform=from_bounds(*bounds, width, height),
                      dst_crs="EPSG:3857", dst_nodata=np.nan, resampling=Resampling.bilinear)
        # Same gamma0 VV scale on both dates. Reserve gray level 0 for transparency.
        valid = np.isfinite(gamma) & (gamma > 0)
        gray = np.zeros(gamma.shape, dtype=np.uint8)
        db = 10 * np.log10(gamma[valid])
        gray[valid] = 1 + np.rint(254 * np.clip((db + 25) / 25, 0, 1)).astype("uint8")
        buf = io.BytesIO()
        Image.fromarray(gray).save(buf, format="PNG", transparency=0)
        w, s, e, n = transform_bounds("EPSG:3857", "EPSG:4326", *bounds)
        scenes.append(dict(label=scene["local_label"], bounds=[[s,w],[n,e]],
                           image="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()))
    cells = []
    for cell_id, cell in pair["cells"].items():
        x, y = cell["xy"]
        h = cell["half"]
        lon, lat = transform(pair["crs"], "EPSG:4326", [x-h,x+h,x+h,x-h], [y+h,y+h,y-h,y-h])
        cells.append(dict(id=cell_id, system=SINKS[cell["system"]], corners=list(zip(lat,lon))))
    return dict(scenes=scenes, cells=cells)


def flood_layer(path, channels):
    with ZipFile(path) as z:
        prefix = "EMSR848_AOI03_DEL_PRODUCT_"
        aoi = json.loads(z.read(prefix+"areaOfInterestA_v1.json"))
        with MemoryFile(z.read(prefix+"floodDepthA_v1.tif")) as mem, mem.open() as src:
            bounds = transform_bounds(src.crs,"EPSG:3857",*src.bounds,densify_pts=30)
            width=2200
            height=round(width*(bounds[3]-bounds[1])/(bounds[2]-bounds[0]))
            out=np.full((height,width),np.nan,dtype="float32")
            reproject(rasterio.band(src,1),out,src_transform=src.transform,src_crs=src.crs,
                      dst_transform=from_bounds(*bounds,width,height),dst_crs="EPSG:3857",
                      src_nodata=src.nodata,dst_nodata=np.nan,resampling=Resampling.nearest)
        def mask(layer):
            data=json.loads(z.read(prefix+layer+"_v1.json"))
            crs=data["crs"]["properties"]["name"]
            shapes=(transform_geom(crs, "EPSG:3857", f["geometry"]) for f in data["features"])
            return rasterize(shapes, out_shape=(height,width), transform=from_bounds(*bounds,width,height),
                             dtype="uint8").astype(bool)

        inside=mask("areaOfInterestA")
        wet=inside & mask("imageFootprintA") & mask("observedEventA")
    image=np.zeros((height,width,4),dtype="uint8")
    for threshold,color in [(0,[166,221,241,190]),(.3,[67,164,207,210]),(1,[22,103,173,225]),(2,[46,50,129,235])]:
        image[inside & (out>threshold)]=color
    depth=image_payload(image,bounds)
    image[:]=0
    image[wet]=[8,156,155,255]
    observed=image_payload(image,bounds)
    rows,cols=np.nonzero(wet)
    if not len(rows):
        raise ValueError("Không tìm thấy vùng ngập quan sát trong phạm vi ảnh.")
    i=np.argmin((rows-np.median(rows))**2 + (cols-np.median(cols))**2)
    x,y=from_bounds(*bounds,width,height)*(cols[i]+.5,rows[i]+.5)
    lon,lat=transform("EPSG:3857","EPSG:4326",[x],[y])
    observed["focus"]=[lat[0],lon[0]]
    # Open the comparison view on a real downstream vertex adjacent to visible SAR flooding.
    vertices=np.concatenate([f["geometry"]["coordinates"] for f in channels["features"]
                             if f["properties"]["downstream"]])
    east,north=transform("EPSG:4326","EPSG:3857",*vertices.T)
    rr,cc=rasterio.transform.rowcol(from_bounds(*bounds,width,height),east,north)
    for j in np.argsort((rr-rows[i])**2 + (cc-cols[i])**2):
        r,c=rr[j],cc[j]
        if 0 <= r < height and 0 <= c < width and inside[r,c]:
            if wet[max(0,r-10):r+11,max(0,c-10):c+11].any():
                observed["river_focus"]=vertices[j,::-1].tolist()
                break
    if "river_focus" not in observed:
        raise ValueError("Thiếu đoạn sông hạ du gần vùng ngập SAR cho khung so sánh.")
    return aoi, depth, observed


def mesh_layer(path, focus):
    """Tile-sized blocks of occupied cells and undirected connections from the saved graph."""
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path}. Chạy scripts/build_downstream_graph.py trước.")
    with np.load(path, allow_pickle=False) as bundle:
        meta=json.loads(str(bundle["metadata_json"]))
        if meta["geometry"]["mode"] != "pilot_square_grid":
            raise ValueError("Bản đồ viền ô cần graph lưới vuông hoặc polygon ô của lưới nhập ngoài.")
        step=meta["geometry"]["cell_size_m"]
        xy=bundle["pos_m"]
        u,v=bundle["edge_index"]
    left,top=xy[:,0].min()-step/2,xy[:,1].max()+step/2
    c=np.rint((xy[:,0]-left)/step-.5).astype(int)
    r=np.rint((top-xy[:,1])/step-.5).astype(int)
    flags=np.zeros((r.max()+1,c.max()+1), dtype=np.uint8)
    flags[r,c]=1
    if np.any(np.abs(c[u]-c[v])+np.abs(r[u]-r[v])!=1):
        raise ValueError("Cạnh graph không khớp với lưới ô.")
    horizontal=r[u]==r[v]
    flags[r[u[horizontal]],np.minimum(c[u[horizontal]],c[v[horizontal]])] |= 2
    flags[np.minimum(r[u[~horizontal]],r[v[~horizontal]]),c[u[~horizontal]]] |= 4
    # West and north sides bordering empty space must also be drawn.
    occupied=(flags & 1).astype(bool)
    flags[occupied & ~np.pad(occupied[:,:-1],((0,0),(1,0)))] |= 8
    flags[occupied & ~np.pad(occupied[:-1],((1,0),(0,0)))] |= 16
    size=8
    blocks=[]
    corners=[]
    for y in range(0,len(flags),size):
        for x in range(0,flags.shape[1],size):
            part=flags[y:y+size,x:x+size]
            if not part.any():
                continue
            block=np.zeros((size,size),dtype=np.uint8)
            block[:part.shape[0],:part.shape[1]]=part
            blocks.append(base64.b64encode(block.tobytes()).decode())
            corners.extend([(left+col*step,top-row*step)
                            for row,col in [(y,x),(y,x+size),(y+size,x),(y+size,x+size)]])
    mx,my=transform(meta["crs"],"EPSG:3857",*np.asarray(corners).T)
    half=np.pi*6378137
    world=np.column_stack([(np.asarray(mx)+half)*128/half,(half-np.asarray(my))*128/half])
    x,y=transform("EPSG:4326",meta["crs"],[focus[1]],[focus[0]])
    center=xy[np.argmin(np.sum((xy-[x[0],y[0]])**2,axis=1))]
    lon,lat=transform(meta["crs"],"EPSG:4326",[center[0]],[center[1]])
    return {"size":size,"step":step,"nodes":len(xy),"edges":len(u),"blocks":blocks,
            "corners":world.reshape(-1,8).round(10).tolist(),"focus":[lat[0],lon[0]]}




def build(root, output, html, mesh_path=None):
    raw=root/"data/raw"
    processed=root/"data/processed"
    sites=pd.read_csv(ASSETS/"sites.csv")
    edges=pd.read_csv(ASSETS/"edges.csv")
    graph=nx.from_pandas_edgelist(edges,"source","target",edge_attr=True,create_using=nx.DiGraph)
    if set(graph)!=set(sites.site)|set(SINKS) or not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Kiểm tra lại mã nút hoặc chiều cạnh.")
    rivers=json.loads((ASSETS/"rivers.json").read_text(encoding="utf8"))
    channels=json.loads((ASSETS/"channel_routes.geojson").read_text(encoding="utf8"))
    river_df=gpd.GeoDataFrame.from_features(rivers["hydrorivers"]["features"],crs=4326).set_index("reach").to_crs(32649)
    points=gpd.GeoSeries([Point(s.lon,s.lat) for s in sites.itertuples()],crs=4326)
    sites["distance_to_reference_reach_m"]=[round(pt.distance(river_df.loc[s.reference_reach].geometry),1)
                                            for s,pt in zip(sites.itertuples(),points.to_crs(32649))]
    aoi,flood,observed=flood_layer(processed/"pilot_2025/flood_labels/EMSR848_DaNang_product.zip",channels)
    mesh=mesh_layer(mesh_path or root/"outputs/downstream_graph/graph.npz",observed["focus"])
    area=unary_union([shape(f["geometry"]) for f in aoi["features"]])
    sites["inside_ems_aoi"]=[area.covers(pt) for pt in points]
    dem=elevations(raw,sites)
    sites["elevation_m"]=[dem.get(c,(None,None))[0] for c in sites.site]
    sites["dem_file"]=[dem.get(c,(None,None))[1] for c in sites.site]
    rain=rainfall(raw,sites)
    hydro=pd.read_csv(processed/"train_ready_v06/hydrobasins_l10/hydropower_global_hourly_demo.csv",
                      parse_dates=["timestamp"]).set_index("timestamp",verify_integrity=True).reindex(HOURS)
    daily=rain.set_index(["site","day"])
    rows=[]
    for code in sites.site:
        part=hydro[[code+"_"+f for f in FIELDS]].copy()
        part.columns=FIELDS
        part["rain_prev_day_mm"]=daily.loc[code,"rain_prev_day_mm"].reindex(HOURS.normalize()).to_numpy()
        part["source_status"]=hydro.source_status
        part["site"]=code
        rows.append(part.rename_axis("timestamp").reset_index())
    hourly=pd.concat(rows,ignore_index=True)
    weights=hydro[edges.flow_column].to_numpy(dtype="float32")
    codes=[*sites.site,*SINKS]
    idx={c:i for i,c in enumerate(codes)}
    edge_index=np.array([(idx[r.source],idx[r.target]) for r in edges.itertuples()],dtype="int64").T
    features=[*FIELDS,"rain_prev_day_mm"]
    node_x=np.full((len(HOURS),len(codes),len(features)),np.nan,dtype="float32")
    for code in sites.site:
        node_x[:,idx[code],:]=hourly.loc[hourly.site.eq(code),features]
    output.mkdir(parents=True,exist_ok=True)
    sites.to_csv(output/"reservoirs.csv",index=False)
    edges.to_csv(output/"edges.csv",index=False)
    hourly.to_csv(output/"reservoir_hourly.csv",index=False)
    rain.to_csv(output/"rain_daily.csv",index=False)
    static=np.full((len(codes),1),np.nan,dtype="float32")
    static[:len(sites),0]=sites.elevation_m
    np.savez_compressed(output/"four_dam_dag.npz",node_ids=codes,edge_index=edge_index,
                        timestamps=HOURS.strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype=str),
                        node_features=features,node_x=node_x,node_valid=np.isfinite(node_x),
                        static_features=["elevation_m"],static_x=static,static_valid=np.isfinite(static),
                        edge_flow_m3s=weights,edge_valid=np.isfinite(weights))
    payload={"sites":json.loads(sites.to_json(orient="records")),"edges":edges.to_dict("records"),
             "times":HOURS.strftime("%d/%m/%Y %H:%M").tolist(), "channels":channels,
             "local_waterways":rivers["osm"],"aoi":aoi,"flood":flood,
             "sentinel1":sentinel_pair_layer(processed/"pilot_2025/satellite/sentinel1_boundary_pair"),
             "mesh":mesh, "observed":observed, "terrain":terrain_layer(raw), "data":{c:json.loads(hourly.loc[hourly.site.eq(c),features].to_json(orient="values"))
                     for c in sites.site}}
    mixed_folder = root/"outputs/flood200m_release_hourly_notebook/mixed_cropland_review"
    fp_path = mixed_folder/"previous_false_alarms.csv"
    previous_fp = pd.read_csv(fp_path,usecols=["cell_id"]).cell_id if fp_path.is_file() else ()
    render_model = partial(model_layers, previous_fp=previous_fp)
    payload["model"] = render_model(root/"outputs/flood200m_release_hourly_notebook/bare_subpixel_review/cell_predictions.csv")
    payload["textureModel"] = render_model(root/"outputs/flood200m_release_hourly_notebook/texture_dark_comparison/cell_predictions.csv")
    local_path = root/"outputs/flood200m_release_hourly_notebook/bare_terrain_neighbors/cell_predictions.csv"
    payload["terrainModel"] = render_model(local_path)
    payload["originalModel"] = render_model(local_path, original=True)
    cover_folder = local_path.parent.parent/"water_cover_review"
    payload["coverModel"] = render_model(cover_folder/"cell_predictions.csv")
    if payload["coverModel"]:
        payload["coverModel"]["hotspots"] = json.loads((cover_folder/"hotspots.json").read_text(encoding="utf8"))
    ag_folder = cover_folder.parent/"agricultural_review"
    payload["agModel"] = render_model(ag_folder/"cell_predictions.csv")
    if payload["agModel"]:
        payload["agModel"]["hotspots"] = json.loads((ag_folder/"hotspots.json").read_text(encoding="utf8"))
    fraction_folder = cover_folder.parent/"fraction_calibration"
    payload["fractionModel"] = render_model(fraction_folder/"cell_predictions.csv")
    if payload["fractionModel"]:
        payload["fractionModel"]["hotspots"] = json.loads((fraction_folder/"hotspots.json").read_text(encoding="utf8"))
    context_folder = cover_folder.parent/"grass_neighborhood"
    payload["contextModel"] = render_model(context_folder/"cell_predictions.csv")
    if payload["contextModel"]:
        payload["contextModel"]["hotspotsByScope"] = json.loads((context_folder/"hotspots.json").read_text(encoding="utf8"))
    crop_folder = cover_folder.parent/"crop_river_relief"
    payload["cropModel"] = render_model(crop_folder/"cell_predictions.csv")
    if payload["cropModel"]:
        payload["cropModel"]["hotspotsByScope"] = json.loads((crop_folder/"hotspots.json").read_text(encoding="utf8"))
    severe_folder = cover_folder.parent/"cropland_high_extent"
    payload["severeModel"] = render_model(severe_folder/"cell_predictions.csv")
    if payload["severeModel"]:
        payload["severeModel"]["hotspotsByScope"] = json.loads((severe_folder/"hotspots.json").read_text(encoding="utf8"))
    payload["mixedModel"] = render_model(mixed_folder/"cell_predictions.csv")
    if payload["mixedModel"]:
        payload["mixedModel"]["alarmBlocks"] = json.loads((mixed_folder/"alarm_blocks.json").read_text(encoding="utf8"))
    page=(ASSETS/"map.html.in").read_text(encoding="utf8")
    for tag,val in [("__LEAFLET_CSS__",(ASSETS/"leaflet/leaflet.css").read_text()),
                    ("__LEAFLET_JS__",(ASSETS/"leaflet/leaflet.js").read_text(encoding="utf8")),
                    ("__LAYERS_JS__",(ASSETS/"map_layers.js").read_text(encoding="utf8")),
                    ("__DATA__",json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<","\\u003c"))]:
        page=page.replace(tag,val)
    html.parent.mkdir(parents=True,exist_ok=True)
    html.write_text(page,encoding="utf8")
    print(f"{len(graph)} nodes | {len(edges)} edges | {len(HOURS)} timestamps | {html}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--html",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--mesh",type=Path,help="Gói NPZ của graph ô lưới hạ du")
    args=p.parse_args()
    build(args.root,args.out or args.root/"outputs/dag_4_ho",args.html or args.root/"docs/dag_4_ho.html",args.mesh)

