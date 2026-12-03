"""Pair the existing 200 m features with Copernicus estimated depth at one acquisition."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.warp import Resampling, reproject

from prepare_kaggle_flood200m import LABEL, ROOT, SLUG, cell_pixels


INPUT = ROOT / "exports/kaggle" / SLUG
OUTPUT = ROOT / "outputs/flood200m_depth_snapshot_data"
SOURCE = LABEL.with_name("EMSR848_DaNang_product.zip")


def build():
    manifest = json.loads((INPUT / "manifest.json").read_text(encoding="utf-8"))
    with np.load(INPUT / "vgtb_flood_200m.npz", allow_pickle=False) as data:
        arrays = dict(data)
    xy = arrays["xy_m"]
    with ZipFile(SOURCE) as bundle, rasterio.open(LABEL) as observed:
        member, = [name for name in bundle.namelist() if "floodDepthA" in name and name.endswith(".tif")]
        profile = observed.profile.copy()
        aligned = np.full(observed.shape, np.nan, dtype=np.float32)
        with MemoryFile(bundle.read(member)) as memory, memory.open() as depth:
            reproject(rasterio.band(depth, 1), aligned, dst_crs=observed.crs,
                      dst_transform=observed.transform, dst_nodata=np.nan, resampling=Resampling.nearest)
        obs_order, obs = cell_pixels(observed, xy)
    profile.update(dtype="float32", nodata=np.nan)
    with MemoryFile() as memory:
        with memory.open(**profile) as target:
            target.write(aligned, 1)
        with memory.open() as target:
            depth_order, depths = cell_pixels(target, xy)
    order = np.arange(len(xy))
    if not np.array_equal(obs_order, order) or not np.array_equal(depth_order, order):
        raise ValueError("The rasters must share the labeled cell ordering.")
    wet = np.asarray(obs) == 1
    if np.ma.getmaskarray(obs).any() or not np.allclose(wet.mean(axis=(1, 2)), arrays["flood_fraction"]):
        raise ValueError("The stored Copernicus labels and the reference raster differ.")

    values = np.asarray(depths)
    valid_estimate = np.isfinite(values) & (values >= 0) & ~np.ma.getmaskarray(depths)
    keep = (~wet | valid_estimate).all(axis=(1, 2))
    cell_depth = np.where(wet & valid_estimate, values, 0).max(axis=(1, 2))
    remap = np.full(len(xy), -1, dtype=np.int32)
    remap[keep] = np.arange(int(keep.sum()))
    edges = remap[arrays["edge_index"]]
    edges = edges[:, (edges >= 0).all(axis=0)]
    data = {k: arrays[k][keep] for k in ("x", "xy_m", "cell_id", "split")}
    data.update(depth_m=cell_depth[keep], edge_index=edges, feature_names=arrays["feature_names"])
    counts = {name: int((data["split"] == code).sum()) for name, code in manifest["split_codes"].items()}
    manifest.update(
        target_kind="snapshot_depth_m",
        target="Maximum estimated Copernicus depth over wet pixels within each cell at the acquisition time.",
        value_units="m",
        validity_rule=("Require a valid depth estimate for every wet 20 m label pixel. "
                       "Set 0 only for cells with all 100 reference pixels marked non-flooded."),
        labeled_cells=int(keep.sum()), cells_excluded_missing_depth=int((~keep).sum()),
        edges_within_splits=edges.shape[1], split_counts=counts,
    )
    manifest["sources"]["depth"] = f"{SOURCE.relative_to(ROOT).as_posix()}::{member}"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temporary:
        temporary = Path(temporary)
        np.savez_compressed(temporary / "vgtb_depth_snapshot_200m.npz", **data)
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in ("vgtb_depth_snapshot_200m.npz", "manifest.json"):
            (temporary / name).replace(OUTPUT / name)
    print(f"Cells {counts} | excluded for missing wet depth: {int((~keep).sum())}")


if __name__ == "__main__":
    build()
