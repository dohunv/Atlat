"""Vẽ hai lớp tham chiếu EMSR848 AOI03 từ gói Copernicus gốc."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.plot import plotting_extent
from rasterio.warp import transform_geom

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/processed/pilot_2025/flood_labels/EMSR848_DaNang_product.zip"
PREFIX = "EMSR848_AOI03_DEL_PRODUCT_"
SOURCE = "https://rapidmapping.emergency.copernicus.eu/backend/EMSR848/AOI03/DEL_PRODUCT/EMSR848_AOI03_DEL_PRODUCT_v1.zip"


def layer_mask(archive, layer, grid):
    source = json.loads(archive.read(PREFIX + layer + "_v1.json"))
    crs = source["crs"]["properties"]["name"]
    shapes = (transform_geom(crs, grid.crs, feature["geometry"]) for feature in source["features"])
    return rasterize(shapes, out_shape=grid.shape, transform=grid.transform, dtype="uint8").astype(bool)


def render(archive_path, output):
    if not archive_path.is_file():
        raise FileNotFoundError(f"Thiếu {archive_path}. Tải gói EMSR848 AOI03 từ {SOURCE}")
    with ZipFile(archive_path) as archive:
        with MemoryFile(archive.read(PREFIX + "floodDepthA_v1.tif")) as mem, mem.open() as grid:
            if grid.descriptions[0] != "Estimated depth (m)" or grid.crs.to_epsg() != 32649:
                raise ValueError("Gói đầu vào khác đơn vị độ sâu hoặc hệ tọa độ của sản phẩm AOI03 v1.")
            depth = np.ma.masked_invalid(grid.read(1, masked=True))
            area = layer_mask(archive, "areaOfInterestA", grid)
            footprint = layer_mask(archive, "imageFootprintA", grid)
            observed = layer_mask(archive, "observedEventA", grid)
            valid = area & footprint
            observed = np.ma.array(observed, mask=~valid)
            depth = np.ma.masked_where(~area | (depth < 0), depth)
            bounds = np.array(plotting_extent(grid)) / 1000
            pixel_area = abs(grid.transform.a * grid.transform.e)
    if not depth.count() or not observed.count():
        raise ValueError("Không tìm thấy ô tham chiếu hợp lệ trong AOI03.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.97, bottom=.29, top=.82, wspace=.10)
    levels = [0, .05, .3, .5, 1, 2, 4, 8]
    colors = plt.get_cmap("YlGnBu", len(levels) - 1)
    norm = BoundaryNorm(levels, colors.N, clip=True)
    styles = ["#ebe8e0", "#167698"]
    axes[0].imshow(observed, extent=bounds, cmap=ListedColormap(styles), vmin=0, vmax=1, interpolation="nearest")
    artist = axes[1].imshow(depth, extent=bounds, cmap=colors, norm=norm, interpolation="nearest")
    axes[0].set_title("Phạm vi ngập từ ảnh SAR")
    axes[1].set_title("Độ sâu ước tính từ mô hình EMS")
    axes[0].set_ylabel("Tọa độ Bắc (km)")
    for ax in axes:
        ax.set_xlabel("Tọa độ Đông (km)")
        ax.set_facecolor("white")
    axes[0].legend(handles=[Patch(color=styles[1], label="Vùng ngập được nhận diện"),
                            Patch(color=styles[0], label="Phần còn lại trong vùng đối chiếu")],
                   loc="upper center", bbox_to_anchor=(.5,-.16), frameon=False, fontsize=9)
    bar_ax = axes[1].inset_axes([.04,-.23,.92,.035])
    fig.colorbar(artist, cax=bar_ax, orientation="horizontal", ticks=levels, format="%g", label="Độ sâu (m)")
    fig.suptitle("Ngập tại Đà Nẵng và vùng lân cận", x=.07, ha="left", fontsize=20)
    fig.text(.07,.885,"Ảnh lúc 05:36 ngày 28/10/2025 (UTC+7)   ·   Lưới UTM 49N", fontsize=11)
    fig.text(.07,.022,"Nguồn: Copernicus EMS Rapid Mapping, EMSR848 AOI03 DEL v1. Màu trắng biểu thị vùng thiếu dữ liệu của từng lớp.", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)
    return {"depth_cells_in_aoi": int(depth.count()), "max_estimated_depth_m": round(float(depth.max()), 3),
            "observed_extent_km2_on_demo_grid": round(float(observed.sum()) * pixel_area / 1e6, 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/demo_ngap.png")
    args = parser.parse_args()
    result = render(args.archive, args.output)
    print(json.dumps(result, ensure_ascii=True, indent=2))

