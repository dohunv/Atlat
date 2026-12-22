"""Build only the read-only inputs consumed by Notebook 30. No model execution."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_STORED, ZIP_DEFLATED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DATA = ROOT / "data/raw/starter_v1"
STORE = ROOT / "outputs/gnn_tft_starter_v1"
V8 = STORE / "lofo_v8_phase_24h"
V9 = STORE / "lofo_v9_recession_24h"
V10 = STORE / "lofo_v10_joint_24h"
TARGET = HERE / "upload/v11_inputs.zip"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def inputs():
    for f in ["starter_data.py", "code/src/surrogate/model.py", "code/src/surrogate/__init__.py",
              "runs.csv", "graph_static.h5", "correction_features.npz", "river_cells.h5",
              "sat_labels.h5", "satellite/images.csv"]:
        yield DATA / f
    yield from (DATA / "terrain").glob("*.h5")
    for r in rows(DATA / "runs.csv"):
        if r["folder"] == "runs":
            yield DATA / "runs" / r["file"]
    for r in rows(DATA / "satellite/images.csv"):
        if r["kind"] in ("radar, start image", "radar, satellite pass"):
            yield DATA / r["file"]
    for v in [5, 6]:
        yield STORE / f"lofo_v{v}_full_24h/land_check.npz"
    split = STORE / "lofo_v7_full_24h/splits.csv"
    yield split
    folds = rows(split)
    windows = rows(V10 / "drivers_targets.csv")
    assert len(folds) == 11 and len(windows) == 332
    times = {r["test"]: [int(w["t0"]) for w in windows if w["event"] == r["test"]] for r in folds}
    assert sum(map(len, times.values())) == 332
    for base in (V9, V10):
        for f in ("splits.csv", "mask.npz", "all_scores.csv"):
            yield base / f
    manifest = json.loads((V10 / "manifest.json").read_text(encoding="utf8"))
    for f in [*manifest["files"], "manifest.json", "locked.csv", "drivers_targets.csv",
              "physical_inputs/upstream_base.npz"]:
        yield V10 / f
    for row in folds:
        te, va = row["test"], row["validation"]
        yield V9 / te / "v9_masks.npz"
        yield V10 / te / "extent.csv"
        yield V10 / "control" / te / "masks.npz"
        for f in manifest["maps"][te]:
            yield V10 / te / f
        for base, suffix in [(V8 / "features", "npz"), (V9 / "recession", "npz"),
                             (V10 / "physical_inputs", "npy"), (V10 / "river_inputs", "npy")]:
            yield base / f"{te}.txt"
            if base.name in ("features", "physical_inputs"):
                yield base / f"{te}_static.npy"
            for t in times[te]:
                yield base / f"{te}_{t:03d}.{suffix}"
        for e in [te, va]:
            for t in times[e]:
                yield V10 / "control" / te / f"control_{e}_{t:03d}.npz"
        for t in times[va]:
            yield V10 / te / f"river_{va}_{t:03d}.npz"
            for home in (V10, V10 / "stability/43", V10 / "stability/44"):
                for kind in ("joint", "basin"):
                    yield home / te / f"{kind}_{va}_{t:03d}.npy"


def build():
    files = sorted(set(inputs()))
    for path in files:
        if not (path.is_file() and path.resolve().is_relative_to(ROOT) and
                ".." not in path.parts and path.suffix not in (".pt", ".joblib", ".pth")):
            raise ValueError(path)
    print(len(files), "inputs,", round(sum(p.stat().st_size for p in files)/2**30, 2), "GiB")
    TARGET.parent.mkdir(exist_ok=True)
    temp = HERE / "v11_inputs.partial"
    index = {}
    with ZipFile(temp, "w", allowZip64=True) as z:
        for i, path in enumerate(files, 1):
            name = path.relative_to(ROOT).as_posix()
            stat = path.stat()
            h = hashlib.sha256()
            compress = path.suffix in (".npy", ".csv", ".py", ".html", ".json")
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED if compress else ZIP_STORED
            info._compresslevel = 1
            with path.open("rb") as src, z.open(info, "w") as out:
                for chunk in iter(lambda: src.read(4*1024**2), b""):
                    h.update(chunk)
                    out.write(chunk)
            assert path.stat().st_mtime_ns == stat.st_mtime_ns
            index[name] = [stat.st_size, stat.st_mtime_ns, h.hexdigest()]
            if i % 500 == 0:
                print(i, "/", len(files), name)
        z.writestr("v11_inputs.json", json.dumps(index, sort_keys=True))
    temp.replace(TARGET)
    print(TARGET, TARGET.stat().st_size)


if __name__ == "__main__":
    build()
