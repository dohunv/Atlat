"""Check the published V11 snapshot without reading private data or training."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent / "ket_qua"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["event"], int(row["t0"])


def macro(data, column):
    groups = defaultdict(list)
    for row in data:
        groups[row["event"]].append(float(row[column]))
    require(len(groups) == 11, column)
    return mean(mean(group) for group in groups.values())


def check():
    m = json.loads((ROOT / "manifest.json").read_text("utf-8"))
    for name, expected in m["files"].items():
        if Path(name).name == name and name.endswith((".csv", ".html")):
            actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            require(actual == expected, name)
    split = rows("splits.csv")
    events = {r["test"] for r in split}
    require(len(events) == len(split) == 11, "LOFO")
    for r in split:
        group = r["train"].split() + [r["test"], r["validation"]]
        require(len(group) == 11 and set(group) == events, r["test"])
    logs = rows("history_all_seeds.csv")
    chosen = [(r["test"], int(r["seed"])) for r in logs if r["chosen"] == "True"]
    require(len(logs) == m["n_epochs"] and len(chosen) == 33, "History")
    require(set(chosen) == {(e, s) for e in events for s in m["seed_list"]}, "Seeds")
    stage = m["main_stage"]
    scores = [r for r in rows("all_scores.csv") if r["stage"] == stage]
    require(len(scores) == 344, "Scores")
    for ref, size, expected in [("HEC-RAS", 330, [3.99, 88.01, 93.53]),
                                 ("GFM", 14, [2.60, 87.32, 93.16])]:
        group = [r for r in scores if r["ref"] == ref]
        require(len(group) == len(set(map(key, group))) == size, ref)
        require({r["event"] for r in group} == events, ref)
        if ref == "HEC-RAS":
            times = set(map(key, group))
            for r in split:
                require(sum(e == r["test"] for e, _ in times) == int(r["n_test"]), r["test"])
        result = [macro(group, "abs_pct"), 100 * macro(group, "CSI"), 100 * macro(group, "F1")]
        require([round(v, 2) for v in result] == expected, ref)
        print(ref, size, "area error / CSI / F1 (%)", expected)
    depth = [r for r in rows("depth_scores.csv") if r["stage"] == stage]
    detail = rows("depth_threshold.csv")
    for group in [depth, detail]:
        require(len(group) == 330 and set(map(key, group)) == times, "Depth keys")
    source = {key(r): r for r in depth}
    for r in detail:
        for field in ("mae", "rmse"):
            require(math.isclose(float(r[field]), float(source[key(r)]["wet_" + field.upper()]),
                                 abs_tol=1e-6), field)
        n, hits, half = (int(r[k]) for k in ("n", "hits", "half_open"))
        require(0 <= half <= hits <= n and math.isclose(100 * hits / n, float(r["pct"])), "Hits")
    counts = [sum(int(r[k]) for r in detail) for k in ("n","hits","half_open")]
    require(counts == [4786125, 3486667, 3482162], "Counts")
    metrics = [macro(detail, field) for field in ("mae", "rmse", "pct")]
    require([round(v, k) for v,k in zip(metrics,(3,3,2))] == [.546,.948,69.50], "Macro")
    print("MAE / RMSE (m) / within 0.5 m (%)", [round(v, 4) for v in metrics])
    print("OK: 11 folds, 33 selected checkpoints,", len(logs), "epochs,", counts[0], "cell-time pairs")


if __name__ == "__main__":
    check()
