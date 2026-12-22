"""Generate an output-free Kaggle notebook from the original V11 notebook."""
import hashlib
import json
from textwrap import indent
from zipfile import ZipFile

import nbformat as nb
from build_dataset import HERE, ROOT, TARGET

SOURCE, = (ROOT / "Notebook").glob("30_LOFO_V11_*.ipynb")
DEST = HERE / "V11_Kaggle.ipynb"

CONFIG = '''# Chạy toàn bộ notebook ở CHECK trước. Dùng FULL trong phiên GPU mới để train.
MODE = "CHECK"  # CHECK | FOLDS | FULL
FIRST, LAST = 1, 1  # FOLDS học đủ ba seed cho từng lượt trong khoảng này (1–11).
PREVIOUS = []  # Chỉ FULL. Danh sách đường dẫn folds.json của chính bạn từ FOLDS.
'''

MOUNT = '''from pathlib import Path
import sys, json, hashlib, shutil, tempfile, zipfile
import torch

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
if not INPUT.is_dir() or not WORK.is_dir() or sys.platform != "linux":
    raise RuntimeError("Chỉ chạy notebook này trong Kaggle. Không train trên máy cá nhân.")
if MODE not in {"CHECK", "FOLDS", "FULL"} or not 1 <= FIRST <= LAST <= 11:
    raise ValueError("Kiểm tra MODE và khoảng lượt LOFO.")
if PREVIOUS and MODE != "FULL":
    raise ValueError("Chỉ FULL mới nhận kết quả FOLDS.")
if MODE != "CHECK" and not torch.cuda.is_available():
    raise RuntimeError("Hãy bật GPU trong Kaggle trước khi train.")
if MODE != "CHECK" and shutil.disk_usage(WORK).free < 10 * 2**30:
    raise RuntimeError("Cần ít nhất 10 GiB trống cho kết quả.")
INDEX_SHA = "@INDEX@"
CODE_SHA = "@CODE@"

def sha_file(file):
    digest0 = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024**2), b""):
            digest0.update(block)
    return digest0.hexdigest()

def read_index(raw):
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA:
        raise RuntimeError("Dataset không khớp notebook. Hãy dùng cùng bộ phát hành.")
    return json.loads(raw)

def mount_dataset():
    indexes = list(INPUT.rglob("v11_inputs.json"))
    if len(indexes) == 1:
        return indexes[0].parent, read_index(indexes[0].read_bytes())
    archives = list(INPUT.rglob("v11_inputs.zip"))
    if indexes or len(archives) != 1:
        raise RuntimeError("Gắn đúng một dataset V11 bằng Add Input.")
    tmp = Path(tempfile.mkdtemp(prefix="v11-", dir="/tmp"))
    with zipfile.ZipFile(archives[0]) as z:
        raw = z.read("v11_inputs.json")
        index = read_index(raw)
        if shutil.disk_usage(tmp).free < sum(v[0] for v in index.values()) + 10 * 2**30:
            raise RuntimeError("Thiếu đĩa tạm. Hãy giải nén ZIP khi tạo Kaggle Dataset.")
        for key in index:
            z.extract(key, tmp)
    return tmp, index

ROOT, FILES = mount_dataset()
for i, (name, (size, modified, expected)) in enumerate(FILES.items(), 1):
    path = ROOT / name
    if not path.is_file() or path.stat().st_size != size or sha_file(path) != expected:
        raise ValueError(f"Tệp thiếu hoặc sai SHA-256: {name}")
    if i % 500 == 0:
        print(i, "/", len(FILES), flush=True)
print("Đã xác minh", len(FILES), "tệp.", MODE, torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
CLOUD_OUT = WORK / ("v11_" + MODE.lower())
if MODE != "CHECK" and CLOUD_OUT.exists():
    raise FileExistsError("Đã có thư mục đầu ra. Hãy lưu kết quả và dùng phiên Kaggle mới.")
'''

CHECK = '''for tr0, va0, te0 in folds:
    get_meta(tr0, va0, te0)
    row0 = sample_bank(te0, [slots[te0][0]])
    assert next(iter(row0.values()))[2].shape[1] == 114
del row0
print("Đã kiểm tra 11 lượt, dữ liệu mẫu 114 biến mỗi trận, 330 mốc và 14 ảnh.")
if MODE == "CHECK":
    print("CHECK hoàn tất. Chưa huấn luyện. Để train, chọn GPU, đặt MODE = 'FULL' và chạy lại từ đầu.")
'''

PARTIAL = '''if MODE == "FOLDS":
    completed = {}
    for tr0, va0, te0 in folds[FIRST-1:LAST]:
        for seed0 in SEEDS:
            seed_all(seed0)
            target0 = rep_dir(te0, seed0)
            target0.mkdir(parents=True, exist_ok=True)
            train_fold(tr0, va0, te0, get_meta(tr0, va0, te0), target0, seed0, seed0 == SEED)
            for filename in ("v11.pt", "history.csv"):
                path0 = target0 / filename
                completed[path0.relative_to(OUT).as_posix()] = sha_file(path0)
        (OUT / "folds.json").write_text(json.dumps(dict(dataset=INDEX_SHA, code=CODE_SHA,
            files=completed), indent=2), encoding="utf8")
        print("Đã lưu", te0, "với 3 seed. Chưa đánh giá toàn bộ.")
if MODE == "FULL" and PREVIOUS:
    allowed = {(rep_dir(e0, s0) / f0).relative_to(OUT).as_posix()
               for e0 in events for s0 in SEEDS for f0 in ("v11.pt", "history.csv")}
    for prior in PREVIOUS:
        source0 = Path(prior).resolve()
        assert source0.is_relative_to(INPUT.resolve()) and source0.name == "folds.json"
        metadata0 = json.loads(source0.read_text(encoding="utf8"))
        assert metadata0["dataset"] == INDEX_SHA and metadata0["code"] == CODE_SHA
        for name0, checksum0 in metadata0["files"].items():
            src0, dst0 = source0.parent / name0, OUT / name0
            assert name0 in allowed and not dst0.exists() and sha_file(src0) == checksum0, name0
            dst0.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src0, dst0)
    REUSE = True
'''


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Source changed. Review {old}")
    return text.replace(old, new)


def sources():
    original = json.loads(SOURCE.read_text(encoding="utf8"))
    src = ["".join(c["source"]) for c in original["cells"] if c["cell_type"] == "code"]
    assert len(src) == 33
    src[0] = once(src[0], next(l for l in src[0].splitlines() if l.startswith("ROOT=")), "# ROOT do Kaggle cấp")
    src[0] = once(src[0], "OUT=STORE/'lofo_v11_deep_24h'", "OUT=CLOUD_OUT")
    src[0] = once(src[0], "REUSE=True", "REUSE=False")
    src[0] = once(src[0], next(l for l in src[0].splitlines() if l.startswith("# Đặt False")),
                  "# Chỉ bật lại khi người dùng gắn các lượt FOLDS đã huấn luyện trong bộ này.")
    src[0] = once(src[0], next(l for l in src[0].splitlines() if l.startswith("DEVICE=")),
                  "DEVICE='cpu' if MODE=='CHECK' else 'cuda'")
    src[0] = once(src[0], "np.diff(tm.asi8)==pd.Timedelta(hours=1).value",
                  "np.diff(tm.to_numpy(dtype='datetime64[ns]'))==np.timedelta64(1,'h')")
    src[1] = once(src[1], "return (p.name,p.stat().st_size,p.stat().st_mtime_ns)",
                  "return (p.name,*FILES[p.relative_to(ROOT).as_posix()][:2])")
    src[5] = once(src[5], "    dest=run_dir/'v11.pt'",
                  "    assert DEVICE=='cuda' and OUT.parent==Path('/kaggle/working')\n    dest=run_dir/'v11.pt'")
    src[32] = once(src[32], "record=dict(version=", "record=dict(dataset_sha256=INDEX_SHA,code_sha256=CODE_SHA,version=")
    return src


def build():
    with ZipFile(TARGET) as z:
        index_hash = hashlib.sha256(z.read("v11_inputs.json")).hexdigest()
    src = sources()
    code_hash = hashlib.sha256(json.dumps(src).encode()).hexdigest()
    cells = []
    def md(text):
        cells.append(nb.v4.new_markdown_cell(text))
    def code(text, cond=None):
        if cond:
            text = (f"if {cond}:\n"
                    "    if DEVICE!='cuda' or not torch.cuda.is_available() or OUT != Path('/kaggle/working') / ('v11_' + MODE.lower()):\n"
                    "        raise RuntimeError('Hãy chạy từ đầu trong phiên Kaggle GPU mới.')\n"
                    + indent(text, "    "))
        compile(text, "V11_Kaggle", "exec")
        cells.append(nb.v4.new_code_cell(text))
    md("# GNN–TFT V11 · Vu Gia – Thu Bồn · Kaggle GPU\n\n"
       "Gắn dataset riêng tư chứa **v11_inputs.zip**. Chạy **CHECK** để kiểm tra đầu vào, "
       "sau đó **FULL** để học 11 lượt × 3 seed từ đầu. **FOLDS** chỉ học một nhóm lượt để ghép sau. "
       "Mỗi lượt gồm 9 trận train, 1 validation và 1 test. Dự báo hồi cứu 24 giờ giả định biết mưa và xả tương lai.")
    code(CONFIG)
    code(MOUNT.replace("@INDEX@", index_hash).replace("@CODE@", code_hash))
    md("## 1. Kiểm tra đầu vào, mặt nạ, thời gian và đặc trưng")
    for i in [0, 1, 2, 3, 7]:
        code(src[i])
    code(CHECK)
    md("## 2. Mạng V11 và huấn luyện trên GPU\n\nCHECK bỏ qua các ô còn lại. FOLDS chỉ lưu trọng số và lịch sử.")
    for text in [src[4], src[5], PARTIAL]:
        code(text, "MODE != 'CHECK'")
    sections = {6:"3. Huấn luyện và dự báo cả 33 mạng", 8:"4. Đối chiếu V10 và học nhánh hỗ trợ",
                12:"5. Hiệu chỉnh trên validation và chấm test", 19:"6. Biểu đồ và bản đồ",
                31:"7. Nạp lại checkpoint, xác minh và lưu manifest"}
    for i in [6, *range(8, 33)]:
        if i in sections:
            md("## " + sections[i])
        code(src[i], "MODE == 'FULL'")
    book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec":{
        "name":"python3", "language":"python", "display_name":"Python 3"}})
    nb.validate(book)
    nb.write(book, DEST)
    print(DEST, len(cells), "cells")


if __name__ == "__main__":
    build()
