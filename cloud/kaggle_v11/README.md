# Train lại GNN–TFT V11 trên Kaggle GPU

Để xem kết quả đã tính, mở [trang V11](../../docs/WebAtlat_V11/README.md). Để huấn luyện lại, cần có quyền sử dụng gói riêng `upload/v11_inputs.zip` (khoảng 19 GB). Git không chứa gói này. Đưa gói lên **Kaggle Dataset riêng tư** và nhập [V11_Kaggle.ipynb](V11_Kaggle.ipynb) vào **Kaggle Notebook riêng tư**. Khi đã có gói, không cần chạy các notebook 21–29.

## 1. Đưa dữ liệu lên Kaggle

1. Tại [Kaggle Datasets](https://www.kaggle.com/datasets), tạo dataset **Private**, ví dụ `vgtb-v11-inputs`. Tải lên duy nhất `upload/v11_inputs.zip`. Chỉ dùng tài khoản và phạm vi chia sẻ được phép với bộ dữ liệu này.
2. Giữ nguyên tên, cấu trúc và nội dung tệp. Nếu Kaggle giải nén, thư mục chứa `v11_inputs.json` phải có hai thư mục con `data/` và `outputs/`. Nếu ZIP còn nguyên, notebook sẽ giải nén vào `/tmp` khi đủ chỗ. Gói hiện tại chứa 4.519 tệp đầu vào và một chỉ mục SHA-256, khoảng 21,03 GiB khi giải nén.
3. Mở [Kaggle Code](https://www.kaggle.com/code), tạo notebook và nhập `V11_Kaggle.ipynb` bằng **Import Notebook**. Dùng **Add Input** để gắn đúng một bản dataset. Không dán khóa API vào notebook.

## 2. Kiểm tra và chạy

| Ô cấu hình đầu tiên | Thao tác | Kết quả |
|---|---|---|
| `MODE = "CHECK"` | Chạy **Run All** với CPU | So khớp SHA-256, đặc trưng, mặt nạ, 11 lượt chia, 332 cửa sổ gồm 330 mốc chính và 14 ảnh đối chiếu. Chưa train. |
| `MODE = "FULL"`, `PREVIOUS = []` | Sau khi CHECK đạt, bật GPU ở **Settings → Accelerator**. Chạy từ đầu bằng **Save Version → Save & Run All** trong phiên mới. | Train từ đầu 11 lượt × 3 seed, học nhánh hỗ trợ, hiệu chỉnh trên validation, đánh giá và kiểm tra lại 33 checkpoint. |
| `MODE = "FOLDS"` | Khi cần chia phiên, xem mục 3. | Chỉ huấn luyện và lưu mạng cho một nhóm lượt. |

Notebook dừng nếu không tìm thấy GPU khi huấn luyện. Nếu đổi chế độ, chạy lại từ ô đầu trong phiên mới. Không dùng lệnh ghi đè khi đã có thư mục kết quả. Nếu báo lỗi SHA-256, kiểm tra phiên bản dataset và notebook, không tắt bước xác minh.

## 3. Chia phiên khi thời lượng GPU hạn chế

Chạy `FOLDS` với `FIRST, LAST = 1, 1` để đo thời gian một lượt đủ ba seed. Lưu phiên đã hoàn tất. Trong phiên mới có thể tiếp tục các khoảng rời nhau, ví dụ `2, 5`, `6, 8` và `9, 11`. Từng lượt dùng 9 trận train, 1 validation, 1 test. Đây là chia theo lượt LOFO, không tiếp tục từ giữa epoch.

Gắn đầu ra **của chính bạn** từ các phiên đã lưu vào notebook cuối qua **Add Input**. Tìm các đường dẫn bằng một ô Python riêng trên Kaggle.

```python
from pathlib import Path
print([str(p) for p in Path("/kaggle/input").rglob("folds.json")])
```

Đặt `MODE = "FULL"` và thay `PREVIOUS = []` bằng danh sách đường dẫn vừa tìm. Chỉ dùng các nhóm không trùng nhau tạo từ cùng bộ notebook và dữ liệu. FULL xác minh dấu nhận diện và trọng số, nạp những lượt phù hợp, huấn luyện lượt còn thiếu rồi chạy dự báo, hiệu chỉnh và đánh giá. Cần dành thời gian cho các bước này dù đã đủ 33 mạng. Phiên chưa lưu đầu ra có thể mất tiến độ.

## 4. Lấy kết quả

Tại **Output**, tải thư mục `/kaggle/working/v11_full/` về một thư mục riêng theo phiên, ví dụ `C:\ThucTap\outputs\kaggle_v11\lan_01\`. Giữ nguyên thư mục V11 cũ. Chỉ coi lần chạy hoàn tất khi có `manifest.json` ở cuối quy trình với `n_checkpoints = 33`, `n_assessed = 330` và `n_images = 14`.

- Xem `V11_ket_qua.html`, `V11_ban_do.html`, `V11_so_sanh_11_tran.csv` và `all_scores.csv` để đọc kết quả.
- Xem `history_all_seeds.csv` và `checkpoint_replay.csv` để kiểm tra lịch sử và kết quả nạp lại. Seed 42 lưu trong thư mục tên trận, seed 43 và 44 ở `stability/<seed>/<trận>/`.
- V11 dự báo hồi cứu 24 giờ với trạng thái thủy lực ban đầu và kịch bản mưa, xả tương lai. Ảnh GFM chỉ kiểm tra phạm vi ngập tại các mốc khớp ảnh. Không dùng chúng làm số đo độ sâu.

## Nguồn và cách đóng gói lại

Nguồn là [Notebook 30](../../Notebook/30_LOFO_V11_GNN_TFT_Ngap_sau_Sentinel1.ipynb). Dữ liệu gồm 11 đợt chính của `starter_v1`, mặt nạ và cách chia V5–V7, đặc trưng V8–V10, dự báo nền và bảng đối chiếu V9–V10. Không kèm checkpoint V11 cũ. Notebook giữ kiến trúc, 114 biến, seed 42/43/44, tối đa 28 epoch và patience 7. Dấu thời gian gốc chỉ dùng để khớp mã đặc trưng sau khi đã xác minh nội dung gói.

Chỉ khi thay nguồn, chạy hai lệnh sau ở `C:\ThucTap` để dựng lại gói và notebook. Các lệnh này thay bản đóng gói, không huấn luyện. Thay đổi dữ liệu gốc có thể cần dựng lại đặc trưng và kết quả nền tương ứng trước.

```powershell
& "$HOME\anaconda3\envs\ai_env\python.exe" -B .\cloud\kaggle_v11\tools\build_dataset.py
& "$HOME\anaconda3\envs\ai_env\python.exe" -B .\cloud\kaggle_v11\tools\build_notebook.py
```

## Kiểm tra bản đóng gói ngày 18/12/2026

Đã giải nén gói vào thư mục tạm, đối chiếu 4.519 mã SHA-256 và chạy phần CHECK với đường dẫn tạm trên Windows. Đã đọc được cả các mặt nạ nền V9–V10, tín hiệu kiểm soát và độ sâu validation của V10. Đã thử ghép hai nhóm lượt bằng tệp mô phỏng và xác nhận tệp sai mã băm bị từ chối. Chưa chạy trên Kaggle, chưa train hoặc đo thời lượng GPU. Mã SHA-256 dưới đây chỉ áp dụng cho lần đóng gói này.

| Tệp | SHA-256 |
|---|---|
| `v11_inputs.zip` | `e50eff194a7a0c75a6b8aca1ca80a2e3b1f2f10debcb17eca37f8be107bef146` |
| `V11_Kaggle.ipynb` | `2ae5afa6c09c7c878e6617b594e7ca8e688d4123192aba217235487524e2342c` |

Tham khảo [hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) về gắn dataset, GPU và lưu đầu ra.
