# WebAtlat · GNN–TFT V11

**Dự báo phạm vi và độ sâu ngập ở hạ du Vu Gia – Thu Bồn sau 24 giờ**

[Slide thuyết trình · 24 trang](WebAtlat_GNN_TFT_V11.pptx) · [Video đối chiếu · 25 giây](HECRAS_V11.mp4) · [Bảng kết quả 11 trận](ket_qua/V11_so_sanh_11_tran.csv) · [Notebook V11](../../Notebook/30_LOFO_V11_GNN_TFT_Ngap_sau_Sentinel1.ipynb)

![So sánh mô phỏng và dự báo ngập trên cùng khung bản đồ](poster.png)

## Xem kết quả

- **Bản đồ tương tác** — Tải [V11_ban_do.html](ket_qua/V11_ban_do.html) bằng **Download raw file**, mở tệp bằng Edge, Chrome hoặc Cốc Cốc. Chọn trận và kéo thanh thời gian để so sánh độ sâu, vị trí báo dư, bỏ sót và phần ảnh Sentinel-1 có dữ liệu. Tệp khoảng 45 MB, mở được ngoại tuyến.
- **Bảng và biểu đồ** — Tải [V11_ket_qua.html](ket_qua/V11_ket_qua.html) để chọn trận hoặc chỉ số. Để các liên kết tới bản đồ và CSV hoạt động, tải cả kho bằng **Code → Download ZIP**, giải nén và mở tệp trong `docs/WebAtlat_V11/ket_qua/`.
- **Kiểm tra số liệu** — Chạy `python docs/WebAtlat_V11/verify.py` từ thư mục gốc với Python 3.10 trở lên. Lệnh chỉ đọc bảng kết quả, không cần GPU hoặc bộ dữ liệu riêng.

## Kết quả trên 11 trận lũ

Mỗi lượt Leave-One-Flood-Out dùng 9 trận huấn luyện, 1 trận chọn tham số và 1 trận kiểm tra. Mỗi trận được giữ lại đúng một lần. V11 kết hợp ba lần khởi tạo với seed 42, 43, 44. Các bảng dùng dòng **V11 ×3**. Tính trung bình từng mốc trong mỗi trận, sau đó lấy trung bình đều 11 trận.

| Tham chiếu | Diện tích tham chiếu | V11 | Sai lệch tuyệt đối trung bình | CSI | F1 |
|---|---:|---:|---:|---:|---:|
| HEC-RAS · 330 mốc | 148,19 km² | 149,07 km² | 3,99% | 88,01% | 93,53% |
| Sentinel-1 GFM · 14 ảnh | 34,78 km² | 35,41 km² | 2,60% | 87,32% | 93,16% |

Diện tích GFM chỉ tính trên phần có nhãn hợp lệ của từng ảnh, tương ứng **0,59–2,01%** diện tích đánh giá. Ảnh thể hiện mặt nước, gồm cả nước thường xuyên. Không suy ra độ sâu hoặc mức chính xác toàn lưu vực từ 14 ảnh này.

**Độ sâu so với HEC-RAS** có MAE 0,546 m và RMSE 0,948 m. Mỗi mốc được tính theo diện tích trên các ô có nước phủ ít nhất 50% theo HEC-RAS, kể cả những ô V11 báo khô. Lưới 100 m giữ 353.496 ô sau khi loại đất canh tác và ô thiếu phân loại.

| Quy ước sai số độ sâu (V11 trừ HEC-RAS) | Tỷ lệ đạt |
|---|---:|
| Tính cả hai cận ±0,5 m, lấy trung bình đều theo trận | 69,50% |
| Tính cả hai cận, gộp 3.486.667 trên 4.786.125 lượt ô | 72,85% |
| Theo biểu đồ slide 14, từ −0,5 m đến dưới +0,5 m | 72,76% |

Có 4.505 lượt ô đúng cận +0,5 m. Hai hàng cuối khác nhau ở cách tính cận này. [Bảng từng mốc](ket_qua/depth_threshold.csv) ghi số lượt ngập (`n`), số đạt cả hai cận (`hits`) và số đạt theo slide (`half_open`).

## Hai điểm yếu đã biết

Số liệu lấy từ [Notebook 30](../../Notebook/30_LOFO_V11_GNN_TFT_Ngap_sau_Sentinel1.ipynb), mục 11.1, 14 và 16. Cách lấy trung bình trên 11 trận giống bảng kết quả ở trên. CSI đo mức trùng nhau của hai vùng có nước, càng cao càng tốt.

### 1. Trên ảnh vệ tinh, một cách đoán đơn giản khớp hơn V11

Cách đoán này không dùng mưa, xả hồ hay mạng học máy. Nó xem ảnh Sentinel-1 của chín trận huấn luyện và coi một ô là có nước nếu ô đó có nước trong ít nhất một nửa số trận có ảnh tại đó.

| So với Sentinel-1 GFM · 14 ảnh | Sai lệch diện tích | CSI |
|---|---:|---:|
| Đoán theo nơi thường có nước | 2,42% | **97,03%** |
| V11 | 2,60% | 87,32% |

Cách đoán này có CSI cao hơn V11 ở cả 11 trận. Nó không biết gì về trận lũ đang xét, nên điểm cao cho thấy phần ảnh chấm được chịu ảnh hưởng lớn của nước thường xuyên như sông, hồ. Vì vậy, CSI 87,32% trên ảnh **chưa chứng minh** V11 dự báo đúng vùng mới ngập. ([Số liệu từng ảnh](ket_qua/radar_overlap.csv), cột `prior_CSI` và `prior_abs`)

### 2. Phần bổ sung radar giúp khớp ảnh nhưng làm giảm độ khớp với HEC-RAS

Sau khi mạng dự báo, V11 điều chỉnh bản đồ tại những vị trí từng có ảnh Sentinel-1 trong các trận huấn luyện. Bảng dưới so sánh khi bật và tắt bước này.

| Chỉ số | Bật · V11 đã công bố | Tắt |
|---|---:|---:|
| CSI so với HEC-RAS | 88,01% | **90,91%** |
| Sai lệch diện tích so với HEC-RAS | 3,99% | 3,99% |
| CSI so với Sentinel-1 GFM | **87,32%** | 76,80% |
| Sai lệch diện tích so với Sentinel-1 GFM | **2,60%** | 13,59% |

Khi tắt, CSI so với HEC-RAS cao hơn ở cả 11 trận, nhưng sai lệch diện tích trên ảnh tăng khoảng năm lần. Đây là một sự đánh đổi. HEC-RAS chấm toàn vùng đánh giá nhưng là mô phỏng. Ảnh là quan sát thật nhưng chỉ phủ 0,59–2,01% diện tích. Hai nguồn này chưa đủ để kết luận cách nào đúng hơn ngoài thực tế. Phép so sánh chỉ tắt bước bổ sung của V11, còn nhánh V10 bên trong vẫn giữ hiệu chỉnh cũ. ([Bảng tắt từng thành phần](ket_qua/ablation.csv))

## Phạm vi sử dụng

Mô hình dùng 12 giờ lịch sử, trạng thái thủy lực ban đầu cùng kịch bản mưa và xả bốn hồ trong 24 giờ tới. Đây là đánh giá hồi cứu trên cùng lưu vực. Nhiều phiên bản đã được điều chỉnh sau khi xem kết quả các trận này. Cần kiểm chứng thêm trên trận mới với dữ liệu có sẵn tại giờ phát dự báo trước khi dùng trong vận hành.

## Mã nguồn và đối chiếu

- [Notebook 30](../../Notebook/30_LOFO_V11_GNN_TFT_Ngap_sau_Sentinel1.ipynb) lưu quy trình gốc và kết quả. [Bản Kaggle](../../cloud/kaggle_v11/V11_Kaggle.ipynb) mặc định chạy chế độ kiểm tra. Xem [hướng dẫn và điều kiện tái lập](../../cloud/kaggle_v11/README.md).
- [Chia tập](ket_qua/splits.csv) · [Lịch sử 33 lần huấn luyện](ket_qua/history_all_seeds.csv) · [Điểm từng mốc](ket_qua/all_scores.csv) · [Độ sâu](ket_qua/depth_scores.csv) · [Danh mục đầu ra gốc](ket_qua/manifest.json).
- Git chứa kết quả đã xuất và công cụ kiểm tra. Bộ đầu vào riêng, checkpoint và bộ nhớ đệm của các phiên bản nền không đi kèm. Các tệp HTML nhúng sẵn dữ liệu hiển thị. Để huấn luyện lại cần quyền truy cập bộ đầu vào riêng.
