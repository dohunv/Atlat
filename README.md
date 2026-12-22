# Atlat · Bản đồ ngập hạ du Vu Gia – Thu Bồn

## WebAtlat · GNN–TFT V11

**[Xem bản dành cho người hướng dẫn](docs/WebAtlat_V11/README.md)** · [Slide 24 trang](docs/WebAtlat_V11/WebAtlat_GNN_TFT_V11.pptx) · [Video 25 giây](docs/WebAtlat_V11/HECRAS_V11.mp4) · [Bảng 11 trận](docs/WebAtlat_V11/ket_qua/V11_so_sanh_11_tran.csv)

V11 dự báo phạm vi và độ sâu ngập tại giờ +24 trên lưới 100 m. Mỗi lượt giữ riêng một trận để kiểm tra, một trận để chọn mô hình và chín trận để huấn luyện. Trên 330 mốc HEC-RAS, sai lệch tuyệt đối trung bình của diện tích ngập là **3,99%** và MAE độ sâu là **0,546 m**. Mỗi trận có cùng trọng số. Thử nghiệm giả định đã biết mưa và lịch xả trong 24 giờ tới.

Để xem nhanh, tải [bản đồ V11](docs/WebAtlat_V11/ket_qua/V11_ban_do.html) bằng **Download raw file**, sau đó mở tệp trong trình duyệt. Bản đồ chứa sẵn dữ liệu hiển thị của 11 trận. Có thể xem kết quả mà không cần cài Python.

### Huấn luyện lại V11 trên Kaggle GPU

Mở [hướng dẫn Kaggle V11](cloud/kaggle_v11/README.md) và [notebook cloud](cloud/kaggle_v11/V11_Kaggle.ipynb). Gói dữ liệu riêng nằm tại `cloud/kaggle_v11/upload/v11_inputs.zip` trên máy, không đưa vào Git. Chạy `CHECK` trước, sau đó dùng `FULL` cho 11 lượt LOFO × 3 seed. Các notebook gốc và kết quả trong `outputs/` được giữ để đối chiếu.

## Các thí nghiệm trước V11

Tải [bản đồ bốn hồ](docs/dag_4_ho.html) bằng **Download raw file** trên GitHub rồi mở tệp HTML bằng trình duyệt. Hai ảnh Sentinel‑1, thanh trượt so sánh và lớp ngập Copernicus đều dùng được ngoại tuyến.

Thí nghiệm cũ đặt mục tiêu dự báo **độ sâu ngập cực đại theo ngày tại từng ô** và xác định **vùng ngập** theo ngưỡng độ sâu cho kỳ 23–27/10/2025 (UTC+7). Bản demo bốn hồ trình bày hai lớp tham chiếu độc lập với quá trình huấn luyện mô hình hồ, cùng lấy từ sản phẩm Copernicus EMSR848 cho khu vực Đà Nẵng.

![Phạm vi ngập từ ảnh SAR và độ sâu ước tính của Copernicus](docs/demo_ngap.png)

### Tìm tệp trong dự án

| Thư mục | Nội dung |
|---|---|
| [Notebook/](Notebook/) | Notebook đang sử dụng, đánh số theo bước chuẩn bị dữ liệu, tạo đặc trưng, huấn luyện và trình diễn. |
| [scripts/](scripts/) | Script dựng bản đồ, đánh giá và kiểm kê dữ liệu. Hướng dẫn kiểm kê nằm trong [audit_local](scripts/audit_local/HUONG_DAN.txt). |
| `data/raw/` và `data/processed/` | Dữ liệu địa phương. Thư mục `raw/` giữ các bộ nguồn. Trong `processed/`, `pilot_2025/` chứa dữ liệu sự kiện đã xử lý và `train_ready_v06/` chứa đặc trưng từ Notebook 06. |
| [assets/dag_4_ho/](assets/dag_4_ho/) | Bảng hồ, cạnh, dữ liệu sông, mẫu HTML và thư viện Leaflet để dựng bản đồ. |
| [docs/](docs/) | Bản đồ HTML và ảnh demo đã kết xuất, có thể mở trực tiếp. |
| `outputs/` | Kết quả theo thí nghiệm. `dag_4_ho/` chứa các bảng và gói NPZ của đồ thị. `gnn_tft_hq_ho_hourly/` chứa kết quả dự báo tại hồ. |
| [cloud/kaggle_v11/](cloud/kaggle_v11/) | Notebook, gói đầu vào và công cụ đóng gói lại riêng cho V11. |
| `exports/kaggle/` | Các gói xuất trước đây cho thí nghiệm khác. V11 dùng gói trong `cloud/kaggle_v11/upload/`. |
| `archive/legacy_notebooks/` | Bản notebook cũ để tra cứu. |

Trong `outputs/gnn_tft_hq_ho_hourly/`, mở `reports/` để đọc báo cáo Word và bảng tổng hợp Excel, hoặc `tables/metrics_summary.csv` để xem chỉ số. Notebook 07 ghi các bảng và chuỗi dự báo vào `tables/`, biểu đồ vào `figures/`, trọng số vào `models/` và cấu hình vào `run_settings.json`.

### Tìm dữ liệu trên máy

| Thư mục trong `data/` | Dữ liệu |
|---|---|
| `raw/starter_v1/` | Lưới HEC-RAS 100 m, 11 đợt chính trong `runs/`, 21 biến thể trong `variants/`, địa hình và ảnh vệ tinh. Dùng `runs.csv` để chọn tập theo đợt. |
| `raw/events/` | Sáu đợt từ 2020 đến 2024, gồm Sonca và Trà Mi. Mỗi thư mục giữ các tệp nguồn theo đợt. |
| `raw/chirps/`, `raw/DEM/` | Mưa ngày CHIRPS và địa hình FABDEM. |
| `raw/reservoir_history/`, `processed/reservoir_history/` | Lịch vận hành gốc, chuỗi theo giờ và danh sách thời gian thiếu số liệu. |
| `processed/observations/` | Số đo trạm, dấu vết ngập, dữ liệu hạn và mực nước biển theo đợt. |
| `processed/multievent_flood_training/` | Bộ 12 cảnh trên lưới 200 m, lịch xả và mưa 72 giờ trước ảnh. |
| `processed/flood_release_pairs/` | Bộ hai đợt dùng trong Notebook 12. |

Một số tệp nguồn giống hệt nhau dùng liên kết cứng NTFS để các notebook vẫn đọc được tên tệp cũ. Khi cần cập nhật riêng một bản, hãy lưu ra tệp mới rồi thay thế đường dẫn cần cập nhật. Ghi trực tiếp vào tệp liên kết sẽ thay đổi nội dung ở mọi tên cùng trỏ tới tệp đó.

### Đồ thị ô lưới hạ du

Mở [Notebook 10](Notebook/10_Graph_Vung_Ngap_Ha_Du.ipynb) để xem lưới ô, mặt chung và năm chuỗi xả từ bốn hồ. Lệnh `python scripts/build_downstream_graph.py` dựng lưới thử từ ranh EMS AOI03 và FABDEM. Script cũng nhận bảng ô và mặt của lưới HEC‑RAS, cùng bảng phân bổ xả vào các ô biên đã xác minh. [Định dạng dữ liệu, cách chạy và danh mục cần bổ sung](docs/graph_ha_du.md)

### DAG vận hành bốn hồ

Trên bản đồ, bấm **Ô biên Vu Gia** hoặc **Ô biên Thu Bồn**, rồi kéo vạch dọc để so sánh Sentinel‑1 ngày 16/10/2025 (trái) và 28/10/2025 (phải). Ô **Phạm vi ngập quan sát (SAR)** bật tắt lớp Copernicus ngày 28/10 trên cả hai phía. [Ảnh toàn cảnh, GeoTIFF và hướng dẫn tạo lại các lớp radar](docs/graph_ha_du.md#sentinel1-202510)

Mở [bản đồ HTML ngoại tuyến](docs/dag_4_ho.html) hoặc chạy [Notebook 09](Notebook/09_DAG_4_ho.ipynb). Chọn **Chi tiết lưới** để so viền ô hoặc nút và cạnh với phạm vi ngập quan sát SAR và độ sâu ước tính của Copernicus. Chọn **Sông qua vùng ngập**, **Cửa Hàn** hoặc **Cửa Đại** để phóng tới tuyến đang so sánh. Bấm điểm hồ trên bản đồ hoặc chọn hồ từ danh sách. **Xem toàn tuyến** đưa cả đường từ hồ tới cửa biển vào khung nhìn. Nét cam và mũi tên cam đánh dấu tuyến chính của hồ đang chọn. **La Thọ – Thanh Quýt** đưa bản đồ tới khu vực có các sông nhánh. Từng lớp có công tắc riêng. Nét sông và mũi tên dùng cùng các đỉnh của tuyến lòng sông OpenStreetMap, theo chiều hạ lưu. Chọn một hồ để mở số liệu theo giờ. Hai lớp ngập giữ nguyên thời điểm chụp 05:36 ngày 28/10/2025 (UTC+7).

Bốn nút hồ có tọa độ đập tham chiếu. Hai nút tổng hợp VG và TB đại diện cho hệ Vu Gia và Thu Bồn. Năm cạnh có hướng mang lưu lượng xả thành phần. Đăk Mi 4 có hai hướng xả riêng. Sơ đồ bỏ qua các công trình trung gian, thời gian truyền và dòng nhập lưu. Các giá trị trên cạnh chỉ tính từ các cột xả của bốn hồ. [Bộ TN&MT về chuyển nước Đăk Mi 4](https://vupc.mae.gov.vn/linh-vuc-tai-nguyen-nuoc/1855/tra-loi-chat-van-cua-dai-bieu-quoc-hoi-nguyen-ba-son-%28doan-dbqh-tp-da-nang%29)

Khi dựng lại HTML từ dữ liệu địa phương, tạo graph ô lưới bằng `python scripts/build_downstream_graph.py` nếu chưa có, sau đó chạy `python scripts/build_four_dam_dag.py`. Lệnh thứ hai cũng tạo lại các bảng CSV và `outputs/dag_4_ho/four_dam_dag.npz`. Gói NPZ này lưu thứ tự sáu nút vận hành, chỉ số cạnh, đặc trưng theo giờ, cao độ tĩnh, lưu lượng trên cạnh và mặt nạ hợp lệ. Hai nút nhận mang giá trị thiếu cho các đặc trưng đo tại hồ. Mưa là tổng ngày trước tại ô CHIRPS 0,25° gần đập. Mốc giờ thiếu được giữ nguyên. Nhãn độ sâu cho huấn luyện cần chuỗi theo từng ô của miền ngập.

Tọa độ đập từ Global Dam Watch (mã trong `assets/dag_4_ho/sites.csv`). Đăk Mi 4 được đối chiếu thêm với OSM way 439942289. Đoạn tự nhiên tham chiếu cho A Vương chọn nhánh chính bậc 4 gần đập. Lớp HydroRIVERS lần theo NEXT_DOWN từ các đoạn ứng viên tới đoạn đầu giao AOI hoặc hết mạng nguồn. Các tuyến là tham chiếu địa lý và cần xác minh tại cửa xả thực tế. Các đoạn OSM chi tiết trong bán kính 8 km quanh đập dùng để đối chiếu. Lớp độ sâu EMSR848 là kết quả ước tính tại một thời điểm; màu trắng/trong suốt có thể gồm ô khô hoặc thiếu dữ liệu. [Global Dam Watch](https://www.globaldamwatch.org/) · [Lớp điểm GDW đã truy vấn](https://services8.arcgis.com/oTalEaSXAuyNT7xf/ArcGIS/rest/services/GDW_v1_epsilon_gdb/FeatureServer/0) · [OSM Đăk Mi 4](https://www.openstreetmap.org/way/439942289) · [HydroRIVERS](https://www.hydrosheds.org/products/hydrorivers) · [Nguồn OSM Việt Nam](https://download.geofabrik.de/asia/vietnam.html) · [Giấy phép ODbL](https://www.openstreetmap.org/copyright)

Các tuyến lòng sông hiển thị được lưu trong `assets/dag_4_ho/channel_routes.geojson`, kèm ID OSM của từng đoạn. Có thể tạo lại bằng `python scripts/extract_osm_dam_routes.py vietnam.osm.pbf` với pyosmium, SciPy, pyproj và NetworkX. Script đi từ gần mỗi đập qua điểm cuối của tuyến tham chiếu HydroRIVERS, rồi chọn đường ngắn nhất theo chiều các đoạn sông OSM đến hai nút chung với đường bờ biển tại Cửa Hàn và Cửa Đại. Đoạn dùng chung chỉ vẽ một lần. Các nhánh gồm sông Yên – Cẩm Lệ – Hàn, Thu Bồn và các đường nối qua Quảng Huế, Vĩnh Điện. Mũi tên thể hiện chiều địa lý của tuyến. Dòng chảy thực tế vùng cửa biển có thể đổi theo triều. Ảnh vệ tinh và bản trích OSM có thể khác thời điểm hoặc mực nước. [Quy ước chiều sông OSM](https://wiki.openstreetmap.org/wiki/Tag:waterway%3Driver)

Lớp **Sông nhánh, suối và kênh hạ du** lấy các đường OSM có nhãn `waterway=river|stream|canal` trong ranh khảo sát EMSR848 AOI03, bỏ các cạnh đã vẽ trên tuyến chính. Nét đứt biểu diễn kênh. Lớp này cung cấp bối cảnh địa lý khi chọn hồ. Phần màu cam thể hiện đường đi trên mạng sông tự nhiên đã chọn; để xác định tỷ lệ nước xả vào từng nhánh và đường chuyển nước qua nhà máy cần thêm dữ liệu vận hành, thủy lực. Khi tái trích, có thể chỉ định gói Copernicus gốc bằng `--ems`.

Để tái trích mạng tham chiếu HydroRIVERS và các đường thủy quanh đập, dùng `python scripts/extract_four_dam_rivers.py --hydrorivers FILE.gpkg --osm osm_waterways_vugia_region.json.gz --ems EMSR848_DaNang_product.zip`. Các bản trích đã kèm theo mã nguồn.

### Chạy demo trong Jupyter

1. Mở [notebook 08](Notebook/08_Demo_DoSau_VungNgap.ipynb) và chọn kernel Python của dự án.
2. Chọn **Run All**. Với bản clone chỉ có mã nguồn, notebook hiển thị hình đã kết xuất kèm theo. Với ZIP nguồn ở đúng vị trí, notebook dựng lại hình từ dữ liệu.
3. Để tái tạo, tải [EMSR848 AOI03 DEL v1 của Copernicus](https://rapidmapping.emergency.copernicus.eu/backend/EMSR848/AOI03/DEL_PRODUCT/EMSR848_AOI03_DEL_PRODUCT_v1.zip), giữ nguyên nội dung ZIP và đặt tại `data/processed/pilot_2025/flood_labels/EMSR848_DaNang_product.zip`. Hoặc chỉ định đường dẫn bằng `--archive`.

Trong môi trường đã có NumPy, Rasterio và Matplotlib, có thể chạy từ thư mục gốc:

```powershell
python scripts/demo_ngap.py
```

Ảnh nguồn được chụp lúc **05:36 ngày 28/10/2025 giờ Việt Nam**. Lớp `observedEventA` biểu diễn vùng ngập nhận diện bằng SAR. Lớp `floodDepthA` chứa độ sâu **ước tính** theo mét. Script vẽ cả hai trên lưới gốc của raster độ sâu (31 m, EPSG:32649). Màu trắng là vùng thiếu thông tin của từng lớp. Phạm vi này chỉ bao phủ AOI03. Khoảng đánh giá 23–27/10 kết thúc trước mốc ảnh. Nguồn dữ liệu là European Union, Copernicus Emergency Management Service, EMSR848 AOI03 DEL v1.

### Dữ liệu và mô hình trong dự án

| Thành phần | Vai trò |
|---|---|
| [Notebook 00](Notebook/00_Flood_Vietnam_Chuan_bi_du_lieu_Train_VSCode_FIX_DAG.ipynb) | Kiểm kê dữ liệu địa phương, kiểm tra SAR/EMS và DAG. Cần bộ dữ liệu nghiên cứu trên máy. Lớp minh họa HydroRIVERS tùy chọn dùng shapefile khi có. |
| [Notebook 06](Notebook/06_Spatial_Temporal_Feature_Engineering_VuGiaThuBon.ipynb) | Tạo đặc trưng theo 165 tiểu lưu vực HydroBASINS và 129 cạnh thượng–hạ lưu. Đường nối tâm biểu thị quan hệ thoát nước. Chưa xác minh đầy đủ ánh xạ hồ và lưới vùng ngập. |
| [Notebook 07](Notebook/07_Train_TFT_GNN_TFT_H_Q_Den_Ho.ipynb) | Thí nghiệm phụ dự báo mực nước hồ và lưu lượng đến 4 hồ. Các báo cáo cục bộ trong `outputs/gnn_tft_hq_ho_hourly/` đánh giá hai biến này. |
| [Notebook 08](Notebook/08_Demo_DoSau_VungNgap.ipynb) | Bản đồ phạm vi ngập quan sát và độ sâu ước tính tại mốc ảnh. |
| DEM, WorldCover, CHIRPS, vận hành hồ, Sentinel‑1 | Các đầu vào hiện có. Mưa CHIRPS có bước ngày. Khi dự báo, chỉ dùng dữ liệu đã khả dụng tại thời điểm phát bản tin. |

### Đánh giá bản đồ cực đại ngày trong thí nghiệm cũ

Để huấn luyện TFT và GNN–TFT cho mục tiêu chính, cần chuỗi nhãn độ sâu cực đại từng ngày trên lưới sông và đồng bằng ngập, có nhiều sự kiện để tách train/validation/test. Có thể dùng kết quả HEC‑RAS 2D đã kiểm tra và ghi rõ xuất xứ mô phỏng. Trong bản dự án hiện tại, chưa có đủ chuỗi nhãn hoặc hai bộ dự báo độ sâu cho 23–27/10.

Khi có kết quả, chuẩn bị ba thư mục `reference`, `tft`, `gnn_tft`. Mỗi thư mục chứa một GeoTIFF **cực đại ngày** theo mẫu `2025-10-23.tif` cho từng ngày đến `2025-10-27.tif`. Dùng mét, một băng, cùng CRS, phép biến đổi và kích thước lưới. Giá trị 0 chỉ ô thực sự khô. Khai báo NoData cho ô thiếu. Dùng cùng quy ước giờ, kỳ dự báo và thời điểm phát giữa hai mô hình.

```powershell
python scripts/evaluate_flood_maps.py --reference data/forecast/reference --tft data/forecast/tft --gnn-tft data/forecast/gnn_tft --output outputs/flood_depth
```

Script lấy cực đại theo kỳ tại từng ô, dùng các ô có đủ tất cả ngày ở cả ba bộ bản đồ. Kết quả gồm hình so sánh tham chiếu, dự báo, sai số tuyệt đối (m) và bảng MAE, RMSE, CSI/IoU tại độ sâu vượt 0,05 m và 0,30 m. CSI để trống khi cả hai vùng ngập đều rỗng. Cách trình bày dựa trên [Hình 4, trang 6414 của DUALFloodGNN](https://ijcai.org/proceedings/2026/0713.pdf#page=7).

