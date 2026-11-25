# Đồ thị ô và mặt chung cho hạ du Vu Gia – Thu Bồn

[Notebook 10](../Notebook/10_Graph_Vung_Ngap_Ha_Du.ipynb) mở đồ thị, vẽ miền lưới, phóng to kết nối giữa các ô và hiển thị chuỗi xả tại nguồn. [Script dựng graph](../scripts/build_downstream_graph.py) chạy độc lập với Notebook 07.

### Chạy với dữ liệu đang có

Từ thư mục gốc, dùng Python có NumPy và Rasterio. Notebook dùng thêm Matplotlib.

```powershell
python scripts/build_downstream_graph.py
```

Đầu ra mặc định là `outputs/downstream_graph/graph.npz`. Mỗi nút là ô vuông 200 m có tâm nằm trong ranh khảo sát EMSR848 AOI03 và có cao độ FABDEM. Mỗi cặp ô kề cạnh tạo một mặt chung duy nhất, với chiều quy ước sang Đông hoặc xuống Nam. Dấu dương của lưu lượng tương lai ứng với chiều đó. Dòng ngược có dấu âm. Phép dựng dùng ranh khảo sát độc lập với lớp ngập tại ngày có ảnh. Miền này bao gồm cả đồi và đồng bằng. Ranh mô phỏng, công trình và khả năng truyền nước qua từng mặt cần được xác minh riêng. [Phương pháp và dữ liệu gốc của DUALFloodGNN](https://github.com/acostacos/dual_flood_gnn/tree/e21ebce70deaab1f0677a1368ef699cd3a901fe5)

Để đổi miền, truyền `--domain ranh_ha_du.geojson` với một FeatureCollection polygon trong WGS84 hoặc khai báo CRS nguồn. Dùng `--cell-size` để đổi kích thước ô theo mét. Với miền lớn hơn vùng DEM hiện có, cần bổ sung các mảnh FABDEM tương ứng trong `data/raw/DEM/`. Ô thiếu cao độ bị loại. WorldCover thiếu có mặt nạ riêng. Khi thử một miền khác, chỉ định `--output` mới để dễ đối chiếu.

| Mảng trong NPZ | Ý nghĩa |
|---|---|
| `cell_id`, `pos_m`, `x_static`, `node_features` | ID ô, tâm ô (Đông, Bắc) theo EPSG:32649, đặc trưng tĩnh và thứ tự cột. Mặc định gồm diện tích và cao độ DEM trung bình. Lưới thử còn có `landcover_code` là lớp WorldCover chiếm ưu thế và `landcover_valid`. |
| `face_id`, `edge_index[2,E]`, `edge_attr[E,5]` | ID mặt, chỉ số hai ô trong thứ tự `cell_id`, độ lệch tâm theo x/y (m), chiều dài mặt (m), khoảng cách hai tâm (m), chênh cao nguồn trừ đích chia khoảng cách (m/m). Mỗi cột cạnh ứng với cùng hàng đặc trưng. |
| `is_boundary` | Ô tiếp giáp ngoài miền. Với lưới thử, ô có dưới bốn láng giềng được đánh dấu, kể cả cạnh khoảng trống do thiếu DEM. Cần xác minh vị trí nào là biên hở của sông hoặc biển. |
| `time_local`, `release_id`, `release_column`, `release_m3s[T,5]`, `release_valid`, `release_source_status` | Chuỗi tại nguồn và xuất xứ theo giờ từ bảng vận hành hiện có. Năm nhánh là AV→VG, DM→VG (tràn), DM→TB (máy), SB→VG, ST→TB. Dữ liệu hiện có 120 mốc từ 23 đến 27/10/2025, mỗi nhánh có 119 giá trị. Giờ địa phương là giả định cần đối chiếu sổ vận hành. |
| `metadata_json` | Nguồn hình học, CRS, quy ước dấu, nguồn xả, các liên kết biên được dùng và trạng thái nhãn thủy lực. |

### Dữ liệu cần bổ sung

| Ưu tiên | Dữ liệu cần xin ở đơn vị thủy lợi, vận hành hồ hoặc nhóm HEC‑RAS | Dùng cho |
|---|---|---|
| 1. Miền và hình học thủy lực | Project HEC‑RAS 2D hạ du, geometry HDF hoặc bảng xuất có ID ô, tâm, diện tích, cao độ đáy, hệ số Manning, ID mặt và hai ô giáp mặt. Kèm ranh đồng bằng, mặt cắt/lòng dẫn, đê, đường, cống, tràn và quy tắc vận hành liên quan. Ghi CRS và mốc cao độ. | Chốt miền, nhận diện đường cản và các mặt thực sự trao đổi nước. Nếu công trình có quy luật trao đổi riêng, cần mô tả liên kết đó trước khi huấn luyện. |
| 2. Biên vào và biên ra | Vị trí mặt cắt nhận nước từ từng nhánh xả, ID ô/mặt biên trên đúng phiên bản lưới, hydrograph đo hoặc đã diễn toán tại biên, dòng nhập lưu địa phương. Với biên biển, xin chuỗi mực nước/triều theo giờ và mốc cao độ. | Chuyển xả tại hồ thành lượng nước thực sự đến miền, kể cả độ trễ và ảnh hưởng công trình trung gian. Hai nhánh Đăk Mi 4 cần được xác minh riêng. |
| 3. Nhãn động qua nhiều trận lũ | Tệp kết quả HEC‑RAS 2D theo sự kiện, gồm thời gian, `cell_volume[t, cell_id]` (m³) và `face_flow[t, face_id]` (m³/s, có dấu), điều kiện ban đầu và dòng qua biên. Để đánh giá độ sâu, xin thêm độ sâu (m) hoặc mực nước và quan hệ cao trình–thể tích của từng ô. | Huấn luyện đầu ra nút/cạnh, tính sai số bảo toàn nước và cực đại độ sâu từng ngày. Tách train/validation/test theo trận lũ. |
| 4. Mưa và kiểm chứng | Mưa theo khoảng thời gian trên miền, chuỗi trạm H/Q hạ du, dấu vết lũ hoặc ảnh ngập có thời điểm và vùng quan sát. Ghi đơn vị, múi giờ, độ dài bước, mưa tích lũy hay mưa trong bước. | Cân bằng nước và đánh giá độc lập. CHIRPS ngày và ảnh EMS lúc 05:36 ngày 28/10/2025 có độ phân giải thời gian khác chuỗi dự báo 23–27/10. |

### Nhập lưới HEC‑RAS

Xuất hai bảng CSV UTF‑8 từ cùng một phiên bản hình học. Giữ nguyên ID gốc, có thể dùng ID dạng chuỗi. Các tọa độ và kích thước phải ở hệ UTM 49N (EPSG:32649), đơn vị mét.

- `cells.csv` gồm `cell_id,x_m,y_m,area_m2,bed_elevation_m,is_boundary`. Cờ biên nhận 0 hoặc 1. Có thể thêm cột `manning_n` nếu có giá trị hợp lệ cho mọi ô.
- `faces.csv` gồm `face_id,from_cell,to_cell,face_length_m`. Mỗi mặt trong miền có một hàng. Giữ cùng chiều dương với dữ liệu lưu lượng. Mặt biên ngoài chỉ có một ô thuộc miền cần lưu trong danh mục biên riêng.

```powershell
python scripts/build_downstream_graph.py --cells cells.csv --faces faces.csv --output outputs/downstream_graph/hecras_graph.npz
```

Để xem lưới này trong Notebook 10, đổi `graph_path` sang tệp vừa tạo. Khi nhập nhãn kết quả HDF ở bước huấn luyện sau này, ghép theo `cell_id`, `face_id` và thời gian. Thứ tự hàng trong bảng xuất có thể khác thứ tự trong HDF. Nếu lưới thay đổi giữa các sự kiện, cần đối chiếu hình học hoặc quy đổi bảo toàn đại lượng trước khi ghép.

### Ô sông đi vào lưới 200 m và thời gian truyền từ hồ

Trên graph hiện tại, bốn tuyến sông tự nhiên đi vào miền tại hai ô. Bảng dưới ghi chiều dài dọc tim sông OSM từ điểm gần đập đến lần đầu đi vào ô còn hiệu lực của graph. Điểm đầu cách tọa độ đập từ 31 đến 120 m. Tọa độ trong bảng là điểm cắt trên cạnh ô, theo thứ tự vĩ độ, kinh độ WGS84. Các kết quả gắn với lưới thử theo AOI03 và bản trích OSM ngày 18/11/2026.

| Nhánh xả trong graph | Ô biên ứng viên | Cạnh vào | Điểm cắt | Chiều dài tuyến |
|---|---|---|---|---:|
| A Vương → Vu Gia | `g200_162400_1751600` | Nam | 15.818592, 107.849869 | 44,3 km |
| Đăk Mi 4 qua tràn → Vu Gia | `g200_162400_1751600` | Nam | 15.818592, 107.849869 | 60,9 km |
| Sông Bung 4 → Vu Gia | `g200_162400_1751600` | Nam | 15.818592, 107.849869 | 34,8 km |
| Sông Tranh 2 → Thu Bồn | `g200_180800_1726600` | Đông | 15.596072, 108.025512 | 56,3 km |
| Đăk Mi 4 qua máy → Thu Bồn | Chưa xác định | — | — | — |

Ba tuyến phía Vu Gia đã hợp lưu trước khi vào miền. Với từng hồ, kiểm tra theo cả đường ra Cửa Hàn và đường ra Cửa Đại cho cùng điểm vào đầu tiên. Một phép kiểm tra độc lập dựng lại đường bao từ toàn bộ các ô hoạt động rồi cắt tuyến sông với đường bao. Trên cả tám đường kiểm tra, điểm trước giao cắt 1 m nằm ngoài lưới và điểm sau giao cắt 1 m nằm trong lưới. Cả hai ID đều có cờ `is_boundary`, với một mặt hở đúng phía ghi trong bảng.

Để tính lại sau khi đổi lưới vuông, chạy `python scripts/find_boundary_candidates.py` với NumPy, NetworkX, pyproj và Shapely 2. Kết quả có thể mở bằng Excel. Lệnh nhận `--graph` và `--output` nếu dùng tệp khác. [Bảng giao cắt theo nhánh xả](../outputs/downstream_graph/boundary_candidates.csv) · [Mã tính giao cắt](../scripts/find_boundary_candidates.py)

**Mức xác minh.** Ranh AOI03 là ranh khảo sát Copernicus. Vị trí cắt tim sông cho biết nơi nên đối chiếu mặt cắt thực địa hoặc biên HEC‑RAS. Chiều dài được đo theo lòng sông tự nhiên từ gần đập. Với các hồ có xả qua máy, cần kiểm tra riêng điểm trả nước sau nhà máy trước khi dùng chiều dài đó cho thành phần qua máy. Riêng Đăk Mi 4, dữ liệu hiện chỉ mô tả bằng bảng rằng nước qua máy chuyển sang hệ Thu Bồn. Tệp tuyến sông của hồ bắt đầu gần đập và đi về Vu Gia. Cần tọa độ cửa trả nước phía Thu Bồn và tuyến sông liên tục từ đó tới miền, kể cả các bậc điều tiết trung gian.

Riêng phần xả Đăk Mi 4 về Vu Gia, graph đang dùng cột xả tràn. Khi xin số liệu, cần hỏi thêm xả qua cống điều tiết đã nằm trong cột đó hay được ghi riêng. Bộ Tài nguyên và Môi trường có mô tả cống điều tiết dòng chảy về Vu Gia tại tuyến đập. [Trả lời của Bộ về công trình Đăk Mi 4](https://vupc.mae.gov.vn/linh-vuc-tai-nguyen-nuoc/1855/tra-loi-chat-van-cua-dai-bieu-quoc-hoi-nguyen-ba-son-%28doan-dbqh-tp-da-nang%29)

**Đối chiếu thời gian.** Chuỗi xả trong graph có 119 giá trị ở mỗi nhánh trên 120 mốc giờ 23–27/10/2025. Trong bảng lịch sử đã làm sạch, hai cột mang tên hệ sông khớp với các phép cộng sau ở tất cả các hàng có đủ thành phần, trong sai số làm tròn 0,01 m³/s. [Bảng lịch sử dùng đối chiếu](../data/processed/pilot_2025/hydropower_clean_unresolved_flags_2024_2026.csv.gz)

| Cột | Phép cộng tại cùng thời điểm | Số hàng đối chiếu được |
|---|---|---:|
| `Q_ve_VuGia_m3s` | Xả máy và tràn của A Vương + Đăk Mi 4 + Sông Bung 4 | 21.448 |
| `Q_ve_ThuBon_m3s` | Xả máy Đăk Mi 4 + xả máy và tràn Sông Tranh 2 | 21.493 |

Xả máy Đăk Mi 4 xuất hiện trong cả hai tổng ở dữ liệu nguồn. Dùng hai cột này để tìm độ trễ sẽ đối chiếu lại chính các số liệu xả cùng giờ. Bốn tệp `inflow_*` riêng từng hồ trong thư mục HEC‑RAS cũng trùng tổng xả của hồ tương ứng tại toàn bộ 72 mốc chung với bảng xả đã kiểm tra. Tệp DSS chứa mưa CHIRPS. Ảnh ngập Copernicus ghi nhận tình trạng lúc 05:36 ngày 28/10/2025. Trong dữ liệu dự án chưa tìm thấy chuỗi đo lưu lượng hoặc mực nước tại hai điểm cắt, hay kết quả diễn toán theo thời gian tại đó.

**Dữ liệu ưu tiên cần bổ sung**

1. Xin tọa độ, tên sông, mặt cắt và vị trí trạm gần hai điểm trong bảng. Ưu tiên chuỗi lưu lượng theo giờ hoặc dày hơn, đồng bộ với giờ xả, bao phủ trước lúc tăng xả đến hết nhánh rút của nhiều trận lũ. Nếu chỉ có mực nước, xin thêm quan hệ mực nước–lưu lượng khi cần tính lưu lượng. Ghi rõ múi giờ và khoảng cách dọc sông từ trạm tới ô biên.
2. Xin vị trí cửa xả qua tràn và qua máy, đường trả nước, chuỗi vận hành các công trình trung gian và dòng nhập lưu trên tuyến. Ở điểm chung của ba hồ phía Vu Gia, cần các đợt xả tách biệt, trạm trung gian hoặc mô hình diễn toán đã hiệu chỉnh để tách độ trễ từng hồ. Đợt mưa lớn và các hồ xả đồng thời đều có thể tạo đỉnh tại mặt cắt.
3. Khi có cặp chuỗi nguồn–biên, thống nhất cần đo thời gian từ lúc tăng xả đến lúc biên bắt đầu lên, hay độ trễ giữa hai đỉnh. Ước tính theo từng sự kiện rồi kiểm tra trên sự kiện khác. Một nguồn thay thế là chuỗi đầu ra tại đúng mặt cắt của mô hình thủy lực đã hiệu chỉnh với số đo, có cùng mốc thời gian và cấu hình vận hành.

Cột `lag_hours` trong bảng ứng viên để trống cho cả năm nhánh. Graph vẫn có `has_routed_dam_forcing=false`. Bảng ứng viên dùng cho khảo sát vị trí. Chỉ truyền bảng đã xác minh, có độ trễ và tỷ lệ phân bổ vào tùy chọn bên dưới.

### Ảnh Sentinel bổ sung trên Drive

Đã kiểm tra nội dung 20 tệp PNG trong hai thư mục ngày 25/11/2026. Cả 20 đều là ảnh RGB và chỉ chứa các khối PNG `IHDR`, `IDAT`, `IEND`. Hai thư mục không có tệp tọa độ đi kèm. Ngày và địa danh dưới đây lấy từ tên tệp. Giờ chụp, hệ tọa độ và phép chuyển từ pixel sang tọa độ bản đồ đều chưa có trong các PNG.

| Bộ ảnh | Ngày ghi trên tệp | Giá trị đối với dự án |
|---|---|---|
| 7 PNG Sentinel‑1 | 31/10/2020, 15/10/2022, 15/11/2023, 06/06/2024 và 28/10/2024 | Có cặp mùa khô và trận Trà Mi ở cùng vùng ghi là Thu Bồn – Vu Gia. Bộ năm 2024 có thể đối chiếu với vận hành bốn hồ. [Thư mục Sentinel‑1](https://drive.google.com/drive/folders/1NNWZhNu_1Iawby7c3WEgR5p8PLd1pHYw) |
| 13 PNG Sentinel‑2 | 29/10/2020 và 11/07/2023 | Có ảnh vùng Điện Bàn – Đại Lộc, Hội An, Đà Nẵng – sông Hàn, Tam Kỳ – hồ Phú Ninh và thượng nguồn Sông Tranh. Một cặp ảnh Hội An mùa khô trùng toàn bộ nội dung theo SHA‑256. Các vùng mây che cần loại khi diễn giải ảnh lũ. [Thư mục Sentinel‑2](https://drive.google.com/drive/folders/1-YNO6NcGbjelcA3tz6CBWU-s76G78nk_) |

Ngày 06/06/2024, bảng vận hành đã làm sạch có đủ 24 mốc giờ với số xả máy và tràn của cả bốn hồ. Ngày 28/10/2024 có 23 mốc với đủ các cột này, thiếu 00:00. Có thể chọn sự kiện Trà Mi để so sánh trạng thái mặt nước với vận hành khi có ảnh gốc kèm tọa độ và giờ chụp. Hai ảnh Sentinel‑2 ngày 29/10 và Sentinel‑1 ngày 31/10/2020 cách nhau hai ngày theo tên tệp. Tình trạng ngập có thể thay đổi giữa hai lần quan sát.

GeoTIFF Sentinel‑1 cắt ban đầu cho tháng 10/2025 có phạm vi hẹp hơn miền lưới. Hai ô biên nằm ngoài phạm vi của tệp đó. Hai ảnh có phạm vi mở rộng dùng trên bản đồ được mô tả ngay bên dưới. Với Sentinel‑2, để định vị và sàng mây cần các băng phổ cùng lớp phân loại mây. Nhiều lần chụp sát nhau có thể giới hạn khoảng thời gian mặt đất chuyển từ khô sang ngập tại nơi quan sát được. Độ trễ của từng hồ vẫn cần chuỗi xả và chuỗi quan trắc ở hạ du. [GeoTIFF Sentinel‑1 cắt ban đầu](../data/raw/pilot_2025/sentinel1/VuGia_S1_20251015_to_20251027.tif)

<a id="sentinel1-202510"></a>

### Cặp cảnh Sentinel‑1A phủ hai ô biên tháng 10/2025

[Bản đồ bốn hồ](dag_4_ho.html) mở ở chế độ **So sánh trước / trong lũ**. Bấm **Ô biên Vu Gia** hoặc **Ô biên Thu Bồn**, rồi kéo vạch dọc qua ô 200 m. Bên trái là ảnh ngày 16/10/2025, bên phải là ảnh ngày 28/10/2025. Bật **Phạm vi ngập quan sát (SAR)** để chồng ranh ngập Copernicus ngày 28/10 lên cả hai phía. Thanh độ đậm điều chỉnh riêng lớp ngập.

| Giai đoạn | Bắt đầu chụp theo giờ Việt Nam | Dữ liệu toàn cảnh và ảnh đã cắt |
|---|---|---|
| Trước lũ | 16/10/2025 lúc 05:36:08 | [GRD VV/VH và metadata](../data/raw/sentinel1_202510/20251016/) · [GeoTIFF VV 20 m](../data/processed/pilot_2025/satellite/sentinel1_boundary_pair/20251016_VV_gamma0_20m.tif) |
| Trong lũ | 28/10/2025 lúc 05:36:08 | [GRD VV/VH và metadata](../data/raw/sentinel1_202510/20251028/) · [GeoTIFF VV 20 m](../data/processed/pilot_2025/satellite/sentinel1_boundary_pair/20251028_VV_gamma0_20m.tif) |

Hai cảnh cùng chế độ IW, quỹ đạo xuống số tương đối 120, cách nhau 12 ngày. Tên sản phẩm ghi ngày UTC tương ứng là 15/10 và 27/10. Dữ liệu toàn cảnh lưu hai ảnh đo GRD phân cực VV và VH theo định dạng COG do Planetary Computer phân phối, cùng thông tin định vị, hiệu chuẩn và nhiễu. Bản đồ dùng sản phẩm RTC của đúng hai lần chụp, lấy trung bình công suất VV trên lưới 20 m UTM 49N rồi hiển thị trong Web Mercator với cùng thang xám từ −25 đến 0 dB. Pixel thiếu trong suốt. Cả hai cảnh phủ trọn hai ô biên theo đường bao cảnh và có đủ 100 pixel hợp lệ trên từng ô ở độ phân giải 20 m. Ảnh trong lũ trùng thời điểm quan sát của EMSR848 AOI03, nên phép chồng lớp là đối chiếu trực quan trên cùng lần chụp. [Danh mục Sentinel‑1 của Planetary Computer](https://planetarycomputer.microsoft.com/dataset/group/sentinel-1) · [Mã cảnh, nguồn và kiểm tra độ phủ](../data/processed/pilot_2025/satellite/sentinel1_boundary_pair/pair.json)

Để tải lại ảnh toàn cảnh, chạy `python scripts/download_sentinel1_pair.py`. Để tạo lại hai lớp cho bản đồ, chạy `python scripts/prepare_sentinel1_map.py` sau khi đã có bảng ô biên, rồi chạy `python scripts/build_four_dam_dag.py`. Khi hai GeoTIFF và tệp `pair.json` đã có trên máy, bước dựng HTML chạy ngoại tuyến.

### Gắn các nhánh xả vào biên

Khi có căn cứ về vị trí và diễn toán, truyền thêm `--routing routing.csv`. Bảng này gồm `release_id,cell_id,fraction,lag_hours,source`. Mỗi dòng xác định một nhánh trong `release_id`, một ô biên, tỷ lệ phân bổ, độ trễ nguyên theo giờ và tài liệu xác minh. Tỷ lệ của mỗi nhánh phải cộng thành 1. Nếu mới biết tọa độ đập, tiếp tục dùng `release_m3s` làm đầu vào cấp toàn miền và để trống phần ánh xạ.

Chế độ này chỉ dịch chuỗi theo giờ và phân chia theo tỷ lệ cố định. Với diễn toán suy giảm đỉnh lũ, tích trữ hoặc ảnh hưởng triều, cần sử dụng hydrograph đo/diễn toán tại mặt cắt trong mô hình thủy lực. Kết quả `dam_inflow_m3s[T,B]` là phần đóng góp của bốn hồ vào B ô biên có ánh xạ. `boundary_cell_index` xác định thứ tự B cột. Giờ thiếu tại nguồn hoặc chưa đủ lịch sử trước độ trễ tiếp tục mang NaN và có mặt nạ `dam_inflow_valid`. Chỉ dùng xả thực tế tương lai cho mô phỏng hồi cứu. Khi dự báo, cần dùng số đã quan sát hoặc lịch xả có tại giờ phát tin.
