# Hướng dẫn công việc: Thành

Bạn lo phần dữ liệu từ lúc tải về tới lúc sạch: EDA, làm sạch, xử lý thiếu dữ liệu, cùng ba mô hình cây. Bạn cũng giữ nhịp cả nhóm: họp, biên bản, minh chứng, bảng đóng góp và nộp bài. Lịch, mốc, họp, quy trình và giao diện module của cả nhóm nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | EDA, làm sạch, thiếu dữ liệu: E1a, E1b |
| Mô hình | Decision Tree, Random Forest, HistGradientBoosting |
| Vai xuyên suốt | quản lý nhóm và minh chứng: lịch họp, agenda, biên bản (kèm tin nhắn việc đầu tuần), liên lạc thầy (bạn soạn, Quang Anh gửi tiếp trong luồng email cũ), bảng đóng góp, nộp bài |
| File | `modules/eda.py`, `modules/cleaning.py`, `modules/missing.py`, `modules/models_tree.py`, `reports/evidence/` |
| Mục báo cáo | 2 (phần cây), 3, 5.1, 6 (phần cây), 10 |
| Review chéo | bạn duyệt PR của Bảo; Bảo duyệt PR của bạn |
| Tiêu chí chấm gánh chính | hoàn thành pipeline (40%: EDA, tiền xử lý), làm việc nhóm (5%), bảng phân công trong báo cáo (20%) |
| Giờ công ước tính | khoảng 47 giờ việc, cộng chừng 10 giờ họp (kế hoạch §8.2) |

Mã việc `TH-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `eda/TH-2.1-data-dictionary`.

## W1 · T6 25/09 – CN 27/09 · Khởi động lại

Mốc: M0 · CN 27/09.

- [ ] `TH-1.1` Xem LMS · hạn CN 27/09, trước giờ họp (hạn cũ là T7 26/09)
  1. Hạn nộp BTL chính thức: ngày, giờ, cách nộp. Ghi vào bảng "Hạn nộp" trong README hướng dẫn, kèm ngày xem, rồi báo cả nhóm. Khác 30/11 thì nêu ngay trong họp để dời lịch.
  2. Google Sheet đăng ký nhóm: nhóm 9 đã đủ bốn tên chưa. Chụp màn hình làm minh chứng.
  3. Lịch thi giữa kỳ, nếu đã đăng.
  4. Thông báo khác của thầy về BTL (mẫu báo cáo, vấn đáp, báo cáo tiến độ), nếu có.
- [ ] `TH-1.2` Lưu email với thầy làm minh chứng · hạn CN 27/09
  1. Nhờ Quang Anh, người gửi, xuất ra PDF mọi email với thầy từ 18/09: email thứ nhất; email 25/09 (thầy nhận Kick, xếp MLP vào pipeline truyền thống, % đóng góp của bốn người cộng lại 100%); email thầy nhận TabNet.
  2. Lưu vào thư mục Google Drive chung của nhóm (tạo nếu chưa có), không commit vào repo: repo sẽ public từ 15/11, còn email có địa chỉ email và MSSV.
  3. Xin Quang Anh bản email hỏi TabNet đúng như đã gửi, để thay bản nháp ở kế hoạch Phụ lục A.2.
- [ ] `TH-1.3` Tải thử Kick trên Colab mới · hạn CN 27/09
  1. Tải parquet theo link ở kế hoạch §4.1; tính sha256 và so với `0cc49df3…e310`.
  2. So shape (72 983 × 33), % thiếu, số giá MMR bằng 0 và tỉ lệ nhãn (12,3%) với kế hoạch §4.1; báo kết quả trong họp.
- [ ] `TH-1.4` Họp 27/09 (M0) · CN 27/09 20:00
  1. Gửi agenda sáng Chủ nhật: thông qua kế hoạch §3, §8, §9 (gồm việc E7 chuyển sang TabNet và MLP vào E5); cách dùng bốn file hướng dẫn; giao diện module (Tuấn Anh trình bày); nơi viết báo cáo (Bảo đề xuất); giờ họp cố định.
  2. Ai muốn đổi vai thì đổi trọn một dòng của kế hoạch §8.1 (công đoạn, mô hình, vai xuyên suốt); ghi vào biên bản.
  3. Ghi hình buổi họp, hoặc chụp màn hình nếu không ghi được.
  4. Biên bản theo `reports/evidence/meetings/_template.md`, lưu thành `reports/evidence/meetings/2026-09-27.md`, đẩy lên trước tối T2 28/09.
- [ ] `TH-1.5` Cài đặt một lần theo mục "Cài đặt một lần" của README hướng dẫn · hạn CN 27/09

## W2 · T2 28/09 – CN 04/10 · Hạ tầng, EDA phần đầu, đọc tài liệu

Mốc: M1 · T6 02/10.

- [ ] `TH-2.1` Data dictionary và thiếu dữ liệu, chưa dùng nhãn · hạn T4 30/09
  1. Data dictionary: mỗi cột một dòng gồm ý nghĩa, kiểu (số, danh mục, thứ bậc, ID, ngày), số giá trị khác nhau, % thiếu, có nghi rò rỉ nhãn không. Ý nghĩa cột lấy từ file `Carvana_Data_Dictionary.txt` ở trang dữ liệu của cuộc thi Kaggle "Don't Get Kicked!" (kaggle.com/competitions/DontGetKicked/data, cần tài khoản Kaggle); trang OpenML không mô tả từng cột. Bản OpenML có 33 cột, không có cột RefId của bản Kaggle. Giữ tên cột đúng như trong file, kể cả chỗ gõ sai có sẵn trong dữ liệu gốc (`MMRAcquisitonRetailCleanPrice`). Trong parquet, 14 cột là số; WheelTypeID, VNZIP1, BYRNO, IsOnlineSale đã là kiểu category.
  2. % thiếu theo cột; heatmap vị trí thiếu (lấy mẫu vài nghìn dòng cho dễ nhìn); các cột hay thiếu cùng nhau (bốn giá MMR hiện tại cùng thiếu trên đúng 315 dòng).
  3. Thiếu trá hình: giá MMR bằng 0 (828 dòng ở MMRAcquisitionAuctionAveragePrice, 504 dòng ở MMRCurrentAuctionAveragePrice); tìm thêm `?`, `unknown`, `NULL`, chuỗi rỗng trong cột danh mục.
  4. Các bước này không dùng nhãn nên chạy trên toàn bộ dữ liệu được (kế hoạch §6.1).
- [ ] `TH-2.2` Nhãn, và thiếu dữ liệu so với nhãn, chỉ trên phần train · hạn CN 04/10
  1. Lấy phần train bằng `load_kick` và `holdout_split` của Tuấn Anh (có từ T3 29/09). Mọi thống kê có dùng nhãn chỉ chạy trên train.
  2. Phân bố nhãn và tỉ lệ mất cân bằng.
  3. Tỉ lệ kick ở dòng thiếu so với dòng đủ, theo từng cột. WheelType là ví dụ rõ nhất: trên toàn bộ dữ liệu, xe thiếu WheelType có 70,48% là kick, xe có WheelType chỉ 9,65% (kế hoạch §4.1); đo lại trên train.
  4. Hình lưu `reports/figures/eda_*.png`, dùng style chung của `plotting.py` (Quang Anh, có từ CN 04/10).
- [ ] `TH-2.3` `cleaning.py` và `missing.py` bản mặc định · bắt đầu tuần này, merge hạn T4 07/10 vì Tuấn Anh cần cho pipeline nền
  1. `clean(X, zero_price_as_missing=True, drop_sparse=False)`: bỏ WheelTypeID (một-một với WheelType); đổi giá MMR bằng 0 về NaN khi bật; khi `drop_sparse` bật thì bỏ PRIMEUNIT và AUCGUART (thiếu 95,3%); giữ VNZIP1, BYRNO, IsOnlineSale ở dạng danh mục. Hàm không học gì từ dữ liệu, nên đặt được ở đầu Pipeline qua `FunctionTransformer`.
  2. `make_numeric_imputer(name, add_indicator=False)`: `mean`, `median`, `knn` (`KNNImputer`), `iterative` (`IterativeImputer`, cần `from sklearn.experimental import enable_iterative_imputer`).
  3. `make_categorical_imputer(name)`: `constant_missing` (điền hằng `"Missing"`, coi thiếu là một mức riêng) và `most_frequent`.
  4. Test nhỏ trong `tests/`: số dòng không đổi; số NaN mới sinh ra ở mỗi cột MMR đúng bằng số giá 0 ban đầu của cột đó.
- [ ] `TH-2.4` Đọc và tự học · hạn CN 04/10
  1. Cả nhóm: note §7, §8, §9.5, §13.6, §14.3.
  2. Riêng bạn: Müller *Preprocessing and Scaling* (PDF 146–153), *Categorical Variables* (226–233); `HW/DecisionTree_Programming_EL.pdf` Problem 2 (điền thiếu); User Guide của scikit-learn, mục *Imputation of missing values*.
- [ ] `TH-2.5` Nhịp nhóm · trong tuần
  1. Chép tin nhắn việc đầu tuần vào mục "Việc tuần này" của biên bản; làm vậy mọi tuần.
  2. T6 02/10 (M1): hạn trên LMS đã nằm trong README hướng dẫn.
  3. T7 03/10 gửi agenda; CN 04/10 họp, biên bản trong 24 giờ.

## W3 · T2 05/10 – CN 11/10 · Pipeline nền, E0, mô hình mặc định

Mốc: M2 · CN 11/10.

- [ ] `TH-3.1` EDA phần còn lại, trên train · hạn CN 11/10
  1. Cột số: thống kê mô tả, histogram theo lớp, độ lệch, ngoại lai theo quy tắc IQR, ma trận tương quan (tám cột giá MMR tương quan từng cặp từ 0,847 trở lên).
  2. Cột danh mục: số mức, mức hiếm (gặp dưới 10 lần), tỉ lệ kick theo từng mức; cột trùng thông tin WheelTypeID ↔ WheelType.
  3. Dòng trùng; PurchDate (khoảng ngày, tỉ lệ kick theo quý); cột suy ra được từ cột khác (VehicleAge gần bằng năm mua trừ VehYear); cột ID; cột lộ nhãn (note §7.5).
  4. Bảng phát hiện → quyết định (kế hoạch §6.1, mục 7): mỗi phát hiện dẫn tới một lựa chọn ở kế hoạch §6.2. Gửi cả nhóm; bảng này nối EDA với pipeline, và là chỗ ăn điểm phân tích.
  5. Các hàm trong `eda.py` trả bảng và hình, để Tuấn Anh gọi từ notebook.
  - Xong khi: đủ bảy mục EDA của kế hoạch §6.1.
- [ ] `TH-3.2` `models_tree.py` bản mặc định · merge hạn T4 07/10, chạy thử qua runner trước CN 11/10
  1. Đăng ký `decision_tree`, `random_forest` (300 cây, `n_jobs=-1`, `random_state=42`) và `hist_gb` theo quy ước `MODELS`. Random Forest và HistGradientBoosting có `nan_ok = True` (chỉ để runner cho phép cấu hình không imputer của E1a); HistGradientBoosting có `dense = True`, đi với `OrdinalEncoder(max_categories=255)` và `categorical_features` (kế hoạch §5.3).
  2. Merge trước T4 07/10 để Tuấn Anh ghép vào pipeline nền (`TA-3.3`, merge T6 09/10); sau đó chạy thử Random Forest qua runner trước CN 11/10, vì E1a của bạn và E3 của Tuấn Anh dùng nó ngay W4.
- [ ] `TH-3.3` Tự học cây · hạn CN 11/10: `Lectures/Decision_Tree.pdf` (bản 2026) tr. 65–68 (xử lý thiếu trong cây); Müller 84–105 (cây quyết định, Random Forest); `ensemble-learning.pdf` tr. 4–9 (bagging, nền của Random Forest).
- [ ] `TH-3.4` Nhịp nhóm: biên bản CN 11/10 ghi rõ M2 đạt hay chưa, thiếu gì, ai lo.

## W4 · T2 12/10 – CN 18/10 · Ablation đợt một

Mốc: không có.

- [ ] `TH-4.1` E1a: xử lý chỗ thiếu thật kiểu nào tốt · hạn CN 18/10
  1. `grid.E1a`, mỗi cấu hình đổi đúng một khoá so với `defaults`: cột danh mục thiếu ∈ {constant_missing, most_frequent, bỏ cột thiếu trên 90% (`drop_sparse`)}; giá 0 ∈ {đổi về NaN, giữ nguyên}; cờ thiếu ∈ {không, có}; tất cả × {logreg, random_forest}. Thêm một cấu hình Random Forest tự xử lý NaN: `numeric_imputer: none` và encoder `ordinal_nan` (nhánh số không imputer, nhánh danh mục giữ NaN).
  2. Hình ablation có thanh sai số; nhận xét riêng về cờ thiếu, nhất là ở WheelType, vì kế hoạch §4.1 ghi tỉ lệ kick rất khác giữa xe thiếu và xe có cột này.
  3. 3–5 câu vào bản nháp. Đối chiếu slide 65–68 của `Decision_Tree.pdf`: từ scikit-learn 1.4, Random Forest nhận NaN trực tiếp (kế hoạch §6.2).
- [ ] `TH-4.2` E1b phần giả lập · bắt đầu tuần này, xong ở `TH-6.1`
  1. Trên phần train, chọn VehOdo và WarrantyCost (không thiếu ô nào, không có số 0); xoá ngẫu nhiên 10% và 30% giá trị (thiếu hoàn toàn ngẫu nhiên, seed cố định), như `HW/DecisionTree_Programming_EL.pdf` Problem 2.
  2. Điền bằng mean, median, KNN, Iterative. Tính RMSE giữa giá trị điền và giá trị thật, chia cho độ lệch chuẩn của cột để so được hai cột với nhau; lặp vài seed, báo mean ± std.

## W5 · T2 19/10 – CN 25/10 · Tuần đệm thi giữa kỳ

Mốc: không có.

- [ ] `TH-5.1` Không nhận việc mới. Biết lịch thi giữa kỳ khác W5 thì báo nhóm đổi tuần đệm. Họp CN 25/10 ngắn, hoặc hoãn nếu cả nhóm thi, ghi lý do vào biên bản.

## W6 · T2 26/10 – CN 01/11 · Ablation đợt hai, chốt cấu hình nền mới

Mốc: chốt cấu hình nền mới · CN 01/11.

- [ ] `TH-6.1` E1b xong · hạn CN 01/11
  1. Bảng RMSE khôi phục: tỉ lệ thiếu (10%, 30%) × imputer, mean ± std qua các seed.
  2. F1-macro của pipeline nền khi dùng từng imputer trên dữ liệu đã giả lập thiếu.
  3. Hình; 3–5 câu vào bản nháp.
- [ ] `TH-6.2` Đo trước lưới cây · hạn CN 01/11: fit vài cấu hình Decision Tree, Random Forest, HistGradientBoosting trên mẫu con 10–20% của train, đo thời gian, ước lượng thời gian của lưới E5 đầy đủ; báo nhóm để chia máy và giờ chạy.
- [ ] `TH-6.3` Họp CN 01/11: agenda có mục "chốt cấu hình nền mới"; bạn mang lựa chọn thắng của E1a (`TA-6.2`).

## W7 · T2 02/11 – CN 08/11 · Dò siêu tham số, chọn đặc trưng, xong TabNet

Mốc: M3 · CN 08/11.

- [ ] `TH-7.1` E5 cho cây · hạn CN 08/11
  1. Decision Tree: `max_depth`, `min_samples_leaf`. Random Forest: `n_estimators` [300], `max_depth` ∈ {None, 10, 20}, `min_samples_leaf` ∈ {1, 5} (kế hoạch §5.3), thêm `class_weight` ∈ {None, balanced}. HistGradientBoosting: `learning_rate`, `max_leaf_nodes`, `max_iter` kèm dừng sớm.
  2. Lưới lớn thì dò bằng 3 fold hoặc mẫu con; lưới đầy đủ chạy riêng với `FULL_RUN = True` (kế hoạch §6.4).
  3. Độ quan trọng đặc trưng của cây và validation curve theo `max_depth` → hình.
  4. Gửi Quang Anh cấu hình tốt nhất theo CV của từng mô hình (cho E6).
- [ ] `TH-7.2` Họp M3 (CN 08/11): trình bày công đoạn của bạn khoảng 10 phút; bản nháp mục 3 và 5.1 đã có gạch đầu dòng và số.

## W8 · T2 09/11 – CN 15/11 · Đánh giá cuối trên test, đóng băng code

Mốc: M4 · CN 15/11.

- [ ] `TH-8.1` E6 cùng Quang Anh · xong T4 11/11: phần mô hình cây trên test theo cách Quang Anh chia việc; permutation importance của Random Forest.
- [ ] `TH-8.2` Viết mục 3 (Dataset and EDA: data dictionary, thiếu dữ liệu và giá 0 trá hình, bảng phát hiện → quyết định) và 5.1 (thiếu dữ liệu: E1a, E1b) · hạn CN 15/11
- [ ] `TH-8.3` Nơi nộp bài · hạn T6 20/11: thầy đã chia sẻ thư mục Google Drive để nộp chưa (đề §8)? Chưa thì soạn email hỏi, nhờ Quang Anh gửi trong luồng email cũ.
- [ ] `TH-8.4` Nhịp nhóm: biên bản CN 15/11 ghi M4 đạt hay chưa.

## W9 · T2 16/11 – CN 22/11 · Viết và ghép báo cáo

Mốc: M5 · CN 22/11.

- [ ] `TH-9.1` Viết mục 2 (phần cây: nguyên lý, dẫn deck của môn, xếp loại), 6 (phần cây) và 10 (Teamwork: bảng phân công, tóm tắt biên bản, link minh chứng; cột % để trống) · hạn T6 20/11, gửi Bảo ghép
- [ ] `TH-9.2` Bảng đóng góp · chốt trong họp CN 22/11
  1. Trước họp: gom nhật ký giờ công của bốn người, số commit và PR theo người, biên bản; đề xuất bốn số % cộng lại 100% (kế hoạch Phụ lục C).
  2. Trong họp: cả nhóm thống nhất, ghi vào biên bản; tối CN 22/11 điền cột % vào mục 10 và báo Bảo.
  3. Nếu có số lệch khỏi 25%, hỏi thầy cách quy đổi trước khi nộp (kế hoạch §2.4, câu 15).
- [ ] `TH-9.3` Review chéo phần báo cáo Bảo giao; họp M5: trình bày khoảng 10 phút.

## W10 · T2 23/11 – CN 29/11 · Chạy thử cuối, đóng gói, nộp

Mốc: M6 · T6 27/11; nộp T7 28/11.

- [ ] `TH-10.1` Chốt minh chứng · hạn T6 27/11: `reports/evidence/` đủ biên bản mọi buổi họp, link ảnh hoặc video, nhật ký giờ công, nhật ký AI.
- [ ] `TH-10.2` Nhận zip từ Tuấn Anh tối T6 27/11 và kiểm lại: giải nén được, đủ bốn thư mục, `report.pdf` mở được, báo cáo có bảng đóng góp.
- [ ] `TH-10.3` Nộp · T7 28/11: tải zip lên thư mục Drive của thầy; chụp màn hình xác nhận, gửi nhóm, lưu làm minh chứng.
- [ ] `TH-10.4` CN 29/11 – T2 30/11: trực sự cố; nộp lại nếu Tuấn Anh phải gắn `v1.1`.

## Checklist 10 điểm của bạn

- [ ] 40% · EDA có đủ năm thứ đề kể (descriptive statistics, visualization, missing value detection, outlier detection, distribution analysis), gói trong bảy mục của kế hoạch §6.1.
- [ ] 40% · Dữ liệu thiếu được điền thật và so nhiều cách; cột danh mục được mã hoá (cùng Quang Anh). Đó là hai ràng buộc dataset của đề §4.1.
- [ ] 25% · E1a, E1b có CSV, hình có thanh sai số, có giải thích vì sao; bảng phát hiện → quyết định.
- [ ] 20% · Mục 2 (cây), 3, 5.1, 6 (cây), 10 đúng hạn; bảng phân công và bốn số % cộng lại 100%.
- [ ] 5% · Biên bản mọi buổi họp, ảnh hoặc video, lịch sử PR có review.
- [ ] Nộp đúng hạn, đúng chỗ, có ảnh xác nhận.

## Lỗi hay gặp

- EDA có nhãn chạy trên cả tập test, kể cả chỉ để "xem qua": đó là rò rỉ.
- Điền thiếu trước khi chia dữ liệu, hoặc ngoài Pipeline: imputer học luôn thống kê của phần validation.
- Coi giá MMR bằng 0 là một mức giá thật.
- Để `handle_unknown` mặc định ở `OrdinalEncoder`: fold gặp mức lạ là lỗi.
- HistGradientBoosting với cột hơn 255 mức mà không đặt `max_categories=255`: `fit` báo `ValueError` (kế hoạch §5.3).
- Để dồn biên bản tới cuối kỳ mới viết: mất chi tiết, và mất giá trị minh chứng.
