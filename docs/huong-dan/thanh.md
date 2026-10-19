# Hướng dẫn công việc: Thành

Bạn lo phần dữ liệu từ lúc tải về tới lúc sạch: EDA, làm sạch, xử lý thiếu dữ liệu, cùng hai mô hình cây. Bạn cũng giữ nhịp cả nhóm: họp, biên bản, minh chứng, bảng đóng góp và nộp bài. Lịch, mốc, họp, quy trình và giao diện module của cả nhóm nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | EDA, làm sạch, thiếu dữ liệu: E1a, E1b |
| Mô hình | Decision Tree, Random Forest (HistGradientBoosting bỏ ngày 18/10, cùng phần "có thì tốt") |
| Vai xuyên suốt | quản lý nhóm và minh chứng: lịch họp, agenda, biên bản (kèm tin nhắn việc đầu tuần), liên lạc thầy (bạn soạn, Quang Anh gửi tiếp trong luồng email cũ), bảng đóng góp, nộp bài |
| File | `modules/eda.py`, `modules/cleaning.py`, `modules/missing.py`, `modules/models_tree.py`, `reports/evidence/` |
| Mục báo cáo | 2 (phần cây), 3, 5.1, 6 (phần cây), 10 |
| Review chéo | bạn duyệt PR của Bảo; Bảo duyệt PR của bạn |
| Tiêu chí chấm gánh chính | hoàn thành pipeline (40%: EDA, tiền xử lý), làm việc nhóm (5%), bảng phân công trong báo cáo (20%) |
| Giờ công ước tính | khoảng 46 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Mã việc `TH-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `eda/TH-1.3-data-dictionary`.

## W1 · T2 19/10 – CN 25/10 · Khởi động lại, hạ tầng

Mốc: M0 · T4 21/10; M1 · CN 25/10.

- [ ] `TH-1.1` Hoàn tất PR #1 (`cleaning.py`, `missing.py`) · merge hạn **T4 21/10**, vì Tuấn Anh cần cho pipeline nền và Bảo cần `clean` cho TabNet
  1. PR #1 mở từ 05/10 trên nhánh `prep/TH-2.3-cleaning-missing`; `TH-2.3` là mã của lịch cũ, nay là việc này. Code chạy: thử ngày 18/10, `python -m pytest -q` qua 3/3.
  2. Điền mô tả PR theo template: mã việc `TH-1.1`, ngày thử trên Colab, đánh dấu các ô đã kiểm.
  3. Thêm vào `tests/test_cleaning.py`: một test cho `zero_price_as_missing=False` (giá 0 giữ nguyên); một test cho mọi cột MMR có giá 0, kiểm số NaN mới sinh ra ở mỗi cột đúng bằng số giá 0 ban đầu của cột đó (test hiện kiểm hai cột).
  4. `pytest -q` gọi từ gốc repo đang báo không tìm thấy `modules`, vì repo thiếu `pytest.ini`. Tuấn Anh thêm file này ở `TA-1.2`; PR của bạn không cần sửa chỗ đó.
  5. Bảo duyệt (`BA-1.1`, hạn T3 20/10); sửa theo góp ý rồi merge.
- [ ] `TH-1.2` Xem LMS và lưu minh chứng · hạn T4 21/10, trước buổi họp
  1. Hạn nộp BTL chính thức: ngày, giờ, cách nộp. Lịch LMS xuất sang Google Calendar ngày 18/10 chưa có hạn BTL nào của CO3117, nên xem thẳng trang môn học. Ghi vào bảng "Hạn nộp" trong README hướng dẫn, kèm ngày xem; chưa đăng thì ghi "chưa đăng". Sớm hơn 28/11 thì nêu ngay trong họp để cắt việc theo thứ tự ở README hướng dẫn.
  2. Google Sheet đăng ký nhóm: nhóm 9 đã đủ bốn tên chưa. Chụp màn hình làm minh chứng.
  3. Thông báo khác của thầy về BTL (mẫu báo cáo, vấn đáp), nếu có.
  4. Nhận từ Quang Anh PDF mọi email với thầy từ 18/09 (`QA-1.5`); lưu vào thư mục Google Drive chung của nhóm, không commit vào repo: repo sẽ public từ 22/11, còn email có địa chỉ email và MSSV.
- [ ] `TH-1.3` Data dictionary và thiếu dữ liệu, chưa dùng nhãn · hạn T6 23/10
  1. Data dictionary: mỗi cột một dòng gồm ý nghĩa, kiểu (số, danh mục, thứ bậc, ID, ngày), số giá trị khác nhau, % thiếu, có nghi rò rỉ nhãn không. Ý nghĩa cột lấy từ file `Carvana_Data_Dictionary.txt` ở trang dữ liệu của cuộc thi Kaggle "Don't Get Kicked!" (kaggle.com/competitions/DontGetKicked/data, cần tài khoản Kaggle); trang OpenML không mô tả từng cột. Bản OpenML có 33 cột, không có cột RefId của bản Kaggle. Giữ tên cột đúng như trong file, kể cả chỗ gõ sai có sẵn trong dữ liệu gốc (`MMRAcquisitonRetailCleanPrice`). Trong parquet, 14 cột là số; WheelTypeID, VNZIP1, BYRNO, IsOnlineSale đã là kiểu category.
  2. % thiếu theo cột; heatmap vị trí thiếu (lấy mẫu vài nghìn dòng cho dễ nhìn); các cột hay thiếu cùng nhau (bốn giá MMR hiện tại cùng thiếu trên đúng 315 dòng).
  3. Thiếu trá hình: giá MMR bằng 0 (828 dòng ở MMRAcquisitionAuctionAveragePrice, 504 dòng ở MMRCurrentAuctionAveragePrice); tìm thêm `?`, `unknown`, `NULL`, chuỗi rỗng trong cột danh mục.
  4. Các bước này không dùng nhãn nên chạy trên toàn bộ dữ liệu được (kế hoạch §6.1). Dữ liệu lấy bằng `fetch_dataset` và `load_kick` của Tuấn Anh (có từ T3 20/10).
- [ ] `TH-1.4` Nhãn, và thiếu dữ liệu so với nhãn, chỉ trên phần train · hạn CN 25/10
  1. Lấy phần train bằng `load_kick` và `holdout_split` của Tuấn Anh. Mọi thống kê có dùng nhãn chỉ chạy trên train.
  2. Phân bố nhãn và tỉ lệ mất cân bằng.
  3. Tỉ lệ kick ở dòng thiếu so với dòng đủ, theo từng cột. WheelType là ví dụ rõ nhất: trên toàn bộ dữ liệu, xe thiếu WheelType có 70,48% là kick, xe có WheelType chỉ 9,65% (kế hoạch §4.1); đo lại trên train.
  4. Hình lưu `reports/figures/eda_*.png`, dùng style chung của `plotting.py` (Quang Anh, có từ T6 23/10).
- [ ] `TH-1.5` `models_tree.py` bản mặc định · merge hạn CN 25/10, chạy thử qua runner trước T7 31/10
  1. Đăng ký `decision_tree` và `random_forest` (300 cây, `n_jobs=-1`, `random_state=42`) theo quy ước `MODELS`. Random Forest có `nan_ok = True` (chỉ để runner cho phép cấu hình không imputer của E1a).
  2. Merge trước CN 25/10 để Tuấn Anh ghép vào pipeline nền (`TA-2.2`, merge T5 29/10); E1a của bạn và E3 của Tuấn Anh dùng Random Forest ngay W3.
- [ ] `TH-1.6` Nhịp nhóm · trong tuần
  1. Họp khởi động lại T4 21/10, ngay sau buổi học: gửi agenda trong nhóm chat tối T3 20/10 (lịch mới, giao diện module, nơi viết báo cáo, giờ họp cố định); chụp ảnh nhóm; biên bản `reports/evidence/meetings/2026-10-21.md` trong 24 giờ. Biên bản ghi thẳng việc lịch cũ trễ (tới 18/10 repo mới có PR #1) và lịch sáu tuần mới được thông qua.
  2. Chép tin nhắn việc đầu tuần vào mục "Việc tuần này" của biên bản; làm vậy mọi tuần.
  3. T7 24/10 gửi agenda; CN 25/10 20:00 họp (M1), biên bản trong 24 giờ.
  4. Nhắc cả nhóm ghi giờ công tuần này vào `reports/evidence/hours/<tên>.csv`, và điền tên vào hai dòng tháng 9 của nhật ký AI.

## W2 · T2 26/10 – CN 01/11 · Pipeline nền, E0, EDA xong

Mốc: M2 · CN 01/11.

- [ ] `TH-2.1` EDA phần còn lại, trên train · hạn T6 30/10; bảng phát hiện → quyết định gửi nhóm CN 01/11
  1. Cột số: thống kê mô tả, histogram theo lớp, độ lệch, ngoại lai theo quy tắc IQR, ma trận tương quan (tám cột giá MMR tương quan từng cặp từ 0,847 trở lên).
  2. Cột danh mục: số mức, mức hiếm (gặp dưới 10 lần), tỉ lệ kick theo từng mức; cột trùng thông tin WheelTypeID ↔ WheelType.
  3. Dòng trùng; PurchDate (khoảng ngày, tỉ lệ kick theo quý); cột suy ra được từ cột khác (VehicleAge gần bằng năm mua trừ VehYear); cột ID; cột lộ nhãn (note §7.5).
  4. Bảng phát hiện → quyết định (kế hoạch §6.1, mục 7): mỗi phát hiện dẫn tới một lựa chọn ở kế hoạch §6.2. Bảng này nối EDA với pipeline, và là chỗ ăn điểm phân tích.
  5. Các hàm trong `eda.py` trả bảng và hình, để Tuấn Anh gọi từ notebook.
  - Xong khi: đủ bảy mục EDA của kế hoạch §6.1.
- [ ] `TH-2.2` Chạy Decision Tree và Random Forest qua runner với pipeline nền · hạn T7 31/10 (pipeline nền merge T5 29/10)
- [ ] `TH-2.3` Chuẩn bị E1a và E1b · hạn CN 01/11
  1. `grid.E1a` trong `kick.yaml` theo `TH-3.1`.
  2. Đoạn giả lập thiếu của E1b (`TH-3.2`, bước 1) chạy được với một seed trên phần train.
- [ ] `TH-2.4` Tự học Random Forest · hạn CN 01/11 (chương 9 chưa giảng tới): `ensemble-learning.pdf` tr. 4–9 (bagging, nền của Random Forest); Müller 97–105; `Lectures/Decision_Tree.pdf` (bản 2026) tr. 65–68 (xử lý thiếu trong cây).
- [ ] `TH-2.5` Nhịp nhóm: T7 31/10 gửi agenda; biên bản CN 01/11 ghi rõ M2 đạt hay chưa, thiếu gì, ai lo.

## W3 · T2 02/11 – CN 08/11 · Ablation, chốt cấu hình nền mới

Mốc: chốt cấu hình nền mới · CN 08/11.

- [ ] `TH-3.1` E1a: xử lý chỗ thiếu thật kiểu nào tốt · hạn T6 06/11
  1. `grid.E1a`, mỗi cấu hình đổi đúng một khoá so với `defaults`: cột danh mục thiếu ∈ {constant_missing, most_frequent, bỏ cột thiếu trên 90% (`drop_sparse`)}; giá 0 ∈ {đổi về NaN, giữ nguyên}; cờ thiếu ∈ {không, có}; tất cả × {logreg, random_forest}. Thêm một cấu hình Random Forest tự xử lý NaN: `numeric_imputer: none` và encoder `ordinal_nan` (nhánh số không imputer, nhánh danh mục giữ NaN).
  2. Hình ablation có thanh sai số; nhận xét riêng về cờ thiếu, nhất là ở WheelType, vì kế hoạch §4.1 ghi tỉ lệ kick rất khác giữa xe thiếu và xe có cột này.
  3. 3–5 câu vào bản nháp. Đối chiếu slide 65–68 của `Decision_Tree.pdf`: từ scikit-learn 1.4, Random Forest nhận NaN trực tiếp (kế hoạch §6.2).
- [ ] `TH-3.2` E1b: imputer cột số nào khôi phục tốt nhất · hạn CN 08/11
  1. Trên phần train, chọn VehOdo và WarrantyCost (không thiếu ô nào, không có số 0); xoá ngẫu nhiên 10% và 30% giá trị (thiếu hoàn toàn ngẫu nhiên, seed cố định), như `HW/DecisionTree_Programming_EL.pdf` Problem 2.
  2. Điền bằng mean, median, KNN, Iterative. Tính RMSE giữa giá trị điền và giá trị thật, chia cho độ lệch chuẩn của cột để so được hai cột với nhau; lặp ba seed, báo mean ± std.
  3. F1-macro của pipeline nền khi dùng từng imputer trên dữ liệu đã giả lập thiếu.
  4. Bảng RMSE khôi phục: tỉ lệ thiếu (10%, 30%) × imputer; hình; 3–5 câu vào bản nháp.
- [ ] `TH-3.3` Đo trước lưới cây · hạn CN 08/11: fit vài cấu hình Decision Tree và Random Forest trên mẫu con 10–20% của train, đo thời gian, ước lượng thời gian của lưới E5 đầy đủ; báo nhóm để chia máy và giờ chạy.
- [ ] `TH-3.4` Họp CN 08/11: agenda có mục "chốt cấu hình nền mới"; bạn mang lựa chọn thắng của E1a (`TA-3.4`).

## W4 · T2 09/11 – CN 15/11 · Dò siêu tham số, chọn đặc trưng, xong TabNet

Mốc: M3 · CN 15/11.

- [ ] `TH-4.1` E5 cho cây · hạn T6 13/11
  1. Decision Tree: `max_depth`, `min_samples_leaf`. Random Forest: `n_estimators` [300], `max_depth` ∈ {None, 10, 20}, `min_samples_leaf` ∈ {1, 5} (kế hoạch §5.3), thêm `class_weight` ∈ {None, balanced}.
  2. Lưới lớn thì dò bằng 3 fold hoặc mẫu con; lưới đầy đủ chạy riêng với `FULL_RUN = True` (kế hoạch §6.4).
  3. Độ quan trọng đặc trưng của cây và validation curve theo `max_depth` → hình.
  4. Gửi Quang Anh cấu hình tốt nhất theo CV của từng mô hình (cho E6).
- [ ] `TH-4.2` Nháp mục 3 và 5.1 · hạn CN 15/11: gạch đầu dòng và số (data dictionary, thiếu dữ liệu và giá 0 trá hình, bảng phát hiện → quyết định; E1a, E1b).
- [ ] `TH-4.3` Họp M3 (CN 15/11): agenda; trình bày công đoạn của bạn khoảng 10 phút; biên bản ghi M3 đạt hay chưa.

## W5 · T2 16/11 – CN 22/11 · Đánh giá cuối trên test, đóng băng code

Mốc: M4 · CN 22/11.

- [ ] `TH-5.1` E6 cùng Quang Anh · xong T4 18/11: phần mô hình cây trên test theo cách Quang Anh chia việc; permutation importance của Random Forest.
- [ ] `TH-5.2` Viết mục 2 (phần cây: nguyên lý, dẫn deck của môn, xếp loại), 3 (Dataset and EDA), 5.1 (thiếu dữ liệu: E1a, E1b) và 6 (phần cây) · hạn T6 20/11, gửi Bảo ghép
- [ ] `TH-5.3` Nơi nộp bài · hạn T6 20/11: thầy đã chia sẻ thư mục Google Drive để nộp chưa (đề §8)? Chưa thì soạn email hỏi, nhờ Quang Anh gửi trong luồng email cũ.
- [ ] `TH-5.4` Đề xuất bảng đóng góp · họp CN 22/11
  1. Trước họp: gom nhật ký giờ công của bốn người, số commit và PR theo người, biên bản; đề xuất bốn số % cộng lại 100% (kế hoạch Phụ lục C).
  2. Nếu có số lệch khỏi 25%, soạn ngay tối 22/11 câu hỏi cho thầy về cách quy đổi (kế hoạch §2.4, câu 15), nhờ Quang Anh gửi, để kịp có trả lời trước khi nộp.
- [ ] `TH-5.5` Nhịp nhóm: biên bản CN 22/11 ghi M4 đạt hay chưa.

## W6 · T2 23/11 – CN 29/11 · Chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: M5 · T3 24/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `TH-6.1` Viết mục 10 (Teamwork: bảng phân công, tóm tắt biên bản, link minh chứng; cột % để trống) · hạn T2 23/11, gửi Bảo
- [ ] `TH-6.2` Review chéo phần báo cáo Bảo giao · T3 24/11 – T4 25/11
- [ ] `TH-6.3` Chốt bảng đóng góp · T4 25/11, sau buổi học: cả nhóm thống nhất bốn số %, ghi vào biên bản; tối đó điền cột % vào mục 10 và báo Bảo.
- [ ] `TH-6.4` Chốt minh chứng · hạn T6 27/11: `reports/evidence/` đủ biên bản mọi buổi họp, link ảnh hoặc video, nhật ký giờ công, nhật ký AI.
- [ ] `TH-6.5` Nhận zip từ Tuấn Anh tối T6 27/11 và kiểm lại: giải nén được, đủ bốn thư mục, `report.pdf` mở được, báo cáo có bảng đóng góp.
- [ ] `TH-6.6` Nộp · T7 28/11: tải zip lên thư mục Drive của thầy; chụp màn hình xác nhận, gửi nhóm, lưu làm minh chứng.
- [ ] `TH-6.7` CN 29/11 – T2 30/11: trực sự cố; nộp lại nếu Tuấn Anh phải gắn `v1.1`.

## Checklist 10 điểm của bạn

- [ ] 40% · EDA có đủ năm thứ đề kể (descriptive statistics, visualization, missing value detection, outlier detection, distribution analysis), gói trong bảy mục của kế hoạch §6.1.
- [ ] 40% · Dữ liệu thiếu được điền thật và so nhiều cách; cột danh mục được mã hoá (cùng Quang Anh). Đó là hai ràng buộc dataset của đề §4.1.
- [ ] 25% · E1a, E1b có CSV, hình có thanh sai số, có giải thích vì sao; bảng phát hiện → quyết định.
- [ ] 20% · Mục 2 (cây), 3, 5.1, 6 (cây) đúng hạn T6 20/11, mục 10 đúng hạn T2 23/11; bảng phân công và bốn số % cộng lại 100%.
- [ ] 5% · Biên bản mọi buổi họp, ảnh hoặc video, lịch sử PR có review.
- [ ] Nộp đúng hạn, đúng chỗ, có ảnh xác nhận.

## Lỗi hay gặp

- EDA có nhãn chạy trên cả tập test, kể cả chỉ để "xem qua": đó là rò rỉ.
- Điền thiếu trước khi chia dữ liệu, hoặc ngoài Pipeline: imputer học luôn thống kê của phần validation.
- Coi giá MMR bằng 0 là một mức giá thật.
- Để `handle_unknown` mặc định ở `OrdinalEncoder`: fold gặp mức lạ là lỗi.
- Để dồn biên bản tới cuối kỳ mới viết: mất chi tiết, và mất giá trị minh chứng.
