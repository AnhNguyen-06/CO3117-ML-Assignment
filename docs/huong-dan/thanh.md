# Hướng dẫn công việc: Thành

Bạn lo phần dữ liệu từ lúc tải về tới lúc sạch: EDA, làm sạch, xử lý thiếu dữ liệu, cùng hai mô hình cây. Bạn cũng giữ nhịp cả nhóm: họp, biên bản, minh chứng, bảng đóng góp và nộp bài. Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | EDA, làm sạch, thiếu dữ liệu: E1a, E1b |
| Mô hình | Decision Tree, Random Forest (HistGradientBoosting bỏ ngày 18/10, cùng phần "có thì tốt") |
| Vai xuyên suốt | quản lý nhóm và minh chứng: lịch họp, agenda, biên bản (kèm tin nhắn việc đầu tuần), liên lạc thầy (bạn soạn, Quang Anh gửi tiếp trong luồng email cũ), bảng đóng góp, nộp bài |
| File | `modules/eda.py`, `modules/cleaning.py`, `modules/missing.py`, `modules/models_tree.py`, `tests/test_cleaning.py`, `reports/evidence/` |
| Mục báo cáo | 2 (phần cây), 3, 5.1, 6 (phần cây), 10 |
| Review chéo | bạn duyệt PR của Bảo; Bảo duyệt PR của bạn |
| Tiêu chí chấm gánh chính | hoàn thành pipeline (40%: EDA, tiền xử lý), làm việc nhóm (5%), bảng phân công trong báo cáo (20%) |
| Giờ công ước tính | khoảng 46 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Mã việc `TH-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `eda/TH-3.3-eda-rest`.

Runner, TabNet và E0 đều cần `clean` của bạn. Lịch 31/10 không bắt ai chờ nó, vì runner có mặc định cho khe làm sạch và Bảo giữ bản chép tạm; nhưng cấu hình nào chạy trước khi PR #1 vào `main` thì phải chạy lại, nên merge PR #1 sớm nhất tuần.

## W1–W2 (lịch 18/10): đã làm và chuyển mã

| Mã cũ | Việc | Tình trạng 31/10 |
|---|---|---|
| `TH-1.1` | PR #1 `cleaning.py`, `missing.py` | mở, có review 31/10 → `TH-3.1` |
| `TH-1.2` | xem LMS, Google Sheet đăng ký | chưa có dòng "Hạn trên LMS" trong README hướng dẫn → `TH-3.7` |
| `TH-1.3`, `TH-1.4` | data dictionary, thiếu dữ liệu, nhãn trên train | PR #6, có review 31/10 → `TH-3.2` |
| `TH-1.5` | `models_tree.py` | PR #4, review 31/10 đồng ý → `TH-3.2` |
| `TH-1.6`, `TH-2.5` | nhịp nhóm, biên bản | chưa có biên bản nào trong repo → `TH-3.7` |
| `TH-2.1` | EDA phần còn lại, bảng phát hiện → quyết định | → `TH-3.3` |
| `TH-2.2` | chạy cây qua runner | bỏ; runner tự gom `MODELS` |
| `TH-2.3` | chuẩn bị E1a, E1b | → `TH-3.4` (E1b), `TH-4.1` (E1a) |
| `TH-2.4` | tự học Random Forest | → `TH-3.6` |

## W3 · T2 02/11 – CN 08/11 · Dựng: mỗi người tự kiểm module của mình

Mốc: M2 · CN 08/11. Tuần này bạn chỉ cần `data_download.py` (đã có trên `main`), scikit-learn và code của chính bạn.

- [x] `TH-3.1` Hoàn tất PR #1 theo review ngày 31/10 · đã mở [PR #11](https://github.com/EigenKai/co3117-ml-assignment/pull/11) (Bảo duyệt trước T3 03/11)
  1. Giá MMR bằng 1 cũng là thiếu trá hình: `MMRAcquisitionAuctionCleanPrice` có 697 dòng bằng 0 và 131 dòng bằng 1, `MMRCurrentAuctionCleanPrice` có 378 và 126; gộp 0 và 1 thì khớp từng dòng với 828 và 504 dòng giá 0 của cột AveragePrice cùng nhóm. Đổi thành `df[col].mask(df[col] <= 1)`.
  2. Thêm vào `tests/test_cleaning.py`: một test cho `zero_price_as_missing=False` (giá giữ nguyên); một test cho cả tám cột trong `MMR_PRICE_COLS`, kiểm số NaN mới sinh ra ở mỗi cột đúng bằng số giá ≤ 1 ban đầu của cột đó.
  3. `IterativeImputer` nhận `random_state` qua tham số thay vì gán cứng 42 (không chặn merge).
  4. Điền mô tả PR theo template: mã việc `TH-3.1`, ngày thử trên Colab, đánh dấu các ô đã kiểm. Bảo duyệt; Bảo bận quá 48 giờ thì nhắn nhóm để Tuấn Anh duyệt thay.
- [x] `TH-3.2` PR #4 và PR #6 · PR #4 đã merge (commit `f3f0cc6`); PR #6 đã mở [PR #6](https://github.com/EigenKai/co3117-ml-assignment/pull/6)
  1. PR #4 (`models_tree.py`): review 31/10 đồng ý; điền mô tả theo template rồi merge. Muốn E1a có cả Decision Tree trong cấu hình không imputer thì đặt `nan_ok=True` cho nó (scikit-learn từ 1.3 cho cây quyết định nhận NaN).
  2. PR #6 (`eda.py`): xoá 12 khoá lặp trong `COLUMN_INFO` (từ `MMRAcquisitonRetailCleanPrice` tới `IsOnlineSale`); `disguised_missing` đếm giá ≤ 1; sửa docstring "columns wiaN"; ghi cả hai mã việc cũ trong mô tả PR.
  3. Sau khi PR #1 merge, chạy `kick_rate_by_missing` trên `clean(X)` để giá trá hình được tính là thiếu, rồi vẽ lại hình.
  4. Dán vào mô tả PR các ô notebook đã dùng để tạo hình và CSV, để Tuấn Anh đưa vào notebook nộp.
- [x] `TH-3.3` EDA phần còn lại, trên train · đã mở [PR #12](https://github.com/EigenKai/co3117-ml-assignment/pull/12)
  1. Cột số: thống kê mô tả, histogram theo lớp, độ lệch, ngoại lai theo quy tắc IQR, ma trận tương quan (tám cột giá MMR tương quan từng cặp từ 0,847 trở lên).
  2. Cột danh mục: số mức, mức hiếm (gặp dưới 10 lần), tỉ lệ kick theo từng mức; cột trùng thông tin WheelTypeID ↔ WheelType.
  3. Dòng trùng; PurchDate (khoảng ngày, tỉ lệ kick theo quý); cột suy ra được từ cột khác (VehicleAge gần bằng năm mua trừ VehYear); cột ID; cột lộ nhãn (note §7.5).
  4. Lưu bảng co-missing và bảng thiếu trá hình thành CSV trong `reports/results/`.
  5. Bảng phát hiện → quyết định (kế hoạch §6.1, mục 7): mỗi phát hiện dẫn tới một lựa chọn ở kế hoạch §6.2. Bảng này nối EDA với pipeline, và là chỗ ăn điểm phân tích.
  6. Hình dùng `matplotlib` thường; khi `plotting.py` của Quang Anh vào `main` (CN 08/11) thì vẽ lại bằng style chung ở W4, không cần chờ trong tuần này.
  - Xong khi: đủ bảy mục EDA của kế hoạch §6.1.
- [x] `TH-3.4` E1b: imputer cột số nào khôi phục tốt nhất · đã mở [PR #13](https://github.com/EigenKai/co3117-ml-assignment/pull/13)
  1. Trên phần train, chọn VehOdo và WarrantyCost (không thiếu ô nào, không có số 0); xoá ngẫu nhiên 10% và 30% giá trị (thiếu hoàn toàn ngẫu nhiên, seed cố định), như `HW/DecisionTree_Programming_EL.pdf` Problem 2.
  2. Điền bằng mean, median, KNN, Iterative. Tính RMSE giữa giá trị điền và giá trị thật, chia cho độ lệch chuẩn của cột để so được hai cột với nhau; lặp ba seed, báo mean ± std.
  3. Bảng RMSE khôi phục: tỉ lệ thiếu (10%, 30%) × imputer → `reports/results/E1b.csv`; hình; 3–5 câu vào bản nháp.
  4. KNN và Iterative chậm trên 58 000 dòng: đo trước trên mẫu con, ghi thời gian.
- [x] `TH-3.5` Đo trước lưới cây · ghi vào biên bản họp 01/11: Decision Tree fit 0.64s, Random Forest 300 cây fit 2.68s trên 58k dòng; lưới E5 đầy đủ 12 cấu hình x 5 fold = 60 lần fit chỉ mất ~160s, quyết định chạy 5-fold đầy đủ không cần subsample.
- [x] `TH-3.6` Tự học Random Forest · hoàn thành tóm tắt 3 ý tại `reports/notes/th-3.6-theory-rf.md`: Bagging (nền tảng và giảm phương sai), Müller tr. 97–105 (khử tương quan qua 2 tầng ngẫu nhiên), xử lý thiếu trong cây (C4.5, CART, scikit-learn `nan_ok=True`).
- [x] `TH-3.7` Nhịp nhóm và minh chứng · hoàn tất trong tuần (biên bản họp 21/10, 25/10, 01/11; kiểm tra LMS; nhật ký giờ công `thanh.csv`)
  1. Biên bản họp CN 01/11 (thông qua lịch 31/10) trong 24 giờ; các buổi đã họp từ 21/10 mà chưa có biên bản thì viết bù từ ghi chú hoặc ảnh, ghi rõ là viết bù.
  2. Xem trang môn trên LMS: hạn nộp BTL chính thức, cách nộp; ghi vào bảng "Hạn nộp" của README hướng dẫn, kèm ngày xem; chưa đăng thì ghi "chưa đăng". Sớm hơn 28/11 thì báo nhóm ngay để cắt việc theo thứ tự ở README hướng dẫn. Kiểm Google Sheet đăng ký nhóm đủ bốn tên, chụp màn hình.
  3. Nhận từ Quang Anh PDF các email với thầy (`QA-3.6`), lưu vào thư mục Google Drive chung, không commit (repo sẽ public, email có MSSV).
  4. T7 07/11 gửi agenda; CN 08/11 20:00 họp (M2), biên bản ghi M2 đạt hay chưa, thứ gì chưa vào `main`.
  5. Nhắc cả nhóm ghi giờ công tuần này.

## W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng runner, `defaults` v0 và LR có trên `main` từ CN 08/11.

- [ ] `TH-4.1` E1a: xử lý chỗ thiếu thật kiểu nào tốt · hạn T6 13/11
  1. `grid.E1a`, mỗi cấu hình đổi đúng một khoá so với `defaults` v0: cột danh mục thiếu ∈ {constant_missing, most_frequent, bỏ cột thiếu trên 90% (`drop_sparse`)}; giá trá hình ∈ {đổi về NaN, giữ nguyên}; cờ thiếu ∈ {không, có}; tất cả × {logreg, random_forest}. Thêm một cấu hình Random Forest tự xử lý NaN: `numeric_imputer: none` và encoder `ordinal_nan` (nhánh số không imputer, nhánh danh mục giữ NaN).
  2. Thêm vào E1a bốn cấu hình imputer cột số (mean, median, KNN, Iterative) × LR; đây là bước "F1-macro của pipeline với từng imputer" của E1b, cần runner nên dời sang tuần này.
  3. Hình ablation có thanh sai số; nhận xét riêng về cờ thiếu và về imputer danh mục, nhất là ở WheelType: thử ngày 31/10 trên Decision Tree mặc định, `constant_missing` cho ROC-AUC 0,62, `most_frequent` chỉ 0,55, vì xe thiếu WheelType có 70% kick trên train.
  4. 3–5 câu vào bản nháp. Đối chiếu slide 65–68 của `Decision_Tree.pdf`: từ scikit-learn 1.4, Random Forest nhận NaN trực tiếp (kế hoạch §6.2).
  5. Mang lựa chọn thắng tới họp CN 15/11 (`TA-4.5`).
- [ ] `TH-4.2` E5 cho cây, trên `defaults` v0 · hạn T7 14/11
  1. Decision Tree: `max_depth`, `min_samples_leaf`. Random Forest: `n_estimators` [300], `max_depth` ∈ {None, 10, 20}, `min_samples_leaf` ∈ {1, 5} (kế hoạch §5.3), thêm `class_weight` ∈ {None, balanced}.
  2. Lưới lớn thì dò bằng 3 fold hoặc mẫu con theo số đo của `TH-3.5`; ghi `E5-decision_tree.csv`, `E5-random_forest.csv`.
  3. Độ quan trọng đặc trưng của cây và validation curve theo `max_depth` → hình.
- [ ] `TH-4.3` Vẽ lại hình EDA bằng `plotting.py` (đã có trên `main`) · hạn CN 15/11
- [ ] `TH-4.4` Nháp mục 3 và 5.1 · hạn CN 15/11: gạch đầu dòng và số (data dictionary, thiếu dữ liệu và giá trá hình, bảng phát hiện → quyết định; E1a, E1b).
- [ ] `TH-4.5` Họp M3 (CN 15/11): agenda có mục "chốt `defaults` cuối"; trình bày công đoạn của bạn khoảng 10 phút; biên bản ghi M3 đạt hay chưa.

## W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối, `final_eval` (Quang Anh) và `decision.py` (Bảo), đều đã có trên `main` từ ranh giới trước.

- [ ] `TH-5.1` E6 cho `decision_tree`, `random_forest` theo quy trình E6 chung ở README hướng dẫn · hạn T6 20/11: năm bước, cộng permutation importance của Random Forest trên tập test.
- [ ] `TH-5.2` Viết mục 2 (phần cây: nguyên lý, dẫn deck của môn, xếp loại), 3 (Dataset and EDA), 5.1 (thiếu dữ liệu: E1a, E1b) và 6 (phần cây) · hạn CN 22/11, gửi Bảo ghép
- [ ] `TH-5.3` Nơi nộp bài · hạn T6 20/11: thầy đã chia sẻ thư mục Google Drive để nộp chưa (đề §8)? Chưa thì soạn email hỏi, nhờ Quang Anh gửi trong luồng email cũ.
- [ ] `TH-5.4` Đề xuất bảng đóng góp · họp CN 22/11
  1. Trước họp: gom nhật ký giờ công của bốn người, số commit và PR theo người, biên bản; đề xuất bốn số % cộng lại 100% (kế hoạch Phụ lục C).
  2. Nếu có số lệch khỏi 25%, soạn ngay tối 22/11 câu hỏi cho thầy về cách quy đổi (kế hoạch §2.4, câu 15), nhờ Quang Anh gửi.
- [ ] `TH-5.5` Nhịp nhóm: biên bản CN 22/11 ghi M4 đạt hay chưa.

## W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `TH-6.1` Viết mục 10 (Teamwork: bảng phân công, tóm tắt biên bản, link minh chứng; cột % để trống) · hạn T3 24/11, 18:00, gửi Bảo
- [ ] `TH-6.2` Review chéo phần báo cáo Bảo giao · T4 25/11 – T5 26/11
- [ ] `TH-6.3` Chốt bảng đóng góp · T4 25/11, sau buổi học: cả nhóm thống nhất bốn số %, ghi vào biên bản; tối đó điền cột % vào mục 10 và báo Bảo.
- [ ] `TH-6.4` Chốt minh chứng · hạn T6 27/11: `reports/evidence/` đủ biên bản mọi buổi họp, link ảnh hoặc video, nhật ký giờ công, nhật ký AI.
- [ ] `TH-6.5` Nhận zip từ Tuấn Anh tối T6 27/11 và kiểm lại: giải nén được, đủ bốn thư mục, `report.pdf` mở được, báo cáo có bảng đóng góp.
- [ ] `TH-6.6` Nộp · T7 28/11: tải zip lên thư mục Drive của thầy; chụp màn hình xác nhận, gửi nhóm, lưu làm minh chứng.
- [ ] `TH-6.7` CN 29/11 – T2 30/11: trực sự cố; nộp lại nếu Tuấn Anh phải gắn `v1.1`.

## Checklist 10 điểm của bạn

- [ ] 40% · EDA có đủ năm thứ đề kể (descriptive statistics, visualization, missing value detection, outlier detection, distribution analysis), gói trong bảy mục của kế hoạch §6.1.
- [ ] 40% · Dữ liệu thiếu được điền thật và so nhiều cách; cột danh mục được mã hoá (cùng Quang Anh). Đó là hai ràng buộc dataset của đề §4.1.
- [ ] 25% · E1a, E1b có CSV, hình có thanh sai số, có giải thích vì sao; bảng phát hiện → quyết định.
- [ ] 20% · Mục 2 (cây), 3, 5.1, 6 (cây) đúng hạn CN 22/11, mục 10 đúng hạn T3 24/11; bảng phân công và bốn số % cộng lại 100%.
- [ ] 5% · Biên bản mọi buổi họp, ảnh hoặc video, lịch sử PR có review.
- [ ] Nộp đúng hạn, đúng chỗ, có ảnh xác nhận.

## Lỗi hay gặp

- EDA có nhãn chạy trên cả tập test, kể cả chỉ để "xem qua": đó là rò rỉ.
- Điền thiếu trước khi chia dữ liệu, hoặc ngoài Pipeline: imputer học luôn thống kê của phần validation.
- Coi giá MMR bằng 0 hay bằng 1 là một mức giá thật.
- Để `handle_unknown` mặc định ở `OrdinalEncoder`: fold gặp mức lạ là lỗi.
- Để dồn biên bản tới cuối kỳ mới viết: mất chi tiết, và mất giá trị minh chứng.
