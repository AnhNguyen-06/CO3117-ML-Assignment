# Hướng dẫn công việc: Quang Anh

Bạn giữ chuẩn đánh giá của cả nhóm: metric, cross-validation, khoảng tin cậy, kiểm định, phong cách hình, gom kết quả. Mọi con số trong báo cáo đều đi qua code của bạn. Bạn còn làm phần đặc trưng: mã hoá (E2), đặc trưng thống kê (E8), chọn đặc trưng (E9), và chủ trì so sánh cuối trên test (E6). Lịch, mốc, họp, quy trình và giao diện module của cả nhóm nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | mã hoá (E2), đặc trưng thống kê (E8), chọn đặc trưng (E9), so sánh cuối trên test (E6) |
| Mô hình | k-NN, Naive Bayes (GaussianNB) |
| Vai xuyên suốt | chuẩn đánh giá: metric, CV, bootstrap CI, McNemar, phong cách hình, gom kết quả; gửi email cho thầy trong luồng đã mở thay nhóm 9 |
| File | `modules/evaluation.py`, `modules/feature_io.py`, `modules/plotting.py`, `modules/encoding.py`, `modules/feature_engineering.py`, `modules/feature_selection.py`, `modules/models_knn_nb.py`, `tests/` |
| Mục báo cáo | 2 (phần k-NN, NB), 4.4, 5.2, 5.4, 6 (phần k-NN, NB), 7 (phần E6) |
| Review chéo | bạn duyệt PR của Tuấn Anh; Tuấn Anh duyệt PR của bạn |
| Tiêu chí chấm gánh chính | chất lượng phân tích (25%), hoàn thành pipeline (40%: trích và chọn đặc trưng, đánh giá) |
| Giờ công ước tính | khoảng 45 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Mã việc `QA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `infra/QA-1.1-evaluation`.

## W1 · T2 19/10 – CN 25/10 · Khởi động lại, hạ tầng

Mốc: M0 · T4 21/10; M1 · CN 25/10.

- [ ] `QA-1.1` `evaluation.py` · `cv_evaluate` merge hạn **T6 23/10**, vì runner của Tuấn Anh (`TA-1.6`, hạn CN 25/10) gọi nó; phần còn lại hạn CN 25/10
  1. Bộ metric (kế hoạch §5.4 bước 4): F1-macro là metric chính; thêm accuracy, precision, recall, F1 của lớp kick, ROC-AUC và average precision. AUC và AP tính trên điểm liên tục: `predict_proba[:, 1]` hoặc `decision_function`. LinearSVC không có xác suất, và ngưỡng mặc định của `decision_function` là 0, không phải 0,5.
  2. `cv_evaluate(pipe, X, y, cv_cfg, fit_params=None)`: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cùng `cross_validate` với nhiều scorer; trả mean, std của từng metric và thời gian fit. `fit_params` để MLP truyền `sample_weight` (`BA-1.3`); đưa vào `cross_validate` qua tham số `params`, vì tham số `fit_params` cũ của `cross_validate` đã bị gỡ ở các bản scikit-learn gần đây.
  3. `test_scores(y, y_pred, y_score)`: đủ bộ metric trên một tập.
  4. `bootstrap_ci(...)`: lấy mẫu lại có hoàn lại trên tập test, B = 1000, khoảng phân vị 2,5–97,5% (note §9.5).
  5. `mcnemar(y, pred_a, pred_b)`: bảng 2×2 đúng/sai của hai mô hình; kiểm định nhị thức chính xác trên các cặp bất đồng (`scipy.stats.binomtest`).
  6. Mức sàn `DummyClassifier` luôn có mặt khi so sánh.
- [ ] `QA-1.2` `plotting.py` · hạn T6 23/10, vì hình EDA của Thành (`TH-1.4`) dùng style chung
  1. `apply_style()`: cỡ hình, font, bảng màu cố định theo họ mô hình, dùng chung cho mọi hình của báo cáo.
  2. `plot_ablation(df, batch, metric)`: cột giá trị trung bình kèm thanh sai số là độ lệch chuẩn, đọc từ CSV.
  3. `save_fig(fig, name)` → `reports/figures/<name>.png`.
- [ ] `QA-1.3` `encoding.py` · merge hạn CN 25/10, vì Tuấn Anh cần encoder mặc định cho pipeline nền
  1. `make_encoder(name, **params)` với bốn lựa chọn:
     - `onehot_min_frequency`: `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=…)`, mặc định của pipeline nền;
     - `ordinal`: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`, dùng ở E2. Mức chưa gặp thành −1 chứ không thành NaN, vì Logistic Regression không nhận NaN, mà fold CV nào cũng sẽ gặp vài mức Model chưa thấy;
     - `target`: `TargetEncoder` của scikit-learn, tự cross-fit trong `fit_transform` nên không rò nhãn;
     - `ordinal_nan`: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)`, chỉ cho cấu hình Random Forest tự xử lý NaN của E1a.
  2. Danh sách cột ít mức và nhiều mức lấy từ `kick.yaml`.
  3. Lựa chọn `ordinal_hgb` của lịch cũ bỏ, cùng HistGradientBoosting (quyết định 18/10).
- [ ] `QA-1.4` `models_knn_nb.py` bản mặc định · merge hạn CN 25/10, chạy thử qua runner trước T7 31/10: đăng ký `knn` (`KNeighborsClassifier`, `n_jobs=-1`) và `gaussian_nb` (`dense = True`) theo quy ước `MODELS`. k-NN phải chạy được trước W3, vì E3 của Tuấn Anh dùng nó.
- [ ] `QA-1.5` Hồ sơ email · hạn T4 21/10
  1. Xuất ra PDF mọi email đã trao đổi với thầy từ 18/09, gửi Thành (`TH-1.2`).
  2. Gửi nhóm bản email hỏi TabNet đúng như đã gửi, để thay bản nháp ở kế hoạch Phụ lục A.2.
- [ ] `QA-1.6` Chốt giao diện `evaluation.py` và các cột của CSV kết quả cùng Tuấn Anh · họp T4 21/10 (`TA-1.3`)

## W2 · T2 26/10 – CN 01/11 · Pipeline nền, E0, EDA xong

Mốc: M2 · CN 01/11.

- [ ] `QA-2.1` `feature_io.py` · hạn CN 01/11
  1. `save_dense`: `np.save` dạng float32; tên `features/kick__<cấu_hình>__<split>.npy`, nhãn ở `…_y.npy` (kế hoạch §5.5).
  2. `save_csr_h5`: `h5py` ghi bốn mảng `data`, `indices`, `indptr`, `shape` của ma trận CSR vào một file `.h5`. Thầy trả lời đây là cách chuẩn để lưu ma trận thưa (câu hỏi về TF-IDF, kế hoạch §2.1 câu 7); ma trận one-hot thưa lưu y như vậy.
  3. Hàm đọc tương ứng; `write_manifest` ghi cấu hình sinh ra file, shape, sha256, ngày tạo.
- [ ] `QA-2.2` Smoke test · hạn CN 01/11
  1. `tests/test_evaluation.py`: metric đúng trên một ví dụ nhỏ tính tay được; khoảng tin cậy chứa giá trị điểm; McNemar đúng trên một bảng 2×2 tự dựng.
  2. `tests/test_feature_io.py`: ghi rồi đọc lại khớp; sha256 khớp manifest.
  3. `tests/test_runner.py`: một lưới hai cấu hình trên vài nghìn dòng chạy hết qua runner và ghi đúng định dạng CSV.
  4. `pytest -q` chạy được trên Colab, từ gốc repo.
- [ ] `QA-2.3` Chạy k-NN và GaussianNB qua runner với pipeline nền · hạn T7 31/10 (pipeline nền merge T5 29/10)
- [ ] `QA-2.4` Chuẩn bị lưới E2 trong `kick.yaml` · hạn CN 01/11
- [ ] `QA-2.5` `FeatureBuilder` trong `feature_engineering.py` · bắt đầu tuần này, merge hạn **T3 03/11**
  1. Tỉ số và hiệu giá: VehBCost / MMRAcquisitionAuctionAveragePrice; VehBCost − MMRAcquisitionRetailAveragePrice; MMR hiện tại trừ MMR lúc mua; WarrantyCost / VehBCost. Giá 0 đã thành NaN ở bước làm sạch nên không có phép chia cho 0.
  2. Thống kê theo nhóm: trung bình và độ lệch chuẩn của VehBCost, VehOdo theo Model, cùng z-score của từng xe trong nhóm Model của nó. Model có dưới 30 xe trong phần train thì dùng Make, rồi tới toàn cục.
  3. Mức sử dụng: VehOdo / max(VehicleAge, 1).
  4. Thống kê nhóm học trong `fit`, chỉ trên phần train của fold (kế hoạch §5.4 bước 2).
  5. `transform` trả DataFrame gồm mọi cột cũ cộng các cột số mới, để nhánh số của ColumnTransformer (chọn cột theo kiểu dữ liệu) nhận chúng. Tuấn Anh nối vào runner ở `TA-3.1`; thử cùng nhau T3 03/11.
- [ ] `QA-2.6` Tự học · hạn CN 01/11: Müller *Categorical Variables* (PDF 226–233) và *Utilizing Expert Knowledge* (256–263); User Guide của scikit-learn, mục TargetEncoder (phần cross fitting); k-NN (môn không có chương riêng): Müller 49–58, Murphy §16.1 (577–580).

## W3 · T2 02/11 – CN 08/11 · Ablation, chốt cấu hình nền mới

Mốc: chốt cấu hình nền mới · CN 08/11.

- [ ] `QA-3.1` E2: mã hoá nào hợp cột nhiều mức · hạn T5 05/11
  1. `grid.E2`: với các cột nhiều mức, `onehot_min_frequency` (vài ngưỡng) · `ordinal` · `target`, × {logreg, random_forest}. Cả hai mô hình đi qua cùng pipeline nền, chỉ encoder thay đổi.
  2. Ghi số cột sau mã hoá và thời gian fit; hình ablation; 3–5 câu vào bản nháp.
- [ ] `QA-3.2` E8: đặc trưng thống kê có giúp không · hạn CN 08/11
  1. `grid.E8`: bốn cấu hình (không thêm · chỉ tỉ số · chỉ thống kê nhóm · cả hai) × {logreg, random_forest}.
  2. Kiểm rò rỉ: thống kê nhóm phải tính lại trong từng fold.
  3. Hình; 3–5 câu. Đối chiếu kết quả với giả thuyết về tỉ số giá ở kế hoạch §6.4; lời giải thích tự viết, dựa trên số đo và cách từng mô hình dùng đặc trưng.
- [ ] `QA-3.3` Họp CN 08/11: mang lựa chọn thắng của E2 và E8 (`TA-3.4`).

## W4 · T2 09/11 – CN 15/11 · Dò siêu tham số, chọn đặc trưng, xong TabNet

Mốc: M3 · CN 15/11.

- [ ] `QA-4.1` E9: chọn đặc trưng · `make_selector` merge hạn T3 10/11, đợt chạy hạn T6 13/11. Chạy song song E5; chỉ vào cấu hình cuối nếu thắng rõ trên CV.
  1. `make_selector(spec)` trong `feature_selection.py`: `SelectKBest(mutual_info_classif, k)` với k ∈ {20, 50, 100}; `SelectFromModel` với LR phạt L1 (`solver="saga"`); `SelectFromModel` với Random Forest, ngưỡng là trung vị độ quan trọng.
  2. Với `mutual_info_classif`: runner xuất ma trận đặc dạng DataFrame khi cấu hình chọn `mutual_info` (`TA-4.2`, thử cùng nhau T3 10/11); bạn truyền `discrete_features` là mặt nạ các cột có tên bắt đầu bằng `cat__`, dựng trong `fit` của một transformer nhỏ. Trên ma trận thưa, hàm này coi mọi cột là rời rạc, kể cả cột số đã chuẩn hoá (kế hoạch §5.3).
  3. × {logreg, random_forest}. Báo số cột giữ lại, F1-macro, thời gian fit; bảng các cột sống sót ở cả ba cách; so với PCA của E4.
- [ ] `QA-4.2` E5 cho k-NN và Naive Bayes · hạn T6 13/11: k-NN dò `n_neighbors` (vd. 5, 15, 31, 51) và `weights`, chạy trên mẫu con hoặc 3 fold nếu chậm và ghi rõ điều đó; vẽ validation curve theo k (kế hoạch §5.4 bước 6). GaussianNB dò `var_smoothing`. Báo cấu hình tốt nhất.
- [ ] `QA-4.3` Chuẩn bị E6 · hạn CN 15/11: gom cấu hình tốt nhất theo CV của từng mô hình từ `E5.csv`; lập danh sách mô hình vào E6, gồm cả Dummy và MLP; chia phần mô hình cây cho Thành (`TH-5.1`).
- [ ] `QA-4.4` Nháp mục 4.4, 5.2 và 5.4 · hạn CN 15/11: gạch đầu dòng và số (quy trình đánh giá; E2, E8, E9).
- [ ] `QA-4.5` Họp M3 (CN 15/11): trình bày công đoạn của bạn khoảng 10 phút.
- [ ] `QA-4.6` Tự học · hạn CN 15/11: Müller *Automatic Feature Selection* (PDF 250–255); Murphy §11.4 (415–428); NB so với LR: `discriminative-models.pdf` tr. 3–4 và 21–22, Murphy §9.4 (366–368).

## W5 · T2 16/11 – CN 22/11 · Đánh giá cuối trên test, đóng băng code

Mốc: M4 · CN 22/11.

- [ ] `QA-5.1` E6 phần lõi · hạn T4 18/11
  1. Mỗi mô hình lấy cấu hình tốt nhất theo CV, fit lại trên toàn bộ phần train với cùng `fit_params` như lúc CV (MLP cần `sample_weight`), rồi đánh giá đúng một lần trên test với đủ bộ metric. Riêng SVC kernel RBF fit trên mẫu con có phân tầng như lúc dò (không quá 20 000 dòng), ghi rõ trong bảng.
  2. CI bootstrap 95% (B = 1000) cho F1-macro và ROC-AUC.
  3. Gửi Bảo dự đoán trên test của mô hình truyền thống tốt nhất, cho McNemar với TabNet.
- [ ] `QA-5.2` E6 đủ · hạn CN 22/11, PR trước 17:00
  1. McNemar giữa hai mô hình dẫn đầu, xếp theo điểm CV chứ không theo test; so dự đoán ở ngưỡng E10 của từng mô hình (`reports/results/E10_thresholds.csv`, Bảo gửi T3 17/11).
  2. Confusion matrix, learning curve (note §12.4), permutation importance, hệ số LR.
  3. Bảng so sánh cuối gồm mọi mô hình, Dummy, MLP, và TabNet (Bảo gửi T5 19/11); F1-macro có hai cột: ngưỡng mặc định và ngưỡng E10. Ghi bảng này ra `reports/results/E6_final.csv`: báo cáo lấy số từ đây, và ô đối chiếu cuối notebook so với nó (`TA-5.3`).
  4. Chi phí: thời gian fit, thời gian dự đoán, số chiều đặc trưng (kế hoạch §5.4 bước 9).
  5. PR kèm các ô notebook của E6, merge trước 17:00 CN 22/11 để Tuấn Anh kịp gắn tag `v0.9` và diễn tập (`TA-5.4`).
- [ ] `QA-5.3` Viết mục 2 (phần k-NN, NB: nguyên lý, dẫn deck của môn, xếp loại sinh/phân biệt, tham số/phi tham số), 4.4 (quy trình đánh giá), 5.2 (mã hoá, E2), 5.4 (đặc trưng thống kê và chọn đặc trưng, E8, E9) và 6 (phần k-NN, NB) · hạn T6 20/11, gửi Bảo ghép

## W6 · T2 23/11 – CN 29/11 · Chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: M5 · T3 24/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `QA-6.1` Viết mục 7 (phần E6) · hạn T2 23/11, gửi Bảo
- [ ] `QA-6.2` Review chéo phần báo cáo Bảo giao · T3 24/11 – T4 25/11; sau buổi học T4 25/11, cùng cả nhóm chốt % đóng góp.
- [ ] `QA-6.3` Soát số liệu · T5 26/11 – T6 27/11: mọi số trong báo cáo khớp CSV và output của Run all (cùng Tuấn Anh, `TA-6.3`); chú thích hình ghi rõ số mẫu và metric.
- [ ] `QA-6.4` Nếu nhóm cần hỏi thầy (nơi nộp, cách quy đổi % đóng góp), gửi email trong luồng cũ ngay trong ngày Thành soạn xong.

## Checklist 10 điểm của bạn

- [ ] 40% · Mã hoá chọn được (one-hot, ordinal, target); đặc trưng thống kê đúng chữ "mean, std" của đề; chọn đặc trưng nằm trong pipeline.
- [ ] 25% · E2, E8, E9 có CSV, hình có thanh sai số, 3–5 câu giải thích; E6 có CI bootstrap và McNemar; mọi hình vẽ từ CSV.
- [ ] 20% · Mục 2 (k-NN, NB), 4.4, 5.2, 5.4, 6 (k-NN, NB) đúng hạn T6 20/11; mục 7 (E6) đúng hạn T2 23/11.
- [ ] 10% · `feature_io.py` ghi đúng `.npy` float32 và `.h5` dạng CSR, có manifest.
- [ ] Mọi số trong báo cáo khớp CSV và Run all.

## Lỗi hay gặp

- Chọn mô hình, ngưỡng hay cột dựa vào test. Tập test chỉ mở một lần, ở E6.
- TargetEncoder hay thống kê nhóm fit ngoài Pipeline: rò nhãn, điểm CV đẹp giả.
- `mutual_info_classif` trên ma trận thưa: coi cả cột số đã chuẩn hoá là rời rạc.
- Bootstrap trên train, hoặc trên điểm CV, thay vì trên dự đoán ở tập test.
- Tính AUC của LinearSVC từ `predict` (nhãn 0/1) thay vì từ `decision_function`.
- McNemar giữa hai mô hình được chọn theo điểm test.
