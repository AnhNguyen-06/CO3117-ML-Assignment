# Hướng dẫn công việc: Quang Anh

Bạn giữ chuẩn đánh giá trên tập test của cả nhóm: metric, khoảng tin cậy, kiểm định, phong cách hình, và bảng tổng hợp cuối mà báo cáo lấy số. Bạn còn làm phần đặc trưng: mã hoá (E2), đặc trưng thống kê (E8), chọn đặc trưng (E9). Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | mã hoá (E2), đặc trưng thống kê (E8), chọn đặc trưng (E9), tổng hợp so sánh cuối trên test (E6) |
| Mô hình | k-NN, Naive Bayes (GaussianNB); thêm Dummy làm mức sàn ở E6 |
| Vai xuyên suốt | chuẩn đánh giá trên test: `test_scores`, bootstrap CI, McNemar, `final_eval` mà cả nhóm dùng, phong cách hình, bảng tổng hợp E6, ô đối chiếu số cuối của notebook; gửi email cho thầy trong luồng đã mở thay nhóm 9 |
| File | `modules/evaluation.py`, `modules/plotting.py`, `modules/encoding.py`, `modules/feature_engineering.py`, `modules/feature_selection.py`, `modules/models_knn_nb.py`, `tests/test_evaluation.py`, `tests/test_features.py` |
| Mục báo cáo | 2 (phần k-NN, NB), 4.4, 5.2, 5.4, 6 (phần k-NN, NB), 7 (phần E6) |
| Review chéo | bạn duyệt PR của Tuấn Anh; Tuấn Anh duyệt PR của bạn |
| Tiêu chí chấm gánh chính | chất lượng phân tích (25%), hoàn thành pipeline (40%: trích và chọn đặc trưng, đánh giá) |
| Giờ công ước tính | khoảng 43 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Mã việc `QA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `infra/QA-3.1-evaluation`.

Lịch 31/10 chuyển hai việc của bạn đi để không ai phải chờ giữa tuần: `cv_evaluate` vào runner của Tuấn Anh, `feature_io.py` sang Tuấn Anh. Đổi lại bạn nhận ô đối chiếu số cuối của notebook, và E6 thành bảng tổng hợp: mỗi người tự đưa mô hình của mình lên test bằng `final_eval` của bạn, còn bạn viết `aggregate_e6` gom tất cả.

## W1–W2 (lịch 18/10): đã làm và chuyển mã

Ngày 31/10 chưa có nhánh nào của bạn trên GitHub. Code đã viết trên máy thì đẩy lên trong tuần W3 theo mã mới.

| Mã cũ | Việc | Chuyển sang |
|---|---|---|
| `QA-1.1` | `evaluation.py` | phần CV sang `TA-3.2`; phần test → `QA-3.1` |
| `QA-1.2` | `plotting.py` | `QA-3.2` |
| `QA-1.3` | `encoding.py` | `QA-3.3` |
| `QA-1.4` | `models_knn_nb.py` | `QA-3.4` |
| `QA-1.5` | hồ sơ email | `QA-3.6` |
| `QA-1.6` | chốt giao diện | chốt lại trong README ngày 31/10; thông qua ở họp CN 01/11 |
| `QA-2.1` | `feature_io.py` | sang Tuấn Anh, `TA-4.4` |
| `QA-2.2` | smoke test | test của ai người đó viết |
| `QA-2.3` | chạy k-NN, NB qua runner | bỏ; runner tự gom `MODELS` |
| `QA-2.4` | chuẩn bị lưới E2 | `QA-4.1` |
| `QA-2.5` | `FeatureBuilder` | `QA-3.5` |
| `QA-2.6` | tự học | `QA-3.7` |

## W3 · T2 02/11 – CN 08/11 · Dựng: mỗi người tự kiểm module của mình

Mốc: M2 · CN 08/11. Tuần này bạn chỉ cần `data_download.py` (đã có trên `main`), scikit-learn và code của chính bạn. Mọi module dưới đây phải merge trước họp CN 08/11, vì ba người kia dùng chúng từ W4; mở PR muộn nhất T6 06/11 để Tuấn Anh kịp duyệt.

- [ ] `QA-3.1` `evaluation.py`, phần trên tập test
  1. `test_scores(y, y_pred, y_score)`: đủ bảy metric như runner (F1-macro, accuracy, precision, recall, F1 của lớp kick, ROC-AUC, average precision). AUC và AP tính trên điểm liên tục, không tính từ nhãn 0/1.
  2. `bootstrap_ci(...)`: lấy mẫu lại có hoàn lại trên tập test, B = 1000, khoảng phân vị 2,5–97,5% (note §9.5), cho F1-macro và ROC-AUC.
  3. `mcnemar(y, pred_a, pred_b)`: bảng 2×2 đúng/sai của hai mô hình; kiểm định nhị thức chính xác trên các cặp bất đồng (`scipy.stats.binomtest`).
  4. `final_eval(name, pipe, X_tr, y_tr, X_te, y_te, threshold, fit_params=None)`: fit trên toàn bộ phần train với `fit_params`, lấy điểm trên test đúng thang của mô hình (`predict_proba[:, 1]` hay `decision_function`), dự đoán ở ngưỡng mặc định (0,5 cho xác suất, 0 cho `decision_function`) và ở `threshold`; ghi `reports/results/E6/<name>.csv` (metric ở hai ngưỡng, CI, thời gian fit và dự đoán, số chiều đặc trưng) và `reports/results/preds/<name>.csv` (chỉ số dòng test, điểm, hai cột dự đoán). Ba người kia gọi hàm này ở W5 cho mô hình của họ, theo quy trình E6 chung ở README hướng dẫn.
  5. `tests/test_evaluation.py`: metric đúng trên một ví dụ nhỏ tính tay được; khoảng tin cậy chứa giá trị điểm; McNemar đúng trên một bảng 2×2 tự dựng; `final_eval` trên dữ liệu giả ghi đúng hai file.
- [ ] `QA-3.2` `plotting.py`
  1. `apply_style()`: cỡ hình, font, bảng màu cố định theo họ mô hình, dùng chung cho mọi hình của báo cáo.
  2. `plot_ablation(df, batch, metric)`: cột giá trị trung bình kèm thanh sai số là độ lệch chuẩn, đọc từ CSV theo định dạng ở README hướng dẫn.
  3. `save_fig(fig, name)` → `reports/figures/<name>.png`.
- [ ] `QA-3.3` `encoding.py`: `make_encoder(name, **params)` với bốn lựa chọn
  1. `onehot_min_frequency`: `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=…)`; ở `min_frequency=10` nó phải cho đúng kết quả như mặc định của runner, vì `defaults` v0 dùng nó.
  2. `ordinal`: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`, dùng ở E2. Mức chưa gặp thành −1 chứ không thành NaN, vì Logistic Regression không nhận NaN, mà fold CV nào cũng sẽ gặp vài mức Model chưa thấy.
  3. `target`: `TargetEncoder` của scikit-learn, tự cross-fit trong `fit_transform` nên không rò nhãn.
  4. `ordinal_nan`: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)`, chỉ cho cấu hình Random Forest tự xử lý NaN của E1a.
  5. Cột trong parquet là category có `ordered=True`; thử cả bốn lựa chọn trên vài nghìn dòng thật.
- [ ] `QA-3.4` `models_knn_nb.py`: `knn` (`KNeighborsClassifier`, `n_jobs=-1`) và `gaussian_nb` (`dense = True`) theo quy ước `MODELS`. E3 của Tuấn Anh dùng k-NN từ W4.
- [ ] `QA-3.5` `FeatureBuilder` trong `feature_engineering.py`
  1. Tỉ số và hiệu giá: VehBCost / MMRAcquisitionAuctionAveragePrice; VehBCost − MMRAcquisitionRetailAveragePrice; MMR hiện tại trừ MMR lúc mua; WarrantyCost / VehBCost. Giá trá hình đã thành NaN ở bước làm sạch; trên nhánh của bạn `clean` có thể chưa có, nên tự chặn chia cho số ≤ 1.
  2. Thống kê theo nhóm: trung bình và độ lệch chuẩn của VehBCost, VehOdo theo Model, cùng z-score của từng xe trong nhóm Model của nó. Model có dưới 30 xe trong phần train thì dùng Make, rồi tới toàn cục.
  3. Mức sử dụng: VehOdo / max(VehicleAge, 1).
  4. Thống kê nhóm học trong `fit`, chỉ trên phần train của fold (kế hoạch §5.4 bước 2).
  5. `transform` trả DataFrame gồm mọi cột cũ cộng các cột số mới, để nhánh số của ColumnTransformer (chọn cột theo kiểu dữ liệu) nhận chúng. Runner đã có khe cho nó (`TA-3.2`), nên không cần thử cùng ai.
  6. `tests/test_features.py`: fit trên một nửa dữ liệu giả rồi transform nửa kia, thống kê nhóm không đổi theo nửa kia (không rò rỉ); nhóm nhỏ rơi về Make.
- [ ] `QA-3.6` Hồ sơ email · hạn T4 04/11: xuất ra PDF mọi email đã trao đổi với thầy từ 18/09, gửi Thành; gửi nhóm bản email hỏi TabNet đúng như đã gửi, để thay bản nháp ở kế hoạch Phụ lục A.2.
- [ ] `QA-3.7` Tự học · hạn CN 08/11: Müller *Categorical Variables* (PDF 226–233) và *Utilizing Expert Knowledge* (256–263); User Guide của scikit-learn, mục TargetEncoder (phần cross fitting); k-NN (môn không có chương riêng): Müller 49–58, Murphy §16.1 (577–580).
- [ ] `QA-3.8` Duyệt PR của Tuấn Anh trong 48 giờ; ghi giờ công tuần này.

## W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng runner, `defaults` v0, LR và Random Forest có trên `main` từ CN 08/11, cùng code của chính bạn.

- [ ] `QA-4.1` E2: mã hoá nào hợp cột nhiều mức · hạn T4 11/11
  1. `grid.E2`: với các cột nhiều mức, `onehot_min_frequency` (vài ngưỡng) · `ordinal` · `target`, × {logreg, random_forest}. Cả hai mô hình đi qua cùng pipeline v0, chỉ encoder thay đổi.
  2. Ghi số cột sau mã hoá và thời gian fit; hình ablation; 3–5 câu vào bản nháp.
- [ ] `QA-4.2` E8: đặc trưng thống kê có giúp không · hạn T6 13/11
  1. `grid.E8`: bốn cấu hình (không thêm · chỉ tỉ số · chỉ thống kê nhóm · cả hai) × {logreg, random_forest}.
  2. Kiểm rò rỉ: thống kê nhóm phải tính lại trong từng fold.
  3. Hình; 3–5 câu. Đối chiếu kết quả với giả thuyết về tỉ số giá ở kế hoạch §6.4; lời giải thích tự viết, dựa trên số đo và cách từng mô hình dùng đặc trưng.
- [ ] `QA-4.3` E9: chọn đặc trưng · PR `feature_selection.py` muộn nhất T6 13/11, merge trước họp CN 15/11; đợt chạy hạn T7 14/11 trên nhánh của bạn
  1. `make_selector(spec)`: `SelectKBest(mutual_info_classif, k)` với k ∈ {20, 50, 100}; `SelectFromModel` với LR phạt L1 (`solver="saga"`); `SelectFromModel` với Random Forest, ngưỡng là trung vị độ quan trọng.
  2. Với `mutual_info_classif`: runner đã xuất DataFrame có tên cột khi cấu hình chọn `mutual_info` (`TA-3.2` bước 7); bạn truyền `discrete_features = pipeline_slots.discrete_mask(X.columns)` (cột `cat__` và `cat_high__`), dựng trong `fit` của một transformer nhỏ. Trên ma trận thưa, hàm này coi mọi cột là rời rạc, kể cả cột số đã chuẩn hoá (kế hoạch §5.3).
  3. × {logreg, random_forest}. Báo số cột giữ lại, F1-macro, thời gian fit; bảng các cột sống sót ở cả ba cách; so với PCA của E4. E9 chỉ vào `defaults` cuối nếu thắng rõ trên CV.
- [ ] `QA-4.4` E5 cho k-NN và Naive Bayes, trên `defaults` v0 · hạn T7 14/11: k-NN dò `n_neighbors` (vd. 5, 15, 31, 51) và `weights`, chạy trên mẫu con hoặc 3 fold nếu chậm và ghi rõ điều đó; vẽ validation curve theo k (kế hoạch §5.4 bước 6). GaussianNB dò `var_smoothing`. Ghi `E5-knn.csv`, `E5-gaussian_nb.csv`.
- [ ] `QA-4.5` Nháp mục 4.4, 5.2 và 5.4 · hạn CN 15/11: gạch đầu dòng và số (quy trình đánh giá; E2, E8, E9).
- [ ] `QA-4.6` Họp M3 (CN 15/11): mang lựa chọn thắng của E2, E8, E9 (`TA-4.5`); trình bày công đoạn của bạn khoảng 10 phút.
- [ ] `QA-4.7` Tự học · hạn CN 15/11: Müller *Automatic Feature Selection* (PDF 250–255); Murphy §11.4 (415–428); NB so với LR: `discriminative-models.pdf` tr. 3–4 và 21–22, Murphy §9.4 (366–368).

## W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối và `decision.py` (Bảo), đã có trên `main` từ ranh giới trước.

- [ ] `QA-5.1` E6 cho `knn`, `gaussian_nb` và `dummy` theo quy trình E6 chung ở README hướng dẫn · hạn T5 19/11. Dummy (`most_frequent` và `stratified`) không có E5 hay ngưỡng: gọi thẳng `final_eval` với ngưỡng mặc định.
- [ ] `QA-5.2` `aggregate_e6()` và `compare_with_final()` · PR muộn nhất T6 20/11, merge trước họp CN 22/11
  1. `aggregate_e6()` đọc mọi file trong `reports/results/E6/` và `preds/`, ghi `reports/results/E6_final.csv`: mỗi mô hình một dòng, F1-macro hai cột (ngưỡng mặc định và ngưỡng E10), các metric khác, CI, chi phí (thời gian fit, thời gian dự đoán, số chiều đặc trưng).
  2. McNemar giữa hai mô hình truyền thống dẫn đầu, xếp theo điểm CV ở `E5final-*.csv` chứ không theo test, so dự đoán ở ngưỡng E10; và McNemar giữa `tabnet` với mô hình truyền thống dẫn đầu. Mô hình nào chưa có file thì bỏ qua và in tên nó ra.
  3. Confusion matrix của các mô hình dẫn đầu → hình.
  4. `compare_with_final(df_rerun)`: in số vừa chạy lại cạnh `E6_final.csv`, từng mô hình, từng metric; mô hình scikit-learn phải khớp, TabNet được lệch trong mức Bảo ghi ở file của nó; lệch quá mức thì in cảnh báo rõ ràng. Việc này trước thuộc Tuấn Anh (`TA-5.3` cũ).
  5. Thử cả hai hàm trên file của chính bạn (k-NN, NB, Dummy); hàm phải chạy đúng với bất kỳ tập mô hình nào có trong thư mục.
- [ ] `QA-5.3` Viết mục 2 (phần k-NN, NB: nguyên lý, dẫn deck của môn, xếp loại sinh/phân biệt, tham số/phi tham số), 4.4 (quy trình đánh giá), 5.2 (mã hoá, E2), 5.4 (đặc trưng thống kê và chọn đặc trưng, E8, E9) và 6 (phần k-NN, NB) · hạn CN 22/11, gửi Bảo ghép
- [ ] `QA-5.4` Họp M4 (CN 22/11): trình bày khoảng 10 phút.

## W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `QA-6.1` Tổng hợp E6 · T2 23/11, merge trước 18:00: chạy `aggregate_e6()` trên `main` (đã có file của cả bốn người từ CN 22/11), commit `E6_final.csv` và hình, báo nhóm. Tuấn Anh chờ PR này để gắn tag `v0.9`.
- [ ] `QA-6.2` Viết mục 7 (phần E6) · hạn T3 24/11, 18:00, gửi Bảo
- [ ] `QA-6.3` Review chéo phần báo cáo Bảo giao · T4 25/11 – T5 26/11; sau buổi học T4 25/11, cùng cả nhóm chốt % đóng góp.
- [ ] `QA-6.4` Soát số liệu · T5 26/11 – T6 27/11: mọi số trong báo cáo khớp CSV và output của Run all (cùng Tuấn Anh, `TA-6.4`); chú thích hình ghi rõ số mẫu và metric.
- [ ] `QA-6.5` Nếu nhóm cần hỏi thầy (nơi nộp, cách quy đổi % đóng góp), gửi email trong luồng cũ ngay trong ngày Thành soạn xong.

## Checklist 10 điểm của bạn

- [ ] 40% · Mã hoá chọn được (one-hot, ordinal, target); đặc trưng thống kê đúng chữ "mean, std" của đề; chọn đặc trưng nằm trong pipeline.
- [ ] 25% · E2, E8, E9 có CSV, hình có thanh sai số, 3–5 câu giải thích; E6 có CI bootstrap và McNemar; mọi hình vẽ từ CSV.
- [ ] 20% · Mục 2 (k-NN, NB), 4.4, 5.2, 5.4, 6 (k-NN, NB) đúng hạn CN 22/11; mục 7 (E6) đúng hạn T3 24/11.
- [ ] Mọi số trong báo cáo khớp `E6_final.csv` và Run all.

## Lỗi hay gặp

- Chọn mô hình, ngưỡng hay cột dựa vào test. Mỗi mô hình chỉ đánh giá trên test một lần, ở W5.
- TargetEncoder hay thống kê nhóm fit ngoài Pipeline: rò nhãn, điểm CV đẹp giả.
- `mutual_info_classif` trên ma trận thưa: coi cả cột số đã chuẩn hoá là rời rạc.
- Bootstrap trên train, hoặc trên điểm CV, thay vì trên dự đoán ở tập test.
- Tính AUC của LinearSVC từ `predict` (nhãn 0/1) thay vì từ `decision_function`.
- McNemar giữa hai mô hình được chọn theo điểm test.
