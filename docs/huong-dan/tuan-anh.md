# Hướng dẫn công việc: Tuấn Anh

Bạn giữ repo và khả năng tái lập của cả bài. Ai clone repo về, mở notebook trên Colab mới rồi bấm Run all cũng phải ra đúng những số trong báo cáo. Bạn dựng runner có đủ khe để ba người kia cắm công đoạn của họ vào mà không phải chờ bạn sửa runner, làm hai đợt thí nghiệm co giãn (E3) và PCA (E4), và lưu file đặc trưng. Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | runner và cross-validation, pipeline nền, co giãn, PCA: E0, E3, E4; lưu file đặc trưng |
| Mô hình | Logistic Regression, SVM (LinearSVC; SVC kernel RBF trên mẫu con) |
| Vai xuyên suốt | repo và tái lập: GitHub, ô khởi động, `requirements.txt`, notebook nộp, README, diễn tập Run all, đóng zip; chủ điểm cộng GitHub |
| File | `modules/config.py`, `modules/data_download.py`, `modules/experiment_runner.py`, `modules/scaling_reduction.py`, `modules/models_linear.py`, `modules/feature_io.py`, `notebooks/kick_pipeline.ipynb`, `configs/`, `pytest.ini`, `README.md`, `tests/test_runner.py`, `tests/test_feature_io.py` |
| Mục báo cáo | 2 (phần LR, SVM), 4.1–4.3, 5.3, 6 (phần LR, SVM), 9 |
| Review chéo | bạn duyệt PR của Quang Anh và mọi PR đụng notebook; Quang Anh duyệt PR của bạn |
| Tiêu chí chấm gánh chính | hoàn thành pipeline (40%), đủ sản phẩm (10%), repo GitHub (+5%) |
| Giờ công ước tính | khoảng 50 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Mã việc `TA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `infra/TA-3.2-runner`.

Lịch 31/10 bỏ ba chỗ cả nhóm phải chờ bạn giữa tuần. Còn lại hai ranh giới: runner đủ khe và `defaults` v0 vào `main` trước họp CN 08/11; `defaults` cuối merge ngay trong tối họp CN 15/11. Runner có mặc định cho mọi khe, nên ba người kia không phải chờ module của nhau, và cũng không chờ bạn sửa runner khi module của họ vào.

## W1–W2 (lịch 18/10): đã làm và chuyển mã

| Mã cũ | Việc | Tình trạng 31/10 |
|---|---|---|
| `TA-1.1` | tải dữ liệu, tách test | đã merge (PR #3); tick khi chạy được trên Colab runtime mới |
| `TA-1.2` | `config.py`, `kick.yaml`, `pytest.ini` | → `TA-3.1` |
| `TA-1.3` | họp khởi động lại, chốt giao diện | giao diện chốt lại trong README ngày 31/10; thông qua ở họp CN 01/11 |
| `TA-1.4`, `TA-2.1` | `models_linear.py`, `scaling_reduction.py` | → `TA-3.3` |
| `TA-1.5`, `TA-2.4` | notebook khung, Run all bản dev | → `TA-3.5` |
| `TA-1.6`, `TA-2.2` | khung runner, pipeline nền | gộp thành runner đủ khe, `TA-3.2` |
| `TA-2.3` | E0 | → `TA-3.4` |
| `TA-2.5` | tự học SVM và co giãn | → `TA-3.6` |

## W3 · T2 02/11 – CN 08/11 · Dựng: mỗi người tự kiểm module của mình

Mốc: M2 · CN 08/11. Tuần này bạn chỉ cần `data_download.py` (đã có trên `main`) và scikit-learn.

- [ ] `TA-3.1` `config.py`, `configs/kick.yaml` bản v0 và `pytest.ini` · hạn T3 03/11
  1. `load_config(path)` đọc YAML (PyYAML có sẵn trên Colab); `set_seed(seed)` đặt seed cho `random`, NumPy, và PyTorch nếu đã cài.
  2. `kick.yaml` gồm `seed: 42` (cho CV và mô hình), `dataset: kick`, `split: {test_size: 0.2, stratify: true, seed: 2026}`, `cv: {n_splits: 5, scoring: f1_macro}`, danh sách cột nhiều mức (Model, SubModel, VNZIP1, Trim, BYRNO), và khối `defaults` v0. Giá trị của `defaults` v0 trùng đúng cột "Mặc định khi chưa có" trong bảng khe ở README hướng dẫn (median, `constant_missing`, `onehot_min_frequency` với `min_frequency=10`, `standard`, không PCA, không đặc trưng thêm, không chọn đặc trưng, `zero_price_as_missing: true`, `drop_sparse: false`). Để trống `grid`, `models` và `tabnet`; chủ của từng khối tự thêm.
  3. `pytest.ini` ở gốc repo, gồm `[pytest]` và `pythonpath = .`. Thiếu nó thì `pytest -q` gọi từ gốc repo báo `ModuleNotFoundError: No module named 'modules'`.
- [ ] `TA-3.2` `experiment_runner.py` có đủ khe · PR muộn nhất T6 06/11, merge trước họp CN 08/11
  1. `cv_evaluate(pipe, X, y, cv_cfg, fit_params=None)`: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cùng `cross_validate` với bảy scorer: F1-macro (metric chính), accuracy, precision, recall, F1 của lớp kick, ROC-AUC, average precision. AUC và AP tính trên điểm liên tục (`predict_proba[:, 1]` hoặc `decision_function`); LinearSVC không có xác suất, và ngưỡng mặc định của `decision_function` là 0. Trả mean, std của từng metric và thời gian fit. `fit_params` (MLP cần `sample_weight`) đưa vào qua tham số `params` của `cross_validate`, vì tham số `fit_params` cũ đã bị gỡ ở các bản scikit-learn gần đây. Việc này trước thuộc Quang Anh (`QA-1.1`); lịch 31/10 chuyển sang bạn để runner không phải chờ.
  2. `build_pipeline(run_cfg)` dựng đủ khe theo thứ tự ở bảng khe trong README hướng dẫn: làm sạch → `FeatureBuilder` → ColumnTransformer [nhánh số: imputer → scaler → PCA; nhánh danh mục: imputer → encoder] → chọn đặc trưng → mô hình. Mỗi khe import hàm của chủ module bên trong `try`; module chưa có trên nhánh đang chạy thì dùng mặc định trong bảng, và ghi tên khe dùng mặc định vào cột `notes`. Khi module của người khác merge, runner tự dùng nó, bạn không sửa gì.
  3. `clean` bọc trong `FunctionTransformer` vì nó không học gì, nhận `zero_price_as_missing` và `drop_sparse` từ cấu hình.
  4. Chọn cột theo kiểu dữ liệu (`make_column_selector`), không theo danh sách cố định: nhánh số lấy mọi cột kiểu số, nên cột mới của `FeatureBuilder` không bị bỏ; nhánh danh mục lấy cột category, tách cột nhiều mức bằng giao của danh sách trong `kick.yaml` với các cột đang có, nên khi `clean` bỏ PRIMEUNIT, AUCGUART (E1a) ColumnTransformer không báo thiếu cột.
  5. Scaler và PCA nằm trong nhánh số, không đặt sau ColumnTransformer: one-hot trả ra ma trận thưa mà `MinMaxScaler` từ chối (kế hoạch §5.3).
  6. Đường "không imputer, `OrdinalEncoder` giữ NaN" chỉ bật khi cấu hình ghi `numeric_imputer: none` (một cấu hình của E1a); cờ `nan_ok` trong `MODELS` dùng để từ chối cấu hình ấy với mô hình không nhận NaN. Cờ `dense`: one-hot xuất dạng đặc (`sparse_output=False`) cho mô hình cần ma trận đặc (GaussianNB).
  7. Khe chọn đặc trưng: khi `feature_selection` là `mutual_info`, one-hot xuất dạng đặc và ColumnTransformer đặt `set_output(transform="pandas")`, để bước chọn đặc trưng của Quang Anh thấy tên cột có tiền tố `cat__`.
  8. Từ chối tổ hợp vô nghĩa thay vì chạy ra số rác (kế hoạch §5.3): PCA trên ma trận one-hot thưa; GaussianNB với ma trận thưa; SVC kernel RBF trên hơn khoảng 20 000 mẫu.
  9. `MODELS`: gom từ mọi file `models_*.py` đang có; tên mô hình chưa có thì báo lỗi nêu đúng tên đó.
  10. `expand_grid(batch, cfg)`: mỗi cấu hình của một đợt bằng `defaults` cộng đúng các khoá của đợt đó. Mã băm cấu hình ổn định (JSON đã sắp khoá).
  11. `run_batch(batch, cfg, X, y, run_by)`: mỗi cấu hình dựng pipeline, gọi `cv_evaluate`, ghi một dòng vào `reports/results/<đợt>.csv` theo định dạng ở README hướng dẫn, kể cả commit git (`git rev-parse --short HEAD`). Cấu hình đã có trong CSV thì bỏ qua, trừ khi ép chạy lại. Đợt E5 và E5final ghi `E5-<mô hình>.csv`, `E5final-<mô hình>.csv`.
  12. `load_results(batch=None)`: đọc và nối các CSV; `load_results("E5")` đọc mọi `E5-*.csv`. Cờ `FULL_RUN`: `False` thì chỉ đọc CSV; `True` thì chạy lại lưới.
  13. `tests/test_runner.py`: một lưới hai cấu hình trên vài nghìn dòng chạy hết và ghi đúng định dạng CSV; một khe thiếu module thì rơi về mặc định và cột `notes` ghi đúng tên khe.
  - Xong khi: pipeline ở `defaults` v0 với LR fit và chạy CV 5 fold trên phần train không lỗi, không cảnh báo hội tụ; test qua bằng `pytest -q` từ gốc repo.
- [ ] `TA-3.3` `scaling_reduction.py` và `models_linear.py` · cùng PR với `TA-3.2` hoặc PR riêng, merge trước CN 08/11
  1. `make_scaler(spec)`: `none` → `"passthrough"`; `standard` → `StandardScaler()`; `{minmax: [a, b]}` → `MinMaxScaler(feature_range=(a, b))`.
  2. `make_pca(variance)`: `null` → `"passthrough"`; số trong khoảng (0, 1) → `PCA(n_components=variance, svd_solver="full")`.
  3. `MODELS`: `logreg` (LogisticRegression, `max_iter` đủ lớn để hội tụ), `linear_svm` (LinearSVC), `svc_rbf` (SVC kernel RBF, chỉ chạy trên mẫu con). LR chấm điểm bằng `predict_proba`, hai SVM bằng `decision_function`.
- [ ] `TA-3.4` E0: mức sàn · hạn CN 08/11
  1. Chạy qua runner của bạn `DummyClassifier` (`most_frequent` và `stratified`) và pipeline v0 với LR mặc định → `reports/results/E0.csv`. PR #1 của Thành chưa merge thì khe làm sạch và imputer chạy bằng mặc định, và cột `notes` ghi điều đó. Imputer mặc định trùng `defaults` v0, nhưng làm sạch mặc định chưa đổi giá MMR thiếu trá hình về NaN, nên khi PR #1 vào `main` thì ép chạy lại E0 một lần (vài phút).
  2. Kiểm nhanh: Dummy `most_frequent` cho F1-macro khoảng 0,47, vì đoán toàn lớp 0 thì F1 lớp 0 khoảng 0,93 còn F1 lớp 1 bằng 0.
  3. Ghi thời gian một lần fit để ước lượng các lưới sau (kế hoạch §6.4). 3–5 câu vào bản nháp.
- [ ] `TA-3.5` Notebook khung, ô khởi động, Run all bản dev · hạn CN 08/11
  1. Tạo `notebooks/kick_pipeline.ipynb`. Ô markdown đầu có bảng "mục – chủ mục – thời gian chạy dự kiến". Các mục theo thứ tự pipeline, tiêu đề ghi người phụ trách: thiết lập và tải dữ liệu (Tuấn Anh), EDA (Thành), làm sạch và thiếu dữ liệu (Thành), mã hoá và đặc trưng thống kê (Quang Anh), co giãn và PCA (Tuấn Anh), chọn đặc trưng (Quang Anh), mô hình và dò siêu tham số (cả nhóm), đánh giá cuối (Quang Anh), pipeline deep learning TabNet (Bảo), ngưỡng quyết định (Bảo), lưu đặc trưng (Tuấn Anh).
  2. Ô khởi động làm đúng các việc ở kế hoạch §5.2: `REPO = "github.com/EigenKai/co3117-ml-assignment.git"`, `REF = "main"` trong lúc làm. Clone vào đường dẫn tuyệt đối `/content/co3117-ml-assignment`, chỉ clone khi thư mục chưa có, để Run all lần hai không clone lồng nhau. Token lấy từ Colab Secrets `GH_TOKEN`; clone lỗi thì báo lỗi mà không in token. Sau đó `pip install -r requirements.txt`, `load_config`, `set_seed`, `fetch_dataset`. Đoạn code trong kế hoạch §5.2 là bản phác soạn với Claude để hiểu ý: tự viết lại ô của bạn, đừng chép nguyên.
  3. Mục tải dữ liệu có ô markdown ghi link công khai của dữ liệu (cùng URL với `datasets.yaml`), và ô code in ra URL nó đang tải: đề §5 đòi link nằm ngay trong notebook.
  4. In phiên bản Python, NumPy, pandas, scikit-learn, torch của Colab ra ô đầu và ghi vào biên bản. Cần scikit-learn từ 1.4 trở lên (Random Forest nhận NaN, `cross_validate` có tham số `params`); `MLPClassifier` chỉ nhận `sample_weight` từ bản 1.7 (`BA-3.2`).
  5. Ô cho các hàm EDA đã có trên `main` và cho E0. Ô của mỗi đợt về sau chỉ là `run_batch("<đợt>", …)` khi `FULL_RUN`, rồi `load_results("<đợt>")` và hình; bạn viết được trước mà không chờ ai.
  6. Run all trên runtime mới, có token: không lỗi. Xoá output rồi mới commit.
- [ ] `TA-3.6` Tự học SVM và co giãn · hạn CN 08/11 (chương 7 chưa giảng tới): `2016-SVM.pdf` tr. 5–13, 29–38; Müller *Support Vector Machines* (PDF 106–118) và *Preprocessing and Scaling* (146–153); thêm Murphy §17.3 (615–626) nếu cần.
- [ ] `TA-3.7` Duyệt PR của Quang Anh trong 48 giờ; ghi giờ công tuần này.

## W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng những gì có trên `main` từ CN 08/11. Mô hình của người khác chưa vào `main` thì chạy phần đã có, phần thiếu chạy bù khi nó vào (runner bỏ qua cấu hình đã có trong CSV).

- [ ] `TA-4.1` E3: co giãn ảnh hưởng mô hình nào · hạn T5 12/11
  1. `grid.E3` trong `kick.yaml`: `scaler` ∈ {none, standard, minmax [0, 1], minmax [−1, 1]} × `model` ∈ {logreg, linear_svm, knn, random_forest}.
  2. k-NN dự đoán chậm trên khoảng 58 000 dòng: chạy CV của nó trên mẫu con có phân tầng hoặc 3 fold, ghi rõ vào cột `notes` và vào báo cáo.
  3. Hình ablation có thanh sai số bằng `plot_ablation` → `reports/figures/E3_scaling.png`.
  4. Đối chiếu kết quả với giả thuyết về co giãn ở kế hoạch §6.4. Lời giải thích trong báo cáo do bạn tự viết, dựa trên số đo và bài giảng về cách từng mô hình dùng khoảng cách hay ngưỡng. 3–5 câu vào bản nháp.
  - Xong khi: `E3.csv` đủ 16 cấu hình, có hình, có đoạn nháp.
- [ ] `TA-4.2` E4: PCA 90/95/99% đánh đổi gì · hạn T7 14/11
  1. `grid.E4`: `pca_variance` ∈ {null, 0.90, 0.95, 0.99} × `model` ∈ {logreg, linear_svm, random_forest}. PCA áp lên khối cột số, sau scaler.
  2. Bảng số thành phần giữ lại, F1-macro, thời gian fit. Lúc chọn dataset, PCA trên 14 cột số cần 4, 5, 8 thành phần để giữ 90, 95, 99% phương sai (kế hoạch §4.1); số của bạn có thể khác vì đo trên phần train, sau làm sạch.
  3. Scree plot (phương sai giải thích cộng dồn) → `reports/figures/E4_scree.png`; thêm hình ablation.
  4. Đối chiếu với giả thuyết về PCA và Random Forest ở kế hoạch §6.4; tự giải thích bằng số đo của bạn. 3–5 câu vào bản nháp.
- [ ] `TA-4.3` E5 cho LR và SVM, trên `defaults` v0 · hạn T7 14/11
  1. LR `C` ∈ {0.01, 0.1, 1, 10}, `class_weight` ∈ {None, balanced}; LinearSVC `C` ∈ {0.1, 1, 10} (kế hoạch §5.3), thêm `class_weight`; SVC kernel RBF dò `C` và `gamma` trên mẫu con có phân tầng, không quá 20 000 dòng.
  2. Ghi `E5-logreg.csv`, `E5-linear_svm.csv`, `E5-svc_rbf.csv`. Validation curve theo `C` → hình.
- [ ] `TA-4.4` `feature_io.py` · PR muộn nhất T6 13/11, merge trước họp CN 15/11, vì Bảo lưu biểu diễn TabNet bằng nó ở W5. Việc này trước thuộc Quang Anh (`QA-2.1`).
  1. `save_dense`: `np.save` dạng float32; tên `features/kick__<cấu_hình>__<split>.npy`, nhãn ở `…_y.npy` (kế hoạch §5.5).
  2. `save_csr_h5`: `h5py` ghi bốn mảng `data`, `indices`, `indptr`, `shape` của ma trận CSR vào một file `.h5`. Thầy trả lời đây là cách chuẩn để lưu ma trận thưa (kế hoạch §2.1 câu 7).
  3. Hàm đọc tương ứng; `write_manifest` ghi cấu hình sinh ra file, shape, sha256, ngày tạo.
  4. `tests/test_feature_io.py`: ghi rồi đọc lại khớp; sha256 khớp manifest.
- [ ] `TA-4.5` Chốt `defaults` cuối · trong họp CN 15/11, merge ngay tối đó
  1. Đọc từ `main` lựa chọn thắng của E1a (Thành), E2, E8, E9 (Quang Anh), E3, E4 (bạn), theo F1-macro trung bình trên CV. Hai lựa chọn chênh nhau ít hơn một độ lệch chuẩn thì giữ lựa chọn đơn giản hơn. Đợt nào chưa có CSV trên `main` thì giữ v0 cho công đoạn ấy; đợt trễ không vào cấu hình cuối.
  2. Sửa khối `defaults` trong `kick.yaml`; ghi lý do vào biên bản.
- [ ] `TA-4.6` Nháp mục 4.1–4.3 và 5.3 · hạn CN 15/11: gạch đầu dòng và số của E0, E3, E4; sơ đồ pipeline nền.
- [ ] `TA-4.7` Tự học PCA · hạn CN 15/11 (chương 8 không có deck): Müller *PCA* (PDF 154–169); Murphy §20.1 (687–695).
- [ ] `TA-4.8` Họp M3 (CN 15/11): trình bày công đoạn của bạn khoảng 10 phút.

## W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối, `final_eval` (Quang Anh) và `decision.py` (Bảo), đều đã có trên `main` từ ranh giới trước.

- [ ] `TA-5.1` E6 cho `logreg`, `linear_svm`, `svc_rbf` theo quy trình E6 chung ở README hướng dẫn · hạn T6 20/11
  1. Năm bước của quy trình chung: E5final, ngưỡng E10, `final_eval` đúng một lần trên test, hình riêng (hệ số LR), 3–5 câu.
  2. SVC kernel RBF fit trên mẫu con có phân tầng như lúc dò, ghi rõ trong `notes`.
- [ ] `TA-5.2` Lưu file đặc trưng của cấu hình cuối · hạn CN 22/11
  1. Ma trận sau tiền xử lý ở `defaults` cuối, của train và test (pipeline fit trên train, test chỉ `transform`). Thưa thì `.h5` dạng CSR, đặc thì `.npy` float32; nhãn ở `…_y.npy`; `manifest.json` ghi cấu hình, shape, sha256, ngày tạo (kế hoạch §5.5).
  2. File đặc trưng không commit (`.gitignore` đã chặn `.npy`, `.h5` trong `features/`): đưa lên GitHub Release `features-v1`, ghi link vào README và notebook. Manifest thì commit.
- [ ] `TA-5.3` Viết mục 2 (phần LR, SVM: nguyên lý, dẫn deck của môn, xếp loại sinh/phân biệt, tham số/phi tham số), 4.1–4.3 (repo, cấu hình, runner, pipeline nền, tái lập), 5.3 (co giãn, PCA: E3, E4) và 6 (phần LR, SVM) · hạn CN 22/11, gửi Bảo ghép
- [ ] `TA-5.4` README đủ bảy mục trừ tóm tắt kết quả (kế hoạch Phụ lục D) · hạn CN 22/11
  1. Tên môn, mã môn, học kỳ, năm học; giảng viên; thành viên (họ tên, MSSV, email; mỗi người tự điền dòng của mình trong tuần); mục tiêu; cách chạy (link Open in Colab, thư viện, tải dữ liệu, thời gian chạy, `FULL_RUN`); cấu trúc thư mục; link báo cáo PDF, notebook Colab, file đặc trưng.
  2. README khung do Claude soạn (đã ghi nhật ký AI): viết lại bằng lời của nhóm phần mục tiêu và cách chạy; thêm khai báo AI.
- [ ] `TA-5.5` Chuẩn bị chuyển public · hạn CN 22/11: soát lịch sử commit xem có token, mật khẩu, file lớn hay thông tin cá nhân không muốn công khai (`git log -p | grep -n -i -E "ghp_|gho_|token|password"` rồi đọc từng chỗ khớp). Quyết định giữ hay bỏ `docs/huong-dan/`; giữ được, vì nó là minh chứng làm việc nhóm và việc dùng AI đã khai.
- [ ] `TA-5.6` Họp M4 (CN 22/11): trình bày khoảng 10 phút; góp ý đề xuất bảng đóng góp của Thành.

## W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11. Tuần này là chuỗi nối tiếp có giờ cố định (README hướng dẫn, mục "Phải có trên `main`").

- [ ] `TA-6.1` Tag `v0.9`, public, diễn tập · T2 23/11, sau khi `E6_final.csv` (Quang Anh) và hình E10 (Bảo) merge lúc 18:00
  1. Thêm ô gọi `aggregate_e6`, `plot_thresholds` và ô đối chiếu cuối gọi `compare_with_final` (Quang Anh): mô hình scikit-learn phải khớp; TabNet được lệch trong mức Bảo ghi.
  2. Settings → General → Danger Zone → Change visibility → Public. Bật bảo vệ `main`: bắt PR, một approval.
  3. Commit notebook có `REF = "v0.9"`, gắn tag `v0.9` lên chính commit đó, push tag.
  4. Diễn tập đúng đường thầy chạy: runtime mới, không secret, clone ẩn danh, Run all. Ghi thời gian chạy vào ô markdown đầu notebook; mục tiêu dưới 30 phút ở chế độ mặc định (kế hoạch §5.2).
- [ ] `TA-6.2` Viết mục 9 (điều rút ra xuyên các công đoạn, giới hạn, mối đe doạ tính hợp lệ) · hạn T3 24/11, 18:00, gửi Bảo. Mục 9 nói rõ lần chạy thử ngày 25/09: nó dùng một cách tách test khác (seed 42), chỉ để kiểm tính khả thi, và không lựa chọn nào dựa trên nó; và nói rõ E5 dò trên `defaults` v0 rồi kiểm lại ba cấu hình đầu trên `defaults` cuối.
- [ ] `TA-6.3` Review chéo phần báo cáo Bảo giao · T4 25/11 – T5 26/11; sau buổi học T4 25/11, cùng cả nhóm chốt % đóng góp.
- [ ] `TA-6.4` Run all lần một · T5 26/11: runtime mới, không secret, `REF = "main"` ở commit ứng viên. Ghi thời gian chạy; cùng Quang Anh so từng số in ra với số trong báo cáo (`QA-6.3`).
- [ ] `TA-6.5` Run all lần hai và tag `v1.0` · T6 27/11
  1. Run all lần hai như lần một. Hai lần đều đạt, và `reports/report.pdf` bản cuối của Bảo đã merge, thì đặt `REF = "v1.0"`, commit, gắn tag `v1.0` lên commit đó, push tag.
  2. Chạy thêm một lần, clone theo tag `v1.0`, để chắc chính tag chạy được.
  3. Hỏng ở bước nào thì sửa rồi gắn tag mới (`v1.0.1`); không dời tag đã push.
- [ ] `TA-6.6` README bản cuối · T6 27/11: phiên bản thật của scikit-learn, pandas, torch, pytorch-tabnet (`pip show` trên Colab) và ngày thử (kế hoạch §5.2); tóm tắt kết quả lấy từ `E6_final.csv`.
- [ ] `TA-6.7` Đóng zip · T6 27/11, giao Thành trước 21:00
  1. Xuất nội dung của tag `v1.0` bằng `git archive` để zip khớp đúng tag, trong đó đã có `reports/report.pdf` bản cuối; chép thêm file đặc trưng vào `features/`; nén lại, tên ví dụ `CO3117_CC02_Group09.zip`.
  2. Notebook trong zip là bản đã chạy ngày 27/11, giữ output (Colab → File → Download .ipynb), để thầy xem được kết quả cả khi chưa chạy lại.
  3. Giải nén thử vào thư mục trống: đủ `notebooks/`, `modules/`, `reports/`, `features/`; notebook mở được; `report.pdf` mở được; file đặc trưng khớp sha256 trong manifest.
- [ ] `TA-6.8` T7 28/11 – T2 30/11: trực sự cố. Phải sửa sau khi nộp thì gắn `v1.1`, đổi `REF`, báo Thành nộp lại.

## Checklist 10 điểm của bạn

- [ ] 40% · Mọi bước chọn được bằng `kick.yaml`; scaler cấu hình được feature range của MinMax; PCA 90% và 95% (thêm 99%); LR, SVM, Random Forest đều chạy và được so với nhau.
- [ ] 25% · E0, E3, E4 có CSV, hình có thanh sai số, mỗi đợt 3–5 câu nói vì sao; E5 có validation curve.
- [ ] 20% · Mục 2 (LR, SVM), 4.1–4.3, 5.3, 6 (LR, SVM) gửi Bảo đúng hạn CN 22/11; mục 9 đúng hạn T3 24/11.
- [ ] 10% · Run all trên runtime mới không lỗi, không mount Drive, dữ liệu tải từ link công khai ghi trong notebook, `FULL_RUN = False` mặc định, số in ra khớp báo cáo.
- [ ] 10% · Zip đủ `notebooks/`, `modules/`, `reports/`, `features/`; đặc trưng dạng `.npy` hoặc `.h5` CSR, kèm manifest.
- [ ] 5% · Nhật ký giờ công đủ; PR của bạn có người duyệt.
- [ ] +5% · Repo public, README bảy mục, link repo nằm trong notebook và trong báo cáo.

## Lỗi hay gặp

- Đặt scaler sau ColumnTransformer: `MinMaxScaler` từ chối ma trận thưa, còn `StandardScaler` không trừ trung bình được trên nó.
- Để `handle_unknown` mặc định (`"error"`) ở OneHotEncoder hay OrdinalEncoder: fold nào gặp mức chưa thấy lúc fit là lỗi ngay, mà Model có 1 063 mức.
- Mặc định của khe trong runner lệch với `defaults` v0: số chạy trước và sau khi module thật vào `main` sẽ khác nhau mà không ai biết vì sao.
- `requirements.txt` kéo NumPy về bản khác bản của Colab: Colab bắt khởi động lại runtime và Run all dừng giữa chừng.
- Clone vào đường dẫn tương đối: Run all lần hai clone lồng thư mục.
- Để token trong notebook, hoặc in token ra output khi clone lỗi.
- Commit notebook còn output: diff khổng lồ, dễ xung đột.
- Dời một tag đã push: ai đã clone tag cũ sẽ không thấy thay đổi.
