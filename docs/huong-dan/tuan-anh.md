# Hướng dẫn công việc: Tuấn Anh

Bạn giữ repo và khả năng tái lập của cả bài. Ai clone repo về, mở notebook trên Colab mới rồi bấm Run all cũng phải ra đúng những số trong báo cáo. Bạn dựng pipeline nền để ba người kia cắm công đoạn của họ vào, và làm hai đợt thí nghiệm co giãn (E3) và PCA (E4). Lịch, mốc, họp, quy trình và giao diện module của cả nhóm nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | pipeline nền, co giãn, PCA: E0, E3, E4 |
| Mô hình | Logistic Regression, SVM (LinearSVC; SVC kernel RBF trên mẫu con) |
| Vai xuyên suốt | repo và tái lập: GitHub, ô khởi động, `requirements.txt`, notebook nộp, README, diễn tập Run all, đóng zip; chủ điểm cộng GitHub |
| File | `modules/config.py`, `modules/data_download.py`, `modules/experiment_runner.py`, `modules/scaling_reduction.py`, `modules/models_linear.py`, `notebooks/kick_pipeline.ipynb`, `configs/`, `README.md` |
| Mục báo cáo | 2 (phần LR, SVM), 4.1–4.3, 5.3, 6 (phần LR, SVM), 9 |
| Review chéo | bạn duyệt PR của Quang Anh và mọi PR đụng notebook; Quang Anh duyệt PR của bạn |
| Tiêu chí chấm gánh chính | hoàn thành pipeline (40%), đủ sản phẩm (10%), repo GitHub (+5%) |
| Giờ công ước tính | khoảng 48 giờ việc, cộng chừng 10 giờ họp (kế hoạch §8.2) |

Mã việc `TA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `infra/TA-2.1-data-download`.

## W1 · T6 25/09 – CN 27/09 · Khởi động lại

Mốc: M0 · CN 27/09.

- [ ] `TA-1.1` Nhận quản trị repo · hạn CN 27/09
  1. Repo `PTAxHVA/co3117-ml-assignment` (private) đã dựng đêm 26/09: khung thư mục theo kế hoạch §5.1, README khung, template PR, mẫu biên bản, nhật ký giờ công, nhật ký AI, milestone M0–M6 và nhãn theo công đoạn. Đọc lướt để biết thứ gì nằm đâu.
  2. Lời mời quyền Write đã gửi ngày 27/09 cho `thanhmcpe123` (Thành), `AnhNguyen-06` (Quang Anh), `nnbao19` (Bảo), hết hạn sau 7 ngày: nhắc ba bạn nhận trong họp tối 27/09. Nhóm không dùng GitHub Project; việc từng tuần theo dõi bằng tin nhắn đầu tuần lấy từ các file hướng dẫn.
  3. Nhánh `main` chưa khoá được: GitHub Free không cho bảo vệ nhánh ở repo private. Tới 15/11 cả nhóm giữ quy ước không push thẳng lên `main`; ngày repo chuyển public thì bật bảo vệ (`TA-8.2`).
  - Xong khi: ba người đã nhận lời mời vào repo.
- [ ] `TA-1.2` Cài đặt một lần theo mục "Cài đặt một lần" của README hướng dẫn · hạn CN 27/09
- [ ] `TA-1.3` Trình bày thiết kế trong họp 27/09 · CN 27/09 20:00
  1. Kế hoạch §5 trong khoảng 10 phút: cấu trúc repo, ô khởi động, cờ `FULL_RUN`, pipeline điều khiển bằng YAML, pipeline nền.
  2. Đi qua bảng giao diện module trong README hướng dẫn; ghi lại chỗ nhóm muốn sửa để chốt ở `TA-2.3`.

## W2 · T2 28/09 – CN 04/10 · Hạ tầng, EDA phần đầu, đọc tài liệu

Mốc: M1 · T6 02/10.

- [ ] `TA-2.1` Tải dữ liệu và tách tập test · hạn **T3 29/09**, vì Thành chờ phần train để làm EDA có nhãn
  1. `configs/datasets.yaml`: tên `kick`; URL parquet `https://data.openml.org/datasets/0004/41162/dataset_41162.pq`; sha256 `0cc49df3b51fbf8ad91f99d554304c3e50b82e03ce2e5d929094894a6fd9e310`; cột nhãn `IsBadBuy`; nguồn OpenML 41162; giấy phép CC0.
  2. `fetch_dataset(name)`: tải vào `data/` (đã nằm trong `.gitignore`) rồi tính sha256. Lệch thì dừng với thông báo rõ ràng, không chạy tiếp trên file lạ. Đã có file đúng thì không tải lại.
  3. `load_kick(path)`: đọc parquet, trả `X` (32 cột) và `y` (số nguyên 0/1; trong parquet, `IsBadBuy` là kiểu category với hai mức `'0'`, `'1'`). Kiểm 72 983 dòng và 12,3% nhãn 1 (kế hoạch §4.1).
  4. Tách test 20% có phân tầng theo `y`, `random_state=2026`, đúng một lần. Không dùng seed 42: lần chạy thử ngày 25/09 đã tách test bằng `train_test_split(..., stratify=y, random_state=42)` và đã xem điểm trên tập đó (kế hoạch §3.3), nên tập test chính thức phải là một tập khác. Lưu chỉ số các dòng test vào `configs/split_kick.json` rồi commit. `holdout_split(y)` chỉ đọc file này và kiểm số dòng khớp.
  5. Chạy thử trên Colab runtime mới.
  - Xong khi: Thành lấy được phần train trên Colab bằng `load_kick` và `holdout_split`.
- [ ] `TA-2.2` `config.py` và `configs/kick.yaml` bản đầu · hạn T4 30/09
  1. `load_config(path)` đọc YAML (PyYAML có sẵn trên Colab); `set_seed(seed)` đặt seed cho `random`, NumPy, và PyTorch nếu đã cài.
  2. `kick.yaml` gồm `seed: 42` (cho CV và mô hình), `dataset: kick`, `split: {test_size: 0.2, stratify: true, seed: 2026}`, `cv: {n_splits: 5, scoring: f1_macro}`, danh sách cột nhiều mức (Model, SubModel, VNZIP1, Trim, BYRNO), và khối `defaults` theo các lựa chọn ở kế hoạch §5.3. Để trống `grid`, `models` và `tabnet`; chủ của từng khối tự thêm.
- [ ] `TA-2.3` Chốt giao diện module và định dạng CSV · hạn T4 30/09
  1. Sửa bảng giao diện trong README hướng dẫn theo ý họp 27/09, ghi ngày chốt vào đó.
  2. Thống nhất các cột của CSV kết quả với Quang Anh, người viết `evaluation.py`.
  3. Báo cả nhóm; ba người xác nhận đã đọc trong nhóm chat.
- [ ] `TA-2.4` Khung `experiment_runner.py` · hạn CN 04/10
  1. `expand_grid(batch, cfg)`: mỗi cấu hình của một đợt bằng `defaults` cộng đúng các khoá của đợt đó.
  2. Mã băm cấu hình ổn định (JSON đã sắp khoá), để nhận ra cấu hình đã chạy.
  3. `run_batch(batch, cfg, X, y, run_by)`: với mỗi cấu hình, dựng pipeline, gọi `cv_evaluate` của Quang Anh, ghi một dòng vào `reports/results/<đợt>.csv` theo định dạng đã chốt, kể cả commit git (`git rev-parse --short HEAD`). Cấu hình đã có trong CSV thì bỏ qua, trừ khi ép chạy lại. Truyền được `fit_params`, vì MLP cần `sample_weight` (`BA-3.2`).
  4. Tới khi có pipeline nền (`TA-3.3`), dùng tạm một pipeline đơn giản: `SimpleImputer` → `OneHotEncoder` → `LogisticRegression`.
  5. `load_results(batch=None)`: đọc và nối các CSV.
  6. Cờ `FULL_RUN`: `False` thì chỉ đọc CSV; `True` thì chạy lại lưới.
  7. Từ chối tổ hợp vô nghĩa thay vì chạy ra số rác (kế hoạch §5.3): PCA trên ma trận one-hot thưa; GaussianNB hay HistGradientBoosting với ma trận thưa; SVC kernel RBF trên hơn khoảng 20 000 mẫu.
  - Xong khi: một lưới hai cấu hình chạy qua runner trên vài nghìn dòng và ghi đúng định dạng CSV. Quang Anh viết smoke test cho việc này ở tuần sau (`QA-3.3`).
- [ ] `TA-2.5` Notebook khung và ô khởi động · hạn CN 04/10
  1. Tạo `notebooks/kick_pipeline.ipynb`. Ô markdown đầu có bảng "mục – chủ mục – thời gian chạy dự kiến". Các mục theo thứ tự pipeline, tiêu đề ghi người phụ trách: thiết lập và tải dữ liệu (Tuấn Anh), EDA (Thành), làm sạch và thiếu dữ liệu (Thành), mã hoá và đặc trưng thống kê (Quang Anh), co giãn và PCA (Tuấn Anh), chọn đặc trưng (Quang Anh), mô hình và dò siêu tham số (cả nhóm), đánh giá cuối (Quang Anh), pipeline deep learning TabNet (Bảo), ngưỡng quyết định (Bảo), lưu đặc trưng (Tuấn Anh).
  2. Ô khởi động làm đúng các việc ở kế hoạch §5.2: `REPO = "github.com/PTAxHVA/co3117-ml-assignment.git"`, `REF = "main"` trong lúc làm. Clone vào đường dẫn tuyệt đối `/content/co3117-ml-assignment`, chỉ clone khi thư mục chưa có, để Run all lần hai không clone lồng nhau. Token lấy từ Colab Secrets `GH_TOKEN`; clone lỗi thì báo lỗi mà không in token. Sau đó `pip install -r requirements.txt`, `load_config`, `set_seed`, `fetch_dataset`. Đoạn code trong kế hoạch §5.2 là bản phác soạn với Claude để hiểu ý: tự viết lại ô của bạn, đừng chép nguyên.
  3. Mục tải dữ liệu có ô markdown ghi link công khai của dữ liệu (cùng URL với `datasets.yaml`), và ô code in ra URL nó đang tải: đề §5 đòi link nằm ngay trong notebook.
  4. In phiên bản Python, NumPy, pandas, scikit-learn, torch của Colab ra ô đầu và ghi vào biên bản. Cần scikit-learn từ 1.4 trở lên (Random Forest nhận NaN, `cross_validate` có tham số `params`); `MLPClassifier` chỉ nhận `sample_weight` từ bản 1.7 (`BA-3.2`).
  5. Xoá output rồi mới commit.
  - Xong khi: Run all trên runtime mới chạy hết phần tải dữ liệu, không lỗi.
- [ ] `TA-2.6` Đọc và tự học · hạn CN 04/10
  1. Cả nhóm (kế hoạch §14, việc 6): note §7 (chia dữ liệu, rò rỉ), §8 (k-fold), §9.5 (khoảng tin cậy), §13.6 và §14.3 (metric khi lệch lớp).
  2. Riêng bạn: Müller ch6 *Algorithm Chains and Pipelines* (PDF 319–334); User Guide của scikit-learn, mục *ColumnTransformer for heterogeneous data*.

## W3 · T2 05/10 – CN 11/10 · Pipeline nền, E0, mô hình mặc định

Mốc: M2 · CN 11/10.

- [ ] `TA-3.1` `scaling_reduction.py` · hạn T4 07/10
  1. `make_scaler(spec)`: `none` → `"passthrough"`; `standard` → `StandardScaler()`; `{minmax: [a, b]}` → `MinMaxScaler(feature_range=(a, b))`.
  2. `make_pca(variance)`: `null` → `"passthrough"`; số trong khoảng (0, 1) → `PCA(n_components=variance, svd_solver="full")`.
  3. Scaler và PCA nằm trong nhánh số của ColumnTransformer, không đặt sau nó: one-hot trả ra ma trận thưa mà `MinMaxScaler` từ chối (kế hoạch §5.3).
- [ ] `TA-3.2` `models_linear.py` bản mặc định · hạn T4 07/10
  1. Đăng ký `logreg` (LogisticRegression, `max_iter` đủ lớn để hội tụ), `linear_svm` (LinearSVC), `svc_rbf` (SVC kernel RBF, chỉ chạy trên mẫu con) theo quy ước `MODELS` ở README hướng dẫn. LR chấm điểm bằng `predict_proba`, hai SVM bằng `decision_function`.
  2. Lưới E5 của các mô hình này đặt trong khối `models` của `kick.yaml` (`TA-7.1`).
- [ ] `TA-3.3` Pipeline nền trong `build_pipeline(run_cfg)` · merge hạn **T6 09/10**, để ba người kịp chạy thử mô hình của mình qua runner trước CN 11/10
  1. Thứ tự theo kế hoạch §5.3: `clean` của Thành, bọc trong `FunctionTransformer` vì nó không học gì, nhận `zero_price_as_missing` và `drop_sparse` từ cấu hình → ColumnTransformer [nhánh số: imputer → scaler → PCA; nhánh danh mục: imputer → encoder] → mô hình. Chỗ cho `FeatureBuilder` (trước ColumnTransformer) và bước chọn đặc trưng (sau nó) nối ở `TA-4.2`.
  2. Chọn cột theo kiểu dữ liệu (`make_column_selector`), không theo danh sách cố định: nhánh số lấy mọi cột kiểu số, nên cột mới của `FeatureBuilder` không bị `remainder="drop"` bỏ mất; nhánh danh mục lấy cột category, tách cột nhiều mức bằng giao của danh sách trong `kick.yaml` với các cột đang có, nên khi `clean` bỏ PRIMEUNIT, AUCGUART (E1a) ColumnTransformer không báo thiếu cột.
  3. Imputer lấy từ `missing.py` của Thành, encoder từ `encoding.py` của Quang Anh, cả hai hạn T4 07/10. Chưa merge thì dùng tạm `SimpleImputer(strategy="median")` và `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` rồi thay sau.
  4. Mọi mô hình, kể cả Random Forest, đi qua cùng pipeline nền; ở E2, E3, E4, chỉ khoá của đợt thay đổi. Đường "không imputer, `OrdinalEncoder` giữ NaN" chỉ bật khi cấu hình ghi `numeric_imputer: none` (một cấu hình của E1a); cờ `nan_ok` trong `MODELS` chỉ dùng để từ chối cấu hình ấy với mô hình không nhận NaN. Cờ `dense`: GaussianNB nhận one-hot dạng đặc (`sparse_output=False`). HistGradientBoosting (chỉ dùng ở E5) đi với `ordinal_hgb` và `categorical_features` (kế hoạch §5.3).
  5. Thử: pipeline nền với LR fit và `cross_validate` 5 fold trên phần train mà không lỗi, không cảnh báo hội tụ.
- [ ] `TA-3.4` E0: mức sàn · hạn CN 11/10
  1. Chạy qua runner `DummyClassifier` (`most_frequent` và `stratified`) và pipeline nền với LR mặc định → `reports/results/E0.csv`.
  2. Kiểm nhanh: Dummy `most_frequent` cho F1-macro khoảng 0,47, vì đoán toàn lớp 0 thì F1 lớp 0 khoảng 0,93 còn F1 lớp 1 bằng 0.
  3. Ghi thời gian một lần fit để ước lượng các lưới sau (kế hoạch §6.4).
  4. 3–5 câu vào bản nháp báo cáo.
- [ ] `TA-3.5` Notebook bản dev Run all sạch · hạn CN 11/10
  1. Thêm các ô gọi EDA của Thành và E0; ô đọc CSV khi `FULL_RUN = False`.
  2. Run all trên runtime mới, có token: không lỗi.
- [ ] `TA-3.6` Tự học LR và co giãn · hạn CN 11/10: `Logistic-Regression.pdf`; `discriminative-models.pdf` tr. 18–24; Müller *Linear Models* (PDF 59–81) và *Preprocessing and Scaling* (146–153).

## W4 · T2 12/10 – CN 18/10 · Ablation đợt một

Mốc: không có.

- [ ] `TA-4.1` E3: co giãn ảnh hưởng mô hình nào · hạn CN 18/10
  1. `grid.E3` trong `kick.yaml`: `scaler` ∈ {none, standard, minmax [0, 1], minmax [−1, 1]} × `model` ∈ {logreg, linear_svm, knn, random_forest}. k-NN (Quang Anh) và Random Forest (Thành) đã có bản mặc định từ W3.
  2. k-NN dự đoán chậm trên khoảng 58 000 dòng: chạy CV của nó trên mẫu con có phân tầng hoặc 3 fold, ghi rõ vào cột `notes` và vào báo cáo.
  3. Hình ablation có thanh sai số bằng `plot_ablation` → `reports/figures/E3_scaling.png`.
  4. Đối chiếu kết quả với giả thuyết về co giãn ở kế hoạch §6.4. Lời giải thích trong báo cáo do bạn tự viết, dựa trên số đo và bài giảng về cách từng mô hình dùng khoảng cách hay ngưỡng.
  5. 3–5 câu vào bản nháp: kết quả và vì sao.
  - Xong khi: `E3.csv` đủ 16 cấu hình, có hình, có đoạn nháp.
- [ ] `TA-4.2` Nối E8, E9 vào runner · hạn CN 18/10
  1. `engineered_features` khác rỗng thì chèn `FeatureBuilder` của Quang Anh trước ColumnTransformer; `feature_selection` khác null thì chèn `make_selector(spec)` sau ColumnTransformer. Import khi cần, để runner vẫn chạy khi file của Quang Anh chưa merge.
  2. Khi `feature_selection` là `mutual_info`: one-hot xuất dạng đặc (`sparse_output=False`) và ColumnTransformer đặt `set_output(transform="pandas")`, để bước chọn đặc trưng thấy tên cột có tiền tố `cat__` (`QA-7.1`).
  3. Thử cùng Quang Anh khi `FeatureBuilder` merge (hạn CN 18/10, `QA-4.2`), để E8 chạy được ngay đầu W6.
- [ ] `TA-4.3` Tự học SVM · hạn CN 18/10: `2016-SVM.pdf` tr. 5–13, 29–38; Müller 106–118; Murphy §17.3 (PDF 615–626).

## W5 · T2 19/10 – CN 25/10 · Tuần đệm thi giữa kỳ

Mốc: không có.

- [ ] `TA-5.1` Không nhận việc mới. Để lưới đang dở chạy nền nếu cần, sửa lỗi nhỏ, ôn thi (giữa kỳ thi tới hết chương 5, theo đề cương).

## W6 · T2 26/10 – CN 01/11 · Ablation đợt hai, chốt cấu hình nền mới

Mốc: chốt cấu hình nền mới · CN 01/11.

- [ ] `TA-6.1` E4: PCA 90/95/99% đánh đổi gì · hạn CN 01/11
  1. `grid.E4`: `pca_variance` ∈ {null, 0.90, 0.95, 0.99} × `model` ∈ {logreg, linear_svm, random_forest}. PCA áp lên khối cột số, sau scaler.
  2. Bảng số thành phần giữ lại, F1-macro, thời gian fit. Lúc chọn dataset, PCA trên 14 cột số cần 4, 5, 8 thành phần để giữ 90, 95, 99% phương sai (kế hoạch §4.1); số của bạn có thể khác vì đo trên phần train, sau làm sạch.
  3. Scree plot (phương sai giải thích cộng dồn) → `reports/figures/E4_scree.png`; thêm hình ablation.
  4. Đối chiếu kết quả với giả thuyết về PCA và Random Forest ở kế hoạch §6.4; tự giải thích bằng số đo của bạn.
  5. 3–5 câu vào bản nháp.
- [ ] `TA-6.2` Chốt `defaults` mới · họp CN 01/11, merge trước T2 02/11
  1. Gom lựa chọn thắng của E1a (Thành), E2 và E8 (Quang Anh), E3 và E4 (bạn) theo F1-macro trung bình trên CV. Hai lựa chọn chênh nhau ít hơn một độ lệch chuẩn thì giữ lựa chọn đơn giản hơn.
  2. Sửa khối `defaults` trong `kick.yaml`; ghi lý do vào biên bản.
  3. Đợt nào chưa xong thì E5 giữ mặc định cũ cho công đoạn ấy; đợt trễ chỉ vào cấu hình cuối nếu thắng rõ trên CV (kế hoạch §5.3).
- [ ] `TA-6.3` Tự học PCA · hạn CN 01/11: Müller *PCA* (PDF 154–169); Murphy §20.1 (687–695).

## W7 · T2 02/11 – CN 08/11 · Dò siêu tham số, chọn đặc trưng, xong TabNet

Mốc: M3 · CN 08/11.

- [ ] `TA-7.1` E5 cho LR và SVM · hạn CN 08/11
  1. Trên `defaults` mới: LR `C` ∈ {0.01, 0.1, 1, 10}, `class_weight` ∈ {None, balanced}; LinearSVC `C` ∈ {0.1, 1, 10} (kế hoạch §5.3), thêm `class_weight`; SVC kernel RBF dò `C` và `gamma` trên mẫu con có phân tầng, không quá 20 000 dòng.
  2. Validation curve theo `C` → hình.
  3. Ghi vào `reports/results/E5.csv`; gửi Quang Anh cấu hình tốt nhất theo CV của từng mô hình (cho E6).
- [ ] `TA-7.2` Lưu file đặc trưng của cấu hình cuối · hạn CN 08/11
  1. Dùng `feature_io.py` của Quang Anh cho ma trận sau tiền xử lý của train và test (pipeline fit trên train, test chỉ `transform`). Thưa thì `.h5` dạng CSR, đặc thì `.npy` float32; nhãn ở `…_y.npy`; `manifest.json` ghi cấu hình, shape, sha256, ngày tạo (kế hoạch §5.5).
  2. File đặc trưng không commit (`.gitignore` đã chặn `.npy`, `.h5` trong `features/`): đưa lên GitHub Release (vd. tag `features-v1`), ghi link vào README và notebook. Manifest thì commit.
- [ ] `TA-7.3` Họp M3 (CN 08/11): trình bày công đoạn của bạn khoảng 10 phút; bản nháp các mục của bạn đã có gạch đầu dòng và số.

## W8 · T2 09/11 – CN 15/11 · Đánh giá cuối trên test, đóng băng code

Mốc: M4 · CN 15/11.

- [ ] `TA-8.1` Viết mục 4.1–4.3 (repo, cấu hình, runner, pipeline nền, tái lập) và 5.3 (co giãn, PCA: E3, E4) · hạn CN 15/11
- [ ] `TA-8.2` Đóng băng code, chuyển public, tag `v0.9` · CN 15/11
  1. Nhận đủ ô notebook của E6 (Quang Anh), E7, E10 và kiểm tra chia theo thời gian (Bảo) trước 17:00 CN 15/11 rồi mới gắn tag. Sau 15/11, code (`modules/`, `notebooks/`, `configs/`) chỉ nhận PR sửa lỗi (`fix:`); README, báo cáo, minh chứng vẫn cập nhật bình thường (`docs:`).
  2. Trước khi public, soát lịch sử commit xem có token, mật khẩu, file lớn hay thông tin cá nhân không muốn công khai: `git log -p | grep -n -i -E "ghp_|gho_|token|password"` rồi đọc từng chỗ khớp. Quyết định giữ hay bỏ `docs/huong-dan/`; giữ được, vì nó là minh chứng làm việc nhóm và việc dùng AI đã khai.
  3. Settings → General → Danger Zone → Change visibility → Public. Bật bảo vệ `main`: bắt PR, một approval.
  4. Commit notebook có `REF = "v0.9"`, gắn tag `v0.9` lên chính commit đó, push tag.
  5. Diễn tập đúng đường thầy chạy: runtime mới, không secret, clone ẩn danh, Run all. Ghi thời gian chạy; mục tiêu dưới 30 phút ở chế độ mặc định (kế hoạch §5.2).
  6. Từ tuần này, mỗi tuần diễn tập lại một lần.
  - Xong khi: Run all đạt trên runtime mới không secret, thời gian chạy đã ghi vào ô markdown đầu notebook.
- [ ] `TA-8.3` Ô đối chiếu số cuối trong notebook · hạn CN 15/11, trước khi gắn tag
  1. Ô cuối notebook đọc `reports/results/E6_final.csv` (bảng số cuối mà báo cáo dùng, do Quang Anh ghi) và in cạnh số vừa chạy lại, từng mô hình, từng metric.
  2. Mô hình scikit-learn phải khớp; TabNet được lệch trong mức Bảo ghi vào file đó (kế hoạch §5.2, §12). Lệch quá mức thì in cảnh báo rõ ràng.

## W9 · T2 16/11 – CN 22/11 · Viết và ghép báo cáo

Mốc: M5 · CN 22/11.

- [ ] `TA-9.1` Viết mục 2 (phần LR, SVM: nguyên lý, dẫn deck của môn, xếp loại sinh/phân biệt, tham số/phi tham số), 6 (phần LR, SVM) và 9 (điều rút ra xuyên các công đoạn, giới hạn, mối đe doạ tính hợp lệ) · hạn T6 20/11, gửi Bảo ghép. Mục 9 nói rõ lần chạy thử ngày 25/09: nó dùng một cách tách test khác (seed 42), chỉ để kiểm tính khả thi, và không lựa chọn nào dựa trên nó.
- [ ] `TA-9.2` README đủ bảy mục (kế hoạch Phụ lục D) · hạn CN 22/11
  1. Tên môn, mã môn, học kỳ, năm học; giảng viên; thành viên (họ tên, MSSV, email, mỗi người tự điền dòng của mình); mục tiêu; cách chạy (link Open in Colab, thư viện, tải dữ liệu, thời gian chạy, `FULL_RUN`); cấu trúc thư mục; link báo cáo PDF, notebook Colab, file đặc trưng.
  2. README khung do Claude soạn (đã ghi nhật ký AI): viết lại bằng lời của nhóm phần mục tiêu và cách chạy; thêm tóm tắt kết quả và khai báo AI.
- [ ] `TA-9.3` Diễn tập Run all trên runtime mới, không secret · hạn CN 22/11
- [ ] `TA-9.4` Review chéo phần báo cáo Bảo giao; họp M5 (CN 22/11): trình bày khoảng 10 phút, chốt bảng đóng góp.

## W10 · T2 23/11 – CN 29/11 · Chạy thử cuối, đóng gói, nộp

Mốc: M6 · T6 27/11; nộp T7 28/11.

- [ ] `TA-10.1` Run all lần một · T5 26/11: runtime mới, không secret, `REF = "main"` ở commit ứng viên. Ghi thời gian chạy; cùng Quang Anh so từng số in ra với số trong báo cáo (`QA-10.1`).
- [ ] `TA-10.2` Run all lần hai và tag `v1.0` · T6 27/11
  1. Run all lần hai như lần một. Hai lần đều đạt, và `reports/report.pdf` bản cuối của Bảo (kể cả bản sửa ở `BA-10.2`) đã merge, thì đặt `REF = "v1.0"`, commit, gắn tag `v1.0` lên commit đó, push tag.
  2. Chạy thêm một lần, clone theo tag `v1.0`, để chắc chính tag chạy được.
  3. Hỏng ở bước nào thì sửa rồi gắn tag mới (`v1.0.1`); không dời tag đã push.
- [ ] `TA-10.3` Ghi vào README phiên bản thật của scikit-learn, pandas, torch, pytorch-tabnet (`pip show` trên Colab) và ngày thử (kế hoạch §5.2) · T6 27/11
- [ ] `TA-10.4` Đóng zip · T6 27/11, giao Thành trước 21:00
  1. Xuất nội dung của tag `v1.0` bằng `git archive` để zip khớp đúng tag, trong đó đã có `reports/report.pdf` bản cuối; chép thêm file đặc trưng vào `features/` (chúng không nằm trong git); nén lại, tên ví dụ `CO3117_CC02_Group09.zip`.
  2. Notebook trong zip là bản đã chạy ngày 27/11, giữ output (Colab → File → Download .ipynb), để thầy xem được kết quả cả khi chưa chạy lại.
  3. Giải nén thử vào thư mục trống: đủ `notebooks/`, `modules/`, `reports/`, `features/`; notebook mở được; `report.pdf` mở được; file đặc trưng khớp sha256 trong manifest.
- [ ] `TA-10.5` T7 28/11 – T2 30/11: trực sự cố. Phải sửa sau khi nộp thì gắn `v1.1`, đổi `REF`, báo Thành nộp lại.

## Checklist 10 điểm của bạn

- [ ] 40% · Mọi bước chọn được bằng `kick.yaml`; scaler cấu hình được feature range của MinMax; PCA 90% và 95% (thêm 99%); LR, SVM, Random Forest đều chạy và được so với nhau.
- [ ] 25% · E0, E3, E4 có CSV, hình có thanh sai số, mỗi đợt 3–5 câu nói vì sao; E5 có validation curve.
- [ ] 20% · Mục 2 (LR, SVM), 4.1–4.3, 5.3, 6 (LR, SVM), 9 nộp Bảo đúng hạn T6 20/11.
- [ ] 10% · Run all trên runtime mới không lỗi, không mount Drive, dữ liệu tải từ link công khai ghi trong notebook, `FULL_RUN = False` mặc định, số in ra khớp báo cáo.
- [ ] 10% · Zip đủ `notebooks/`, `modules/`, `reports/`, `features/`; đặc trưng dạng `.npy` hoặc `.h5` CSR, kèm manifest.
- [ ] 5% · Nhật ký giờ công đủ; PR của bạn có người duyệt.
- [ ] +5% · Repo public, README bảy mục, link repo nằm trong notebook và trong báo cáo.

## Lỗi hay gặp

- Đặt scaler sau ColumnTransformer: `MinMaxScaler` từ chối ma trận thưa, còn `StandardScaler` không trừ trung bình được trên nó.
- Để `handle_unknown` mặc định (`"error"`) ở OneHotEncoder hay OrdinalEncoder: fold nào gặp mức chưa thấy lúc fit là lỗi ngay, mà Model có 1 063 mức.
- `requirements.txt` kéo NumPy về bản khác bản của Colab: Colab bắt khởi động lại runtime và Run all dừng giữa chừng.
- Clone vào đường dẫn tương đối: Run all lần hai clone lồng thư mục.
- Để token trong notebook, hoặc in token ra output khi clone lỗi.
- Commit notebook còn output: diff khổng lồ, dễ xung đột.
- Dời một tag đã push: ai đã clone tag cũ sẽ không thấy thay đổi.
