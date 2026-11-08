# Hướng dẫn công việc: Quang Anh

Bạn giữ hai thứ. Thứ nhất là chuẩn đánh giá của cả nhóm: metric, khoảng tin cậy, kiểm định, phong cách hình, bảng tổng hợp cuối mà báo cáo lấy số, cùng phần đặc trưng: mã hoá (E2), đặc trưng thống kê (E8), chọn đặc trưng (E9). Thứ hai, từ 06/11, là phần hạ tầng Tuấn Anh để lại: bạn làm chủ repo, giữ runner và notebook nộp, chốt `defaults` cuối, và lo để ai clone repo về, mở notebook trên Colab mới rồi bấm Run all cũng ra đúng số trong báo cáo. Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | mã hoá (E2), đặc trưng thống kê (E8), chọn đặc trưng (E9), tổng hợp so sánh cuối trên test (E6); runner và CV, cấu hình (nhận từ Tuấn Anh) |
| Mô hình | k-NN, Naive Bayes (GaussianNB); thêm Dummy làm mức sàn ở E6 |
| Vai xuyên suốt | chuẩn đánh giá trên test; **chủ repo và tái lập**: notebook nộp, `requirements.txt`, README, chuyển public, tag, Run all, đóng zip (chủ điểm cộng GitHub); gửi email cho thầy trong luồng đã mở thay nhóm 9 |
| File | `modules/evaluation.py`, `plotting.py`, `encoding.py`, `feature_engineering.py`, `feature_selection.py`, `models_knn_nb.py`; nhận thêm `config.py`, `data_download.py`, `experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`, `notebooks/kick_pipeline.ipynb`, `configs/` (khoá chung), `pytest.ini`, `requirements.txt`, `README.md`; các test tương ứng |
| Mục báo cáo | 2 (phần k-NN, NB), 4 (cả 4.1–4.4), 5.2, 5.4, 6 (phần k-NN, NB), 7 (phần E6) |
| Review chéo | bạn duyệt PR của Bảo; Thành duyệt PR của bạn, kể cả PR đụng notebook |
| Tiêu chí chấm gánh chính | chất lượng phân tích (25%), hoàn thành pipeline (40%), đủ sản phẩm (10%), repo GitHub (+5%) |
| Giờ công còn lại ước tính | khoảng 42 giờ từ 06/11, cộng họp |

Mã việc `QA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `infra/QA-3.10-ban-giao-runner`.

Việc bạn nhận thêm nặng nhất ở W6, khi bạn vừa tổng hợp E6 vừa gắn tag và đóng zip. Vì vậy hai việc soát số liệu và README bản cuối có Thành làm cùng (`TH-6.9`), và notebook nên có đủ ô cho mọi đợt từ cuối W5, để W6 chỉ còn chạy.

## W3 · T2 02/11 – CN 08/11 · Dựng, cộng bàn giao từ Tuấn Anh

Mốc: M2 · CN 08/11.

- [x] `QA-3.1` `evaluation.py`, phần trên tập test: `test_scores`, `bootstrap_ci`, `mcnemar`, `final_eval`, test (PR #8)
- [x] `QA-3.2` `plotting.py`: `apply_style`, `plot_ablation`, `save_fig` (PR #8)
- [x] `QA-3.3` `encoding.py`: `onehot_min_frequency`, `ordinal`, `target`, `ordinal_nan` (PR #8)
- [x] `QA-3.4` `models_knn_nb.py`: `knn`, `gaussian_nb` (PR #8). Còn một việc từ review PR #8: GaussianNB trên one-hot cho F1-macro khoảng 0,25; ghi nhận xét này vào nháp mục 6, không cần sửa code.
- [x] `QA-3.5` `FeatureBuilder` trong `feature_engineering.py` (PR #8)
- [ ] `QA-3.6` Hồ sơ email: xuất ra PDF mọi email đã trao đổi với thầy từ 18/09, gửi Thành; gửi nhóm bản email hỏi TabNet đúng như đã gửi, để thay bản nháp ở kế hoạch Phụ lục A.2.
- [ ] `QA-3.7` Tự học · hạn CN 08/11: Müller *Categorical Variables* (PDF 226–233) và *Utilizing Expert Knowledge* (256–263); User Guide của scikit-learn, mục TargetEncoder (phần cross fitting); k-NN: Müller 49–58, Murphy §16.1 (577–580).
- [ ] `QA-3.8` Duyệt PR #15 của Bảo trong 48 giờ kể từ khi Bảo báo đã sửa (`BA-3.2`): lấy nhánh, chạy `pytest -q`, đối chiếu bảng giao diện, Approve hoặc Request changes kèm bình luận theo dòng. Ghi giờ công tuần này.
- [ ] `QA-3.9` Nhận repo · hạn CN 08/11
  1. Tuấn Anh bấm Transfer ownership sang `AnhNguyen-06`; bạn nhận trong email GitHub gửi (lời mời có hạn một ngày; quá hạn thì nhắn Tuấn Anh gửi lại).
  2. Settings → Collaborators: phải còn `thanhmcpe123` và `nnbao19` với quyền Write. Thiếu ai thì mời lại và nhắn người đó nhận.
  3. Mở PR `infra/QA-3.9-doi-chu-repo`: `REPO = "github.com/AnhNguyen-06/co3117-ml-assignment.git"` trong ô khởi động của notebook; đổi tên trong `README.md` gốc và trong mục "Cài đặt một lần" của README hướng dẫn. Thành duyệt.
  4. Run all trên Colab runtime mới với `GH_TOKEN` của bạn, `REF` là nhánh PR. Đạt thì ghi ngày, thời gian chạy, phiên bản Python và scikit-learn vào mô tả PR.
- [ ] `QA-3.10` Nắm runner · hạn CN 08/11
  1. Đọc theo thứ tự: `config.py`, `configs/kick.yaml`, `grid_expansion.py` (mỗi cấu hình là `defaults` cộng khoá của đợt), `pipeline_slots.py` (khe và mặc định), `model_registry.py` (gom `MODELS`), `experiment_runner.py` (`cv_evaluate`, `run_batch`, `run_or_load`), `results_store.py` (ghi CSV, quy tắc chạy lại dòng fallback). Chạy `pytest -q`; đọc `tests/test_runner.py` và `tests/test_pipeline_slots.py` để thấy runner được kiểm ra sao.
  2. Chạy lại E0 trên `main`: khe encoder nay có module thật nên dòng E0 sẽ tự chạy lại một lần; số phải giữ nguyên (logreg F1-macro 0,65493, ROC-AUC 0,76348). Commit `E0.csv` mới trong PR chỉ có kết quả.
  3. Viết ra ba điều bạn chưa hiểu và hỏi trong họp CN 08/11; Tuấn Anh để lại giải thích trong mô tả PR #7.
- [ ] `QA-3.11` Gửi email báo thầy nhóm còn ba người (Thành soạn, `TH-3.8`) trong luồng email cũ · ngay trong ngày nhận bản soạn, muộn nhất T3 10/11. Chép nguyên văn câu trả lời vào kế hoạch §2 và báo nhóm.

## W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng runner, `defaults` v0, LR và Random Forest có trên `main` từ CN 08/11, cùng code của chính bạn.

- [ ] `QA-4.1` E2: mã hoá nào hợp cột nhiều mức · hạn T4 11/11
  1. `grid.E2`: với các cột nhiều mức, `onehot_min_frequency` (vài ngưỡng) · `ordinal` · `target`, × {logreg, random_forest}. Cả hai mô hình đi qua cùng pipeline v0, chỉ encoder thay đổi.
  2. Ghi số cột sau mã hoá và thời gian fit; hình ablation; 3–5 câu vào bản nháp.
- [ ] `QA-4.2` E8: đặc trưng thống kê có giúp không · hạn T6 13/11
  1. `grid.E8`: bốn cấu hình (không thêm · chỉ tỉ số · chỉ thống kê nhóm · cả hai) × {logreg, random_forest}.
  2. Kiểm rò rỉ: thống kê nhóm phải tính lại trong từng fold.
  3. Hình; 3–5 câu. Đối chiếu kết quả với giả thuyết về tỉ số giá ở kế hoạch §6.4; lời giải thích tự viết, dựa trên số đo.
- [ ] `QA-4.3` E9: chọn đặc trưng · PR `feature_selection.py` muộn nhất T6 13/11, merge trước họp CN 15/11; đợt chạy hạn T7 14/11
  1. `make_selector(spec)`: `SelectKBest(mutual_info_classif, k)` với k ∈ {20, 50, 100}; `SelectFromModel` với LR phạt L1 (`solver="saga"`); `SelectFromModel` với Random Forest, ngưỡng là trung vị độ quan trọng.
  2. Với `mutual_info_classif`: runner xuất DataFrame có tên cột khi cấu hình chọn `mutual_info`; truyền `discrete_features = pipeline_slots.discrete_mask(X.columns)`, dựng trong `fit` của một transformer nhỏ. Trên ma trận thưa, hàm này coi mọi cột là rời rạc, kể cả cột số đã chuẩn hoá (kế hoạch §5.3).
  3. × {logreg, random_forest}. Báo số cột giữ lại, F1-macro, thời gian fit; bảng các cột sống sót ở cả ba cách. So với PCA của E4 (Bảo) ở bản viết W5, khi `E4.csv` đã trên `main`. E9 chỉ vào `defaults` cuối nếu thắng rõ trên CV.
- [ ] `QA-4.4` E5 cho k-NN và Naive Bayes, trên `defaults` v0 · hạn T7 14/11: k-NN dò `n_neighbors` (vd. 5, 15, 31, 51) và `weights`, chạy trên mẫu con hoặc 3 fold nếu chậm và ghi rõ điều đó; validation curve theo k. GaussianNB dò `var_smoothing`. Ghi `E5-knn.csv`, `E5-gaussian_nb.csv`.
- [ ] `QA-4.5` Nháp mục 4.4, 5.2 và 5.4 · hạn CN 15/11: gạch đầu dòng và số (quy trình đánh giá; E2, E8, E9).
- [ ] `QA-4.6` Họp M3 (CN 15/11): trình bày công đoạn của bạn và runner khoảng 15 phút.
- [ ] `QA-4.7` Tự học · hạn CN 15/11: Müller *Automatic Feature Selection* (PDF 250–255); Murphy §11.4 (415–428); NB so với LR: `discriminative-models.pdf` tr. 3–4 và 21–22, Murphy §9.4 (366–368).
- [ ] `QA-4.8` Chốt `defaults` cuối (trước là `TA-4.5`) · trong họp CN 15/11, merge ngay tối đó
  1. Đọc từ `main` lựa chọn thắng của E1a (Thành), E2, E8, E9 (bạn), E3, E4 (Bảo), theo F1-macro trung bình trên CV. Hai lựa chọn chênh nhau ít hơn một độ lệch chuẩn thì giữ lựa chọn đơn giản hơn. Đợt nào chưa có CSV trên `main` thì giữ v0 cho công đoạn ấy; đợt trễ không vào cấu hình cuối.
  2. Sửa khối `defaults` trong `kick.yaml` (ghi ngày vào dòng chú thích); ghi lý do từng khoá vào biên bản. PR này Thành duyệt ngay trong họp.
- [ ] `QA-4.9` Ô notebook cho W4 (phần tiếp của `TA-3.5`) · hạn CN 15/11
  1. Mục EDA: ô gọi các hàm của `eda.py` (lấy từ mô tả PR #12 của Thành) khi PR đó đã merge.
  2. Ô của mỗi đợt chỉ là `batch_cell("<đợt>")` (đã có cho E0, E1a, E2, E3, E4, E8, E9, E5); thêm hình bằng `plot_ablation` khi CSV có trên `main`.
  3. Đổi tên người phụ trách trong bảng ô markdown đầu và tiêu đề từng mục theo chia lại 06/11.
  4. Run all trên runtime mới: không lỗi; xoá output rồi mới commit.
- [ ] `QA-4.10` Nháp mục 4.1–4.3 (trước là `TA-4.6`) · hạn CN 15/11: repo, cấu hình, runner, pipeline nền, tái lập; sơ đồ pipeline nền. Lấy từ code bạn vừa đọc ở `QA-3.10`.

## W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối và `decision.py` (Bảo), đã có trên `main` từ ranh giới trước.

- [ ] `QA-5.1` E6 cho `knn`, `gaussian_nb` và `dummy` theo quy trình E6 chung · hạn T5 19/11. Dummy (`most_frequent` và `stratified`) không có E5 hay ngưỡng: gọi thẳng `final_eval` với ngưỡng mặc định.
- [ ] `QA-5.2` `aggregate_e6()` và `compare_with_final()` · PR muộn nhất T6 20/11, merge trước họp CN 22/11
  1. `aggregate_e6()` đọc mọi file trong `reports/results/E6/` và `preds/`, ghi `reports/results/E6_final.csv`: mỗi mô hình một dòng, F1-macro hai cột (ngưỡng mặc định và ngưỡng E10), các metric khác, CI, chi phí (thời gian fit, thời gian dự đoán, số chiều đặc trưng).
  2. McNemar giữa hai mô hình truyền thống dẫn đầu, xếp theo điểm CV ở `E5final-*.csv` chứ không theo test, so dự đoán ở ngưỡng E10; và McNemar giữa `tabnet` với mô hình truyền thống dẫn đầu. Mô hình nào chưa có file thì bỏ qua và in tên nó ra.
  3. Confusion matrix của các mô hình dẫn đầu → hình.
  4. `compare_with_final(df_rerun)`: in số vừa chạy lại cạnh `E6_final.csv`, từng mô hình, từng metric; mô hình scikit-learn phải khớp, TabNet được lệch trong mức Bảo ghi ở file của nó; lệch quá mức thì in cảnh báo rõ ràng.
  5. Thử cả hai hàm trên file của chính bạn (k-NN, NB, Dummy); hàm phải chạy đúng với bất kỳ tập mô hình nào có trong thư mục.
- [ ] `QA-5.3` Viết mục 2 (phần k-NN, NB), 4.1–4.4, 5.2, 5.4 và 6 (phần k-NN, NB) · hạn CN 22/11, gửi Bảo ghép
- [ ] `QA-5.4` Họp M4 (CN 22/11): trình bày khoảng 10 phút.
- [ ] `QA-5.5` README đủ bảy mục trừ tóm tắt kết quả (trước là `TA-5.4`; kế hoạch Phụ lục D) · hạn CN 22/11
  1. Tên môn, mã môn, học kỳ, năm học; giảng viên; thành viên (ba dòng; mỗi người tự điền họ tên, MSSV, email của mình trong tuần); mục tiêu; cách chạy (link Open in Colab, thư viện, tải dữ liệu, thời gian chạy, `FULL_RUN`); cấu trúc thư mục; link báo cáo PDF, notebook Colab, file đặc trưng.
  2. README khung do Claude soạn (đã ghi nhật ký AI): viết lại bằng lời của nhóm phần mục tiêu và cách chạy; thêm khai báo AI.
- [ ] `QA-5.6` Chuẩn bị chuyển public (trước là `TA-5.5`) · hạn CN 22/11: soát lịch sử commit xem có token, mật khẩu, file lớn hay thông tin cá nhân không muốn công khai (`git log -p | grep -n -i -E "ghp_|gho_|token|password"` rồi đọc từng chỗ khớp). Giữ `docs/huong-dan/`, vì nó là minh chứng làm việc nhóm và việc dùng AI đã khai.
- [ ] `QA-5.7` Ô notebook cho W5 · hạn CN 22/11: mục E6 (đọc `E6_final.csv`, ô đối chiếu cuối gọi `compare_with_final`), TabNet (Bảo dán ô trong PR của mình), E10 (`plot_thresholds`), lưu đặc trưng (Bảo dán ô gọi `feature_io.py`). Run all trên runtime mới; ghi thời gian chạy.

## W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11. Tuần này là chuỗi nối tiếp có giờ cố định (README hướng dẫn, mục "Phải có trên `main`").

- [ ] `QA-6.1` Tổng hợp E6 · T2 23/11, merge trước 18:00: chạy `aggregate_e6()` trên `main`, commit `E6_final.csv` và hình, báo nhóm.
- [ ] `QA-6.6` Tag `v0.9`, public, diễn tập (trước là `TA-6.1`) · T2 23/11 tối, sau khi `E6_final.csv` và hình E10 (Bảo) đã merge
  1. Settings → General → Danger Zone → Change visibility → Public. Bật bảo vệ `main`: bắt PR, một approval.
  2. Commit notebook có `REF = "v0.9"`, gắn tag `v0.9` lên chính commit đó, push tag.
  3. Diễn tập đúng đường thầy chạy: runtime mới, không secret, clone ẩn danh, Run all. Ghi thời gian chạy vào ô markdown đầu notebook; mục tiêu dưới 30 phút ở chế độ mặc định (kế hoạch §5.2).
- [ ] `QA-6.2` Viết mục 7 (phần E6) · hạn T3 24/11, 18:00, gửi Bảo
- [ ] `QA-6.3` Review chéo phần báo cáo Bảo giao · T4 25/11 – T5 26/11; sau buổi học T4 25/11, cùng cả nhóm chốt % đóng góp.
- [ ] `QA-6.7` Run all lần một (trước là `TA-6.4`) · T5 26/11: runtime mới, không secret, `REF = "main"` ở commit ứng viên. Ghi thời gian chạy; cùng Thành (`TH-6.9`) so từng số in ra với số trong báo cáo, chú thích hình ghi rõ số mẫu và metric.
- [ ] `QA-6.8` Run all lần hai và tag `v1.0` (trước là `TA-6.5`) · T6 27/11
  1. Run all lần hai như lần một. Hai lần đều đạt, và `reports/report.pdf` bản cuối của Bảo đã merge, thì đặt `REF = "v1.0"`, commit, gắn tag `v1.0` lên commit đó, push tag.
  2. Chạy thêm một lần, clone theo tag `v1.0`, để chắc chính tag chạy được.
  3. Hỏng ở bước nào thì sửa rồi gắn tag mới (`v1.0.1`); không dời tag đã push.
- [ ] `QA-6.9` README bản cuối (trước là `TA-6.6`) · T6 27/11: phiên bản thật của scikit-learn, pandas, torch, pytorch-tabnet (`pip show` trên Colab) và ngày thử; tóm tắt kết quả lấy từ `E6_final.csv` (Thành soạn đoạn này ở `TH-6.9`).
- [ ] `QA-6.10` Đóng zip (trước là `TA-6.7`) · T6 27/11, giao Thành trước 21:00
  1. Xuất nội dung của tag `v1.0` bằng `git archive` để zip khớp đúng tag, trong đó đã có `reports/report.pdf` bản cuối; tải file đặc trưng từ Release `features-v1` (Bảo) vào `features/`; nén lại, tên ví dụ `CO3117_CC02_Group09.zip`.
  2. Notebook trong zip là bản đã chạy ngày 27/11, giữ output (Colab → File → Download .ipynb), để thầy xem được kết quả cả khi chưa chạy lại.
  3. Giải nén thử vào thư mục trống: đủ `notebooks/`, `modules/`, `reports/`, `features/`; notebook mở được; `report.pdf` mở được; file đặc trưng khớp sha256 trong manifest.
- [ ] `QA-6.5` Nếu nhóm cần hỏi thầy (nơi nộp, cách quy đổi % đóng góp), gửi email trong luồng cũ ngay trong ngày Thành soạn xong.
- [ ] `QA-6.11` T7 28/11 – T2 30/11: trực sự cố (trước là `TA-6.8`). Phải sửa sau khi nộp thì gắn `v1.1`, đổi `REF`, báo Thành nộp lại.

## Checklist 10 điểm của bạn

- [ ] 40% · Mã hoá chọn được (one-hot, ordinal, target); đặc trưng thống kê đúng chữ "mean, std" của đề; chọn đặc trưng nằm trong pipeline; mọi bước chọn được bằng `kick.yaml`.
- [ ] 25% · E2, E8, E9 có CSV, hình có thanh sai số, 3–5 câu giải thích; E6 có CI bootstrap và McNemar; mọi hình vẽ từ CSV.
- [ ] 20% · Mục 2 (k-NN, NB), 4, 5.2, 5.4, 6 (k-NN, NB) đúng hạn CN 22/11; mục 7 (E6) đúng hạn T3 24/11.
- [ ] 10% · Run all trên runtime mới không lỗi, không mount Drive, dữ liệu tải từ link công khai ghi trong notebook, `FULL_RUN = False` mặc định, số in ra khớp báo cáo; zip đủ bốn thư mục.
- [ ] +5% · Repo public, README bảy mục, link repo nằm trong notebook và trong báo cáo.
- [ ] Mọi số trong báo cáo khớp `E6_final.csv` và Run all.

## Lỗi hay gặp

- Chọn mô hình, ngưỡng hay cột dựa vào test. Mỗi mô hình chỉ đánh giá trên test một lần, ở W5.
- TargetEncoder hay thống kê nhóm fit ngoài Pipeline: rò nhãn, điểm CV đẹp giả.
- `mutual_info_classif` trên ma trận thưa: coi cả cột số đã chuẩn hoá là rời rạc.
- Bootstrap trên train, hoặc trên điểm CV, thay vì trên dự đoán ở tập test.
- Tính AUC của LinearSVC từ `predict` (nhãn 0/1) thay vì từ `decision_function`.
- McNemar giữa hai mô hình được chọn theo điểm test.
- Sửa mặc định của một khe trong `pipeline_slots.py` mà không sửa `defaults` v0 (hoặc ngược lại): số chạy trước và sau khi module thật vào `main` sẽ khác nhau mà không ai biết vì sao.
- `requirements.txt` kéo NumPy về bản khác bản của Colab: Colab bắt khởi động lại runtime và Run all dừng giữa chừng.
- Để token trong notebook, hoặc in token ra output khi clone lỗi. Commit notebook còn output. Dời một tag đã push.
