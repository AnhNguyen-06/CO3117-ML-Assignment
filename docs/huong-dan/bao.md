# Hướng dẫn công việc: Bảo

Bạn làm phần điểm cộng deep learning: pipeline TabNet (E7). Thầy đã nhận TabNet (kế hoạch §2.2, câu 14) sau khi bác MLP, vì thầy xếp MLP vào pipeline truyền thống (câu 13). Ngoài E7, bạn làm MLP trong pipeline truyền thống, công cụ chọn ngưỡng quyết định (E10) mà cả nhóm dùng, và giữ báo cáo: khung, ghép nội dung, thống nhất hình bảng, xuất PDF. Lịch, luật ranh giới tuần, mốc, họp, quy trình, giao diện module và quy trình E6 chung nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | pipeline deep learning TabNet (E7), ngưỡng quyết định (E10: `decision.py` và hình tổng hợp); kiểm tra chia theo thời gian bỏ ngày 18/10, cùng phần "có thì tốt" |
| Mô hình | MLP (`MLPClassifier`, thuộc pipeline truyền thống), TabNet |
| Vai xuyên suốt | trưởng báo cáo: khung, ghép nội dung, thống nhất hình bảng, tài liệu tham khảo, mục khai báo AI, xuất PDF |
| File | `modules/models_mlp.py`, `modules/tabnet_pipeline.py`, `modules/decision.py`, `tests/test_decision.py`, `reports/report.pdf` |
| Mục báo cáo | trang đầu, 1, 2 (phần MLP, TabNet), 6 (phần MLP), 7 (phần E10), 8, 11, References, Appendix |
| Review chéo | bạn duyệt PR của Thành; Thành duyệt PR của bạn |
| Tiêu chí chấm gánh chính | pipeline deep learning (+5%), chất lượng báo cáo (20%) |
| Giờ công ước tính | khoảng 40 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Ba điều giữ suốt E7 (kế hoạch §3.3):

- E7 là một **pipeline** riêng theo các bước deep learning của đề §2: tiền xử lý tối thiểu → TabNet tự học biểu diễn (mỗi cột danh mục một embedding, mặt nạ chú ý chọn cột) → huấn luyện end-to-end bằng gradient descent → đánh giá bằng đúng metric và tập test của pipeline truyền thống. Không one-hot, không PCA, không đặc trưng E8.
- TabNet thua cũng là một kết quả hợp lệ. Đề cộng điểm khi pipeline deep learning được làm và đem so, không đòi nó thắng.
- Không dò TabNet bằng cách nhìn tập test. Chọn cấu hình trên tập validation cắt từ train.

Mã việc `BA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `dl/BA-3.3-tabnet`.

E7 chỉ cần `load_kick`, `holdout_split` và `clean`, nên phần lớn việc của bạn không phụ thuộc ai. `clean` nằm ở PR #1 của Thành; tới khi nó merge, dùng bản chép đang có trên nhánh `bao`, rồi chuyển sang bản trên `main` và chạy lại lần huấn luyện chính.

## W1–W2 (lịch 18/10): đã làm và chuyển mã

| Mã cũ | Việc | Tình trạng 31/10 |
|---|---|---|
| `BA-1.1` | duyệt PR #1 của Thành | chưa có review của bạn; Tuấn Anh đã review ngày 31/10 → `BA-3.1` |
| `BA-1.2` | khung báo cáo | link không nằm trong repo; có rồi thì tick `BA-3.6` và gửi lại link trong họp CN 01/11 |
| `BA-1.3`, `BA-2.2` | `models_mlp.py`, kiểm `sample_weight` | có trên nhánh `bao`, chưa có PR → `BA-3.2` |
| `BA-1.4`, `BA-1.5`, `BA-2.1` | phần dữ liệu E7, cài trên Colab, nguyên mẫu | → `BA-3.3` |
| `BA-1.6` | đọc bài TabNet | → `BA-3.7` |
| `BA-2.3` | nháp mục 1 | → `BA-4.4` |

## W3 · T2 02/11 – CN 08/11 · Dựng: mỗi người tự kiểm module của mình

Mốc: M2 · CN 08/11. Tuần này bạn chỉ cần `data_download.py` (đã có trên `main`), scikit-learn, `pytorch-tabnet` và code của chính bạn. `models_mlp.py`, `decision.py` và link khung báo cáo phải có trước họp CN 08/11, vì ba người kia dùng chúng từ W4.

- [ ] `BA-3.1` Duyệt PR #1 của Thành trong 48 giờ kể từ khi Thành báo đã sửa theo review 31/10: lấy nhánh `prep/TH-2.3-cleaning-missing`, chạy `python -m pytest -q`, đối chiếu với bảng giao diện trong README hướng dẫn, Approve hoặc Request changes trên GitHub kèm bình luận theo dòng. Lượt review trên GitHub cũng là minh chứng làm việc nhóm.
- [ ] `BA-3.2` PR `models_mlp.py` · mở muộn nhất T5 05/11
  1. Tách PR chỉ gồm `models_mlp.py`: bỏ bản chép `cleaning.py`, `missing.py` khỏi PR, vì hai file đó thuộc PR #1.
  2. Đăng ký `mlp` (`MLPClassifier`, `early_stopping=True`, `random_state=42`) theo quy ước `MODELS`, kèm khoá `"fit_params": get_mlp_fit_params` (hàm `y -> {"model__sample_weight": ...}`); runner gọi hàm này trên phần train rồi cắt theo fold, test `test_fit_params_reach_the_model_in_every_fold` chứng minh đường đi. Colab đang chạy scikit-learn 1.6.1, chưa nhận `sample_weight` ở `MLPClassifier.fit`, nên chốt trước cách cân lớp khi bản đó chưa có (vd. `pip install -U scikit-learn` ở ô khởi động, hoặc oversampling). MLP nhận được ma trận thưa.
  3. `MLPClassifier` không có `class_weight`; cân lớp bằng `sample_weight` cân bằng truyền vào `fit`, trong Pipeline qua khoá `<tên bước>__sample_weight` (kế hoạch §6.2). Thử bằng một `Pipeline` scikit-learn thường, không cần runner. `MLPClassifier.fit` chỉ nhận `sample_weight` từ scikit-learn 1.7, mà ảnh chụp gói của Colab ngày 03/10 có 1.6.1: xem bản trên Colab; còn cũ thì báo Tuấn Anh để cân nhắc ghim scikit-learn 1.7 trong `requirements.txt`, hoặc MLP chạy không cân lớp và ghi rõ vào báo cáo.
- [ ] `BA-3.3` `tabnet_pipeline.py` và E7 huấn luyện đầy đủ · hạn CN 08/11
  1. Làm sạch như pipeline truyền thống bằng `clean` (xem đoạn đầu file).
  2. Cột số: điền median học trên train, chuẩn hoá, thêm cờ thiếu. TabNet không nhận NaN, nên vẫn phải điền.
  3. Cột danh mục: đổi thành chỉ số nguyên học trên train; thiếu là một mức riêng; mức gặp dưới 10 lần hoặc chưa gặp dùng chung chỉ số 0 (Model còn khoảng 450 mức).
  4. Validation: 10% của phần train, có phân tầng, seed 42. Tập test là file chung `configs/split_kick.json`, chưa mở trước W5.
  5. Trên Colab runtime mới: `pip install pytorch-tabnet==4.1.0`; đo thời gian mỗi epoch. Máy thử ngày 25/09 (Mac giới hạn 2 luồng CPU) mất khoảng 2 giây một epoch; Colab miễn phí có thể chậm hơn.
  6. Cấu hình khởi điểm (kế hoạch §6.5): `n_d = n_a = 16`, `n_steps = 4`, `gamma = 1.5`, `lambda_sparse = 1e-4`; Adam với lr 0,02, `StepLR(step_size=10, gamma=0.9)`; batch 1 024, virtual batch 128; `cat_emb_dim` bằng min(8, ⌈số mức / 2⌉); `TabNetClassifier(cat_idxs=…, cat_dims=…, cat_emb_dim=…, seed=42, device_name="cpu")`.
  7. `fit(…, weights=1)` để lấy mẫu cân bằng hai lớp; theo dõi AUC trên validation; tối đa 60 epoch, dừng khi AUC validation không tăng sau 10 epoch.
  8. `save_model` rồi `load_model`: xác suất trên validation phải trùng. Chạy hai lần cùng seed: xác suất phải trùng.
  9. Ghi mỗi lần chạy vào `reports/results/E7.csv` (metric đo trên validation, cùng tên metric với runner).
- [ ] `BA-3.4` E7 ablation · hạn CN 08/11: 4–6 lần chạy, mỗi lần đổi một khoá so với cấu hình khởi điểm: `n_d = n_a` ∈ {8, 32}; `n_steps` ∈ {3, 5}; embedding 1 chiều cho mọi cột; `weights=0` (không cân lớp). Chọn theo AUC và F1-macro trên validation, không nhìn test. Trễ thì cắt việc này trước (README hướng dẫn, thứ tự cắt).
- [ ] `BA-3.5` `decision.py` · PR muộn nhất T6 06/11, merge trước họp CN 08/11, vì cả nhóm dùng ở W5
  1. `oof_scores(pipe, X, y, cv_cfg, fit_params=None)`: `cross_val_predict` với `method` đúng thang điểm của mô hình (`predict_proba` lấy cột 1, hay `decision_function`); `fit_params` đưa vào qua tham số `params`, để MLP được cân lớp bằng `sample_weight` như lúc CV.
  2. `best_threshold(y, scores)`: ngưỡng tối đa F1-macro trên điểm out-of-fold; trả cả ngưỡng và F1-macro tại đó.
  3. Một hàm ghi `reports/results/E10/<mô hình>.csv` (tên mô hình, thang điểm, ngưỡng, F1-macro out-of-fold, và các điểm out-of-fold kèm nhãn), để mỗi người gọi ở bước 3 của quy trình E6 chung.
  4. `tests/test_decision.py`: trên dữ liệu giả, ngưỡng tìm được cho F1-macro không thấp hơn ngưỡng mặc định; thang `decision_function` cho ngưỡng quanh 0 chứ không quanh 0,5.
- [ ] `BA-3.6` Khung báo cáo · hạn CN 08/11, gửi link trong họp, vì cả nhóm viết nháp từ W4
  1. Overleaf bản miễn phí chỉ cho một người cộng tác trên mỗi project. Bốn người viết nháp trên Google Docs; bạn dàn trang bản cuối, bằng LaTeX trên Overleaf (một mình bạn) hoặc xuất PDF thẳng từ Google Docs.
  2. Viết bằng tiếng Anh. Các mục theo kế hoạch §7: trang đầu, 1 Introduction, 2 Background, 3 Dataset and EDA, 4 System design, 5 Preprocessing and features, 6 Models and tuning, 7 Final evaluation, 8 Deep learning comparison, 9 Findings and limitations, 10 Teamwork, 11 AI usage statement, References, Appendix. Dưới mỗi mục ghi tên người viết chính và hạn (CN 22/11 cho mục 1–6 và 11; T3 24/11, 18:00 cho mục 7–10).
  3. Quy ước hình và bảng: đánh số; chú thích nói hình chứng minh điều gì, trên bao nhiêu mẫu, đo bằng metric nào; số có độ bất định (mean ± std hoặc CI); hình sinh ra từ code trong notebook.
  4. Chia link, quyền sửa cho cả nhóm.
- [ ] `BA-3.7` Đọc · hạn CN 08/11: Arik & Pfister (2021), "TabNet: Attentive Interpretable Tabular Learning", AAAI, arXiv:1908.07442; README của `pytorch-tabnet` (github.com/dreamquark-ai/tabnet); Guo & Berkhahn (2016), "Entity Embeddings of Categorical Variables", arXiv:1604.06737.

## W4 · T2 09/11 – CN 15/11 · Chạy trên CV, cấu hình nền v0

Mốc: M3 · CN 15/11. Tuần này bạn dùng runner và `defaults` v0 có trên `main` từ CN 08/11, cùng code của chính bạn.

- [ ] `BA-4.1` E5 cho MLP, trên `defaults` v0 · hạn T7 14/11: `hidden_layer_sizes` (vd. (64,), (128, 64)), `alpha` ∈ {1e-4, 1e-3, 1e-2}; `sample_weight` cân bằng qua `fit_params` của runner; kiểm `sample_weight` thật sự tới được `MLPClassifier.fit`. Ghi `E5-mlp.csv`.
- [ ] `BA-4.2` E7 xong · hạn CN 15/11
  1. PR #1 đã merge thì chạy lại lần huấn luyện chính bằng `clean` trên `main`; chưa merge thì giữ bản chép và ghi vào `notes` của `E7.csv`.
  2. Đường loss train và AUC validation theo epoch (`model.history`).
  3. Độ quan trọng đặc trưng toàn cục (`feature_importances_`), để W6 đặt cạnh các cột sống sót ở E9 và permutation importance của E6.
  4. Mặt nạ `explain()` của vài xe kick.
  5. Hình 2-D (PCA) của embedding cột Make.
  6. Ghi cấu hình TabNet cuối vào khối `tabnet` của `configs/kick.yaml` (khối của bạn), để Run all đọc lại; merge `tabnet_pipeline.py` bản cuối trước họp CN 15/11.
- [ ] `BA-4.3` Nháp phần kiến trúc của mục 8 · hạn CN 15/11: sơ đồ các bước quyết định; số tham số tự đếm trên mô hình bạn huấn luyện (tổng số phần tử của các tham số trong `model.network`).
- [ ] `BA-4.4` Nháp mục 1 · hạn CN 15/11: bài toán Kick, mục tiêu, cấu trúc báo cáo; phần đóng góp điền sau E6.
- [ ] `BA-4.5` Họp M3 (CN 15/11): trình bày công đoạn của bạn khoảng 10 phút.

## W5 · T2 16/11 – CN 22/11 · Lên tập test, đóng băng code

Mốc: M4 · CN 22/11. Tuần này bạn dùng `defaults` cuối, `final_eval` (Quang Anh) và `feature_io.py` (Tuấn Anh), đều đã có trên `main` từ CN 15/11.

- [ ] `BA-5.1` E6 cho `mlp` theo quy trình E6 chung ở README hướng dẫn · hạn T4 18/11: năm bước, `sample_weight` cân bằng ở cả E5final, E10 và `final_eval`.
- [ ] `BA-5.2` TabNet trên test · hạn T6 20/11
  1. Cấu hình cuối huấn luyện lại trên train (validation cắt từ train); ngưỡng chọn trên điểm validation bằng `best_threshold`, ghi `E10/tabnet.csv`.
  2. Đánh giá đúng một lần trên test với cùng bộ metric: ghi `E6/tabnet.csv` và `preds/tabnet.csv` đúng định dạng của `final_eval`, để `aggregate_e6` của Quang Anh gom được và tự chạy McNemar với mô hình truyền thống dẫn đầu.
  3. Đo mức lệch cho phép khi Run all huấn luyện lại (vài lần chạy lại cùng seed), ghi vào `E6/tabnet.csv` để `compare_with_final` dùng.
- [ ] `BA-5.3` Lưu biểu diễn TabNet qua `feature_io.py` · hạn CN 22/11: biểu diễn học được (đầu vào của lớp `final_mapping`, lấy bằng forward hook), ma trận embedding, mặt nạ; `.npy` kèm manifest. Chúng cũng là file đặc trưng nộp kèm (kế hoạch §5.5).
- [ ] `BA-5.4` `plot_thresholds()` trong `decision.py` · PR muộn nhất T6 20/11, merge trước họp CN 22/11
  1. Đọc mọi file trong `reports/results/E10/`; vẽ đường precision–recall của từng mô hình, đánh dấu ngưỡng mặc định và ngưỡng đã chọn; bảng ngưỡng.
  2. Thử trên file của chính bạn (`mlp`, `tabnet`); hàm phải chạy đúng với bất kỳ tập mô hình nào có trong thư mục.
- [ ] `BA-5.5` Viết các mục của bạn · hạn CN 22/11
  1. Trang đầu: tên nhóm, thành viên, link repo GitHub và link notebook Colab (đề §5 đòi link GitHub nằm trong báo cáo).
  2. Mục 1; mục 2 (phần MLP, TabNet); mục 6 (phần MLP).
  3. Mục 11, khai báo AI, lấy từ `reports/evidence/ai-usage-log.md`; ghi cả vào References, vì đề cương §5.4 đòi khai "trong phần tài liệu tham khảo hoặc ghi chú".
  4. References; Appendix (bảng cấu hình đầy đủ).
- [ ] `BA-5.6` Họp M4 (CN 22/11): nhận mục 1–6 và 11 của ba người, bắt đầu thống nhất thuật ngữ, ký hiệu, hình, bảng, trích dẫn; trình bày khoảng 10 phút.

## W6 · T2 23/11 – CN 29/11 · Tổng hợp, chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: v0.9 · T2 23/11; M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `BA-6.1` Hình E10 · T2 23/11, merge trước 18:00: chạy `plot_thresholds()` trên `main` (đã có file của cả bốn người từ CN 22/11), commit hình và bảng ngưỡng. Tuấn Anh chờ PR này để gắn tag `v0.9`.
- [ ] `BA-6.2` Viết mục 7 (phần E10) và mục 8 · hạn T3 24/11, dùng `E6_final.csv` có trên `main` từ 18:00 T2
  1. Mục 8: kiến trúc; đường loss; so với pipeline truyền thống tốt nhất và với MLP; mặt nạ chú ý so với E9; chi phí; khi nào đáng dùng.
  2. TabNet thua thì nói thẳng và đối chiếu Shwartz-Ziv & Armon (2022), "Tabular data: Deep learning is not all you need", *Information Fusion*, arXiv:2106.03253. Tự đọc phần thí nghiệm và kết luận của bài trước khi dẫn; đoạn tóm tắt ở kế hoạch §6.5 soạn với Claude, không dùng thay bài gốc.
- [ ] `BA-6.3` Ghép báo cáo · hạn T4 25/11 (M5)
  1. Nhận mục 9 (Tuấn Anh), 10 không có cột % (Thành), phần E6 của mục 7 (Quang Anh) lúc 18:00 T3 24/11.
  2. Phân review chéo, T4 25/11 – T5 26/11: mỗi mục có một người không phải tác giả đọc.
  3. Kiểm quy tắc hình bảng ở `BA-3.6`; mọi số khớp `E6_final.csv` và các CSV khác.
  4. Sau buổi học T4 25/11, cả nhóm chốt % đóng góp; Thành gửi cột % của mục 10 tối đó.
- [ ] `BA-6.4` PDF cuối · hạn T5 26/11, 20:00: xuất `reports/report.pdf`, mở PR để nó nằm trong tag `v1.0`, báo Tuấn Anh.
- [ ] `BA-6.5` T6 27/11: Run all in ra số khác báo cáo thì sửa báo cáo ngay trong buổi sáng, xuất lại PDF và merge trước khi Tuấn Anh gắn tag `v1.0`.

## Checklist 10 điểm của bạn

- [ ] +5% · E7 là pipeline riêng theo các bước deep learning của đề §2, đánh giá trên cùng tập test, cùng metric, có CI và McNemar với pipeline truyền thống tốt nhất.
- [ ] 20% · Báo cáo đủ mục; trang đầu có link GitHub và link Colab; hình có chú thích tự đọc được; có bảng phân công và % đóng góp; khai báo AI ở mục riêng và trong References.
- [ ] 25% · E10 chọn ngưỡng trên điểm out-of-fold, có đường precision–recall cho mọi mô hình.
- [ ] 10% · Biểu diễn TabNet, embedding, mặt nạ lưu `.npy` kèm manifest.
- [ ] Mục 1, 2 (MLP, TabNet), 6 (MLP), 11 đúng hạn CN 22/11; mục 7 (E10), 8 đúng hạn T3 24/11; `report.pdf` giao Tuấn Anh trước 20:00 T5 26/11.

## Lỗi hay gặp

- Dò E7 bằng cách nhìn tập test tới khi TabNet thắng: rò rỉ.
- Đưa NaN vào TabNet: phải điền trước.
- Học chỉ số danh mục trên toàn bộ dữ liệu thay vì chỉ trên train.
- So điểm validation của TabNet với điểm CV của mô hình khác: phải so trên cùng tập test ở E6.
- Run all huấn luyện lại TabNet, và số có thể lệch nếu Colab đổi phiên bản torch; notebook in kèm số của báo cáo và mức lệch cho phép (kế hoạch §5.2).
- Gọi MLP là pipeline deep learning trong báo cáo, trong khi thầy đã xếp nó vào pipeline truyền thống.
