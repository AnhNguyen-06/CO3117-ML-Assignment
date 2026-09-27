# Hướng dẫn công việc: Bảo

Bạn làm phần điểm cộng deep learning: pipeline TabNet (E7). Thầy đã nhận TabNet (kế hoạch §2.2, câu 14) sau khi bác MLP, vì thầy xếp MLP vào pipeline truyền thống (câu 13). Ngoài E7, bạn làm MLP trong pipeline truyền thống, ngưỡng quyết định (E10), kiểm tra chia theo thời gian, và giữ báo cáo: khung, ghép nội dung, thống nhất hình bảng, xuất PDF. Lịch, mốc, họp, quy trình và giao diện module của cả nhóm nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | pipeline deep learning TabNet (E7), ngưỡng quyết định (E10), kiểm tra chia theo thời gian |
| Mô hình | MLP (`MLPClassifier`, thuộc pipeline truyền thống), TabNet |
| Vai xuyên suốt | trưởng báo cáo: khung, ghép nội dung, thống nhất hình bảng, tài liệu tham khảo, mục khai báo AI, xuất PDF |
| File | `modules/models_mlp.py`, `modules/tabnet_pipeline.py`, `modules/decision.py`, `reports/report.pdf` |
| Mục báo cáo | trang đầu, 1, 2 (phần MLP, TabNet), 6 (phần MLP), 7 (chia theo thời gian, E10), 8, 11, References, Appendix |
| Review chéo | bạn duyệt PR của Thành; Thành duyệt PR của bạn |
| Tiêu chí chấm gánh chính | pipeline deep learning (+5%), chất lượng báo cáo (20%) |
| Giờ công ước tính | khoảng 45 giờ việc, cộng chừng 10 giờ họp (kế hoạch §8.2) |

Ba điều giữ suốt E7 (kế hoạch §3.3):

- E7 là một **pipeline** riêng theo các bước deep learning của đề §2: tiền xử lý tối thiểu → TabNet tự học biểu diễn (mỗi cột danh mục một embedding, mặt nạ chú ý chọn cột) → huấn luyện end-to-end bằng gradient descent → đánh giá bằng đúng metric và tập test của pipeline truyền thống. Không one-hot, không PCA, không đặc trưng E8.
- TabNet thua cũng là một kết quả hợp lệ. Đề cộng điểm khi pipeline deep learning được làm và đem so, không đòi nó thắng.
- Không dò TabNet bằng cách nhìn tập test. Chọn cấu hình trên tập validation cắt từ train.

Mã việc `BA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `dl/BA-2.2-tabnet-data`.

## W1 · T6 25/09 – CN 27/09 · Khởi động lại

Mốc: M0 · CN 27/09.

- [ ] `BA-1.1` Chọn nơi viết báo cáo · trình bày trong họp CN 27/09
  1. Overleaf bản miễn phí chỉ cho một người cộng tác trên mỗi project (trang giá của Overleaf, xem ngày 26/09), không đủ cho bốn người. Đề xuất: bốn người viết nháp trên Google Docs; bạn dàn trang bản cuối, bằng LaTeX trên Overleaf (một mình bạn) hoặc xuất PDF thẳng từ Google Docs.
  2. Nếu trường có Overleaf bản tổ chức cho sinh viên thì dùng nó và bỏ bước chuyển từ Google Docs.
- [ ] `BA-1.2` Khung báo cáo · hạn CN 27/09 (M0)
  1. Viết bằng tiếng Anh. Các mục theo kế hoạch §7: trang đầu, 1 Introduction, 2 Background, 3 Dataset and EDA, 4 System design, 5 Preprocessing and features, 6 Models and tuning, 7 Final evaluation, 8 Deep learning comparison, 9 Findings and limitations, 10 Teamwork, 11 AI usage statement, References, Appendix. Dưới mỗi mục ghi tên người viết chính.
  2. Quy ước hình và bảng: đánh số; chú thích nói hình chứng minh điều gì, trên bao nhiêu mẫu, đo bằng metric nào; số có độ bất định (mean ± std hoặc CI); hình sinh ra từ code trong notebook.
  3. Chia link, quyền sửa cho cả nhóm.
- [ ] `BA-1.3` Cài đặt một lần theo mục "Cài đặt một lần" của README hướng dẫn · hạn CN 27/09

## W2 · T2 28/09 – CN 04/10 · Hạ tầng, EDA phần đầu, đọc tài liệu

Mốc: M1 · T6 02/10.

- [ ] `BA-2.1` Đọc · hạn CN 04/10
  1. Arik & Pfister (2021), "TabNet: Attentive Interpretable Tabular Learning", AAAI, arXiv:1908.07442: kiến trúc, attentive transformer, sparsemax, feature transformer.
  2. README của `pytorch-tabnet` (github.com/dreamquark-ai/tabnet).
  3. Guo & Berkhahn (2016), "Entity Embeddings of Categorical Variables", arXiv:1604.06737.
  4. Deck `2. MLP.pdf`, `3. TrainingANN.pdf`.
- [ ] `BA-2.2` Phần dữ liệu của E7 trong `tabnet_pipeline.py` · hạn CN 04/10
  1. Làm sạch như pipeline truyền thống: gọi `clean` của Thành (giá 0 về NaN, bỏ WheelTypeID); trong lúc chờ thì viết tạm hai bước đó.
  2. Cột số: điền median học trên train, chuẩn hoá, thêm cờ thiếu. TabNet không nhận NaN, nên vẫn phải điền.
  3. Cột danh mục: đổi thành chỉ số nguyên học trên train; thiếu là một mức riêng; mức gặp dưới 10 lần hoặc chưa gặp dùng chung chỉ số 0 (Model còn khoảng 450 mức).
  4. Validation: 10% của phần train, có phân tầng, seed 42. Tập test là file chung `configs/split_kick.json`, chưa mở trước W8.
- [ ] `BA-2.3` Thử trên Colab · hạn CN 04/10 (kế hoạch §14, việc 10): `pip install pytorch-tabnet==4.1.0` trên runtime mới; huấn luyện thử vài epoch; ghi thời gian mỗi epoch. Máy thử ngày 25/09 (Mac giới hạn 2 luồng CPU) mất khoảng 2 giây một epoch; Colab miễn phí có thể chậm hơn.
- [ ] `BA-2.4` Đọc lại note §7, §8, §9.5, §13.6, §14.3 (cả nhóm) · hạn CN 04/10

## W3 · T2 05/10 – CN 11/10 · Pipeline nền, E0, mô hình mặc định

Mốc: M2 · CN 11/10.

- [ ] `BA-3.1` TabNet nguyên mẫu trên CPU của Colab · hạn CN 11/10 (M2): huấn luyện đủ, có dừng sớm, theo cấu hình khởi điểm ở `BA-4.1`; đo tổng thời gian và thời gian mỗi epoch, ghi vào biên bản.
- [ ] `BA-3.2` `models_mlp.py` · merge hạn T4 07/10, chạy thử qua runner trước CN 11/10
  1. Đăng ký `mlp` (`MLPClassifier`, `early_stopping=True`, `random_state=42`) theo quy ước `MODELS`, merge trước T4 07/10 để Tuấn Anh ghép vào pipeline nền (`TA-3.3`, merge T6 09/10). MLP nhận được ma trận thưa.
  2. `MLPClassifier` không có `class_weight`; cân lớp bằng `sample_weight` cân bằng truyền vào `fit`, trong Pipeline qua khoá `<tên bước>__sample_weight` (kế hoạch §6.2). Báo Tuấn Anh để runner truyền `fit_params` (`TA-2.4`). `MLPClassifier.fit` chỉ nhận `sample_weight` từ scikit-learn 1.7 (changelog 1.7 của scikit-learn): Colab có bản cũ hơn thì MLP chạy không cân lớp, ghi rõ điều đó vào báo cáo và báo nhóm.
  3. Chạy qua runner với pipeline nền.
- [ ] `BA-3.3` Tự học MLP · hạn CN 11/10: `2. MLP.pdf`, `3. TrainingANN.pdf`; Müller 118–132 (có `MLPClassifier`); Murphy §13.2 (PDF 456–467).

## W4 · T2 12/10 – CN 18/10 · Ablation đợt một

Mốc: không có.

- [ ] `BA-4.1` E7: huấn luyện đầy đủ · hạn CN 18/10
  1. Cấu hình khởi điểm (kế hoạch §6.5): `n_d = n_a = 16`, `n_steps = 4`, `gamma = 1.5`, `lambda_sparse = 1e-4`; Adam với lr 0,02, `StepLR(step_size=10, gamma=0.9)`; batch 1 024, virtual batch 128; `cat_emb_dim` bằng min(8, ⌈số mức / 2⌉); `TabNetClassifier(cat_idxs=…, cat_dims=…, cat_emb_dim=…, seed=42, device_name="cpu")`.
  2. `fit(…, weights=1)` để lấy mẫu cân bằng hai lớp; theo dõi AUC trên validation; tối đa 60 epoch, dừng khi AUC validation không tăng sau 10 epoch.
  3. `save_model` rồi `load_model`: xác suất trên validation phải trùng. Chạy hai lần cùng seed: xác suất phải trùng.
  4. Ghi mỗi lần chạy vào `reports/results/E7.csv` (metric đo trên validation).
- [ ] `BA-4.2` Nháp phần kiến trúc của mục 8 · hạn CN 18/10: sơ đồ các bước quyết định; số tham số tự đếm trên mô hình bạn huấn luyện (tổng số phần tử của các tham số trong `model.network`).

## W5 · T2 19/10 – CN 25/10 · Tuần đệm thi giữa kỳ

Mốc: không có.

- [ ] `BA-5.1` Không nhận việc mới. Để lần chạy đang dở chạy nền nếu cần, sửa lỗi nhỏ, ôn thi.

## W6 · T2 26/10 – CN 01/11 · Ablation đợt hai, chốt cấu hình nền mới

Mốc: chốt cấu hình nền mới · CN 01/11.

- [ ] `BA-6.1` E7 ablation · hạn CN 01/11: 4–6 lần chạy, mỗi lần đổi một khoá so với cấu hình khởi điểm: `n_d = n_a` ∈ {8, 32}; `n_steps` ∈ {3, 5}; embedding 1 chiều cho mọi cột; `weights=0` (không cân lớp). Chọn theo AUC và F1-macro trên validation, không nhìn test.
- [ ] `BA-6.2` Kiểm tra chia theo thời gian, bản chạy trong phần train · hạn CN 01/11
  1. Trong phần train: fit trên xe mua trước 01/07/2010, đánh giá trên xe mua từ 01/07/2010 trở đi (kế hoạch §5.4 bước 7), với pipeline nền và hai mô hình LR, Random Forest.
  2. So với điểm CV của cách chia ngẫu nhiên. Bản cuối chạy ở W8 (`BA-8.3`).
- [ ] `BA-6.3` Khung `decision.py` · hạn CN 01/11: `oof_scores(pipe, X, y, cv_cfg, fit_params=None)` (`cross_val_predict` với `method` đúng thang điểm của mô hình, `predict_proba` hay `decision_function`; `fit_params` đưa vào qua tham số `params`, để MLP được cân lớp bằng `sample_weight` như lúc CV) và `best_threshold` (ngưỡng tối đa F1-macro trên điểm out-of-fold).

## W7 · T2 02/11 – CN 08/11 · Dò siêu tham số, chọn đặc trưng, xong TabNet

Mốc: M3 · CN 08/11.

- [ ] `BA-7.1` E5 cho MLP · hạn CN 08/11: `hidden_layer_sizes` (vd. (64,), (128, 64)), `alpha` ∈ {1e-4, 1e-3, 1e-2}; `sample_weight` cân bằng; gửi Quang Anh cấu hình tốt nhất.
- [ ] `BA-7.2` E7 xong · hạn CN 08/11
  1. Đường loss train và AUC validation theo epoch (`model.history`).
  2. Độ quan trọng đặc trưng toàn cục (`feature_importances_`), để W8 đặt cạnh các cột sống sót ở E9 và permutation importance của E6.
  3. Mặt nạ `explain()` của vài xe kick.
  4. Hình 2-D (PCA) của embedding cột Make.
  5. Lưu `.npy` qua `feature_io.py`, kèm manifest: biểu diễn học được (đầu vào của lớp `final_mapping`, lấy bằng forward hook), ma trận embedding, mặt nạ. Chúng cũng là file đặc trưng nộp kèm (kế hoạch §5.5).
  6. Ghi cấu hình TabNet cuối vào khối `tabnet` của `configs/kick.yaml` (khối của bạn), để Run all đọc lại; báo Quang Anh.
- [ ] `BA-7.3` (có thì tốt) Đưa biểu diễn TabNet vào LR và Random Forest, xem đặc trưng mạng học được có giúp mô hình truyền thống không. Đo trên tập validation giữ riêng: TabNet chỉ học trên phần còn lại của train, rồi LR, RF fit trên biểu diễn của phần đó và chấm trên validation. Đừng CV trên chính các dòng TabNet đã học, vì nhãn của chúng đã đi vào biểu diễn và điểm sẽ đẹp giả. Trễ thì cắt việc này trước.
- [ ] `BA-7.4` Họp M3 (CN 08/11): trình bày công đoạn của bạn khoảng 10 phút; bản nháp các mục của bạn đã có gạch đầu dòng và số.

## W8 · T2 09/11 – CN 15/11 · Đánh giá cuối trên test, đóng băng code

Mốc: M4 · CN 15/11.

- [ ] `BA-8.1` E10: ngưỡng quyết định · hạn T4 11/11, vì Quang Anh cần cho bảng E6
  1. Với cấu hình tốt nhất của từng mô hình vào E6: lấy điểm out-of-fold trên train (MLP kèm `sample_weight`), chọn ngưỡng tối đa F1-macro theo đúng thang điểm của mô hình (xác suất hay `decision_function`). Không chọn ngưỡng trên test.
  2. Đường precision–recall có đánh dấu ngưỡng đã chọn → hình.
  3. Lưu các ngưỡng vào `reports/results/E10_thresholds.csv` (mô hình, thang điểm, ngưỡng), để Run all đọc lại, rồi báo Quang Anh.
  4. Có thì tốt: chi phí giả định cho hai loại lỗi; hiệu chỉnh xác suất bằng `CalibratedClassifierCV` bọc cả Pipeline, không bọc riêng mô hình (kế hoạch §5.4 bước 8).
- [ ] `BA-8.2` So E7 với pipeline truyền thống trên test · hạn T6 13/11
  1. TabNet cấu hình cuối huấn luyện lại trên train (validation cắt từ train), đánh giá đúng một lần trên test với cùng bộ metric; ngưỡng chọn trên validation, giống cách làm của E10.
  2. CI bootstrap; McNemar với mô hình truyền thống tốt nhất, cả hai ở ngưỡng chọn theo E10 (dự đoán do Quang Anh gửi T4 11/11); so thêm với MLP của E5.
  3. Gửi Quang Anh số liệu để vào bảng so sánh cuối, kèm mức lệch cho phép của TabNet khi Run all huấn luyện lại (đo bằng vài lần chạy lại cùng seed), để ghi vào `E6_final.csv` (`TA-8.3`).
  4. PR kèm các ô notebook của E7, E10 và kiểm tra chia theo thời gian, merge trước 17:00 CN 15/11 để Tuấn Anh kịp gắn tag `v0.9` và diễn tập (`TA-8.2`).
- [ ] `BA-8.3` Kiểm tra chia theo thời gian, bản cuối · hạn CN 15/11: chạy lại `BA-6.2` trên toàn bộ dữ liệu theo đúng kế hoạch §5.4 bước 7 (huấn luyện trên xe mua trước 01/07/2010, kiểm trên xe mua từ 01/07 tới 30/12/2010, chiếm 26,7% số dòng) với cấu hình cuối. Báo cáo như một phép kiểm riêng, không dùng nó để chọn gì.
- [ ] `BA-8.4` Viết mục 8 · hạn CN 15/11: kiến trúc; đường loss; so với pipeline truyền thống tốt nhất và với MLP; mặt nạ chú ý so với E9; chi phí; khi nào đáng dùng. TabNet thua thì nói thẳng và đối chiếu Shwartz-Ziv & Armon (2022), "Tabular data: Deep learning is not all you need", *Information Fusion*, arXiv:2106.03253. Tự đọc phần thí nghiệm và kết luận của bài trước khi dẫn; đoạn tóm tắt ở kế hoạch §6.5 soạn với Claude, không dùng thay bài gốc.

## W9 · T2 16/11 – CN 22/11 · Viết và ghép báo cáo

Mốc: M5 · CN 22/11.

- [ ] `BA-9.1` Viết các mục của bạn · hạn T6 20/11
  1. Trang đầu: tên nhóm, thành viên, link repo GitHub và link notebook Colab (đề §5 đòi link GitHub nằm trong báo cáo).
  2. Mục 1; mục 2 (phần MLP, TabNet); mục 6 (phần MLP); mục 7 (chia theo thời gian, E10).
  3. Mục 11, khai báo AI, lấy từ `reports/evidence/ai-usage-log.md`; ghi cả vào References, vì đề cương §5.4 đòi khai "trong phần tài liệu tham khảo hoặc ghi chú".
  4. References; Appendix (bảng cấu hình đầy đủ).
- [ ] `BA-9.2` Ghép báo cáo · hạn CN 22/11 (M5)
  1. Nhận các mục của ba người (hạn T6 20/11); thống nhất thuật ngữ, ký hiệu, hình, bảng, trích dẫn.
  2. Phân review chéo: mỗi mục có một người không phải tác giả đọc.
  3. Kiểm quy tắc hình bảng ở `BA-1.2`; mọi số khớp CSV.
- [ ] `BA-9.3` Họp M5 (CN 22/11): trình bày khoảng 10 phút; chốt bảng đóng góp cùng cả nhóm.

## W10 · T2 23/11 – CN 29/11 · Chạy thử cuối, đóng gói, nộp

Mốc: M6 · T6 27/11; nộp T7 28/11.

- [ ] `BA-10.1` PDF cuối · hạn T4 25/11: xuất `reports/report.pdf`, mở PR để nó nằm trong tag `v1.0`, báo Tuấn Anh.
- [ ] `BA-10.2` T5 26/11 – T6 27/11: Run all in ra số khác báo cáo thì sửa báo cáo ngay trong ngày, xuất lại PDF và merge trước khi Tuấn Anh gắn tag `v1.0` (T6 27/11, `TA-10.2`).

## Checklist 10 điểm của bạn

- [ ] +5% · E7 là pipeline riêng theo các bước deep learning của đề §2, đánh giá trên cùng tập test, cùng metric, có CI và McNemar với pipeline truyền thống tốt nhất.
- [ ] 20% · Báo cáo đủ mục; trang đầu có link GitHub và link Colab; hình có chú thích tự đọc được; có bảng phân công và % đóng góp; khai báo AI ở mục riêng và trong References.
- [ ] 25% · E10 chọn ngưỡng trên điểm out-of-fold, có đường precision–recall; kiểm tra chia theo thời gian được so với chia ngẫu nhiên.
- [ ] 10% · Biểu diễn TabNet, embedding, mặt nạ lưu `.npy` kèm manifest.
- [ ] Mục 1, 2 (MLP, TabNet), 6 (MLP), 7, 8, 11 đúng hạn; `report.pdf` giao Tuấn Anh trước T4 25/11.

## Lỗi hay gặp

- Dò E7 bằng cách nhìn tập test tới khi TabNet thắng: rò rỉ.
- Đưa NaN vào TabNet: phải điền trước.
- Học chỉ số danh mục trên toàn bộ dữ liệu thay vì chỉ trên train.
- So điểm validation của TabNet với điểm CV của mô hình khác: phải so trên cùng tập test ở E6.
- Run all huấn luyện lại TabNet, và số có thể lệch nếu Colab đổi phiên bản torch; notebook in kèm số của báo cáo và mức lệch cho phép (kế hoạch §5.2).
- Gọi MLP là pipeline deep learning trong báo cáo, trong khi thầy đã xếp nó vào pipeline truyền thống.
