# Hướng dẫn công việc: Bảo

Bạn làm phần điểm cộng deep learning: pipeline TabNet (E7). Thầy đã nhận TabNet (kế hoạch §2.2, câu 14) sau khi bác MLP, vì thầy xếp MLP vào pipeline truyền thống (câu 13). Ngoài E7, bạn làm MLP trong pipeline truyền thống, ngưỡng quyết định (E10), và giữ báo cáo: khung, ghép nội dung, thống nhất hình bảng, xuất PDF. Lịch, mốc, họp, quy trình và giao diện module của cả nhóm nằm ở [README hướng dẫn](README.md).

| | |
|---|---|
| Công đoạn | pipeline deep learning TabNet (E7), ngưỡng quyết định (E10); kiểm tra chia theo thời gian bỏ ngày 18/10, cùng phần "có thì tốt" |
| Mô hình | MLP (`MLPClassifier`, thuộc pipeline truyền thống), TabNet |
| Vai xuyên suốt | trưởng báo cáo: khung, ghép nội dung, thống nhất hình bảng, tài liệu tham khảo, mục khai báo AI, xuất PDF |
| File | `modules/models_mlp.py`, `modules/tabnet_pipeline.py`, `modules/decision.py`, `reports/report.pdf` |
| Mục báo cáo | trang đầu, 1, 2 (phần MLP, TabNet), 6 (phần MLP), 7 (phần E10), 8, 11, References, Appendix |
| Review chéo | bạn duyệt PR của Thành; Thành duyệt PR của bạn |
| Tiêu chí chấm gánh chính | pipeline deep learning (+5%), chất lượng báo cáo (20%) |
| Giờ công ước tính | khoảng 40 giờ việc, cộng chừng 6 giờ họp (kế hoạch §8.2) |

Ba điều giữ suốt E7 (kế hoạch §3.3):

- E7 là một **pipeline** riêng theo các bước deep learning của đề §2: tiền xử lý tối thiểu → TabNet tự học biểu diễn (mỗi cột danh mục một embedding, mặt nạ chú ý chọn cột) → huấn luyện end-to-end bằng gradient descent → đánh giá bằng đúng metric và tập test của pipeline truyền thống. Không one-hot, không PCA, không đặc trưng E8.
- TabNet thua cũng là một kết quả hợp lệ. Đề cộng điểm khi pipeline deep learning được làm và đem so, không đòi nó thắng.
- Không dò TabNet bằng cách nhìn tập test. Chọn cấu hình trên tập validation cắt từ train.

Mã việc `BA-<tuần>.<số>` dùng trong tin nhắn việc đầu tuần, tên nhánh và mô tả PR, ví dụ nhánh `dl/BA-1.4-tabnet-data`.

## W1 · T2 19/10 – CN 25/10 · Khởi động lại, hạ tầng

Mốc: M0 · T4 21/10; M1 · CN 25/10.

- [ ] `BA-1.1` Duyệt PR #1 của Thành (`cleaning.py`, `missing.py`) · hạn **T3 20/10**, vì PR phải merge trước T4 21/10
  1. PR mở từ 05/10 và đã nhờ bạn duyệt. Lấy nhánh `prep/TH-2.3-cleaning-missing`, chạy `python -m pytest -q` từ gốc repo (thử ngày 18/10: qua 3/3). `pytest -q` không có `python -m` thì báo không tìm thấy `modules`; đó là việc của Tuấn Anh (`TA-1.2`), không chặn PR này.
  2. Đối chiếu với bảng giao diện trong README hướng dẫn: `clean` không học gì từ dữ liệu; tham số và tên imputer đúng như bảng; giữ tên cột gõ sai của dữ liệu gốc.
  3. Góp ý ngay trên GitHub (Approve hoặc Request changes, kèm bình luận theo dòng): mô tả PR phải điền mã việc và ngày thử trên Colab; còn thiếu test cho `zero_price_as_missing=False` (`TH-1.1`). Lượt review trên GitHub cũng là minh chứng làm việc nhóm.
- [ ] `BA-1.2` Khung báo cáo · hạn T4 21/10, trình bày trong buổi họp
  1. Overleaf bản miễn phí chỉ cho một người cộng tác trên mỗi project, không đủ cho bốn người. Bốn người viết nháp trên Google Docs; bạn dàn trang bản cuối, bằng LaTeX trên Overleaf (một mình bạn) hoặc xuất PDF thẳng từ Google Docs. Nếu trường có Overleaf bản tổ chức cho sinh viên thì dùng nó và bỏ bước chuyển.
  2. Viết bằng tiếng Anh. Các mục theo kế hoạch §7: trang đầu, 1 Introduction, 2 Background, 3 Dataset and EDA, 4 System design, 5 Preprocessing and features, 6 Models and tuning, 7 Final evaluation, 8 Deep learning comparison, 9 Findings and limitations, 10 Teamwork, 11 AI usage statement, References, Appendix. Dưới mỗi mục ghi tên người viết chính và hạn nộp mục (T6 20/11 cho mục 1–6 và 11; T2 23/11 cho mục 7–10).
  3. Quy ước hình và bảng: đánh số; chú thích nói hình chứng minh điều gì, trên bao nhiêu mẫu, đo bằng metric nào; số có độ bất định (mean ± std hoặc CI); hình sinh ra từ code trong notebook.
  4. Chia link, quyền sửa cho cả nhóm.
- [ ] `BA-1.3` `models_mlp.py` · merge hạn CN 25/10, chạy thử qua runner trước T7 31/10
  1. Đăng ký `mlp` (`MLPClassifier`, `early_stopping=True`, `random_state=42`) theo quy ước `MODELS`. MLP nhận được ma trận thưa.
  2. `MLPClassifier` không có `class_weight`; cân lớp bằng `sample_weight` cân bằng truyền vào `fit`, trong Pipeline qua khoá `<tên bước>__sample_weight` (kế hoạch §6.2). Báo Tuấn Anh để runner truyền `fit_params` (`TA-1.6`). `MLPClassifier.fit` chỉ nhận `sample_weight` từ scikit-learn 1.7 (changelog 1.7 của scikit-learn): xem bản trên Colab; cũ hơn thì MLP chạy không cân lớp, ghi rõ điều đó vào báo cáo và báo nhóm.
- [ ] `BA-1.4` Phần dữ liệu của E7 trong `tabnet_pipeline.py` · hạn CN 25/10
  1. Làm sạch như pipeline truyền thống: gọi `clean` của Thành (PR #1, merge T4 21/10).
  2. Cột số: điền median học trên train, chuẩn hoá, thêm cờ thiếu. TabNet không nhận NaN, nên vẫn phải điền.
  3. Cột danh mục: đổi thành chỉ số nguyên học trên train; thiếu là một mức riêng; mức gặp dưới 10 lần hoặc chưa gặp dùng chung chỉ số 0 (Model còn khoảng 450 mức).
  4. Validation: 10% của phần train, có phân tầng, seed 42. Tập test là file chung `configs/split_kick.json` (Tuấn Anh, T3 20/10), chưa mở trước W5.
- [ ] `BA-1.5` Thử trên Colab · hạn CN 25/10: `pip install pytorch-tabnet==4.1.0` trên runtime mới; huấn luyện thử vài epoch; ghi thời gian mỗi epoch. Máy thử ngày 25/09 (Mac giới hạn 2 luồng CPU) mất khoảng 2 giây một epoch; Colab miễn phí có thể chậm hơn.
- [ ] `BA-1.6` Đọc · hạn CN 25/10
  1. Arik & Pfister (2021), "TabNet: Attentive Interpretable Tabular Learning", AAAI, arXiv:1908.07442: kiến trúc, attentive transformer, sparsemax, feature transformer.
  2. README của `pytorch-tabnet` (github.com/dreamquark-ai/tabnet).
  3. Guo & Berkhahn (2016), "Entity Embeddings of Categorical Variables", arXiv:1604.06737.

## W2 · T2 26/10 – CN 01/11 · Pipeline nền, E0, EDA xong

Mốc: M2 · CN 01/11.

- [ ] `BA-2.1` TabNet nguyên mẫu trên CPU của Colab · hạn CN 01/11 (M2): huấn luyện đủ, có dừng sớm, theo cấu hình khởi điểm ở `BA-3.1`; đo tổng thời gian và thời gian mỗi epoch, ghi vào biên bản.
- [ ] `BA-2.2` Chạy MLP qua runner với pipeline nền · hạn T7 31/10 (pipeline nền merge T5 29/10): kiểm `sample_weight` thật sự tới được `MLPClassifier.fit`.
- [ ] `BA-2.3` Nháp mục 1 · hạn CN 01/11: bài toán Kick, mục tiêu, cấu trúc báo cáo; phần đóng góp điền sau E6.

## W3 · T2 02/11 – CN 08/11 · Ablation, chốt cấu hình nền mới

Mốc: chốt cấu hình nền mới · CN 08/11.

- [ ] `BA-3.1` E7: huấn luyện đầy đủ · hạn T4 04/11
  1. Cấu hình khởi điểm (kế hoạch §6.5): `n_d = n_a = 16`, `n_steps = 4`, `gamma = 1.5`, `lambda_sparse = 1e-4`; Adam với lr 0,02, `StepLR(step_size=10, gamma=0.9)`; batch 1 024, virtual batch 128; `cat_emb_dim` bằng min(8, ⌈số mức / 2⌉); `TabNetClassifier(cat_idxs=…, cat_dims=…, cat_emb_dim=…, seed=42, device_name="cpu")`.
  2. `fit(…, weights=1)` để lấy mẫu cân bằng hai lớp; theo dõi AUC trên validation; tối đa 60 epoch, dừng khi AUC validation không tăng sau 10 epoch.
  3. `save_model` rồi `load_model`: xác suất trên validation phải trùng. Chạy hai lần cùng seed: xác suất phải trùng.
  4. Ghi mỗi lần chạy vào `reports/results/E7.csv` (metric đo trên validation).
- [ ] `BA-3.2` E7 ablation · hạn CN 08/11: 4–6 lần chạy, mỗi lần đổi một khoá so với cấu hình khởi điểm: `n_d = n_a` ∈ {8, 32}; `n_steps` ∈ {3, 5}; embedding 1 chiều cho mọi cột; `weights=0` (không cân lớp). Chọn theo AUC và F1-macro trên validation, không nhìn test. Trễ thì cắt việc này trước (README hướng dẫn, thứ tự cắt).
- [ ] `BA-3.3` Khung `decision.py` · hạn CN 08/11: `oof_scores(pipe, X, y, cv_cfg, fit_params=None)` (`cross_val_predict` với `method` đúng thang điểm của mô hình, `predict_proba` hay `decision_function`; `fit_params` đưa vào qua tham số `params`, để MLP được cân lớp bằng `sample_weight` như lúc CV) và `best_threshold` (ngưỡng tối đa F1-macro trên điểm out-of-fold).
- [ ] `BA-3.4` Nháp phần kiến trúc của mục 8 · hạn CN 08/11: sơ đồ các bước quyết định; số tham số tự đếm trên mô hình bạn huấn luyện (tổng số phần tử của các tham số trong `model.network`).

## W4 · T2 09/11 – CN 15/11 · Dò siêu tham số, chọn đặc trưng, xong TabNet

Mốc: M3 · CN 15/11.

- [ ] `BA-4.1` E5 cho MLP · hạn T6 13/11: `hidden_layer_sizes` (vd. (64,), (128, 64)), `alpha` ∈ {1e-4, 1e-3, 1e-2}; `sample_weight` cân bằng; gửi Quang Anh cấu hình tốt nhất.
- [ ] `BA-4.2` E7 xong · hạn CN 15/11
  1. Đường loss train và AUC validation theo epoch (`model.history`).
  2. Độ quan trọng đặc trưng toàn cục (`feature_importances_`), để W5 đặt cạnh các cột sống sót ở E9 và permutation importance của E6.
  3. Mặt nạ `explain()` của vài xe kick.
  4. Hình 2-D (PCA) của embedding cột Make.
  5. Lưu `.npy` qua `feature_io.py`, kèm manifest: biểu diễn học được (đầu vào của lớp `final_mapping`, lấy bằng forward hook), ma trận embedding, mặt nạ. Chúng cũng là file đặc trưng nộp kèm (kế hoạch §5.5).
  6. Ghi cấu hình TabNet cuối vào khối `tabnet` của `configs/kick.yaml` (khối của bạn), để Run all đọc lại; báo Quang Anh trong ngày CN 15/11.
- [ ] `BA-4.3` Họp M3 (CN 15/11): trình bày công đoạn của bạn khoảng 10 phút; bản nháp mục 1 và 8 đã có gạch đầu dòng và số.

## W5 · T2 16/11 – CN 22/11 · Đánh giá cuối trên test, đóng băng code

Mốc: M4 · CN 22/11.

- [ ] `BA-5.1` E10: ngưỡng quyết định · hạn **T3 17/11**, vì Quang Anh cần cho bảng E6
  1. Với cấu hình tốt nhất của từng mô hình vào E6: lấy điểm out-of-fold trên train (MLP kèm `sample_weight`), chọn ngưỡng tối đa F1-macro theo đúng thang điểm của mô hình (xác suất hay `decision_function`). Không chọn ngưỡng trên test.
  2. Đường precision–recall có đánh dấu ngưỡng đã chọn → hình.
  3. Lưu các ngưỡng vào `reports/results/E10_thresholds.csv` (mô hình, thang điểm, ngưỡng), để Run all đọc lại, rồi báo Quang Anh.
- [ ] `BA-5.2` So E7 với pipeline truyền thống trên test · hạn T5 19/11
  1. TabNet cấu hình cuối huấn luyện lại trên train (validation cắt từ train), đánh giá đúng một lần trên test với cùng bộ metric; ngưỡng chọn trên validation, giống cách làm của E10.
  2. CI bootstrap; McNemar với mô hình truyền thống tốt nhất, cả hai ở ngưỡng chọn theo E10 (dự đoán do Quang Anh gửi T4 18/11); so thêm với MLP của E5.
  3. Gửi Quang Anh số liệu để vào bảng so sánh cuối, kèm mức lệch cho phép của TabNet khi Run all huấn luyện lại (đo bằng vài lần chạy lại cùng seed), để ghi vào `E6_final.csv` (`TA-5.3`).
  4. PR kèm các ô notebook của E7 và E10, merge trước 17:00 CN 22/11 để Tuấn Anh kịp gắn tag `v0.9` và diễn tập (`TA-5.4`).
- [ ] `BA-5.3` Viết các mục của bạn · hạn T6 20/11
  1. Trang đầu: tên nhóm, thành viên, link repo GitHub và link notebook Colab (đề §5 đòi link GitHub nằm trong báo cáo).
  2. Mục 1; mục 2 (phần MLP, TabNet); mục 6 (phần MLP).
  3. Mục 11, khai báo AI, lấy từ `reports/evidence/ai-usage-log.md`; ghi cả vào References, vì đề cương §5.4 đòi khai "trong phần tài liệu tham khảo hoặc ghi chú".
  4. References; Appendix (bảng cấu hình đầy đủ).
- [ ] `BA-5.4` Nhận mục 1–6 của ba người (hạn T6 20/11), bắt đầu thống nhất thuật ngữ, ký hiệu, hình, bảng, trích dẫn; họp M4 (CN 22/11): trình bày khoảng 10 phút.

## W6 · T2 23/11 – CN 29/11 · Chốt báo cáo, chạy thử cuối, đóng gói, nộp

Mốc: M5 · T3 24/11; M6 · T6 27/11; nộp T7 28/11.

- [ ] `BA-6.1` Viết mục 7 (phần E10) và mục 8 · hạn T2 23/11
  1. Mục 8: kiến trúc; đường loss; so với pipeline truyền thống tốt nhất và với MLP; mặt nạ chú ý so với E9; chi phí; khi nào đáng dùng.
  2. TabNet thua thì nói thẳng và đối chiếu Shwartz-Ziv & Armon (2022), "Tabular data: Deep learning is not all you need", *Information Fusion*, arXiv:2106.03253. Tự đọc phần thí nghiệm và kết luận của bài trước khi dẫn; đoạn tóm tắt ở kế hoạch §6.5 soạn với Claude, không dùng thay bài gốc.
- [ ] `BA-6.2` Ghép báo cáo · hạn T3 24/11 (M5)
  1. Nhận mục 9 (Tuấn Anh), 10 (Thành, chưa có cột %), phần E6 của mục 7 (Quang Anh), hạn T2 23/11.
  2. Phân review chéo, T3 24/11 – T4 25/11: mỗi mục có một người không phải tác giả đọc.
  3. Kiểm quy tắc hình bảng ở `BA-1.2`; mọi số khớp CSV.
  4. Sau buổi học T4 25/11, cả nhóm chốt % đóng góp; Thành gửi cột % của mục 10 tối đó.
- [ ] `BA-6.3` PDF cuối · hạn T5 26/11, 12:00: xuất `reports/report.pdf`, mở PR để nó nằm trong tag `v1.0`, báo Tuấn Anh.
- [ ] `BA-6.4` T5 26/11 – T6 27/11: Run all in ra số khác báo cáo thì sửa báo cáo ngay trong ngày, xuất lại PDF và merge trước khi Tuấn Anh gắn tag `v1.0` (T6 27/11, `TA-6.4`).

## Checklist 10 điểm của bạn

- [ ] +5% · E7 là pipeline riêng theo các bước deep learning của đề §2, đánh giá trên cùng tập test, cùng metric, có CI và McNemar với pipeline truyền thống tốt nhất.
- [ ] 20% · Báo cáo đủ mục; trang đầu có link GitHub và link Colab; hình có chú thích tự đọc được; có bảng phân công và % đóng góp; khai báo AI ở mục riêng và trong References.
- [ ] 25% · E10 chọn ngưỡng trên điểm out-of-fold, có đường precision–recall.
- [ ] 10% · Biểu diễn TabNet, embedding, mặt nạ lưu `.npy` kèm manifest.
- [ ] Mục 1, 2 (MLP, TabNet), 6 (MLP), 11 đúng hạn T6 20/11; mục 7 (E10), 8 đúng hạn T2 23/11; `report.pdf` giao Tuấn Anh trước 12:00 T5 26/11.

## Lỗi hay gặp

- Dò E7 bằng cách nhìn tập test tới khi TabNet thắng: rò rỉ.
- Đưa NaN vào TabNet: phải điền trước.
- Học chỉ số danh mục trên toàn bộ dữ liệu thay vì chỉ trên train.
- So điểm validation của TabNet với điểm CV của mô hình khác: phải so trên cùng tập test ở E6.
- Run all huấn luyện lại TabNet, và số có thể lệch nếu Colab đổi phiên bản torch; notebook in kèm số của báo cáo và mức lệch cho phép (kế hoạch §5.2).
- Gọi MLP là pipeline deep learning trong báo cáo, trong khi thầy đã xếp nó vào pipeline truyền thống.
