# Hướng dẫn làm BTL theo tuần

Nhóm 9, lớp CC02, CO3117 Học máy HK261: Tuấn Anh, Thành, Quang Anh, Bảo. Nhóm làm Task 1 (dữ liệu dạng bảng) trên dataset Kick (OpenML 41162).

Mỗi người một file: [Tuấn Anh](tuan-anh.md) · [Thành](thanh.md) · [Quang Anh](quang-anh.md) · [Bảo](bao.md). File này giữ phần chung: lần lập lại lịch ngày 18/10, hạn nộp, lịch tuần, mốc, họp, quy trình, cài đặt, giao diện giữa các module, ai giao gì cho ai, và bảng tiêu chí chấm → việc.

Nguồn là đề `MLAssignment_ELv2.pdf` (ghi "đề §N") và kế hoạch nhóm `btl-assignment-brief-and-team-plan`, bản 18/10 (ghi "kế hoạch §N"). Kế hoạch §2 chép nguyên văn các email thầy trả lời; chỗ nào email của thầy khác đề thì theo email. Đổi lịch hay phân công thì sửa cả kế hoạch lẫn các file này cho khớp nhau.

Đề cương §5.4 chỉ cho dùng AI để tìm tài liệu, tham khảo ý tưởng, kiểm ngữ pháp, gợi ý trình bày, và bắt khai báo công cụ đã dùng. Theo Tuấn Anh, ngày 18/10 thầy Lân đã cho phép trên lớp dùng AI để viết code cho BTL; lời cho phép này chưa có bằng văn bản. Vì vậy code có thể viết với AI, miễn là mỗi lần dùng có một dòng trong `reports/evidence/ai-usage-log.md` nêu tên từng file AI đã viết hoặc sửa. Lời cho phép không nói tới báo cáo, nên chữ trong báo cáo vẫn là của nhóm, và lời giải thích kết quả là của người chạy thí nghiệm, dựa trên số đo và bài giảng. Khung repo và các file hướng dẫn này soạn với Claude (Anthropic), đã ghi nhật ký; chúng nói việc gì, làm theo thứ tự nào, xong thì kiểm ra sao. Đoạn code phác và các giả thuyết trong kế hoạch (§5.2, §5.3, §6.4) cũng soạn với Claude: chúng để hiểu thiết kế và để kiểm, không chép vào báo cáo.

## Lập lại lịch ngày 18/10

Tiến độ đo trên GitHub tối CN 18/10:

| Hạng mục | Tình trạng |
|---|---|
| `main` | ba commit dựng khung ngày 26–27/09; chưa có module, cấu hình, notebook hay kết quả nào |
| Pull request | một PR: #1 của Thành (`cleaning.py`, `missing.py`, `tests/test_cleaning.py`), mở 05/10, đã nhờ Bảo duyệt, chưa có review. Thử ngày 18/10: `python -m pytest -q` qua 3/3; `pytest -q` gọi từ gốc repo báo `ModuleNotFoundError: No module named 'modules'`, vì repo chưa có `pytest.ini` (`TA-1.2`) |
| Thành viên | ba người đã nhận lời mời vào repo |
| Minh chứng | chưa có biên bản họp nào; bốn file giờ công trống; nhật ký AI có hai dòng của tháng 9, chưa điền tên |
| Mốc của lịch cũ | M0, M1, M2 (hạn 27/09, 02/10, 11/10) chưa đạt |

Lịch cũ có mười tuần, từ 25/09 tới 29/11. Lịch này rút còn sáu tuần, W1 bắt đầu T2 19/10:

- Giữa kỳ đã thi xong trong tuần 12–18/10, nên không còn tuần đệm.
- Mã việc đánh lại từ đầu theo tuần mới; mã của lịch cũ không dùng nữa. PR #1 mang mã cũ `TH-2.3`, nay là `TH-1.1`.
- Giữ nguyên: vai, file, mục báo cáo của từng người (kế hoạch §8.1), mọi quy ước kỹ thuật, và hạn nộp tự đặt T7 28/11.
- Bỏ dòng "có thì tốt" của kế hoạch §3.2 (quyết định ngày 18/10): kiểm tra chia theo thời gian; HistGradientBoosting; chi phí giả định và hiệu chỉnh xác suất ở E10; nối biểu diễn TabNet sang LR, RF. Riêng McNemar giữ lại, vì nó chỉ là vài dòng trong `evaluation.py`.

Nếu trễ thêm, hoặc hạn trên LMS sớm hơn 28/11, cắt tiếp theo thứ tự: ablation E7 (giữ TabNet bản chính) → E10 → SVC kernel RBF (giữ LinearSVC) → E9 chỉ còn cách L1. Không cắt E0–E6, E8, TabNet bản chính, Run all, báo cáo, file đặc trưng, biên bản.

## Hạn nộp và những điều chưa chắc

| Việc | Tình trạng |
|---|---|
| Hạn nộp chính thức | Đề §8 chỉ ghi "Specific submission deadlines are posted on the course LMS". Lịch LMS xuất sang Google Calendar (xem 18/10) chưa có hạn BTL nào của CO3117. Lịch dưới đây giả định hạn là T2 30/11 và tự đặt hạn nộp thật là **T7 28/11**. Thành xem trang môn trên LMS (`TH-1.2`) rồi điền dòng dưới |
| Hạn trên LMS | … (ai xem, ngày xem) |
| Nơi nộp | thư mục Google Drive thầy tạo và chia sẻ (đề §8); chưa có link, Thành theo dõi (`TH-5.3`) |
| Thi giữa kỳ | đã thi xong tuần 12–18/10 |

## Lịch tuần

Tuần chạy từ thứ Hai tới Chủ nhật.

| Tuần | Ngày | Trọng tâm | Mốc |
|---|---|---|---|
| W1 | T2 19/10 – CN 25/10 | khởi động lại; hạ tầng: dữ liệu, tách test, cấu hình, đánh giá, mã hoá, mô hình mặc định; EDA phần đầu | M0 · T4 21/10; M1 · CN 25/10 |
| W2 | T2 26/10 – CN 01/11 | pipeline nền, E0, EDA xong, TabNet nguyên mẫu | M2 · CN 01/11 |
| W3 | T2 02/11 – CN 08/11 | ablation: E1a, E1b, E2, E3, E4, E8; E7 huấn luyện đủ và ablation | chốt cấu hình nền mới · CN 08/11 |
| W4 | T2 09/11 – CN 15/11 | E5, E9, xong E7, lưu đặc trưng, nháp các mục báo cáo | M3 · CN 15/11 |
| W5 | T2 16/11 – CN 22/11 | E10, E6 trên test, viết mục 1–6 và 11; repo public, tag `v0.9` | M4 · CN 22/11 |
| W6 | T2 23/11 – CN 29/11 | viết mục 7–10, ghép báo cáo, review chéo, Run all 26/11 và 27/11, tag `v1.0`, zip, nộp | M5 · T3 24/11; M6 · T6 27/11; nộp T7 28/11 |

## Mốc

| Mốc | Hạn | Xong khi |
|---|---|---|
| M0 Khởi động lại | T4 21/10 | họp sau buổi học thông qua lịch sáu tuần này, có ảnh và biên bản; `configs/split_kick.json` đã merge; PR #1 đã merge; giao diện module và định dạng CSV đã chốt; khung báo cáo đã có link |
| M1 Hạ tầng | CN 25/10 | `load_config`, `load_kick`, `holdout_split` chạy trên Colab mới; `evaluation.py`, `plotting.py`, `encoding.py` đã merge; mục `MODELS` mặc định của bốn người đã merge; khung runner ghi được CSV; notebook Run all chạy hết phần tải dữ liệu; `pytorch-tabnet` cài được trên Colab; data dictionary và EDA thiếu dữ liệu đã có; dòng "Hạn trên LMS" đã điền (hoặc ghi "chưa đăng", kèm ngày xem) |
| M2 EDA và pipeline nền | CN 01/11 | đủ bảy mục EDA; bảng phát hiện → quyết định; pipeline nền chạy qua runner, E0 đã ghi vào CSV; mô hình mặc định của cả bốn người chạy được qua runner; `feature_io.py` và smoke test đã merge; TabNet nguyên mẫu huấn luyện được trên CPU của Colab, đã đo thời gian; notebook bản dev Run all sạch |
| Chốt cấu hình nền mới | CN 08/11 | E1a, E1b, E2, E3, E4, E8 đã chạy; lựa chọn thắng thay vào `defaults`, merge trước T2 09/11; E7 đã huấn luyện đủ và có ablation |
| M3 Thí nghiệm xong | CN 15/11 | E5 của mọi mô hình và E9 đã chạy; E7 bản chính xong; đặc trưng đã lưu; mỗi người có bản nháp (gạch đầu dòng và số) các mục báo cáo của mình |
| M4 Đóng băng code | CN 22/11 | E6, E10 xong; E7 đã so với E6 trên test; số cuối có CI; mục 1–6 và 11 đã gửi Bảo; README đủ bảy mục; repo public, tag `v0.9`, Run all đạt trên runtime mới không secret; từ đây code chỉ sửa lỗi, còn README, báo cáo, minh chứng vẫn cập nhật |
| M5 Bản nháp đủ | T3 24/11 | báo cáo đủ mục, trừ cột % của mục 10; review chéo bắt đầu |
| M6 Sẵn sàng nộp | T6 27/11 | Run all trên runtime mới đạt cả hai lần (26/11, 27/11) rồi mới gắn tag `v1.0`; `report.pdf` bản cuối nằm trong zip; zip đúng cấu trúc |
| Nộp | T7 28/11 | Thành tải lên Drive của thầy; CN 29/11 và T2 30/11 chỉ dành cho sự cố |

## Họp

- Họp khởi động lại: T4 21/10, ngay sau buổi học Học máy (09:00–10:50, phòng C5-502), khoảng 20 phút. Chụp ảnh nhóm làm minh chứng.
- Họp tuần tối Chủ nhật 20:00–21:00 trên Google Meet: 25/10, 01/11, 08/11, 15/11, 22/11. Thêm 10 phút đứng sau buổi học thứ Tư. Tuần W6 không họp Chủ nhật (đã nộp từ 28/11); thay bằng buổi sau giờ học T4 25/11 để chốt % đóng góp.
- Thứ Bảy, Thành gửi agenda. Trước giờ họp Chủ nhật, mỗi người đánh dấu `[x]` những việc đã xong trong file của mình và dán link PR bên cạnh.
- Trong họp, mỗi người ba phút: đã xong gì (kèm link), vướng gì, tuần sau làm gì (đọc từ file của mình).
- Ghi hình buổi họp; không ghi được thì chụp màn hình. Biên bản theo `reports/evidence/meetings/_template.md`, lưu thành `reports/evidence/meetings/<yyyy-mm-dd>.md` trong 24 giờ.
- Ở buổi họp M3 (15/11) và M4 (22/11), mỗi người trình bày công đoạn của mình cho ba người kia khoảng 10 phút (kế hoạch §8.3), để ai cũng trả lời được câu hỏi về cả pipeline.

## Quy trình

- Đầu mỗi tuần, việc của tuần được nhắn lên nhóm Zalo, lấy nguyên từ mục tuần đó trong bốn file này. Nhóm không dùng board hay issue trên GitHub (quyết định ngày 27/09). Thành chép tin nhắn ấy vào mục "Việc tuần này" của biên bản tuần, để làm minh chứng.
- Nhánh đặt theo công đoạn: `eda/…`, `prep/…`, `feat/…`, `model/…`, `dl/…`, `infra/…`, `docs/…`. Không push thẳng lên `main`.
- Mỗi PR do một người khác duyệt, trong vòng 48 giờ: Tuấn Anh ↔ Quang Anh cho hạ tầng và đánh giá; Thành ↔ Bảo cho dữ liệu, làm sạch, MLP, TabNet và báo cáo. PR đụng notebook nộp thì Tuấn Anh duyệt. Người duyệt bận quá 48 giờ thì nhắn nhóm để người khác duyệt thay.
- Commit dạng `feat:`, `fix:`, `docs:`, `test:`, `chore:`.
- Một việc chỉ tính là xong khi code đã merge, chạy được trên Colab runtime mới, kết quả đã vào CSV, hình đã lưu, và bản nháp báo cáo có 3–5 câu về nó (kế hoạch §10).
- Mỗi file `.py` dưới 200 dòng, mỗi hàm dưới 50 dòng. Mỗi file một chủ; muốn sửa file của người khác thì nhờ chủ file (kế hoạch §5.1).
- Chỉ Tuấn Anh sửa `notebooks/kick_pipeline.ipynb`. Người khác thử trong notebook riêng trên Colab (không commit), xong thì dán các ô cần thêm vào mô tả PR (kế hoạch §5.6). Xoá output trước khi commit notebook.
- Không mở tập test trước E6 (W5): không làm EDA có nhãn trên test, không chọn cột, ngưỡng hay siêu tham số dựa trên test (kế hoạch §5.4).
- Không xoá dòng kết quả cũ; đổi ý thì chạy lại và ghi dòng mới.
- Chạy test từ gốc repo bằng `pytest -q` (có `pytest.ini` từ `TA-1.2`; trước đó dùng `python -m pytest -q`).
- Nhật ký giờ công: mỗi tuần ghi vào `reports/evidence/hours/<tên>.csv` (ngày, mã việc, việc, số giờ, link). Bảng đóng góp cuối kỳ lấy từ đây.
- Nhật ký AI: ai dùng công cụ AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.

## Cài đặt một lần

Ai chưa làm thì làm trong W1, hạn T4 21/10.

1. Repo là `EigenKai/co3117-ml-assignment`. Tài khoản GitHub chủ repo đã đổi tên từ `PTAxHVA` sang `EigenKai`; link cũ có thể còn chuyển hướng, nhưng đừng dựa vào nó: ô khởi động, README và lệnh clone đều dùng tên mới.
2. Tạo token để Colab clone được repo khi còn private: GitHub → Settings → Developer settings → Personal access tokens → **Tokens (classic)**, scope `repo`, hạn tới 31/12/2026. Không dùng fine-grained token được: tài liệu của GitHub ghi fine-grained token không hỗ trợ repo mà người dùng chỉ là collaborator. Token classic scope `repo` mở được mọi repo private của bạn, nên chỉ cất nó trong Colab Secrets.
3. Colab → biểu tượng chìa khoá (Secrets) → thêm `GH_TOKEN` với giá trị là token, bật "Notebook access". Không dán token vào notebook, không commit nó.
4. Làm trên máy mình (không bắt buộc): `git clone https://github.com/EigenKai/co3117-ml-assignment.git`; tạo môi trường Python cùng phiên bản với Colab (chạy `!python --version` trên Colab để xem); cài `numpy pandas scikit-learn matplotlib pyarrow h5py pyyaml pytest`; Bảo cài thêm `torch` và `pytorch-tabnet==4.1.0`. Máy mình chỉ để viết code cho nhanh; số đưa vào báo cáo phải chạy lại trên Colab.
5. Từ 22/11 repo public, clone không cần token nữa. Nộp bài xong thì xoá token.

## Tài liệu

- Ba giáo trình ở thư mục tài liệu môn: [1] Müller & Guido, [2] Chollet bản 2, [3] Murphy 2022. Số trang ghi trong các file là **trang PDF** (đã cộng độ lệch so với số in trong sách), dùng thẳng được cho trình đọc PDF. Müller in năm 2017: đọc để hiểu ý, đừng chép code, vì sách chưa có ColumnTransformer và vài API trong sách đã bị gỡ khỏi scikit-learn.
- Deck không ghi thư mục nằm ở `Lectures/Old Lectures/`; `Lectures/Decision_Tree.pdf` là bản 2026.
- "note §N" là mục N của note buổi 1 (`Tutorial/ML-Introduction.md` trong thư mục tài liệu môn); ai chưa có thì xin bản chia sẻ.
- Chương 1–5 và mạng Bayes đã ôn cho giữa kỳ, nên các file cá nhân chỉ giao đọc những phần chưa học: SVM, PCA, Random Forest, k-NN, chọn đặc trưng, TabNet.

## Giao diện giữa các module

Đề xuất để bốn người viết song song mà vẫn ghép được. Tuấn Anh chốt với nhóm trong buổi họp T4 21/10 (`TA-1.3`) và ghi ngày chốt vào đây: …

| Module (chủ) | Hàm, lớp công khai | Ai dùng | Hạn có bản chạy được |
|---|---|---|---|
| `config.py` (Tuấn Anh) | `load_config(path) -> dict`; `set_seed(seed)` | mọi người | T4 21/10 |
| `data_download.py` (Tuấn Anh) | `fetch_dataset(name) -> Path`; `load_kick(path) -> (X, y)`; `holdout_split(y) -> (train_idx, test_idx)`, đọc `configs/split_kick.json` | mọi người | T3 20/10 |
| `evaluation.py` (Quang Anh) | `cv_evaluate(pipe, X, y, cv_cfg, fit_params=None) -> dict`; `test_scores(y, y_pred, y_score) -> dict`; `bootstrap_ci(...)`; `mcnemar(y, pred_a, pred_b)` | runner, E6, E7 | `cv_evaluate` T6 23/10; phần còn lại CN 25/10 |
| `feature_io.py` (Quang Anh) | `save_dense`, `save_csr_h5`, `load_dense`, `load_csr_h5`, `write_manifest` | Tuấn Anh, Bảo | CN 01/11 |
| `plotting.py` (Quang Anh) | `apply_style()`; `plot_ablation(df, batch, metric)`; `save_fig(fig, name)` | mọi người | T6 23/10 |
| `experiment_runner.py` (Tuấn Anh) | `expand_grid(batch, cfg)`; `build_pipeline(run_cfg)`; `run_batch(batch, cfg, X, y, run_by)`; `load_results(batch=None)` | mọi người | khung CN 25/10; pipeline nền T5 29/10; chỗ nối E8 T3 03/11, E9 T3 10/11 |
| `cleaning.py` (Thành) | `clean(X, zero_price_as_missing=True, drop_sparse=False) -> DataFrame`, không học gì từ dữ liệu | runner, TabNet | T4 21/10 (PR #1) |
| `missing.py` (Thành) | `make_numeric_imputer(name, add_indicator=False)`; `make_categorical_imputer(name)` | runner | T4 21/10 (PR #1) |
| `encoding.py` (Quang Anh) | `make_encoder(name, **params)` | runner | CN 25/10 |
| `scaling_reduction.py` (Tuấn Anh) | `make_scaler(spec)`; `make_pca(variance)` | runner | T2 26/10 |
| `models_linear.py` (Tuấn Anh), `models_tree.py` (Thành), `models_knn_nb.py` (Quang Anh), `models_mlp.py` (Bảo) | mỗi file một từ điển `MODELS = {tên: {"make": hàm tạo mô hình mặc định, "dense": có cần ma trận đặc, "nan_ok": có nhận NaN, "score": "proba" hoặc "decision"}}`; `nan_ok` chỉ để runner cho phép cấu hình không imputer của E1a | runner | merge CN 25/10, chạy qua runner trước T7 31/10 |
| `eda.py` (Thành) | các hàm trả bảng và hình EDA | notebook | CN 01/11 |
| `tabnet_pipeline.py` (Bảo) | `prepare_tabnet_data(...)`; `train_tabnet(...)`; `tabnet_outputs(...)` | notebook | phần dữ liệu CN 25/10; huấn luyện CN 01/11 |
| `feature_engineering.py` (Quang Anh) | `FeatureBuilder(groups, min_group_size=30)`, có `fit` và `transform` | runner | T3 03/11 |
| `feature_selection.py` (Quang Anh) | `make_selector(spec)` | runner | T3 10/11 |
| `decision.py` (Bảo) | `oof_scores(pipe, X, y, cv_cfg, fit_params=None)`; `best_threshold(y, scores)` | E6, E7 | khung CN 08/11; ngưỡng T3 17/11 |

Quy ước đi kèm:

- Kết quả: mỗi đợt một file `reports/results/<đợt>.csv` (`E0.csv`, `E1a.csv`, …), và `load_results()` đọc rồi nối tất cả. Để chung một file thì hai nhánh cùng thêm dòng vào cuối file sẽ xung đột khi merge. Cột: `batch, config_hash, config, model, git_commit, run_by, run_at, n_rows, n_folds, fit_time_s`; rồi `<metric>_mean`, `<metric>_std` cho `f1_macro, accuracy, precision_kick, recall_kick, f1_kick, roc_auc, avg_precision`; cuối cùng `notes`. E7 (TabNet) ghi `E7.csv` với cùng tên metric, đo trên tập validation.
- Ba file kết quả đặc biệt: `E10_thresholds.csv` (ngưỡng của từng mô hình, Bảo ghi), `E6_final.csv` (bảng số cuối mà báo cáo dùng, Quang Anh ghi, kèm mức lệch cho phép của TabNet do Bảo đưa), và cấu hình tốt nhất của từng mô hình trong `E5.csv`. Run all đọc lại từ đây, không từ tin nhắn.
- Hình: `reports/figures/<đợt>_<nội-dung>.png`, vẽ từ CSV bằng `plotting.py`.
- Cấu hình: `configs/kick.yaml`. Tuấn Anh giữ `seed`, `split`, `cv`, danh sách cột nhiều mức và `defaults`; mỗi người chỉ sửa khối `grid.<đợt>` và `models.<mô hình>` của mình; Bảo sửa khối `tabnet`.
- Tập test: chỉ số các dòng test nằm trong `configs/split_kick.json`, tách với seed 2026. Seed 42 không dùng cho việc này, vì lần chạy thử ngày 25/09 đã tách test bằng seed 42 và đã xem điểm trên tập ấy (kế hoạch §3.3). Không ai tự gọi `train_test_split` để tạo tập test.
- ColumnTransformer chọn cột theo kiểu dữ liệu, không theo danh sách cố định, để cột mới của `FeatureBuilder` không bị bỏ và cột bị `clean` bỏ không làm vỡ pipeline. Sau ColumnTransformer, tên cột giữ tiền tố mặc định `num__`, `cat__` của scikit-learn; E9 dựa vào tiền tố `cat__` để biết cột nào rời rạc.

## Ai giao gì cho ai

| Hạn | Từ → đến | Giao |
|---|---|---|
| T3 20/10 | Tuấn Anh → cả nhóm | `fetch_dataset`, `load_kick`, `holdout_split` và file `configs/split_kick.json` |
| T3 20/10 | Bảo → Thành | review PR #1 trên GitHub |
| T4 21/10 | Thành → Tuấn Anh, Bảo | `cleaning.py`, `missing.py` đã merge (PR #1) |
| T4 21/10 | Quang Anh → Thành | PDF các email đã trao đổi với thầy; email hỏi TabNet đúng như đã gửi |
| T4 21/10 | Bảo → cả nhóm | link khung báo cáo, có tên người viết chính của từng mục |
| T4 21/10 | Tuấn Anh, Quang Anh → cả nhóm | giao diện module và định dạng CSV đã chốt |
| T6 23/10 | Quang Anh → Tuấn Anh | `cv_evaluate` trong `evaluation.py` |
| T6 23/10 | Quang Anh → Thành | `plotting.py`, để hình EDA dùng chung style |
| CN 25/10 | Quang Anh → Tuấn Anh | `encoding.py` bản mặc định |
| CN 25/10 | Thành, Quang Anh, Bảo → Tuấn Anh | mục `MODELS` mặc định: Decision Tree, Random Forest (Thành), k-NN, GaussianNB (Quang Anh), MLP (Bảo) |
| CN 25/10 | Tuấn Anh → cả nhóm | khung runner; notebook khung có ô khởi động |
| T5 29/10 | Tuấn Anh → cả nhóm | pipeline nền đã merge; mỗi người chạy thử mô hình của mình qua runner trước T7 31/10 |
| CN 01/11 | Tuấn Anh → cả nhóm | E0 |
| CN 01/11 | Thành → cả nhóm | bảng phát hiện → quyết định |
| CN 01/11 | Quang Anh → Tuấn Anh, Bảo | `feature_io.py` |
| T3 03/11 | Quang Anh ↔ Tuấn Anh | `FeatureBuilder` và chỗ nối E8 trong runner, thử cùng nhau |
| CN 08/11 | Thành, Quang Anh, Tuấn Anh → Tuấn Anh | lựa chọn thắng của E1a, E2, E3, E4, E8; Tuấn Anh merge `defaults` mới trước T2 09/11 |
| T3 10/11 | Quang Anh ↔ Tuấn Anh | `make_selector` và chỗ nối E9 trong runner, thử cùng nhau |
| T6 13/11 | cả bốn → Quang Anh | cấu hình tốt nhất theo CV của từng mô hình (E5) |
| CN 15/11 | Bảo → Quang Anh | cấu hình TabNet cuối |
| T3 17/11 | Bảo → Quang Anh | ngưỡng E10 của các mô hình vào E6, lưu ở `E10_thresholds.csv` |
| T4 18/11 | Quang Anh → Bảo | dự đoán trên test của mô hình truyền thống tốt nhất (E6) |
| T5 19/11 | Bảo → Quang Anh | kết quả TabNet trên test: metric, CI, McNemar, mức lệch cho phép khi chạy lại |
| T6 20/11 | cả bốn → Bảo | mục 1–6 và 11, phần của từng người |
| CN 22/11, trước 17:00 | Quang Anh, Bảo → Tuấn Anh | PR có ô notebook của E6, E7, E10, để kịp gắn tag `v0.9` và diễn tập |
| CN 22/11 | Thành → cả nhóm | đề xuất bảng đóng góp |
| T2 23/11 | Tuấn Anh, Thành, Quang Anh → Bảo | mục 9 (Tuấn Anh), 10 không có cột % (Thành), phần E6 của mục 7 (Quang Anh) |
| T3 24/11 | Bảo → cả nhóm | báo cáo ghép đủ; phân người review chéo |
| T4 25/11 | Thành → Bảo | cột % của mục 10, chốt sau buổi học |
| T5 26/11, 12:00 | Bảo → Tuấn Anh | `reports/report.pdf` bản cuối qua PR; bản sửa sau Run all (nếu có) merge trước khi gắn tag `v1.0` T6 27/11 |
| T6 27/11, trước 21:00 | Tuấn Anh → Thành | file zip |
| T7 28/11 | Thành → thầy | zip tải lên Drive của thầy |

## Tiêu chí chấm → việc → người

| Tiêu chí (trọng số) | Đề đòi (đề §7) | Việc chính | Người | Tuần |
|---|---|---|---|---|
| Hoàn thành pipeline truyền thống (40%) | đủ EDA, tiền xử lý, trích đặc trưng, huấn luyện, đánh giá | EDA bảy mục, làm sạch, điền thiếu (Thành); mã hoá, E8, E9, bộ đánh giá (Quang Anh); co giãn, PCA, runner, cấu hình (Tuấn Anh); LR, SVM, Random Forest và các mô hình khác (cả nhóm) | cả nhóm | W1–W4 |
| Chất lượng phân tích, thí nghiệm (25%) | so nhiều cấu hình, giải thích kết quả, ưu và nhược điểm | ablation E1a–E4, E8, E9 có thanh sai số và 3–5 câu giải thích; E5; E6 với CI bootstrap và McNemar; E10; chi phí (thời gian fit, số chiều) | cả nhóm; Quang Anh chủ trì E6 | W3–W5 |
| Chất lượng báo cáo (20%) | cấu trúc rõ, bảng, hình, bảng phân công, % đóng góp | 11 mục cùng References và Appendix; hình có chú thích tự đọc được; bảng đóng góp bốn số cộng lại 100% | Bảo ghép; mỗi người mục của mình; Thành mục 10 | W4–W6 |
| Đủ sản phẩm (10%) | Run all chạy được, thư mục rõ, file đặc trưng đúng định dạng | notebook Run all trên runtime mới; zip có `notebooks/`, `modules/`, `reports/`, `features/`; `.npy`, `.h5` dạng CSR, manifest | Tuấn Anh; Quang Anh (`feature_io.py`); Bảo (đặc trưng TabNet) | W1–W6 |
| Tinh thần làm việc nhóm (5%) | minh chứng: ảnh, video, biên bản | biên bản mọi buổi họp, ghi hình, PR có review chéo, nhật ký giờ công | Thành; cả nhóm | cả kỳ |
| Pipeline deep learning (+5%) | có pipeline deep learning để so với truyền thống | E7 TabNet, thầy đã nhận (kế hoạch §2.2, câu 14): pipeline riêng, so trên cùng tập test, có CI và McNemar | Bảo | W1–W5 |
| Repo GitHub (+5%) | repo gọn, README đủ mục | repo public từ 22/11; README bảy mục; link repo trong notebook và trong báo cáo | Tuấn Anh; Bảo (link trong báo cáo) | W5–W6 |

Điểm BTL chặn ở 10 kể cả điểm cộng (thầy trả lời email thứ nhất của nhóm, kế hoạch §2.1 câu 10). Hai phần cộng chỉ bù chỗ bị trừ, nên không lấy giờ của phần bắt buộc để làm phần cộng (kế hoạch §3.2).

## Hỏi việc tuần này

Mỗi file cá nhân có các mục `## W1` tới `## W6`, cùng tiêu đề và ngày như bảng lịch ở trên. Việc của tuần n gồm mục Wn trong bốn file cộng với dòng mốc và các dòng bàn giao của tuần đó. Mã việc có dạng `<người>-<tuần>.<số>`: `TA` là Tuấn Anh, `TH` là Thành, `QA` là Quang Anh, `BA` là Bảo.
