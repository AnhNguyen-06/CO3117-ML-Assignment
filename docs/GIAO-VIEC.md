# Giao việc BTL Học máy: bản giảm tải, lịch 10/11 – 17/11/2026

Nhóm 9, lớp CC02, CO3117 HK261: **Thành, Bảo, Anh** (Quang Anh, GitHub `AnhNguyen-06`). Task 1, dữ liệu dạng bảng, dataset Kick (OpenML 41162).

File này tổng hợp lịch giảm tải; **không xóa lịch sử** trong `docs/huong-dan/`.
Năm file quen thuộc giữ nội dung phân việc cũ, tiến độ có minh chứng và checklist
hiện hành. Nguyên tắc: đủ yêu cầu của đề, giữ hai phần điểm cộng, giảm thí nghiệm
và giữ quy trình làm việc. Bộ đồng bộ này chờ Quang Anh duyệt trước khi merge main.

Bộ quy tắc ở [QUY-UOC.md](QUY-UOC.md); lịch sử và checklist ở
[huong-dan/README.md](huong-dan/README.md). PDF [BTL_PhanViec.pdf](BTL_PhanViec.pdf)
được xuất trực tiếp từ các phần Markdown hiện hành này, không có quy tắc riêng.

> **Toàn bộ việc làm trong một tuần, T3 10/11 – T3 17/11/2026.**
> 25/11 là hạn nộp nội bộ muộn nhất (dự kiến); hạn chính thức và lịch báo cáo tiến độ phải xác nhận trên LMS.
> Nhóm đã chốt **hoàn thành 17/11**; 18/11 – 25/11 chỉ dự phòng.

## 1. Đối chiếu đề: yêu cầu nào, làm ở đâu, ai làm

| Đề yêu cầu | Làm ở đâu | Ai | Tình trạng |
|---|---|---|---|
| EDA bắt buộc: thống kê mô tả, trực quan hoá, giá trị thiếu, ngoại lai, phân phối (§2, §4) | `eda.py`, các CSV `eda_*`, hình EDA | Thành | ✅ xong |
| Làm sạch dữ liệu | `cleaning.py` | Thành | ✅ xong |
| Xử lý giá trị thiếu, "practice imputation" (§4.1) | E1b: 4 imputer, sai số khôi phục; E1a: 3 imputer, ảnh hưởng lên F1 | Thành | E1b ✅, E1a: M1a |
| Mã hoá biến phân loại, "practice encoding" (§4.1) | E2: one-hot, ordinal, target | Anh | M1a |
| Tách train/test | `holdout_split`, 20% phân tầng, seed 2026 | Anh | ✅ xong |
| Đặc trưng thống kê (mean, std) (§2) | E8: `FeatureBuilder` (tỉ số giá, mean/std theo nhóm) | Anh | đã chạy local, bàn giao ở M1a |
| Scaling: MinMax (cấu hình `feature_range`) và Standard (§4.1) | E3: none, standard, MinMax [0, 1], MinMax [−1, 1] | Bảo | M1a |
| PCA giữ 90%, 95% phương sai (§4.1) | E4 | Bảo | M1a |
| Model: LR, SVM, RF, có so sánh (§4.1) | E5: dò siêu tham số trên CV 5 fold, sau khi chốt preprocessing | Thành | M1b |
| Pipeline cấu hình được ở mọi bước (§4.1) | mọi lựa chọn là một khoá trong `configs/kick.yaml` | Anh | ✅ xong |
| Đánh giá: accuracy, precision, recall, F1 (§2) | E6 trên tập test, kèm confusion matrix | Thành, Anh | M2 |
| Nộp: EDA report, mô tả pipeline, các cấu hình đã thử, so sánh giữa cấu hình (§4.1) | báo cáo các mục 2–5 | cả nhóm | M2–M3 |
| Colab Run all, không mount Drive, tải dữ liệu từ link công khai (§5) | `notebooks/kick_pipeline.ipynb` | Anh | khung ✅ |
| File đặc trưng `.npy`/`.h5` (§5) | ma trận sau tiền xử lý (`.h5`), biểu diễn TabNet (`.npy`) | Anh, Bảo | M2 |
| Zip gồm `notebooks/ modules/ reports/ features/` (§5) | | Anh | M3 |
| Báo cáo PDF có bảng phân công và % đóng góp (§5, §6) | `reports/report.pdf` | Bảo ghép, Thành viết mục 8 | M3 |
| Minh chứng làm việc nhóm: biên bản, ảnh (§6, 5%) | `reports/evidence/meetings/`, PR có review, giờ công | Thành | 3 biên bản đã có; thêm 10/11, 12/11, 16/11 |
| Báo cáo tiến độ định kỳ theo lịch thầy đăng (§7, Note) | lấy nội dung từ biên bản họp gần nhất | Thành | xem lịch trên LMS (TH1.2) |
| Đăng ký nhóm trên Google Sheet (§6) | sửa còn 3 tên | Thành | TH1.2 |
| **+5%** pipeline DL so với pipeline truyền thống | TabNet (E7), so trên cùng tập test | Bảo | E7 đã chạy trên nhánh `bao` |
| **+5%** repo GitHub public, README đủ mục (§5) | `README.md` | Anh | M2–M3 |

## 2. Đã cắt gì

| Bỏ | Vì sao vẫn đủ yêu cầu |
|---|---|
| E9 chọn đặc trưng | đề chỉ lấy PCA làm ví dụ giảm chiều; E4 đã có PCA |
| E10 ngưỡng quyết định, McNemar, E5final, tổng hợp E6 thành module riêng | dùng ngưỡng mặc định; E5 chạy trên preprocessing cuối rồi E6 trên test. Khoảng tin cậy bootstrap `final_eval` tự tính |
| SVC kernel RBF, MLP | LinearSVC đã là SVM; điểm cộng DL đã có TabNet |
| Decision Tree, k-NN, Naive Bayes: không dò, không so | đề chỉ đòi LR, SVM, RF. Code vẫn để trong `modules/`; không ai phải chạy |
| E1a, E2 chỉ bắt buộc chạy với LR | đủ để so cách điền thiếu và mã hoá; RF của E2 đã chạy được giữ làm tham khảo, không yêu cầu chạy thêm |
| k-NN trong E3 | E3 chỉ cần LR và SVM, hai mô hình nhạy với thang đo |
| Nhóm `usage` trong E8 | E8 giữ bốn cấu hình **không thêm / chỉ tỉ số / chỉ thống kê nhóm / cả hai** × LR/RF để tách tác dụng từng nhóm |

**Không cắt** quy trình PR/review chéo, người sở hữu file, giờ công, nhật ký AI, biên bản và giới hạn 200 dòng/file, 50 dòng/hàm (theo QUY-UOC.md). Code, CSV và hình của các phần đã bỏ được bảo toàn trên nhánh cũ; bỏ khỏi phạm vi bắt buộc không có nghĩa xóa công việc cũ.

Lưới có **53 cấu hình CV chính + 3 E0 = 56**, cộng TabNet riêng. E5 có 22 cấu hình
(110 lượt fit), trong đó RF giữ **8 cấu hình**, không tự giảm. PCA so F1, số chiều
và thời gian fit; gần ngang điểm thì giải thích cách đơn giản hơn, không tự bật PCA.

## Tiến trình đã có trước lịch 10–17/11

| Phần việc | Người thực hiện | Trạng thái và minh chứng |
|---|---|---|
| Tải dữ liệu, split cố định | Tuấn Anh | Code đã merge, PR #3 |
| Runner, config, scaler/PCA, LR/SVM, E0, notebook khung | Tuấn Anh | Code/kết quả đã merge, PR #7; bàn giao cho ba người |
| Cleaning/imputation, mô hình cây | Thành | Code đã merge, PR #1, #4, #11 |
| EDA và E1b | Thành | PR #6, #12, #13 đã merge; không cần làm lại từ đầu |
| Evaluation, plotting, encoding, k-NN/NB, FeatureBuilder | Quang Anh | Code W3 đã merge, PR #8 |
| E2/E8, E9 và E5 k-NN/NB | Quang Anh | 45 cấu hình đã chạy local 07/11; E2/E8 chờ bàn giao/xác nhận Colab; phần mở rộng được giữ riêng |
| TabNet/E7 | Bảo | Có code và kết quả trên nhánh bàn giao; chưa coi hoàn tất trên main nếu PR chưa merge |
| Email, hồ sơ và các việc ngoài repo chưa đủ minh chứng | Người phụ trách theo lịch cũ | Giữ trạng thái chờ xác nhận, không tự tick hoặc bỏ mất |

Nội dung cũ được giữ nguyên trong mục lịch sử của từng file; trạng thái lịch sử
không tự biến thành nghĩa vụ còn lại hoặc kết quả đã được xác nhận trên Colab.

## 3. Cách làm việc (tóm tắt QUY-UOC.md)

1. **Nhánh riêng → PR → review chéo → merge.** Nhánh có mã việc (ví dụ `exp/TH1.3-e1a`); chỉ stage file của việc đó, không `git add .`. Dùng template PR, điền đủ. Không push thẳng `main`, không tự merge PR của mình; mọi PR cần ít nhất một approval.
2. **Vòng duyệt:** PR Thành → Bảo duyệt; PR Bảo → Anh duyệt; PR Anh → Thành duyệt. Quy tắc chung phản hồi trong 48 giờ; **tuần này cả nhóm cam kết duyệt trong ngày** vì lịch chỉ có 8 ngày. PR chỉ thêm CSV/hình duyệt trong ngày (vẫn cần approval). PR code mở đúng hạn ghi ở mục 5. Duyệt chậm thì báo nhóm để điều phối, không bỏ approval.
3. **Mỗi người sửa file của mình** (mục 5). Notebook do Anh giữ: ai cần thêm ô thì dán vào PR.
4. **Chạy thí nghiệm** bằng `run_batch("<đợt>", cfg, X_train, y_train, run_by="<tên>")`. Runner ghi thêm vào `reports/results/<đợt>.csv`; không xoá dòng cũ, không sửa hash. Hình lưu ở `reports/figures/`, vẽ bằng `plot_ablation`. **Hoàn tất** nghĩa là: đã review và merge, chạy được trên Colab runtime mới (ghi ngày, phiên bản), đủ CSV và hình, có 3–5 câu diễn giải do người phụ trách tự viết.
5. **Thứ tự cứng:** preprocessing (M1a) → E5 (M1b) → E6 (M2). Không đổi preprocessing sau E5; nếu buộc đổi thì chạy lại E5 trước E6. **Tập test chỉ dùng ở M2**, mỗi mô hình đúng một lần.
6. **Giờ công:** tổng hợp giờ thực tế theo mã việc vào `reports/evidence/hours/<tên>.csv`, kèm link PR, vào **CN 15/11** và **T3 17/11**. Không tự điền giờ thay người khác.
7. **Dùng AI** thì thêm một dòng (công cụ, file, cách dùng) vào `reports/evidence/ai-usage-log.md`.
8. Kẹt việc quá nửa ngày thì nhắn nhóm ngay.

## 4. Mốc

| Mốc | Hạn | Xong khi |
|---|---|---|
| **M1a. Chốt preprocessing** | **T5 12/11**, họp 21:00 | CSV và hình E1a, E2, E3, E4, E8 đã review và merge. Trong họp chốt `defaults` cuối, ghi lý do từng khoá; PR `defaults` merge trước **T6 13/11, 10:00** |
| **M1b. Xong CV mô hình** | **T7 14/11**, 23:59 | E5 LR/SVM/RF chạy trên đúng `defaults` đã merge ở M1a, CSV đã merge; TabNet đã trên `main` với cấu hình cuối; có khung báo cáo |
| **M2. Kết quả test, nháp báo cáo** | **T2 16/11**, họp 21:00 | E6 của LR, SVM, RF, Dummy và TabNet trên test; bảng so sánh, confusion matrix; file đặc trưng; README đủ mục; notebook Run all đạt trên runtime mới; nháp đủ mục 1–7. Trong họp: **chốt % đóng góp** |
| **M3. Hoàn tất bài** | **T3 17/11**, 21:00 | `reports/report.pdf` đã merge; repo public, tag `v1.0`; Run all đạt trên runtime mới khi không có secret; zip đúng cấu trúc, Thành đã giải nén thử |
| Nộp | theo LMS | Nộp ngay khi nơi nộp đã mở; muộn nhất hạn chính thức (hạn nội bộ 25/11) |

Họp (khoảng 30 phút, Google Meet, có ảnh hoặc link ghi hình; Thành ghi biên bản trong 24 giờ):

- **T3 10/11, 21:00, khởi động:** mỗi người xác nhận việc và hạn mở PR của mình; Thành báo hạn LMS.
- **T5 12/11, 21:00, M1a:** mỗi người 3 phút về đợt của mình; chốt `defaults` cuối theo quy tắc chung (chênh dưới một fold std thì giữ cách đơn giản hơn).
- **T2 16/11, 21:00, M2:** xem bảng E6 và TabNet; thống nhất ý cho mục 7; chốt % đóng góp; chia người đọc chéo báo cáo.
- **T3 17/11:** 10:00 Thành gửi mục 8 → 14:00 Bảo mở PR `report.pdf` → 17:00 merge → Anh gắn tag, Run all, đóng zip → 20:00 gửi Thành → 21:00 Thành kiểm xong, nộp nếu nơi nộp đã mở. Họp ngắn 21:00 nếu có sự cố.

## 5. Việc từng người

Cột *Hạn* là hạn mở PR nếu không ghi khác; **mốc cần sản phẩm đã merge**. Mỗi người
có checklist và lịch sử: [Thành](huong-dan/thanh.md), [Quang Anh](huong-dan/quang-anh.md),
[Bảo](huong-dan/bao.md). Bảng dưới đây là lịch tổng; hai nơi phải cùng mã việc.
PR E6 đầu vào phải merge trước khi Anh tổng hợp bảng; nếu có nguy cơ trễ, báo nhóm
điều phối trong mốc 17/11, không đánh dấu xong khi mới mở PR hoặc bỏ approval.

### Thành: thiếu dữ liệu, ba mô hình truyền thống, minh chứng, nộp bài

Sở hữu: `eda.py`, `cleaning.py`, `missing.py`, `models_linear.py`, `models_tree.py`; trong `kick.yaml` là khối `grid.E1a` và `models.*`; thư mục `reports/evidence/`. Duyệt PR của Anh.

| ID | Việc | Hạn |
|---|---|---|
| TH1.1 | Mở PR `giam-tai` → `main`. Anh kiểm chuyên môn và quy trình, Bảo approve | T3 10/11 |
| TH1.2 | LMS: hạn nộp, nơi nộp, lịch báo cáo tiến độ (đề §7), ghi nguồn và ngày xem; kiểm Google Sheet đăng ký nhóm còn đúng 3 tên (đề §6). Hạn sớm hơn 17/11 thì báo nhóm ngay | T3 10/11 |
| TH1.3 | E1a (3 cấu hình) → `E1a.csv`, hình; 3–5 câu đặt cạnh E1b | T4 11/11 |
| TH1.4 | Duyệt PR của Anh (E0, E2, E8, `defaults`) trong ngày | trong ngày |
| TH1.5 | Biên bản họp 10/11 và 12/11 | T6 13/11 |
| TH2.1 | Sau khi PR `defaults` đã merge: `git pull`, chạy E5 cho `random_forest` (8) trước, rồi `logreg` (8), `linear_svm` (6) → `E5-<mô hình>.csv`, hình | T7 14/11, 18:00 |
| TH2.2 | Nháp mục 2 (EDA, dùng CSV, hình và `eda_findings_decisions.md` đã có) và 4.1 (E1a, E1b) trong lúc E5 chạy | T7 14/11 |
| TH3.1 | E6 cho 3 mô hình bằng đoạn code ở mục 7 | CN 15/11, 18:00 |
| TH3.2 | Hình độ quan trọng đặc trưng của RF và hệ số LR lớn nhất | T2 16/11 |
| TH3.3 | Nháp mục 4.4 (E5); giờ công tuần | T2 16/11 |
| TH3.4 | Biên bản họp 16/11; nộp báo cáo tiến độ nếu lịch LMS rơi vào tuần này | T3 17/11 |
| TH4.1 | Mục 8 Teamwork: bảng phân công, % đóng góp đã chốt 16/11, ghi việc Tuấn Anh rút môn ngày 06/11 và phần bạn ấy đã làm (runner, cấu hình, E0, notebook khung); dẫn link biên bản. Gửi Bảo | T3 17/11, 10:00 |
| TH4.2 | Duyệt PR `report.pdf` cùng Anh (đọc chéo các mục mình không viết) | T3 17/11, 16:00 |
| TH4.3 | Nhận zip từ Anh, giải nén thử, nộp nếu nơi nộp đã mở, chụp màn hình gửi nhóm; giờ công cuối | T3 17/11, 21:00 |

### Anh: repo, notebook, mã hoá và đặc trưng, so sánh cuối, đóng gói

Sở hữu: `data_download.py`, `config.py`, `experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`, `encoding.py`, `feature_engineering.py`, `evaluation.py`, `plotting.py`, `feature_io.py` (mới); `notebooks/kick_pipeline.ipynb`; trong `kick.yaml` là khoá chung, `defaults`, `grid.E0`, `E2`, `E8`; `README.md`, `requirements.txt`. Duyệt PR của Bảo.

| ID | Việc | Hạn |
|---|---|---|
| AN1.1 | Repo ở `AnhNguyen-06`, địa chỉ trong notebook/README đúng; Thành, Bảo có quyền Write; **giữ** bảo vệ nhánh `main` (cần 1 approval) | T3 10/11 |
| AN1.2 | Sửa dòng nhật ký AI ngày 09/11 của Quang Anh về UTF-8; bản đồng bộ đã sửa, chờ review/merge để xác nhận xong | T3 10/11 |
| AN1.3 | E0 chạy lại (cấu hình đã bỏ `feature_selection`), E2 LR (3), E8 (8): bàn giao CSV, cấu hình, nguồn chạy của phần đã chạy local và xác nhận tái lập; RF của E2 bàn giao kèm, ghi "tham khảo". Số cột sau mã hoá, thời gian fit, hình, 3–5 câu mỗi đợt | T5 12/11, 12:00 |
| AN1.4 | Notebook: hình `plot_ablation` dưới mỗi đợt; Run all bản dev (`FULL_RUN = False`); PR xoá output | T5 12/11 |
| AN1.5 | Chốt `defaults` trong họp 12/11 từ E1a, E2, E3, E4, E8; ghi lý do từng khoá; mở PR ngay tối đó, merge trước T6 13/11, 10:00 | T5 12/11, 23:59 |
| AN1.6 | Duyệt PR của Bảo (TabNet, E3, E4) trong ngày | trong ngày |
| AN2.1 | `feature_io.py`: lưu ma trận sau tiền xử lý của cấu hình cuối (`build_pipeline(...)[:-1]`, fit trên train, test chỉ `transform`) thành `.h5` dạng CSR (`data`, `indices`, `indptr`, `shape`), nhãn ở `.npy`; có test đọc lại | T6 13/11 |
| AN2.2 | Nháp mục 3 (thiết kế pipeline: sơ đồ, khoá cấu hình, CV) và 4.2 (E2, E8) | T7 14/11 |
| AN3.1 | E6 cho `dummy` (gọi thẳng `final_eval`, không có E5) | CN 15/11 |
| AN3.2 | Notebook: gộp `reports/results/E6/*.csv` thành `E6_final.csv` và một bảng (accuracy, precision, recall, F1 lớp kick, F1-macro, ROC-AUC, thời gian fit); confusion matrix của LR, SVM, RF, TabNet; thêm ô TabNet do Bảo gửi. Run all trên runtime mới đạt | T2 16/11, 12:00 |
| AN3.3 | Đưa `.h5`, `.npy` lên GitHub Release `features-v1` cùng file `.npy` của Bảo (file không commit) | T2 16/11 |
| AN3.4 | README đủ mục đề §5: môn, mã môn, học kỳ, năm học; giảng viên; thành viên (mỗi người tự điền họ tên, MSSV, email); mục tiêu; cách chạy; cấu trúc thư mục; link báo cáo, Colab, Release | T2 16/11 |
| AN3.5 | Nháp mục 5 (so sánh cuối trên test) và 7 (Conclusion and limitations), gửi nhóm trước họp; giờ công tuần | T2 16/11, 18:00 |
| AN4.1 | Soát lịch sử trước public; notebook/README/PDF được review, ghi môi trường và thời gian thử; đặt REF qua PR, gắn tag `v1.0` lên commit cuối, clone theo tag và Run all không secret; không dời tag đã push | T3 17/11, 19:00 |
| AN4.2 | Đóng zip: `notebooks/` (bản đã chạy, giữ output), `modules/`, `reports/` (có `report.pdf`), `features/`. Gửi Thành; giờ công cuối | T3 17/11, 20:00 |

### Bảo: pipeline deep learning, co giãn và PCA, báo cáo

Sở hữu: `scaling_reduction.py`, `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`; trong `kick.yaml` là khối `grid.E3`, `E4`, `tabnet`; khung và bản PDF của báo cáo. Duyệt PR của Thành.

| ID | Việc | Hạn |
|---|---|---|
| BA1.1 | Đưa TabNet lên `main` qua PR riêng (cập nhật PR #17 hoặc mở PR mới): từ nhánh `bao` chỉ lấy `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`, `E7.csv`; **không** mang `cleaning.py`, `missing.py`, `decision.py`, `models_mlp.py`, `mlp.csv`. Anh duyệt | T4 11/11 |
| BA1.2 | E3 (8 cấu hình) và E4 (9) → CSV, hình, bảng số thành phần PCA giữ lại; 3–5 câu mỗi đợt | T5 12/11, 12:00 |
| BA1.3 | Khung báo cáo (Google Docs hoặc Overleaf) theo mục 6, ghi tên người viết dưới mỗi mục, gửi link nhóm | T4 11/11 |
| BA1.4 | Duyệt PR của Thành (`giam-tai`, E1a, E5, E6) trong ngày | trong ngày |
| BA2.1 | Cấu hình TabNet cuối: chọn từ 7 lần chạy trong `E7.csv` theo AUC và F1-macro trên validation (không nhìn test); ghi vào khối `tabnet`; đường loss và AUC validation theo epoch. Ghi rõ E7 chỉ có một lần validation, không có fold std | T6 13/11 |
| BA2.2 | Nháp mục 1 và 4.3 (E3, E4) | T7 14/11 |
| BA3.1 | TabNet trên test đúng một lần → `reports/results/E6/tabnet.csv` (cùng tên cột với `final_eval`: `accuracy_default`, `precision_kick_default`, `recall_kick_default`, `f1_macro_default`, `roc_auc_default`, `fit_time_s`) và `reports/results/preds/tabnet.csv` (`test_idx`, `y_true`, `score`, `pred_default`); gửi Anh ô notebook qua PR | CN 15/11, 18:00 |
| BA3.2 | Biểu diễn TabNet (đầu ra encoder cho train và test) lưu `.npy`, giao Anh đưa lên Release | CN 15/11 |
| BA3.3 | Nháp mục 6 (TabNet so với mô hình truyền thống tốt nhất trên cùng tập test: metric, thời gian huấn luyện, nhận xét; thua cũng là kết quả hợp lệ); giờ công tuần | T2 16/11 |
| BA4.1 | Ghép báo cáo; viết mục 9 (AI usage, lấy từ nhật ký AI) và References; trang đầu có link GitHub và Colab; hình, bảng đánh số và có chú thích | T3 17/11, 12:00 |
| BA4.2 | Xuất `reports/report.pdf`, mở PR (Anh approve, Thành đọc chéo), merge trước 17:00; giờ công cuối | T3 17/11, 14:00 |

## 6. Khung báo cáo (tiếng Anh)

| Mục | Nội dung | Người viết | Nháp xong |
|---|---|---|---|
| 1 | Introduction: bài toán Kick, mục tiêu | Bảo | 14/11 |
| 2 | Dataset and EDA | Thành | 14/11 |
| 3 | Pipeline design: các bước, khoá cấu hình, CV | Anh | 14/11 |
| 4.1 | Missing values: E1a, E1b | Thành | 14/11 |
| 4.2 | Encoding and statistical features: E2, E8 | Anh | 14/11 |
| 4.3 | Scaling and PCA: E3, E4 | Bảo | 14/11 |
| 4.4 | Hyperparameter tuning of LR, SVM, RF: E5 | Thành | 16/11 |
| 5 | Final comparison on the test set: E6 | Anh | 16/11 |
| 6 | Deep learning pipeline: TabNet vs traditional | Bảo | 16/11 |
| 7 | Conclusion and limitations | Anh (mỗi người góp 2–3 ý) | 16/11 |
| 8 | Teamwork: bảng phân công, % đóng góp, biên bản | Thành | 17/11 |
| 9 | AI usage statement | Bảo | 17/11 |
| | References | Bảo | 17/11 |

Mỗi đợt thí nghiệm trong báo cáo cần: một bảng hoặc hình có mean ± std, và 3–5 câu giải thích *vì sao*, dựa trên số đo. Độ bất định ghi đúng nguồn: fold std của CV khác CI bootstrap trên test.

## 7. Đoạn code E6 dùng chung (M2)

Chạy sau khi E5 đã chạy trên `defaults` cuối. CSV E5 ghi thêm, không xoá dòng cũ, nên `final_config` chỉ xét các dòng chạy trên đúng `defaults` hiện tại; không có dòng nào thì dừng, phải chạy E5 trước. Mỗi mô hình đánh giá test **một lần**.

```python
import json
from modules.experiment_runner import build_pipeline, load_results
from modules.pipeline_slots import collect_models
from modules.evaluation import final_eval

def final_config(model):
    """Cấu hình E5 có F1-macro CV cao nhất, chỉ xét dòng chạy trên defaults cuối."""
    keys = set(cfg["defaults"]) - {"model", "model_params", "subsample"}
    df = load_results(f"E5-{model}")
    runs = [json.loads(c) for c in df["config"]]
    ok = [all(r.get(k) == cfg["defaults"][k] for k in keys)
          and r.get("subsample") is None
          and r.get("high_cardinality_cols") == cfg["high_cardinality_cols"]
          for r in runs]
    df = df[ok]
    assert len(df), f"E5-{model}: chưa có dòng nào chạy trên defaults cuối"
    return json.loads(df.nlargest(1, "f1_macro_mean").iloc[0]["config"])

for m in ["logreg", "linear_svm", "random_forest"]:
    row = final_eval(m, build_pipeline(final_config(m)), X_train, y_train, X_test, y_test,
                     threshold=None, score=collect_models()[m]["score"])
    print(row[["model", "accuracy_default", "precision_kick_default", "recall_kick_default", "f1_macro_default"]])
```

Kết quả ghi vào `reports/results/E6/<mô hình>.csv` và `reports/results/preds/<mô hình>.csv`; commit cả hai.
