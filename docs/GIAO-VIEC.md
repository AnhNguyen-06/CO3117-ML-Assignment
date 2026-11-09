# Giao việc BTL Học máy: bản giảm tải (09/11/2026)

Nhóm 9, lớp CC02, CO3117 HK261: **Thành, Bảo, Anh** (Quang Anh, GitHub `AnhNguyen-06`). Task 1, dữ liệu dạng bảng, dataset Kick (OpenML 41162).

File này thay toàn bộ `docs/huong-dan/` cũ (vẫn còn trong lịch sử git). Nguyên tắc: làm **đủ từng yêu cầu** của đề `MLAssignment_ELv2.pdf`, lấy **cả hai phần điểm cộng** (pipeline deep learning, repo GitHub), giảm phạm vi thí nghiệm và giữ quy trình làm việc.

> **Trạng thái 09/11:** bộ quy tắc đã chốt nằm ở [QUY-UOC.md](QUY-UOC.md).
> Các bảng phân công/mốc trong file này là bản nháp chờ **Thành viết lại chi tiết**;
> không coi việc chưa có trên `main` là đã hoàn tất. Nếu có khác biệt, theo QUY-UOC.md.
> Sau khi Thành cập nhật, Quang Anh kiểm lại trước khi PR được duyệt và merge `main`.
> **25/11 là hạn nộp nội bộ dự kiến**, hạn chính thức và lịch báo cáo tiến độ phải xác nhận trên LMS.

## 1. Đối chiếu đề: yêu cầu nào, làm ở đâu, ai làm

| Đề yêu cầu | Làm ở đâu | Ai | Tình trạng |
|---|---|---|---|
| EDA bắt buộc: thống kê mô tả, trực quan hoá, giá trị thiếu, ngoại lai, phân phối (§2, §4) | `eda.py`, các CSV `eda_*`, hình EDA | Thành | ✅ xong |
| Làm sạch dữ liệu | `cleaning.py` | Thành | ✅ xong |
| Xử lý giá trị thiếu, "practice imputation" (§4.1) | E1b: 4 imputer, sai số khôi phục; E1a: 3 imputer, ảnh hưởng lên F1 | Thành | E1b ✅, E1a còn chạy |
| Mã hoá biến phân loại, "practice encoding" (§4.1) | E2: one-hot, ordinal, target | Anh | còn chạy |
| Tách train/test | `holdout_split`, 20% phân tầng, seed 2026 | Anh | ✅ xong |
| Đặc trưng thống kê (mean, std) (§2) | E8: `FeatureBuilder` (tỉ số giá, mean/std theo nhóm) | Anh | còn chạy |
| Scaling: MinMax (cấu hình `feature_range`) và Standard (§4.1) | E3: none, standard, MinMax [0, 1], MinMax [−1, 1] | Bảo | còn chạy |
| PCA giữ 90%, 95% phương sai (§4.1) | E4 | Bảo | còn chạy |
| Model: LR, SVM, RF, có so sánh (§4.1) | E5: dò siêu tham số trên CV 5 fold | Thành | còn chạy |
| Pipeline cấu hình được ở mọi bước (§4.1) | mọi lựa chọn là một khoá trong `configs/kick.yaml` | Anh | ✅ xong |
| Đánh giá: accuracy, precision, recall, F1 (§2) | E6 trên tập test, kèm confusion matrix | Thành, Anh | mốc 2 |
| Nộp: EDA report, mô tả pipeline, các cấu hình đã thử, so sánh giữa cấu hình (§4.1) | báo cáo các mục 2–5 | cả nhóm | mốc 2–3 |
| Colab Run all, không mount Drive, tải dữ liệu từ link công khai (§5) | `notebooks/kick_pipeline.ipynb` | Anh | khung ✅ |
| File đặc trưng `.npy`/`.h5` (§5) | ma trận sau tiền xử lý (`.h5`), biểu diễn TabNet (`.npy`) | Anh, Bảo | mốc 2 |
| Zip gồm `notebooks/ modules/ reports/ features/` (§5) | | Anh | mốc 3 |
| Báo cáo PDF có bảng phân công và % đóng góp (§5, §6) | `reports/report.pdf` | Bảo ghép, Thành viết mục 8 | mốc 3 |
| Minh chứng làm việc nhóm: biên bản, ảnh (§6, 5%) | `reports/evidence/meetings/` | Thành | 3 biên bản đã có trên nhánh đề xuất, chưa merge main; lịch tiếp theo chờ chốt |
| Báo cáo tiến độ định kỳ theo lịch thầy đăng (§7, Note) | lấy nội dung từ biên bản họp gần nhất | Thành | xem lịch trên LMS |
| Đăng ký nhóm trên Google Sheet (§6) | sửa còn 3 tên | Thành | kiểm lại |
| **+5%** pipeline DL so với pipeline truyền thống | TabNet (E7), so trên cùng tập test | Bảo | E7 đã chạy trên nhánh `bao` |
| **+5%** repo GitHub public, README đủ mục (§5) | `README.md` | Anh | mốc 2–3 |

## 2. Đã cắt gì

| Bỏ | Vì sao vẫn đủ yêu cầu |
|---|---|
| E9 chọn đặc trưng | đề chỉ lấy PCA làm ví dụ giảm chiều; E4 đã có PCA |
| E10 ngưỡng quyết định, McNemar, E5final, tổng hợp E6 thành module riêng | dùng ngưỡng mặc định; E5 chạy trên preprocessing cuối rồi E6 trên test. Giữ bảng E6 trong notebook và CI mà `final_eval` đã có |
| SVC kernel RBF, MLP | LinearSVC đã là SVM; điểm cộng DL đã có TabNet |
| Decision Tree, k-NN, Naive Bayes: không dò, không so | đề chỉ đòi LR, SVM, RF. Code của chúng vẫn để trong `modules/` vì đã viết xong; không ai phải chạy |
| E1a, E2 chỉ bắt buộc chạy với LR | đủ để so cách điền thiếu và mã hoá trên LR; RF của E2 đã chạy được giữ làm tham khảo, không yêu cầu chạy thêm |
| k-NN trong E3 | E3 chỉ cần LR và SVM, hai mô hình nhạy với thang đo |
| Không cắt quy trình PR/review, giờ công, AI, minh chứng và giới hạn file/hàm | giữ theo QUY-UOC.md; mã việc và lịch chi tiết do Thành cập nhật, E5 có ngoại lệ nhận defaults giữa tuần từ M1a |

E8 giữ bốn cấu hình **không thêm / chỉ tỉ số / chỉ thống kê nhóm / cả hai** × LR/RF,
không bật `usage`: **8 cấu hình**, tận dụng phần đã chạy local của Quang Anh sau khi
bàn giao và xác nhận tái lập. Code/kết quả E9, k-NN/NB và các phần mở rộng đã làm
được bảo toàn riêng; bỏ khỏi phạm vi bắt buộc không có nghĩa xóa công việc cũ.

Lưới có **53 cấu hình CV chính + 3 E0 = 56**, cộng TabNet riêng. E5 có 22 cấu hình
(110 lượt fit với CV 5 fold), chỉ chạy sau khi preprocessing đã chốt và merge.

## 3. Cách làm việc

1. **Nhánh riêng → PR → review chéo → merge.** Không push thẳng `main`, không tự merge do quá 24/48 giờ. PR Thành do Bảo duyệt, PR Bảo do Quang Anh duyệt, PR Quang Anh do Thành duyệt. Dùng template PR; phản hồi trong 48 giờ, PR chỉ thêm CSV/hình review trong ngày. Trễ thì báo nhóm điều phối, không bỏ approval.
2. **Mỗi người chỉ sửa file của mình** (mục 5, chờ Thành xác nhận lại). Notebook do Anh giữ: ai cần thêm ô thì dán vào PR. Python dưới 200 dòng/file và dưới 50 dòng/hàm.
3. **Chạy thí nghiệm** bằng `run_batch("<đợt>", cfg, X_train, y_train, run_by="<tên>")`. Runner tự ghi `reports/results/<đợt>.csv`. Hình lưu ở `reports/figures/`, vẽ bằng `plot_ablation`. Local dùng để phát triển; trước khi tính hoàn tất hoặc dùng số trong báo cáo phải xác nhận trên Colab runtime mới, ghi môi trường/ngày và kiểm khớp CSV. Không ghi đè nguồn hay hash kết quả cũ.
4. **Tập test chỉ dùng ở mốc 2**, mỗi mô hình đúng một lần, sau khi đã chọn cấu hình trên CV.
5. **Dùng AI** thì thêm một dòng vào `reports/evidence/ai-usage-log.md` (đề cương môn bắt khai báo).
6. **Giữ nhật ký giờ công và biên bản.** Mỗi người tổng hợp giờ thực tế theo đầu việc cuối tuần vào `reports/evidence/hours/<tên>.csv`, kèm link PR. Giữ log đã có, kể cả của Tuấn Anh. Mỗi buổi họp có biên bản/ảnh hoặc link ghi hình theo template; lịch chi tiết do Thành lập lại.
7. Kẹt việc quá một ngày thì nhắn nhóm ngay.

## 4. Ba mốc

| Mốc | Hạn | Xong khi |
|---|---|---|
| **M1a. Chốt preprocessing** | **Mục tiêu T6 13/11** | CSV và hình E1a, E2, E3, E4, E8 đã review/merge; chốt lý do từng khóa và merge `defaults` cuối trước E5 |
| **M1b. Xong CV mô hình** | **Mục tiêu CN 15/11** | E5 LR/SVM/RF chạy trên đúng defaults M1a; kết quả và TabNet đã review/merge, có link khung báo cáo. Nếu trễ, dời E5 sang đầu M2 và ghi rõ, không chạy E6 trước E5 |
| **M2. Xong kết quả test, nháp báo cáo** | **CN 22/11**, họp 20:00 | E6 của LR, SVM, RF, Dummy và TabNet trên test; bảng so sánh, confusion matrix; file đặc trưng đã lưu; README đủ mục; notebook Run all đạt trên runtime mới; mỗi người viết xong nháp các mục báo cáo của mình |
| **M3. Nộp bài (hạn nội bộ)** | **Dự kiến T4 25/11**, 23:59 | `reports/report.pdf` có bảng phân công và % đóng góp; repo public, tag `v1.0`; Run all đạt trên runtime mới khi không có secret; zip đúng cấu trúc; Thành nộp đúng hạn chính thức xác nhận trên LMS |

Lịch họp/đóng gói sau đây là **dự kiến nội bộ, chờ Thành lập lại và xác nhận LMS**:
họp chốt báo cáo và % đóng góp T3 24/11, 20:00; ngày 25/11 Bảo bàn giao `report.pdf`
đã review/merge trước 18:00 → Anh gắn tag, kiểm Run all và gửi zip trước 21:00 → Thành
nộp. Không mặc định 26–30/11 được phép nộp trễ hoặc có gia hạn.

## 5. Việc từng người

### Thành: thiếu dữ liệu, ba mô hình truyền thống, minh chứng, nộp bài

Sở hữu: `eda.py`, `cleaning.py`, `missing.py`, `models_linear.py`, `models_tree.py`; trong `kick.yaml` là khối `grid.E1a` và `models.*`; thư mục `reports/evidence/`.

**Bước tiếp theo:** Thành cập nhật lịch, mã việc, phân công chi tiết của ba người
theo QUY-UOC.md; Quang Anh kiểm lại. Chỉ đưa `giam-tai` vào `main` sau review và
approval, không tự merge bản phân công nháp hiện tại.

M1 (M1a mục tiêu 13/11 trước E5; M1b mục tiêu 15/11, lịch chi tiết chờ Thành):
- [ ] E1a (3 cấu hình) → `E1a.csv` và hình.
- [ ] Sau khi defaults M1a đã chốt/merge, chạy E5 cho `logreg` (8 cấu hình), `linear_svm` (6), `random_forest` (8) → các file `E5-<mô hình>.csv` và hình. Chạy RF trước trong bước E5; nếu trễ chuyển đầu M2, trước E6.
- [ ] Xem LMS: hạn nộp, nơi nộp, **lịch nộp báo cáo tiến độ** (đề §7). Hạn sớm hơn 25/11 thì báo nhóm ngay. Có lịch báo cáo tiến độ thì nộp đúng hạn, nội dung lấy từ biên bản họp gần nhất.
- [ ] Kiểm Google Sheet đăng ký nhóm (đề §6): còn đúng 3 tên Thành, Bảo, Anh.
- [ ] Biên bản họp 08/11 (nếu đã họp) và 15/11.

M2 (CN 22/11):
- [ ] E6 cho 3 mô hình (đoạn code ở mục 7); thêm hình độ quan trọng đặc trưng của Random Forest.
- [ ] Nháp mục 2 (EDA, dùng CSV, hình và `eda_findings_decisions.md` đã có), 4.1 (E1a, E1b), 4.4 (E5).
- [ ] Biên bản họp 22/11.

M3 (hạn nội bộ dự kiến T4 25/11, chờ xác nhận LMS):
- [ ] Mục 8 Teamwork: bảng phân công ba người, % đóng góp (chốt ở buổi họp 24/11), ghi việc Tuấn Anh rút môn ngày 06/11 và phần bạn ấy đã làm (runner, cấu hình, E0, notebook khung); dẫn link các biên bản.
- [ ] Biên bản họp 24/11.
- [ ] Nhận zip từ Anh, giải nén thử, nộp lên Drive của thầy, chụp màn hình xác nhận gửi nhóm.

### Anh: repo, notebook, mã hoá và đặc trưng, so sánh cuối, đóng gói

Sở hữu: `data_download.py`, `config.py`, `experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`, `encoding.py`, `feature_engineering.py`, `evaluation.py`, `plotting.py`, `feature_io.py` (mới); `notebooks/kick_pipeline.ipynb`; trong `kick.yaml` là khoá chung, `defaults`, `grid.E0`, `E2`, `E8`; `README.md`, `requirements.txt`.

M1 (M1a mục tiêu 13/11 trước E5; M1b mục tiêu 15/11, lịch chi tiết chờ Thành):
- [ ] Repo đã chuyển sang `AnhNguyen-06`; kiểm địa chỉ notebook/README và quyền Write của Thành/Bảo. Giữ yêu cầu PR/approval trên `main`.
- [ ] E0 chạy lại (tự chạy vì cấu hình bỏ `feature_selection`), E2 LR (3), E8 (8) → CSV và hình. Bàn giao RF E2 làm tham khảo, không bắt chạy thêm; bảo toàn W4 mở rộng riêng.
- [ ] Notebook: thêm hình `plot_ablation` dưới mỗi đợt; Run all bản dev.
- [ ] Ở M1a (mục tiêu 13/11), chốt `defaults` từ E1a, E2, E3, E4, E8 trước E5. Chênh dưới một fold std thì giữ lựa chọn đơn giản hơn; ghi lý do, mở PR để Thành review và merge. Nếu trễ dời E5, không tráo preprocessing trước E6.

M2 (CN 22/11):
- [ ] E6 cho `dummy` (mức sàn: gọi thẳng `final_eval`, không có E5).
- [ ] Notebook mục 8: gộp `reports/results/E6/*.csv` thành `E6_final.csv` và một bảng (accuracy, precision, recall, F1-macro, ROC-AUC, thời gian fit); vẽ confusion matrix của LR, SVM, RF và TabNet. Thêm ô TabNet do Bảo gửi. Run all trên runtime mới phải đạt.
- [ ] `feature_io.py` gọn: lưu ma trận sau tiền xử lý của cấu hình cuối (`build_pipeline(...)[:-1]`, fit trên train, test chỉ `transform`) thành `.h5` dạng CSR (`h5py`: `data`, `indices`, `indptr`, `shape`), nhãn ở `.npy`. File không commit (`.gitignore` đã chặn): đưa lên GitHub Release `features-v1` cùng file `.npy` của Bảo.
- [ ] README đủ mục đề §5: môn, mã môn, học kỳ, năm học; giảng viên; thành viên (mỗi người tự điền họ tên, MSSV, email); mục tiêu; cách chạy; cấu trúc thư mục; link báo cáo, Colab, Release đặc trưng.
- [ ] Nháp mục 3 (thiết kế pipeline: sơ đồ, các khoá cấu hình, CV 5 fold), 4.2 (E2, E8), 5 (so sánh cuối trên test).

M3 (hạn nội bộ dự kiến T4 25/11, chờ xác nhận LMS):
- [ ] Nháp mục 7 (Conclusion and limitations) trước buổi họp 24/11; mỗi người góp 2–3 ý.
- [ ] Repo public; đặt `REF = "v1.0"` trong notebook, commit, gắn tag `v1.0`; Run all trên runtime mới, không secret; ghi thời gian chạy và phiên bản thư viện vào README.
- [ ] Đóng zip: `notebooks/` (bản đã chạy, giữ output), `modules/`, `reports/` (có `report.pdf`), `features/` (file trên Release). Gửi Thành trước 21:00.

### Bảo: pipeline deep learning, co giãn và PCA, báo cáo

Sở hữu: `scaling_reduction.py`, `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`; trong `kick.yaml` là khối `grid.E3`, `E4`, `tabnet`; khung và bản PDF của báo cáo.

M1 (M1a mục tiêu 13/11 trước E5; M1b mục tiêu 15/11, lịch chi tiết chờ Thành):
- [ ] Đưa TabNet lên `main`. Từ nhánh `bao`, chỉ lấy file TabNet; **không** mang `cleaning.py`, `missing.py` (bản trên `main` mới hơn), `decision.py`, `models_mlp.py`, `mlp.csv` (58 000 dòng):
  Bàn giao qua PR riêng (PR #17 cần cập nhật phạm vi/mô tả tương ứng); giữ bản
  cleaning/missing mới trên main. Quang Anh review, kiểm thử và approval trước
  merge; không copy vào main rồi push thẳng. Bảo toàn các phần bị cắt trên nhánh cũ.
- [ ] Chọn cấu hình TabNet cuối từ `E7.csv` (đã có 7 lần chạy, chọn trên validation), ghi vào khối `tabnet`; vẽ đường loss và AUC validation theo epoch.
- [ ] E3 (8 cấu hình) và E4 (9) → CSV, hình, bảng số thành phần PCA giữ lại.
- [ ] Khung báo cáo (Google Docs hoặc Overleaf) theo mục 6, gửi link trong họp.

M2 (CN 22/11):
- [ ] TabNet trên test đúng một lần → `reports/results/E6/tabnet.csv` (cùng tên cột với `final_eval`: `accuracy_default`, `precision_kick_default`, `recall_kick_default`, `f1_macro_default`, `roc_auc_default`, `fit_time_s`) và `reports/results/preds/tabnet.csv` (`test_idx`, `y_true`, `score`, `pred_default`), để Anh gộp bảng và vẽ confusion matrix. Gửi Anh ô notebook.
- [ ] Lưu biểu diễn TabNet (đầu ra của encoder cho train và test) thành `.npy`, đưa cho Anh để lên Release.
- [ ] Nháp mục 1, 4.3 (E3, E4), 6 (TabNet so với mô hình truyền thống tốt nhất trên cùng tập test: metric, thời gian huấn luyện, nhận xét. TabNet thua cũng là kết quả hợp lệ, đề không đòi DL phải thắng).

M3 (hạn nội bộ dự kiến T4 25/11, chờ xác nhận LMS):
- [ ] Ghép báo cáo; viết mục 9 (AI usage, lấy từ nhật ký AI) và References; trang đầu có link GitHub và Colab; hình và bảng đánh số, có chú thích.
- [ ] Xuất `reports/report.pdf`, bàn giao qua PR và review/merge trước giờ đóng gói (dự kiến 18:00 T4 25/11; Thành chốt lại lịch).

## 6. Khung báo cáo (tiếng Anh)

| Mục | Nội dung | Người viết |
|---|---|---|
| 1 | Introduction: bài toán Kick, mục tiêu | Bảo |
| 2 | Dataset and EDA | Thành |
| 3 | Pipeline design: các bước, khoá cấu hình, CV | Anh |
| 4.1 | Missing values: E1a, E1b | Thành |
| 4.2 | Encoding and statistical features: E2, E8 | Anh |
| 4.3 | Scaling and PCA: E3, E4 | Bảo |
| 4.4 | Hyperparameter tuning of LR, SVM, RF: E5 | Thành |
| 5 | Final comparison on the test set: E6 | Anh |
| 6 | Deep learning pipeline: TabNet vs traditional | Bảo |
| 7 | Conclusion and limitations | Anh (mỗi người góp 2–3 ý) |
| 8 | Teamwork: bảng phân công, % đóng góp, biên bản | Thành |
| 9 | AI usage statement | Bảo |
| | References | Bảo |

Mỗi đợt thí nghiệm trong báo cáo cần: một bảng hoặc hình có mean ± std, và 3–5 câu giải thích *vì sao*, dựa trên số đo.

## 7. Đoạn code E6 dùng chung (mốc 2)

Chạy sau khi `defaults` M1a đã chốt và E5 đã chạy trên đúng defaults đó.
CSV E5 cũ/v0 không được trộn vào lựa chọn cuối; lọc đúng cấu hình nguồn hoặc
chạy lại E5 cần thiết trước E6. Mỗi mô hình đánh giá test **một lần**.

```python
import json
from modules.experiment_runner import build_pipeline, load_results
from modules.pipeline_slots import collect_models
from modules.evaluation import final_eval

def final_config(model):
    """Cấu hình đã được CV chọn trên preprocessing cuối, không thay pipeline ngầm."""
    best = load_results(f"E5-{model}").nlargest(1, "f1_macro_mean").iloc[0]
    run = json.loads(best["config"])
    keys = set(cfg["defaults"]) - {"model", "model_params", "subsample"}
    assert all(run[k] == cfg["defaults"][k] for k in keys), "E5 preprocessing mismatch"
    assert run["high_cardinality_cols"] == cfg["high_cardinality_cols"]
    assert run["subsample"] is None, "E5/E6 must use the same full training set"
    return run

for m in ["logreg", "linear_svm", "random_forest"]:
    row = final_eval(m, build_pipeline(final_config(m)), X_train, y_train, X_test, y_test,
                     threshold=None, score=collect_models()[m]["score"])
    print(row[["model", "accuracy_default", "precision_kick_default", "recall_kick_default", "f1_macro_default"]])
```

Kết quả ghi vào `reports/results/E6/<mô hình>.csv` và `reports/results/preds/<mô hình>.csv`; commit cả hai.
