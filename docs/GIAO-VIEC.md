# Giao việc BTL Học máy: bản giảm tải (09/11/2026)

Nhóm 9, lớp CC02, CO3117 HK261: **Thành, Bảo, Anh** (Quang Anh, GitHub `AnhNguyen-06`). Task 1, dữ liệu dạng bảng, dataset Kick (OpenML 41162).

File này thay toàn bộ `docs/huong-dan/` cũ (vẫn còn trong lịch sử git). Nguyên tắc: làm đúng những gì đề `MLAssignment_ELv2.pdf` đòi, cộng hai phần điểm cộng (pipeline deep learning, repo GitHub), bỏ hết phần thừa. **Chỉ có ba mốc, mốc cuối là nộp bài ngày T4 25/11.**

## 1. Đề đòi gì, nhóm đáp ứng bằng gì

| Tiêu chí (đề §7) | Đề đòi | Nhóm làm | Tình trạng |
|---|---|---|---|
| Pipeline truyền thống (40%) | EDA, tiền xử lý, trích đặc trưng, huấn luyện, đánh giá; mỗi bước cấu hình được | EDA (`eda.py`); làm sạch, điền thiếu, mã hoá, co giãn, PCA, đặc trưng thống kê, tất cả chọn được trong `configs/kick.yaml`; LR, SVM, RF (thêm DT, k-NN, NB); accuracy, precision, recall, F1 | code đã xong, còn chạy thí nghiệm |
| Phân tích, thí nghiệm (25%) | so nhiều cấu hình, giải thích kết quả, ưu và nhược điểm | E1a, E2, E3, E4, E8 (so tiền xử lý), E5 (dò siêu tham số) trên CV 5 fold; E6 so mọi mô hình trên tập test | lưới đã viết sẵn |
| Báo cáo (20%) | cấu trúc rõ, bảng, hình, bảng phân công, % đóng góp | báo cáo tiếng Anh 9 mục (mục 6 của file này) | chưa bắt đầu |
| Sản phẩm (10%) | Run all chạy được, đủ bốn thư mục, file đặc trưng `.npy`/`.h5` | notebook Colab, zip có `notebooks/ modules/ reports/ features/` | khung đã có |
| Làm việc nhóm (5%) | ảnh, video, biên bản họp | biên bản các buổi họp, kèm ảnh chụp màn hình | có 3 biên bản (21/10, 25/10, 01/11) |
| Điểm cộng DL (+5%) | pipeline deep learning so với pipeline truyền thống | TabNet (E7), thầy đã nhận; so trên cùng tập test | E7 đã chạy trên nhánh `bao` |
| Điểm cộng GitHub (+5%) | repo public, README đủ mục | README theo đề §5 | khung đã có |

Đã xong và giữ nguyên: EDA (`eda.py` cùng các CSV, hình), E0, E1b, runner, `cleaning.py`, `missing.py`, `encoding.py`, `feature_engineering.py`, `evaluation.py`, `plotting.py`, `scaling_reduction.py`, các file `models_*.py`.

## 2. Đã cắt gì

| Bỏ | Vì sao |
|---|---|
| E9 chọn đặc trưng (`feature_selection.py`) | đề chỉ lấy PCA làm ví dụ giảm chiều; E4 (PCA) đã đủ |
| E10 ngưỡng quyết định (`decision.py`, `plot_thresholds`) | đề không đòi; mất cân bằng lớp đã xử lý bằng `class_weight` trong E5 |
| SVC kernel RBF | chạy hàng giờ; LinearSVC đã là SVM |
| MLP | không bắt buộc; phần điểm cộng DL đã có TabNet |
| E5final, `aggregate_e6`, `compare_with_final`, McNemar | E6 chỉ cần một bảng metric trên test cùng confusion matrix. Khoảng tin cậy bootstrap `final_eval` vẫn tự tính, không tốn thêm việc |
| Quy trình cũ: luật ranh giới tuần, PR bắt buộc, review chéo 48 giờ, template PR, nhật ký giờ công, mã việc theo tuần, giới hạn 200 dòng mỗi file | tốn giờ mà đề không chấm |
| Lưới thí nghiệm lớn | còn khoảng 80 lần chạy CV, viết sẵn trong `configs/kick.yaml` |

## 3. Cách làm việc

1. **Không bắt buộc PR.** Push thẳng lên `main`:
   ```bash
   git pull                          # trước khi bắt đầu
   git add <file của mình>           # không dùng "git add ." để khỏi kéo theo file rác
   git commit -m "E3: scaling results"
   git pull --rebase && git push
   ```
   Muốn người khác xem trước thì mở PR, nhưng không bắt buộc.
2. **Mỗi người chỉ sửa file của mình** (bảng ở mục 5). Notebook do Anh giữ: ai cần thêm ô thì gửi đoạn code cho Anh qua Zalo, để tránh xung đột file `.ipynb`.
3. **Thí nghiệm chạy qua runner**: `run_batch("<đợt>", cfg, X_train, y_train, run_by="<tên>")`. Runner tự ghi `reports/results/<đợt>.csv`. Hình lưu ở `reports/figures/`, vẽ bằng `plot_ablation`. Không xoá dòng cũ trong CSV. Chạy trên Colab hay máy mình đều được, miễn là commit CSV.
4. **Tập test chỉ dùng ở mốc 2**, mỗi mô hình đúng một lần, sau khi đã chọn cấu hình trên CV.
5. **Dùng AI** thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.
6. **Họp 3 buổi**, mỗi buổi khoảng 30 phút trên Google Meet, có chụp màn hình. Thành ghi biên bản ngắn theo `reports/evidence/meetings/_template.md`, lưu `reports/evidence/meetings/<yyyy-mm-dd>.md` trong 24 giờ.
7. Kẹt việc quá một ngày thì nhắn nhóm ngay, không đợi tới mốc.

## 4. Ba mốc

| Mốc | Hạn | Xong khi |
|---|---|---|
| **M1. Xong thí nghiệm trên CV** | **CN 15/11**, họp 20:00 | CSV và hình của E1a, E2, E3, E4, E8 cùng mọi file `E5-<mô hình>.csv` đã trên `main`; TabNet đã trên `main`; có link khung báo cáo. Trong họp, chốt `defaults` cuối và cấu hình tốt nhất của từng mô hình |
| **M2. Xong kết quả test, nháp báo cáo** | **CN 22/11**, họp 20:00 | E6 của mọi mô hình và TabNet trên test; bảng so sánh, confusion matrix; file đặc trưng đã lưu; notebook Run all đạt trên runtime mới; mỗi người viết xong nháp các mục báo cáo của mình |
| **M3. Nộp bài** | **T4 25/11**, 23:59 | `reports/report.pdf` có bảng phân công và % đóng góp; repo public, tag `v1.0`, README đủ mục; Run all đạt trên runtime mới khi không có secret; zip đúng cấu trúc; Thành đã nộp lên Drive của thầy |

Buổi họp chốt báo cáo và % đóng góp: **T3 24/11, 20:00**. Riêng ngày nộp T4 25/11 có thứ tự: Bảo push `report.pdf` trước 18:00 → Anh gắn tag `v1.0`, chạy Run all, đóng zip, gửi Thành trước 21:00 → Thành nộp. Ngày 26/11 đến 30/11 chỉ dùng khi có sự cố.

## 5. Việc từng người

### Thành

Sở hữu: `eda.py`, `cleaning.py`, `missing.py`, `models_linear.py`, `models_tree.py`; trong `kick.yaml` là khối `grid.E1a` và `models.logreg`, `linear_svm`, `random_forest`, `decision_tree`; thư mục `reports/evidence/`.

**Hôm nay (09/11):** merge nhánh `giam-tai` vào `main` (`git checkout main && git merge giam-tai && git push`), rồi gửi link file này lên nhóm Zalo.

M1 (CN 15/11):
- [ ] E1a (10 cấu hình) → `E1a.csv` và hình ablation. Mang lựa chọn thắng tới họp.
- [ ] E5 cho `logreg` (8 cấu hình), `linear_svm` (6), `random_forest` (8), `decision_tree` (6) → các file `E5-<mô hình>.csv`. Chạy Random Forest trước vì nó chậm nhất.
- [ ] Xem LMS: hạn nộp và nơi nộp. Hạn sớm hơn 25/11 thì báo nhóm ngay.
- [ ] Biên bản họp 08/11 (nếu đã họp) và 15/11.

M2 (CN 22/11):
- [ ] E6 cho 4 mô hình của mình (đoạn code ở mục 7); thêm hình độ quan trọng đặc trưng của Random Forest.
- [ ] Nháp mục 2 (EDA, dùng CSV, hình và `eda_findings_decisions.md` đã có), 4.1 (E1a, E1b), 4.4 (phần LR, SVM, DT, RF).
- [ ] Biên bản họp 22/11.

M3 (T4 25/11):
- [ ] Mục 8 Teamwork: bảng phân công ba người, % đóng góp (chốt ở buổi họp 24/11), ghi việc Tuấn Anh rút môn ngày 06/11 và phần bạn ấy đã làm (runner, cấu hình, E0, notebook khung); dẫn link các biên bản.
- [ ] Biên bản họp 24/11.
- [ ] Nhận zip từ Anh, giải nén thử, nộp lên Drive của thầy, chụp màn hình xác nhận gửi nhóm.

### Anh (Quang Anh)

Sở hữu: `data_download.py`, `config.py`, `experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`, `encoding.py`, `feature_engineering.py`, `evaluation.py`, `plotting.py`, `models_knn_nb.py`; `notebooks/kick_pipeline.ipynb`; trong `kick.yaml` là khoá chung, `defaults`, `grid.E0`, `E2`, `E8`, `models.knn`, `gaussian_nb`; `README.md`, `requirements.txt`.

M1 (CN 15/11):
- [ ] Repo: nếu vẫn còn ở `EigenKai` thì nhờ Tuấn Anh chuyển sang `AnhNguyen-06`, đổi `REPO` trong notebook. Tắt bảo vệ nhánh `main` nếu đang bật, để push thẳng được. Thành và Bảo phải có quyền Write.
- [ ] E0 chạy lại (tự chạy, vì cấu hình đã bỏ khoá `feature_selection`), E2 (6 cấu hình), E8 (4) → CSV và hình.
- [ ] E5 cho `knn` (4, mẫu con 20 000 dòng), `gaussian_nb` (3).
- [ ] Notebook: thêm hình `plot_ablation` dưới mỗi đợt; Run all bản dev.
- [ ] Trong họp: chốt `defaults` cuối từ lựa chọn thắng của E1a, E2, E3, E4, E8. Hai lựa chọn chênh nhau ít hơn một độ lệch chuẩn thì giữ lựa chọn đơn giản hơn. Commit ngay tối đó.

M2 (CN 22/11):
- [ ] E6 cho `knn`, `gaussian_nb`, `dummy` (Dummy không có E5: gọi thẳng `final_eval`).
- [ ] Notebook mục 8: gộp `reports/results/E6/*.csv` thành `E6_final.csv` và một bảng (accuracy, precision, recall, F1-macro, ROC-AUC, thời gian fit); vẽ confusion matrix của 2–3 mô hình đứng đầu và TabNet. Ô TabNet và ô lưu đặc trưng lấy từ Bảo. Run all trên runtime mới phải đạt.
- [ ] README đủ mục đề §5: môn, mã môn, học kỳ, năm học; giảng viên; thành viên (mỗi người tự điền họ tên, MSSV, email); mục tiêu; cách chạy; cấu trúc thư mục; link báo cáo và Colab.
- [ ] Nháp mục 3 (thiết kế pipeline: sơ đồ, các khoá cấu hình, CV 5 fold), 4.2 (E2, E8), 4.4 (phần k-NN, NB), 5 (so sánh cuối trên test).

M3 (T4 25/11):
- [ ] Repo public; đặt `REF = "v1.0"` trong notebook, commit, gắn tag `v1.0`; Run all trên runtime mới, không secret; ghi thời gian chạy và phiên bản thư viện vào README.
- [ ] Đóng zip: `notebooks/` (bản đã chạy, giữ output), `modules/`, `reports/` (có `report.pdf`), `features/` (lấy từ Release của Bảo). Gửi Thành trước 21:00.

### Bảo

Sở hữu: `scaling_reduction.py`, `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`, `feature_io.py`; trong `kick.yaml` là khối `grid.E3`, `E4`, `tabnet`; khung và bản PDF của báo cáo.

M1 (CN 15/11):
- [ ] Đưa TabNet lên `main`. Từ nhánh `bao`, chỉ lấy file TabNet; **không** mang `cleaning.py`, `missing.py` (bản trên `main` mới hơn), `decision.py`, `models_mlp.py`, `mlp.csv` (58 000 dòng):
  ```bash
  git checkout main && git pull
  git checkout origin/bao -- modules/tabnet_data.py modules/tabnet_pipeline.py modules/tabnet_experiments.py reports/results/E7.csv
  pytest -q && git commit -m "E7: TabNet pipeline" && git push
  ```
- [ ] Chọn cấu hình TabNet cuối từ `E7.csv` (đã có 7 lần chạy, chọn trên validation), ghi vào khối `tabnet`; vẽ đường loss và AUC validation theo epoch.
- [ ] E3 (12 cấu hình, có MinMax với hai `feature_range`) và E4 (9, PCA 90%, 95%) → CSV, hình, bảng số thành phần PCA giữ lại.
- [ ] Khung báo cáo (Google Docs hoặc Overleaf) theo mục 6, gửi link trong họp.

M2 (CN 22/11):
- [ ] TabNet trên test đúng một lần → `reports/results/E6/tabnet.csv` (cùng tên cột với `final_eval`: `accuracy_default`, `precision_kick_default`, `recall_kick_default`, `f1_macro_default`, `roc_auc_default`, `fit_time_s`) và `reports/results/preds/tabnet.csv` (`test_idx`, `y_true`, `score`, `pred_default`) để Anh gộp bảng và vẽ confusion matrix.
- [ ] `feature_io.py` gọn: lưu ma trận sau tiền xử lý của cấu hình cuối (pipeline bỏ bước mô hình, fit trên train, test chỉ `transform`) thành `.h5` dạng CSR (`h5py`: `data`, `indices`, `indptr`, `shape`) hoặc `.npy`; thêm biểu diễn TabNet `.npy`. File không commit (`.gitignore` đã chặn): đưa lên GitHub Release `features-v1`. Gửi Anh ô notebook.
- [ ] Nháp mục 1, 4.3 (E3, E4), 6 (TabNet so với mô hình truyền thống tốt nhất trên cùng tập test: metric, thời gian huấn luyện, nhận xét. TabNet thua cũng là kết quả hợp lệ).

M3 (T4 25/11):
- [ ] Ghép báo cáo, viết mục 7 (Conclusion and limitations), 9 (AI usage, lấy từ nhật ký AI), References; trang đầu có link GitHub và Colab; hình và bảng đánh số, có chú thích.
- [ ] Xuất `reports/report.pdf`, push trước 18:00 T4 25/11.

## 6. Khung báo cáo (tiếng Anh)

| Mục | Nội dung | Người viết |
|---|---|---|
| 1 | Introduction: bài toán Kick, mục tiêu | Bảo |
| 2 | Dataset and EDA | Thành |
| 3 | Pipeline design: các bước, khoá cấu hình, CV | Anh |
| 4.1 | Missing values: E1a, E1b | Thành |
| 4.2 | Encoding and statistical features: E2, E8 | Anh |
| 4.3 | Scaling and PCA: E3, E4 | Bảo |
| 4.4 | Hyperparameter tuning: E5 | Thành (LR, SVM, DT, RF), Anh (k-NN, NB) |
| 5 | Final comparison on the test set: E6 | Anh |
| 6 | Deep learning pipeline: TabNet vs traditional | Bảo |
| 7 | Conclusion and limitations | Bảo (mỗi người góp 2–3 ý) |
| 8 | Teamwork: bảng phân công, % đóng góp, biên bản | Thành |
| 9 | AI usage statement | Bảo |
| | References | Bảo |

Mỗi đợt thí nghiệm trong báo cáo cần: một bảng hoặc hình có mean ± std, và 3–5 câu giải thích *vì sao*, dựa trên số đo.

## 7. Đoạn code E6 dùng chung (mốc 2)

Chạy sau khi `defaults` cuối đã chốt ở M1. Mỗi mô hình chạy **một lần**.

```python
import json
from modules.experiment_runner import build_pipeline, load_results
from modules.pipeline_slots import collect_models
from modules.evaluation import final_eval

def final_config(model):
    """defaults cuối + siêu tham số có F1-macro trên CV cao nhất trong E5-<model>.csv."""
    best = load_results(f"E5-{model}").nlargest(1, "f1_macro_mean").iloc[0]
    return {**cfg["defaults"], "high_cardinality_cols": cfg["high_cardinality_cols"], "model": model,
            "model_params": json.loads(best["config"])["model_params"], "subsample": None}

for m in ["logreg", "linear_svm", "random_forest", "decision_tree"]:   # danh sách mô hình của mình
    row = final_eval(m, build_pipeline(final_config(m)), X_train, y_train, X_test, y_test,
                     threshold=None, score=collect_models()[m]["score"])
    print(row[["model", "accuracy_default", "precision_kick_default", "recall_kick_default", "f1_macro_default"]])
```

Kết quả ghi vào `reports/results/E6/<mô hình>.csv` và `reports/results/preds/<mô hình>.csv`; commit cả hai.
