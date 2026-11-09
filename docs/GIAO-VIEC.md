# Giao việc BTL Học máy: bản giảm tải (09/11/2026)

Nhóm 9, lớp CC02, CO3117 HK261: **Thành, Bảo, Anh** (Quang Anh, GitHub `AnhNguyen-06`). Task 1, dữ liệu dạng bảng, dataset Kick (OpenML 41162).

File này thay toàn bộ `docs/huong-dan/` cũ (vẫn còn trong lịch sử git). Nguyên tắc: làm **đủ từng yêu cầu** của đề `MLAssignment_ELv2.pdf`, lấy **cả hai phần điểm cộng** (pipeline deep learning, repo GitHub), ngoài ra không làm thêm gì. **Chỉ có ba mốc, mốc cuối là nộp bài ngày T4 25/11.**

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
| Minh chứng làm việc nhóm: biên bản, ảnh (§6, 5%) | `reports/evidence/meetings/` | Thành | 3 biên bản ✅, còn 3 buổi |
| Báo cáo tiến độ định kỳ theo lịch thầy đăng (§7, Note) | lấy nội dung từ biên bản họp gần nhất | Thành | xem lịch trên LMS |
| Đăng ký nhóm trên Google Sheet (§6) | sửa còn 3 tên | Thành | kiểm lại |
| **+5%** pipeline DL so với pipeline truyền thống | TabNet (E7), so trên cùng tập test | Bảo | E7 đã chạy trên nhánh `bao` |
| **+5%** repo GitHub public, README đủ mục (§5) | `README.md` | Anh | mốc 2–3 |

## 2. Đã cắt gì

| Bỏ | Vì sao vẫn đủ yêu cầu |
|---|---|
| E9 chọn đặc trưng | đề chỉ lấy PCA làm ví dụ giảm chiều; E4 đã có PCA |
| E10 ngưỡng quyết định, McNemar, E5final, tổng hợp E6 tự động | đề chỉ đòi accuracy, precision, recall, F1. Khoảng tin cậy bootstrap `final_eval` tự tính, không tốn thêm việc |
| SVC kernel RBF, MLP | LinearSVC đã là SVM; điểm cộng DL đã có TabNet |
| Decision Tree, k-NN, Naive Bayes: không dò, không so | đề chỉ đòi LR, SVM, RF. Code của chúng vẫn để trong `modules/` vì đã viết xong; không ai phải chạy |
| E1a, E2 chỉ chạy với LR | đủ để so cách điền thiếu và cách mã hoá; LR fit chưa tới 1 giây |
| k-NN trong E3 | E3 chỉ cần LR và SVM, hai mô hình nhạy với thang đo |
| Quy trình cũ: luật ranh giới tuần, PR bắt buộc, review chéo 48 giờ, template PR, nhật ký giờ công, mã việc theo tuần, giới hạn 200 dòng mỗi file | đề không chấm |

Tổng còn **khoảng 50 lần chạy CV**, đã viết sẵn trong `configs/kick.yaml`, cộng TabNet. Runner giữ nguyên vì đã xong và đã có test: mỗi đợt chỉ là một lệnh `run_batch`.

## 3. Cách làm việc

1. **Không bắt buộc PR.** Push thẳng lên `main`:
   ```bash
   git pull                          # trước khi bắt đầu
   git add <file của mình>           # không dùng "git add ." để khỏi kéo theo file rác
   git commit -m "E3: scaling results"
   git pull --rebase && git push
   ```
2. **Mỗi người chỉ sửa file của mình** (mục 5). Notebook do Anh giữ: ai cần thêm ô thì gửi đoạn code cho Anh qua Zalo.
3. **Chạy thí nghiệm** bằng `run_batch("<đợt>", cfg, X_train, y_train, run_by="<tên>")`. Runner tự ghi `reports/results/<đợt>.csv`. Hình lưu ở `reports/figures/`, vẽ bằng `plot_ablation`. Chạy trên Colab hay máy mình đều được, miễn là commit CSV.
4. **Tập test chỉ dùng ở mốc 2**, mỗi mô hình đúng một lần, sau khi đã chọn cấu hình trên CV.
5. **Dùng AI** thì thêm một dòng vào `reports/evidence/ai-usage-log.md` (đề cương môn bắt khai báo).
6. **Họp 3 buổi**, mỗi buổi khoảng 30 phút trên Google Meet, có chụp màn hình. Thành ghi biên bản ngắn theo `reports/evidence/meetings/_template.md`, lưu `reports/evidence/meetings/<yyyy-mm-dd>.md`.
7. Kẹt việc quá một ngày thì nhắn nhóm ngay.

## 4. Ba mốc

| Mốc | Hạn | Xong khi |
|---|---|---|
| **M1. Xong thí nghiệm trên CV** | **CN 15/11**, họp 20:00 | CSV và hình của E1a, E2, E3, E4, E8, E5 (LR, SVM, RF) đã trên `main`; TabNet đã trên `main`; có link khung báo cáo. Trong họp, chốt `defaults` cuối và cấu hình tốt nhất của mỗi mô hình |
| **M2. Xong kết quả test, nháp báo cáo** | **CN 22/11**, họp 20:00 | E6 của LR, SVM, RF, Dummy và TabNet trên test; bảng so sánh, confusion matrix; file đặc trưng đã lưu; README đủ mục; notebook Run all đạt trên runtime mới; mỗi người viết xong nháp các mục báo cáo của mình |
| **M3. Nộp bài** | **T4 25/11**, 23:59 | `reports/report.pdf` có bảng phân công và % đóng góp; repo public, tag `v1.0`; Run all đạt trên runtime mới khi không có secret; zip đúng cấu trúc; Thành đã nộp lên Drive của thầy |

Buổi họp chốt báo cáo và % đóng góp: **T3 24/11, 20:00**. Riêng ngày nộp T4 25/11 có thứ tự: Bảo push `report.pdf` trước 18:00 → Anh gắn tag `v1.0`, chạy Run all, đóng zip, gửi Thành trước 21:00 → Thành nộp. Ngày 26/11 đến 30/11 chỉ dùng khi có sự cố.

## 5. Việc từng người

### Thành: thiếu dữ liệu, ba mô hình truyền thống, minh chứng, nộp bài

Sở hữu: `eda.py`, `cleaning.py`, `missing.py`, `models_linear.py`, `models_tree.py`; trong `kick.yaml` là khối `grid.E1a` và `models.*`; thư mục `reports/evidence/`.

**Hôm nay (09/11):** merge nhánh `giam-tai` vào `main` (`git checkout main && git merge giam-tai && git push`), gửi link file này lên nhóm Zalo.

M1 (CN 15/11):
- [ ] E1a (3 cấu hình) → `E1a.csv` và hình.
- [ ] E5 cho `logreg` (8 cấu hình), `linear_svm` (6), `random_forest` (8) → các file `E5-<mô hình>.csv` và một hình so sánh. Chạy Random Forest trước vì nó chậm nhất.
- [ ] Xem LMS: hạn nộp, nơi nộp, **lịch nộp báo cáo tiến độ** (đề §7). Hạn sớm hơn 25/11 thì báo nhóm ngay. Có lịch báo cáo tiến độ thì nộp đúng hạn, nội dung lấy từ biên bản họp gần nhất.
- [ ] Kiểm Google Sheet đăng ký nhóm (đề §6): còn đúng 3 tên Thành, Bảo, Anh.
- [ ] Biên bản họp 08/11 (nếu đã họp) và 15/11.

M2 (CN 22/11):
- [ ] E6 cho 3 mô hình (đoạn code ở mục 7); thêm hình độ quan trọng đặc trưng của Random Forest.
- [ ] Nháp mục 2 (EDA, dùng CSV, hình và `eda_findings_decisions.md` đã có), 4.1 (E1a, E1b), 4.4 (E5).
- [ ] Biên bản họp 22/11.

M3 (T4 25/11):
- [ ] Mục 8 Teamwork: bảng phân công ba người, % đóng góp (chốt ở buổi họp 24/11), ghi việc Tuấn Anh rút môn ngày 06/11 và phần bạn ấy đã làm (runner, cấu hình, E0, notebook khung); dẫn link các biên bản.
- [ ] Biên bản họp 24/11.
- [ ] Nhận zip từ Anh, giải nén thử, nộp lên Drive của thầy, chụp màn hình xác nhận gửi nhóm.

### Anh: repo, notebook, mã hoá và đặc trưng, so sánh cuối, đóng gói

Sở hữu: `data_download.py`, `config.py`, `experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`, `encoding.py`, `feature_engineering.py`, `evaluation.py`, `plotting.py`, `feature_io.py` (mới); `notebooks/kick_pipeline.ipynb`; trong `kick.yaml` là khoá chung, `defaults`, `grid.E0`, `E2`, `E8`; `README.md`, `requirements.txt`.

M1 (CN 15/11):
- [ ] Repo: nếu vẫn còn ở `EigenKai` thì nhờ Tuấn Anh chuyển sang `AnhNguyen-06`, đổi `REPO` trong notebook. Tắt bảo vệ nhánh `main` nếu đang bật. Thành và Bảo phải có quyền Write.
- [ ] E0 chạy lại (tự chạy, vì cấu hình đã bỏ khoá `feature_selection`), E2 (3 cấu hình), E8 (4) → CSV và hình.
- [ ] Notebook: thêm hình `plot_ablation` dưới mỗi đợt; Run all bản dev.
- [ ] Trong họp: chốt `defaults` cuối từ lựa chọn thắng của E1a, E2, E3, E4, E8. Hai lựa chọn chênh nhau ít hơn một độ lệch chuẩn thì giữ lựa chọn đơn giản hơn. Commit ngay tối đó.

M2 (CN 22/11):
- [ ] E6 cho `dummy` (mức sàn: gọi thẳng `final_eval`, không có E5).
- [ ] Notebook mục 8: gộp `reports/results/E6/*.csv` thành `E6_final.csv` và một bảng (accuracy, precision, recall, F1-macro, ROC-AUC, thời gian fit); vẽ confusion matrix của LR, SVM, RF và TabNet. Thêm ô TabNet do Bảo gửi. Run all trên runtime mới phải đạt.
- [ ] `feature_io.py` gọn: lưu ma trận sau tiền xử lý của cấu hình cuối (`build_pipeline(...)[:-1]`, fit trên train, test chỉ `transform`) thành `.h5` dạng CSR (`h5py`: `data`, `indices`, `indptr`, `shape`), nhãn ở `.npy`. File không commit (`.gitignore` đã chặn): đưa lên GitHub Release `features-v1` cùng file `.npy` của Bảo.
- [ ] README đủ mục đề §5: môn, mã môn, học kỳ, năm học; giảng viên; thành viên (mỗi người tự điền họ tên, MSSV, email); mục tiêu; cách chạy; cấu trúc thư mục; link báo cáo, Colab, Release đặc trưng.
- [ ] Nháp mục 3 (thiết kế pipeline: sơ đồ, các khoá cấu hình, CV 5 fold), 4.2 (E2, E8), 5 (so sánh cuối trên test).

M3 (T4 25/11):
- [ ] Nháp mục 7 (Conclusion and limitations) trước buổi họp 24/11; mỗi người góp 2–3 ý.
- [ ] Repo public; đặt `REF = "v1.0"` trong notebook, commit, gắn tag `v1.0`; Run all trên runtime mới, không secret; ghi thời gian chạy và phiên bản thư viện vào README.
- [ ] Đóng zip: `notebooks/` (bản đã chạy, giữ output), `modules/`, `reports/` (có `report.pdf`), `features/` (file trên Release). Gửi Thành trước 21:00.

### Bảo: pipeline deep learning, co giãn và PCA, báo cáo

Sở hữu: `scaling_reduction.py`, `tabnet_data.py`, `tabnet_pipeline.py`, `tabnet_experiments.py`; trong `kick.yaml` là khối `grid.E3`, `E4`, `tabnet`; khung và bản PDF của báo cáo.

M1 (CN 15/11):
- [ ] Đưa TabNet lên `main`. Từ nhánh `bao`, chỉ lấy file TabNet; **không** mang `cleaning.py`, `missing.py` (bản trên `main` mới hơn), `decision.py`, `models_mlp.py`, `mlp.csv` (58 000 dòng):
  ```bash
  git checkout main && git pull
  git checkout origin/bao -- modules/tabnet_data.py modules/tabnet_pipeline.py modules/tabnet_experiments.py reports/results/E7.csv
  pytest -q && git commit -m "E7: TabNet pipeline" && git push
  ```
- [ ] Chọn cấu hình TabNet cuối từ `E7.csv` (đã có 7 lần chạy, chọn trên validation), ghi vào khối `tabnet`; vẽ đường loss và AUC validation theo epoch.
- [ ] E3 (8 cấu hình) và E4 (9) → CSV, hình, bảng số thành phần PCA giữ lại.
- [ ] Khung báo cáo (Google Docs hoặc Overleaf) theo mục 6, gửi link trong họp.

M2 (CN 22/11):
- [ ] TabNet trên test đúng một lần → `reports/results/E6/tabnet.csv` (cùng tên cột với `final_eval`: `accuracy_default`, `precision_kick_default`, `recall_kick_default`, `f1_macro_default`, `roc_auc_default`, `fit_time_s`) và `reports/results/preds/tabnet.csv` (`test_idx`, `y_true`, `score`, `pred_default`), để Anh gộp bảng và vẽ confusion matrix. Gửi Anh ô notebook.
- [ ] Lưu biểu diễn TabNet (đầu ra của encoder cho train và test) thành `.npy`, đưa cho Anh để lên Release.
- [ ] Nháp mục 1, 4.3 (E3, E4), 6 (TabNet so với mô hình truyền thống tốt nhất trên cùng tập test: metric, thời gian huấn luyện, nhận xét. TabNet thua cũng là kết quả hợp lệ, đề không đòi DL phải thắng).

M3 (T4 25/11):
- [ ] Ghép báo cáo; viết mục 9 (AI usage, lấy từ nhật ký AI) và References; trang đầu có link GitHub và Colab; hình và bảng đánh số, có chú thích.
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
| 4.4 | Hyperparameter tuning of LR, SVM, RF: E5 | Thành |
| 5 | Final comparison on the test set: E6 | Anh |
| 6 | Deep learning pipeline: TabNet vs traditional | Bảo |
| 7 | Conclusion and limitations | Anh (mỗi người góp 2–3 ý) |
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

for m in ["logreg", "linear_svm", "random_forest"]:
    row = final_eval(m, build_pipeline(final_config(m)), X_train, y_train, X_test, y_test,
                     threshold=None, score=collect_models()[m]["score"])
    print(row[["model", "accuracy_default", "precision_kick_default", "recall_kick_default", "f1_macro_default"]])
```

Kết quả ghi vào `reports/results/E6/<mô hình>.csv` và `reports/results/preds/<mô hình>.csv`; commit cả hai.
