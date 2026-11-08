# Bàn giao: Tuấn Anh (rút môn, báo nhóm ngày 06/11/2026)

Tuấn Anh đã rút môn CO3117 và không còn trong nhóm 9. File này không còn là hướng dẫn công việc: nó ghi bạn ấy đã làm gì cho tới 06/11, và mỗi việc còn lại chuyển cho ai, với mã việc mới. Bản cũ của file (lịch 31/10) xem trong lịch sử git, commit trước nhánh `docs/chia-lai-ba-nguoi-261106`. Cách chia và lý do nằm ở [README hướng dẫn](README.md), mục "Chia lại ngày 06/11".

## Đã làm và đã merge

| Mã | Việc | Ở đâu |
|---|---|---|
| `TA-1.1` | tải dữ liệu, kiểm sha256, tách test seed 2026 | PR #3: `data_download.py`, `datasets.yaml`, `split_kick.json` |
| `TA-3.1` | `config.py`, `configs/kick.yaml` có `defaults` v0, `pytest.ini` | PR #7 |
| `TA-3.2` | runner đủ khe có `cv_evaluate`; tách `results_store.py`, `grid_expansion.py`, `model_registry.py`, `pipeline_slots.py`; quy tắc tự chạy lại dòng fallback | PR #7 |
| `TA-3.3` | `scaling_reduction.py`, `models_linear.py` (`logreg`, `linear_svm`, `svc_rbf`) | PR #7 |
| `TA-3.4` | E0: LR v0 F1-macro 0,655 ± 0,005, ROC-AUC 0,763; chạy lại với `clean` thật | PR #7, `reports/results/E0.csv` |
| `TA-3.5` | notebook khung, ô khởi động; Run all trên Colab runtime mới đạt ngày 01/11 (khoảng 37 giây) | PR #7 |
| `TA-3.7` | review PR #1, #4, #6, #8; lập lại lịch 18/10 và 31/10 (PR #2, #9) | GitHub |

Phần code này soạn với Claude (Anthropic) và đã ghi trong `reports/evidence/ai-usage-log.md`. Nhật ký giờ công `reports/evidence/hours/tuan-anh.csv` giữ nguyên làm minh chứng. Báo cáo ghi phần này thế nào (mục 10, bảng đóng góp) là câu hỏi trong email `TH-3.8`; chờ thầy trả lời rồi mới viết.

## Việc còn lại và người nhận

| Mã cũ | Việc | Người nhận | Mã mới |
|---|---|---|---|
| `TA-3.6` | tự học SVM, co giãn | Thành (SVM), Bảo (co giãn) | `TH-4.7`, `BA-4.9` |
| — | chủ repo, đổi tên trong notebook và README | Quang Anh | `QA-3.9` |
| — | nắm runner, chạy lại E0 trên `main` | Quang Anh | `QA-3.10` |
| `TA-4.1` | E3 co giãn | Bảo | `BA-4.6` |
| `TA-4.2` | E4 PCA | Bảo | `BA-4.7` |
| `TA-4.3` | E5 cho LR, LinearSVC, SVC-RBF | Thành | `TH-4.6` |
| `TA-4.4` | `feature_io.py` | Bảo | `BA-4.8` |
| `TA-4.5` | chốt `defaults` cuối | Quang Anh | `QA-4.8` |
| `TA-4.6` | nháp mục 4.1–4.3; nháp 5.3 | Quang Anh; Bảo | `QA-4.10`; `BA-4.10` |
| `TA-4.7` | tự học PCA | Bảo | `BA-4.9` |
| `TA-3.5` (phần tiếp) | ô notebook cho mọi đợt | Quang Anh | `QA-4.9`, `QA-5.7` |
| `TA-5.1` | E6 cho LR, LinearSVC, SVC-RBF | Thành | `TH-5.6` |
| `TA-5.2` | lưu file đặc trưng của cấu hình cuối | Bảo | `BA-5.7` |
| `TA-5.3` | viết mục 2, 6 (LR, SVM); 4.1–4.3; 5.3 | Thành; Quang Anh; Bảo | `TH-5.2`; `QA-5.3`; `BA-5.5` |
| `TA-5.4` | README bảy mục | Quang Anh | `QA-5.5` |
| `TA-5.5` | soát lịch sử trước khi public | Quang Anh | `QA-5.6` |
| `TA-6.1` | tag `v0.9`, public, diễn tập | Quang Anh | `QA-6.6` |
| `TA-6.2` | mục 9 | Thành | `TH-6.8` |
| `TA-6.4` | Run all lần một | Quang Anh, Thành soát số cùng | `QA-6.7`, `TH-6.9` |
| `TA-6.5` | Run all lần hai, tag `v1.0` | Quang Anh | `QA-6.8` |
| `TA-6.6` | README bản cuối | Quang Anh | `QA-6.9` |
| `TA-6.7` | đóng zip | Quang Anh | `QA-6.10` |
| `TA-6.8` | trực sự cố 28–30/11 | Quang Anh | `QA-6.11` |

## Việc Tuấn Anh còn làm trước khi rời

- Chuyển repo sang `AnhNguyen-06`: Settings → General → Danger Zone → Transfer ownership. Quang Anh nhận lời mời chuyển trong email (`QA-3.9`).
- Không còn review, merge hay push sau khi chuyển.
