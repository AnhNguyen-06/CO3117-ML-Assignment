# Hướng dẫn và tiến trình BTL - Nhóm 9

Bản đồng bộ 10/11/2026. Nhóm còn Thành, Quang Anh, Bảo; **hoàn thành 17/11**.
25/11 là hạn nộp nội bộ muộn nhất, hạn chính thức và lịch tiến độ theo LMS.
Chưa merge main trước khi Quang Anh đọc báo cáo đồng bộ và approve; PR vẫn cần
approval theo vòng review (PR Thành → Bảo, Bảo → Quang Anh, Quang Anh → Thành).

## Năm file quen thuộc

| File | Nội dung |
|---|---|
| [Quang Anh](quang-anh.md) | Lịch sử, tiến độ local/merge, checklist AN và các phần nhận bàn giao |
| [Thành](thanh.md) | EDA/E1b đã làm, checklist TH, mô hình truyền thống và minh chứng |
| [Bảo](bao.md) | Trạng thái bàn giao W3, checklist BA, TabNet/PCA và báo cáo |
| [Tuấn Anh](tuan-anh.md) | Đóng góp đã làm, bàn giao cũ và liên hệ mã mới; không có việc mới cho người đã rút |
| README này | Chỉ mục, nguyên tắc đọc tiến trình và bản hướng dẫn chung trước giảm tải |

## Nguồn hiện hành và thứ tự đọc

1. [QUY-UOC.md](../QUY-UOC.md): chuyên môn, PCA/RF, PR/review, giờ công, AI, Colab.
2. [GIAO-VIEC.md](../GIAO-VIEC.md): lịch 10–17/11 và bảng phân công tổng 40 mã việc.
3. Checklist hiện hành trong ba file cá nhân; chỉ một bộ đang dùng, không duy trì
   thêm bộ `docs/giao-viec/` song song.
4. [PDF](../BTL_PhanViec.pdf): bản xuất của các phần hiện hành, không có quy tắc bổ sung.

## Đọc lịch sử và trạng thái

- Mục lịch sử của cả năm file giữ **toàn bộ nội dung từ main trước giảm tải**,
  kể cả đoạn chưa tick và các mốc W3–W6 cũ. Chỉ lùi cấp tiêu đề để phân biệt bản cũ.
- Không dùng lịch/phạm vi cũ để giao thêm việc. Công việc giảm tải ghi là bỏ khỏi
  phạm vi bắt buộc; công việc đã làm vẫn ghi nhận với người thực hiện và minh chứng.
- Code W3 của Quang Anh: PR #8; Thành: PR #1/#4/#6/#11/#12/#13; hạ tầng Tuấn Anh:
  PR #3/#7. Chỉ ghi hoàn tất phần có bằng chứng, không suy ra Colab/hồ sơ đã đủ.
- E2/E8 và E9/k-NN/NB của Quang Anh đã chạy local 07/11 (45 cấu hình); bàn giao
  E2/E8 theo AN1.3, giữ mở rộng riêng. Không sửa hash hoặc xóa kết quả để giả chạy lại.
- TabNet/E7 của Bảo đã có trên nhánh bàn giao; chưa coi hoàn tất trên main khi
  PR chưa merge. Email, quyền truy cập, ảnh và tự học chưa xác nhận vẫn chờ xác nhận.
- Bối cảnh khởi động, tải dữ liệu/split và bàn giao được giữ trong nội dung nguồn
  và file Tuấn Anh. Việc lịch sử chưa đủ minh chứng không tự được đánh dấu đã làm.
- [Báo cáo kiểm tra đồng bộ](../../reports/evidence/plans/2026-11-10-sync.md)
  ghi nguồn, hash, kiểm tra đầy đủ nội dung cũ và mã việc hiện hành.

## Lịch sử phân công trước giảm tải - giữ nguyên nội dung

> Nguồn: `b6f1b250c1cf8b0ba45627b81723ad25d2478798`. Phần dưới là tư liệu lịch sử, **không áp dụng lịch/phạm vi cũ** cho công việc hiện tại. Giữ nguyên checkbox và nội dung nguồn; chỉ lùi cấp tiêu đề để trình bày. Trạng thái mới được ghi ở phía trên, không sửa ngược lịch sử.

<!-- HISTORY-BEGIN -->
### Hướng dẫn làm BTL theo tuần

Nhóm 9, lớp CC02, CO3117 Học máy HK261: **Thành, Quang Anh, Bảo**. Nhóm làm Task 1 (dữ liệu dạng bảng) trên dataset Kick (OpenML 41162). Tuấn Anh đã rút môn và báo nhóm ngày 06/11/2026; phần việc của bạn ấy chia cho ba người theo mục "Chia lại ngày 06/11" dưới đây.

Mỗi người một file: [Thành](thanh.md) · [Quang Anh](quang-anh.md) · [Bảo](bao.md). File [tuan-anh.md](tuan-anh.md) nay chỉ còn biên bản bàn giao: Tuấn Anh đã làm gì, việc nào chuyển cho ai. File này giữ phần chung: việc chia lại, luật ranh giới tuần, hạn nộp, lịch tuần, mốc, họp, quy trình, cài đặt, giao diện giữa các module, quy trình E6 chung, những gì phải có trên `main` ở cuối mỗi tuần, và bảng tiêu chí chấm → việc.

Nguồn là đề `MLAssignment_ELv2.pdf` (ghi "đề §N") và kế hoạch nhóm `btl-assignment-brief-and-team-plan`, bản 06/11 (ghi "kế hoạch §N"). Kế hoạch §2 chép nguyên văn các email thầy trả lời; chỗ nào email của thầy khác đề thì theo email. Đổi lịch hay phân công thì sửa cả kế hoạch lẫn các file này cho khớp nhau.

Đề cương §5.4 chỉ cho dùng AI để tìm tài liệu, tham khảo ý tưởng, kiểm ngữ pháp, gợi ý trình bày, và bắt khai báo công cụ đã dùng. Theo Tuấn Anh, ngày 18/10 thầy Lân đã cho phép trên lớp dùng AI để viết code cho BTL; lời cho phép này chưa có bằng văn bản, và người báo lại nay không còn trong nhóm, nên email `TH-3.8` xin thầy xác nhận. Tới khi thầy trả lời, code có thể viết với AI, miễn là mỗi lần dùng có một dòng trong `reports/evidence/ai-usage-log.md` nêu tên từng file AI đã viết hoặc sửa. Lời cho phép không nói tới báo cáo, nên chữ trong báo cáo vẫn là của nhóm, và lời giải thích kết quả là của người chạy thí nghiệm, dựa trên số đo và bài giảng. Khung repo, runner và các file hướng dẫn này (kể cả bản chia lại 06/11) soạn với Claude (Anthropic), đã ghi nhật ký.

#### Chia lại ngày 06/11

##### Tình trạng sáng T6 06/11 (đo trên GitHub)

| Hạng mục | Tình trạng |
|---|---|
| `main` | `data_download.py`, `config.py`, `kick.yaml` có `defaults` v0, `pytest.ini`, runner đủ khe (`experiment_runner.py`, `pipeline_slots.py`, `grid_expansion.py`, `results_store.py`, `model_registry.py`), `scaling_reduction.py`, `models_linear.py`, notebook khung, `E0.csv` (Tuấn Anh, PR #3, #7); `cleaning.py`, `missing.py`, `models_tree.py` (Thành, PR #1, #4, #11); `evaluation.py`, `plotting.py`, `encoding.py`, `feature_engineering.py`, `models_knn_nb.py` (Quang Anh, PR #8) |
| Run all trên Colab | đạt ngày 01/11 trên runtime mới, khoảng 37 giây, scikit-learn 1.6.1 (ghi ở PR #7) |
| PR của Thành | #12 (EDA đủ mục, thay #6) và #13 (E1b) mở từ 01/11, chưa có review. #14 (biên bản, giờ công, ghi chú lý thuyết) đã **đóng mà không merge**, nên `main` chưa có biên bản nào |
| PR của Bảo | #10 (`models_mlp.py`) xung đột với `main` vì mang `cleaning.py`, `missing.py` bản cũ. #15 (`tabnet_pipeline.py`, `decision.py`, `models_mlp.py`) mở 01/11, lại mang hai file đó, mô tả PR chưa điền; chưa có `E7.csv` |
| Mốc M2 (CN 08/11) | còn thiếu: `eda.py`, `E1b.csv`, `models_mlp.py`, `decision.py`, `tabnet_pipeline.py`, `E7.csv`, link khung báo cáo, biên bản |

Phần W3 của Tuấn Anh đã xong và đã merge; việc còn lại của bạn ấy từ W4 tới W6 nằm ở [tuan-anh.md](tuan-anh.md).

##### Ai nhận gì

Giữ nguyên phạm vi: không cắt thêm thí nghiệm nào. Mỗi người nhận một khối trọn vẹn, để không ai phải làm dở việc của người khác:

| Khối của Tuấn Anh | Người nhận | Vì sao |
|---|---|---|
| Hạ tầng và tái lập: chủ repo, runner, `config.py`, `kick.yaml` (khoá chung), notebook nộp, chốt `defaults` cuối, README, chuyển public, tag `v0.9` và `v1.0`, Run all, đóng zip; mục 4.1–4.3 | **Quang Anh** | đã review runner ở PR #7 và viết phần đánh giá mà runner gọi; email với thầy cũng đi từ tài khoản của bạn |
| Mô hình tuyến tính: `models_linear.py`, E5 và E6 cho `logreg`, `linear_svm`, `svc_rbf`; phần LR, SVM của mục 2 và 6; mục 9 | **Thành** | đã dùng LR làm mô hình đối chứng ở E1a; tuần W6 của bạn nhẹ nhất nên nhận mục 9 |
| Co giãn và PCA: `scaling_reduction.py`, E3, E4, mục 5.3; `feature_io.py` và lưu mọi file đặc trưng | **Bảo** | tuần W4 của bạn nhẹ nhất; bạn đã phải lưu biểu diễn TabNet bằng `feature_io.py` |

Giờ công ước tính cho phần còn lại từ 06/11 tới nộp: Quang Anh khoảng 42 giờ, Bảo 41, Thành 38, chưa kể họp. Số này để biết không ai gánh quá phần; bảng đóng góp cuối kỳ vẫn lấy từ nhật ký giờ công.

##### Đổi gì khác

- **Review chéo xoay vòng**: PR của Thành do Bảo duyệt, PR của Bảo do Quang Anh duyệt, PR của Quang Anh (kể cả PR đụng notebook) do Thành duyệt. Mỗi người duyệt đúng một người và được đúng một người duyệt.
- **Repo đổi chủ** sang tài khoản của Quang Anh (`AnhNguyen-06`), vì repo nộp bài không nên nằm ở tài khoản của người đã rút. Tuấn Anh bấm chuyển; Quang Anh nhận và kiểm (`QA-3.9`). GitHub tự chuyển hướng link cũ, nhưng ô khởi động, README và lệnh clone phải đổi sang tên mới.
- **Báo thầy** nhóm còn ba người, hỏi cách ghi phần việc Tuấn Anh đã làm và xin xác nhận lời cho phép dùng AI viết code (`TH-3.8`, bản nháp ở kế hoạch Phụ lục A.3).
- **Bảng đóng góp** còn ba dòng, ba số % cộng lại 100%.
- Mã việc cũ giữ nguyên. Việc nhận thêm mang mã mới của người nhận, kèm mã cũ trong ngoặc, ví dụ `TH-4.6` (trước là `TA-4.3`).

Nếu trễ, hoặc hạn trên LMS sớm hơn 28/11, cắt theo thứ tự: ablation E7 (giữ TabNet bản chính) → SVC kernel RBF (giữ LinearSVC) → E9 chỉ còn cách L1. Không cắt E0–E6, E8, E10, TabNet bản chính, Run all, báo cáo, file đặc trưng, biên bản.

#### Luật ranh giới tuần

1. Một việc của tuần n chỉ được dùng hai thứ: những gì đã có trên `main` lúc họp tối CN cuối tuần n−1, và code trên nhánh của chính mình.
2. Bàn giao chỉ xảy ra ở ranh giới tuần: thứ người khác cần dùng ở tuần sau phải merge trước giờ họp CN 20:00 của tuần này. Muốn kịp review 48 giờ thì mở PR code muộn nhất tối T6. PR chỉ thêm kết quả (CSV trong `reports/results/`, hình trong `reports/figures/`, không đụng `modules/`) được mở tới trưa CN, và người duyệt duyệt trong ngày: họ chỉ cần xem tên file đúng quy ước và không có dòng cũ bị xoá.
3. Thứ của người khác chưa có trên `main` thì không chờ:
   - module chưa vào: runner dùng mặc định của khe đó và ghi vào cột `notes` của CSV;
   - mô hình của người khác chưa vào: chạy phần đã có, phần thiếu chạy bù khi nó vào `main` (runner bỏ qua cấu hình đã có trong CSV);
   - người trễ báo nhóm ngay, và chạy bù phần của mình ở tuần sau, nhưng lịch của tuần sau không lùi.
4. Trong tuần, chỉ có hai kiểu tương tác giữa hai người: duyệt PR (48 giờ) và họp. Không ai đặt hạn giữa tuần cho người khác.
5. W6 là ngoại lệ duy nhất: ghép báo cáo và đóng gói vốn là chuỗi nối tiếp, nên W6 có giờ bàn giao cố định từng ngày (mục "Phải có trên `main`").

#### Hạn nộp và những điều chưa chắc

| Việc | Tình trạng |
|---|---|
| Hạn nộp chính thức | Đề §8 chỉ ghi "Specific submission deadlines are posted on the course LMS". Lịch dưới đây giả định hạn là T2 30/11 và tự đặt hạn nộp thật là **T7 28/11**. Thành xem trang môn trên LMS (`TH-3.7`) rồi điền dòng dưới |
| Hạn trên LMS | … (ai xem, ngày xem) |
| Nơi nộp | thư mục Google Drive thầy tạo và chia sẻ (đề §8); chưa có link, Thành theo dõi (`TH-5.3`) |
| Nhóm ba người | thầy chưa biết; email `TH-3.8` báo và hỏi cách ghi phần việc của Tuấn Anh |

#### Lịch tuần

Tuần chạy từ thứ Hai tới Chủ nhật.

| Tuần | Ngày | Trọng tâm | Mốc |
|---|---|---|---|
| W1–W2 | 19/10 – 01/11 | (lịch 18/10) khởi động lại, hạ tầng | M0–M2 cũ chưa đạt; họp CN 01/11 thông qua lịch 31/10 |
| W3 | T2 02/11 – CN 08/11 | **dựng**: mỗi người viết và tự kiểm module của mình; từ T6 06/11 thêm việc chia lại: đổi chủ repo, bàn giao runner, email báo thầy | M2 · CN 08/11; họp thông qua bản chia lại |
| W4 | T2 09/11 – CN 15/11 | **chạy trên CV**: E1a, E2, E3, E4, E8, E9, E5 của mọi mô hình trên cấu hình nền v0; E7 xong | M3 · CN 15/11; chốt `defaults` cuối trong họp |
| W5 | T2 16/11 – CN 22/11 | **lên tập test**: mỗi người chạy E5final, E10, E6 cho mô hình của mình; viết mục 1–6 và 11 | M4 · CN 22/11, đóng băng code |
| W6 | T2 23/11 – CN 29/11 | tổng hợp E6, E10; tag `v0.9`, public; mục 7–10; ghép, review chéo, Run all, `v1.0`, zip, nộp | M5 · T4 25/11; M6 · T6 27/11; nộp T7 28/11 |

#### Mốc

| Mốc | Hạn | Xong khi |
|---|---|---|
| M2 Đủ module | CN 08/11 | mọi module có hạn CN 08/11 trong bảng giao diện đã merge; E0, E1b đã có CSV; E7 huấn luyện đủ và có ablation; đủ bảy mục EDA và bảng phát hiện → quyết định; khung báo cáo có link; Quang Anh đã nhận repo và chạy được Run all bản dev bằng token của mình; email báo thầy đã soạn xong (gửi muộn nhất T3 10/11) |
| M3 Thí nghiệm CV xong | CN 15/11 | E1a, E2, E3, E4, E8, E9 và E5 của mọi mô hình đã có CSV trên `main`; E7 có cấu hình cuối; `feature_io.py`, `make_selector` đã merge; `defaults` cuối chốt trong họp và merge ngay tối đó; mỗi người có bản nháp (gạch đầu dòng và số) các mục của mình |
| M4 Kết quả test, đóng băng code | CN 22/11 | mỗi mô hình có file `E5final-<mô hình>.csv` và file trong `reports/results/E10/`, `E6/`, `preds/`; TabNet đã đánh giá trên test; `aggregate_e6`, `compare_with_final`, `plot_thresholds` đã merge; file đặc trưng đã lưu; mục 1–6 và 11 đã gửi Bảo; README đủ bảy mục trừ phần kết quả. Từ 23:59, code (`modules/`, `notebooks/`, `configs/`) chỉ nhận PR sửa lỗi |
| v0.9 | T2 23/11 | `E6_final.csv` và hình E10 đã merge trước 18:00; repo public, tag `v0.9`, Run all đạt trên runtime mới không secret |
| M5 Bản ghép đủ | T4 25/11 | báo cáo đủ mục, trừ cột % của mục 10; review chéo bắt đầu |
| M6 Sẵn sàng nộp | T6 27/11 | Run all trên runtime mới đạt cả hai lần (26/11, 27/11) rồi mới gắn tag `v1.0`; `report.pdf` bản cuối nằm trong zip; zip đúng cấu trúc |
| Nộp | T7 28/11 | Thành tải lên Drive của thầy; CN 29/11 và T2 30/11 chỉ dành cho sự cố |

#### Họp

- Họp tuần tối Chủ nhật 20:00–21:00 trên Google Meet: 08/11, 15/11, 22/11. Thêm 10 phút đứng sau buổi học thứ Tư. W6 không họp Chủ nhật; thay bằng buổi sau giờ học T4 25/11 để chốt % đóng góp.
- Họp CN 08/11 thông qua bản chia lại 06/11; biên bản ghi rõ Tuấn Anh rút môn, ngày báo, và bảng "Ai nhận gì" ở trên.
- Họp Chủ nhật là ranh giới tuần. Trước giờ họp, mỗi người đánh dấu `[x]` những việc đã xong trong file của mình, dán link PR bên cạnh, và nói rõ thứ gì người khác cần ở tuần sau đã vào `main` chưa.
- Thứ Bảy, Thành gửi agenda. Trong họp, mỗi người ba phút: đã xong gì (kèm link), vướng gì, tuần sau làm gì (đọc từ file của mình).
- Ghi hình buổi họp; không ghi được thì chụp màn hình. Biên bản theo `reports/evidence/meetings/_template.md`, lưu thành `reports/evidence/meetings/<yyyy-mm-dd>.md` trong 24 giờ.
- Ở buổi họp M3 (15/11) và M4 (22/11), mỗi người trình bày công đoạn của mình cho hai người kia khoảng 10 phút (kế hoạch §8.3), để ai cũng trả lời được câu hỏi về cả pipeline. Quang Anh trình bày thêm runner và notebook, phần trước đây Tuấn Anh giữ.

#### Quy trình

- Đầu mỗi tuần, việc của tuần được nhắn lên nhóm Zalo, lấy nguyên từ mục tuần đó trong ba file cá nhân. Nhóm không dùng board hay issue trên GitHub (quyết định ngày 27/09). Thành chép tin nhắn ấy vào mục "Việc tuần này" của biên bản tuần, để làm minh chứng.
- Nhánh đặt theo công đoạn: `eda/…`, `prep/…`, `feat/…`, `model/…`, `dl/…`, `infra/…`, `docs/…`. Không push thẳng lên `main`.
- Mỗi PR do một người khác duyệt, trong vòng 48 giờ, theo vòng: Thành → Bảo duyệt; Bảo → Quang Anh duyệt; Quang Anh → Thành duyệt. Người duyệt bận quá 48 giờ thì nhắn nhóm để người thứ ba duyệt thay; không tự merge khi chưa có review, vì lịch sử PR có review là minh chứng của 5% làm việc nhóm.
- Commit dạng `feat:`, `fix:`, `docs:`, `test:`, `chore:`.
- Một việc chỉ tính là xong khi code đã merge, chạy được trên Colab runtime mới, kết quả đã vào CSV, hình đã lưu, và bản nháp báo cáo có 3–5 câu về nó (kế hoạch §10).
- Mỗi file `.py` dưới 200 dòng, mỗi hàm dưới 50 dòng. Mỗi file một chủ; muốn sửa file của người khác thì nhờ chủ file (kế hoạch §5.1).
- Chỉ Quang Anh sửa `notebooks/kick_pipeline.ipynb`. Ô notebook gọi hàm theo tên trong bảng giao diện, nên Quang Anh viết được ô cho mọi đợt mà không chờ ai; ai cần thêm ô thì dán đoạn code vào mục "Ô notebook cần thêm" của mô tả PR. Xoá output trước khi commit notebook.
- Không mở tập test trước W5, và trong W5 mỗi mô hình chỉ đánh giá trên test đúng một lần (kế hoạch §5.4).
- Không xoá dòng kết quả cũ; đổi ý thì chạy lại và ghi dòng mới.
- Chạy test từ gốc repo bằng `pytest -q`.
- Nhật ký giờ công: mỗi tuần ghi vào `reports/evidence/hours/<tên>.csv` (ngày, mã việc, việc, số giờ, link). Bảng đóng góp cuối kỳ lấy từ đây. `hours/tuan-anh.csv` giữ nguyên làm minh chứng, không ai ghi thêm.
- Nhật ký AI: ai dùng công cụ AI thì thêm một dòng vào `reports/evidence/ai-usage-log.md`.

#### Cài đặt một lần

Ai chưa làm thì làm trước họp CN 08/11.

1. Repo đang ở `EigenKai/co3117-ml-assignment` và sẽ chuyển sang `AnhNguyen-06/co3117-ml-assignment` (`QA-3.9`). Sau khi chuyển, link cũ tự chuyển hướng; nhánh, PR và lịch sử giữ nguyên. Máy nào đã clone thì đổi remote: `git remote set-url origin https://github.com/AnhNguyen-06/co3117-ml-assignment.git`.
2. Tạo token để Colab clone được repo khi còn private: GitHub → Settings → Developer settings → Personal access tokens → **Tokens (classic)**, scope `repo`, hạn tới 31/12/2026. Thành và Bảo là collaborator, nên phải dùng token classic: GitHub ghi rằng fine-grained token không hỗ trợ repo mà người dùng chỉ là collaborator. Token classic scope `repo` mở được mọi repo private của bạn, nên chỉ cất nó trong Colab Secrets.
3. Colab → biểu tượng chìa khoá (Secrets) → thêm `GH_TOKEN` với giá trị là token, bật "Notebook access". Không dán token vào notebook, không commit nó.
4. Làm trên máy mình (không bắt buộc): clone repo; tạo môi trường Python cùng phiên bản với Colab (`!python --version` trên Colab); cài `numpy pandas scikit-learn matplotlib pyarrow h5py pyyaml pytest`; Bảo cài thêm `torch` và `pytorch-tabnet==4.1.0`. Máy mình chỉ để viết code cho nhanh; số đưa vào báo cáo phải chạy lại trên Colab.
5. Từ 23/11 repo public, clone không cần token nữa. Nộp bài xong thì xoá token.

#### Tài liệu

- Ba giáo trình ở thư mục tài liệu môn: [1] Müller & Guido, [2] Chollet bản 2, [3] Murphy 2022. Số trang ghi trong các file là **trang PDF** (đã cộng độ lệch so với số in trong sách). Müller in năm 2017: đọc để hiểu ý, đừng chép code, vì sách chưa có ColumnTransformer và vài API trong sách đã bị gỡ khỏi scikit-learn.
- Deck không ghi thư mục nằm ở `Lectures/Old Lectures/`; `Lectures/Decision_Tree.pdf`, `Lectures/SVM.pdf`, `Lectures/C3-LogisticRegression.pdf` là bản 2026.
- "note §N" là mục N của note buổi 1 (`Tutorial/ML-Introduction.md` trong thư mục tài liệu môn); ai chưa có thì xin bản chia sẻ.

#### Giao diện giữa các module

Bảng này là hợp đồng: ai cũng viết code gọi hàm của người khác theo đúng tên và tham số ở đây, kể cả khi hàm đó chưa vào `main`. Cột "Merge trước" là ranh giới tuần mà người khác bắt đầu dùng nó. Chủ mới từ 06/11 in đậm.

| Module (chủ) | Hàm, lớp công khai | Ai dùng | Merge trước |
|---|---|---|---|
| `data_download.py` (**Quang Anh**) | `fetch_dataset(name) -> Path`; `load_kick(path) -> (X, y)`; `holdout_split(y) -> (train_idx, test_idx)` | mọi người | đã merge |
| `config.py` (**Quang Anh**) | `load_config(path) -> dict`; `set_seed(seed)` | mọi người | đã merge |
| `experiment_runner.py` (**Quang Anh**) | `cv_evaluate(pipe, X, y, cv_cfg, fit_params=None) -> dict`; `expand_grid(batch, cfg)`; `build_pipeline(run_cfg)`; `run_batch(batch, cfg, X, y, run_by, force=False)`; `load_results(batch=None)`; `run_or_load(...)` cho notebook. Phần đọc ghi CSV nằm ở `results_store.py`, phần mở rộng lưới ở `grid_expansion.py`, khe ở `pipeline_slots.py`, gom `MODELS` ở `model_registry.py`; runner import lại nên cứ gọi qua `experiment_runner` | mọi người | đã merge |
| `scaling_reduction.py` (**Bảo**) | `make_scaler(spec)`; `make_pca(variance)` | runner | đã merge |
| `feature_io.py` (**Bảo**) | `save_dense`, `save_csr_h5`, `load_dense`, `load_csr_h5`, `write_manifest` | Bảo, notebook | CN 15/11 |
| `cleaning.py` (Thành) | `clean(X, zero_price_as_missing=True, drop_sparse=False) -> DataFrame`, không học gì từ dữ liệu | runner, TabNet | đã merge |
| `missing.py` (Thành) | `make_numeric_imputer(name, add_indicator=False)`; `make_categorical_imputer(name)` | runner | đã merge |
| `eda.py` (Thành) | các hàm trả bảng và hình EDA | notebook | CN 08/11 (PR #12) |
| `encoding.py` (Quang Anh) | `make_encoder(name, **params)` | runner | đã merge |
| `feature_engineering.py` (Quang Anh) | `FeatureBuilder(groups, min_group_size=30)`, có `fit` và `transform` | runner | đã merge |
| `feature_selection.py` (Quang Anh) | `make_selector(spec)` | runner | CN 15/11 |
| `plotting.py` (Quang Anh) | `apply_style()`; `plot_ablation(df, batch, metric)`; `save_fig(fig, name)` | mọi người | đã merge |
| `evaluation.py` (Quang Anh) | `test_scores(y, y_pred, y_score) -> dict`; `bootstrap_ci(...)`; `mcnemar(y, pred_a, pred_b)`; `final_eval(name, pipe, X_tr, y_tr, X_te, y_te, threshold, fit_params=None)` | mọi người ở E6 | đã merge |
| | `aggregate_e6()`; `compare_with_final(df_rerun)` | notebook | CN 22/11 |
| `decision.py` (Bảo) | `oof_scores(pipe, X, y, cv_cfg, fit_params=None)`; `best_threshold(y, scores)` | mọi người ở E10 | CN 08/11 (PR #15) |
| | `plot_thresholds()` | notebook | CN 22/11 |
| `tabnet_pipeline.py` (Bảo) | `prepare_tabnet_data(...)`; `train_tabnet(...)`; `tabnet_outputs(...)` | notebook | CN 15/11 |
| `models_linear.py` (**Thành**), `models_tree.py` (Thành), `models_knn_nb.py` (Quang Anh), `models_mlp.py` (Bảo) | mỗi file một từ điển `MODELS = {tên: {"make": hàm tạo mô hình mặc định, "dense": có cần ma trận đặc, "nan_ok": có nhận NaN, "score": "proba" hoặc "decision"}}`; tuỳ chọn `"max_rows"` và `"fit_params"`: hàm `y -> dict` mà runner truyền vào `fit` ở mỗi fold, vd. `{"model__sample_weight": compute_sample_weight("balanced", y)}` cho MLP (runner cắt mảng theo dòng train của từng fold) | runner | `models_mlp.py`: CN 08/11; còn lại đã merge |

Khe của runner và mặc định khi chủ module chưa merge. `defaults` v0 trong `kick.yaml` dùng đúng các mặc định này. Dòng nào trong CSV có `notes` ghi `fallback: <khe>` mà khe ấy nay đã có module thật thì được chạy lại ở lần `run_batch` kế tiếp, không cần `force`; dòng cũ giữ nguyên trong CSV, `load_results()` lấy dòng mới nhất của mỗi `config_hash`. PR đưa module vào không cần sửa CSV; lần Run all kế tiếp trên `main` tự chạy lại, người chạy commit CSV mới:

| Khe, theo thứ tự trong pipeline | Lấy từ | Mặc định khi chưa có |
|---|---|---|
| làm sạch | `clean` (Thành), bọc `FunctionTransformer` | chỉ bỏ `WheelTypeID`, chưa đổi giá MMR về NaN |
| đặc trưng thống kê | `FeatureBuilder` (Quang Anh) | `"passthrough"` |
| nhánh số: imputer → scaler → PCA | `make_numeric_imputer` (Thành), `make_scaler`, `make_pca` (Bảo) | `SimpleImputer(strategy="median")` → `StandardScaler()` → `"passthrough"` |
| nhánh danh mục: imputer → encoder | `make_categorical_imputer` (Thành), `make_encoder` (Quang Anh) | `SimpleImputer(strategy="constant", fill_value="Missing")` → `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)` |
| chọn đặc trưng | `make_selector` (Quang Anh) | `"passthrough"` |
| mô hình | `MODELS` của bốn file | báo lỗi rõ tên mô hình chưa có |

Quy ước đi kèm:

- Kết quả CV: mỗi đợt một file `reports/results/<đợt>.csv` (`E0.csv`, `E1a.csv`, …), và `load_results()` đọc rồi nối tất cả. Cột: `batch, config_hash, config, model, git_commit, run_by, run_at, n_rows, n_folds, fit_time_s`; rồi `<metric>_mean`, `<metric>_std` cho `f1_macro, accuracy, precision_kick, recall_kick, f1_kick, roc_auc, avg_precision`; cuối cùng `notes`. E7 (TabNet) ghi `E7.csv` với cùng tên metric, đo trên tập validation. E5 và E5final tách theo mô hình: `E5-<mô hình>.csv`, `E5final-<mô hình>.csv`; `load_results("E5")` đọc mọi file `E5-*.csv`. Nhờ vậy không có hai nhánh cùng thêm dòng vào một file.
- Kết quả W5 tách theo mô hình: `reports/results/E10/<mô hình>.csv` (ngưỡng và điểm out-of-fold), `reports/results/E6/<mô hình>.csv` (metric trên test, ở ngưỡng mặc định và ngưỡng E10, kèm CI), `reports/results/preds/<mô hình>.csv` (chỉ số dòng test, điểm, hai cột dự đoán). `aggregate_e6()` đọc cả ba thư mục, ghi `reports/results/E6_final.csv`: báo cáo lấy số từ đây.
- Tên mô hình dùng trong file: `logreg`, `linear_svm`, `svc_rbf`, `decision_tree`, `random_forest` (Thành); `knn`, `gaussian_nb`, `dummy` (Quang Anh); `mlp`, `tabnet` (Bảo).
- Hình: `reports/figures/<đợt>_<nội-dung>.png`, vẽ từ CSV bằng `plotting.py`.
- Cấu hình: `configs/kick.yaml`. Quang Anh giữ `seed`, `split`, `cv`, danh sách cột nhiều mức và `defaults`; mỗi người chỉ sửa khối `grid.<đợt>` và `models.<mô hình>` của mình; Bảo sửa khối `tabnet`.
- Tập test: chỉ số các dòng test nằm trong `configs/split_kick.json`, tách với seed 2026. Seed 42 không dùng cho việc này, vì lần chạy thử ngày 25/09 đã tách test bằng seed 42 và đã xem điểm trên tập ấy (kế hoạch §3.3). Không ai tự gọi `train_test_split` để tạo tập test.
- ColumnTransformer chọn cột theo kiểu dữ liệu, không theo danh sách cố định. Sau ColumnTransformer, tên cột mang tiền tố của nhánh: `num__`, `cat__` (cột danh mục ít mức) và `cat_high__` (cột trong `high_cardinality_cols`). E9 gọi `pipeline_slots.discrete_mask(tên_cột)` thay vì tự so tiền tố.

#### Quy trình E6 chung (W5, mỗi người cho mô hình của mình)

Mỗi người làm năm bước này cho từng mô hình mình sở hữu, không cần ai khác. Dummy do Quang Anh làm; TabNet theo cách riêng ở `BA-5.2`.

1. Từ `E5-<mô hình>.csv` lấy ba cấu hình có F1-macro trung bình trên CV cao nhất của mô hình đó. E5 chạy trên `defaults` v0, còn `defaults` cuối chốt ngày 15/11, nên phải kiểm lại.
2. Chạy lại CV ba cấu hình ấy trên `defaults` cuối, qua runner, đợt `E5final`. Lấy cấu hình có F1-macro cao nhất; chênh nhau ít hơn một độ lệch chuẩn thì lấy cấu hình đơn giản hơn.
3. E10: `oof_scores` rồi `best_threshold` (Bảo) trên phần train, đúng thang điểm của mô hình (`predict_proba` hay `decision_function`), cùng `fit_params` như lúc CV. Ghi `reports/results/E10/<mô hình>.csv`. Không chọn ngưỡng trên test.
4. `final_eval` (Quang Anh): fit lại trên toàn bộ phần train, dự đoán test **đúng một lần**, ghi `E6/<mô hình>.csv` và `preds/<mô hình>.csv`. SVC kernel RBF fit trên mẫu con có phân tầng như lúc dò (không quá 20 000 dòng), ghi rõ trong cột `notes`.
5. Hình riêng của mô hình (độ quan trọng đặc trưng, hệ số, validation curve) và 3–5 câu vào bản nháp.

Không chạy lại bước 4 vì điểm test xấu. Lỡ chạy lại thì ghi vào biên bản và báo cáo.

#### Phải có trên `main` ở cuối mỗi tuần

Đây là toàn bộ bàn giao giữa người với người. Ngoài các dòng này, không ai chờ ai.

| Ranh giới | Người | Đưa vào `main` | Ai dùng ở tuần sau |
|---|---|---|---|
| CN 08/11 20:00 | Thành | `eda.py` đủ bảy mục (PR #12); `E1b.csv` (PR #13); bảng phát hiện → quyết định; biên bản các buổi đã họp | E1a; notebook |
| | Quang Anh | repo đã chuyển sang tài khoản của bạn; `REPO` trong notebook, README đổi tên mới; E0 chạy lại trên `main` | cả nhóm chạy thí nghiệm W4 |
| | Bảo | `models_mlp.py`, `decision.py` (`oof_scores`, `best_threshold`), `tabnet_pipeline.py` bản huấn luyện được (PR #15 sau khi sửa); `E7.csv`; link khung báo cáo | E3, E5; E10 ở W5; mọi người viết nháp W4 |
| CN 15/11, trong họp | Quang Anh | `defaults` cuối, theo lựa chọn thắng của E1a, E2, E3, E4, E8, E9 trên `main`; `feature_selection.py` | quy trình E6 chung |
| | Bảo | `feature_io.py`; cấu hình TabNet cuối trong khối `tabnet`; `tabnet_pipeline.py` bản cuối | lưu đặc trưng; notebook |
| | Cả ba | CSV của mọi đợt CV và E5 của mô hình mình | bước 1 quy trình E6 |
| CN 22/11 20:00 | Cả ba | file E5final, E10, E6, preds của mô hình mình; mục 1–6 và 11 của mình gửi Bảo | tổng hợp E6, E10 |
| | Quang Anh | `aggregate_e6`, `compare_with_final`; README bảy mục trừ kết quả | notebook, tag `v0.9` |
| | Bảo | `plot_thresholds`; file TabNet trên test; file đặc trưng (Release `features-v1`), manifest | notebook, zip |

W6 là chuỗi nối tiếp có giờ cố định:

| Hạn | Từ → đến | Giao |
|---|---|---|
| T2 23/11, 18:00 | Quang Anh → cả nhóm | `E6_final.csv`, McNemar, confusion matrix (chạy `aggregate_e6`, merge) |
| T2 23/11, 18:00 | Bảo → cả nhóm | hình E10 của mọi mô hình (chạy `plot_thresholds`, merge) |
| T2 23/11, tối | Quang Anh → cả nhóm | repo public, tag `v0.9`, kết quả diễn tập Run all |
| T3 24/11, 18:00 | Thành, Quang Anh → Bảo | mục 9 và mục 10 không có cột % (Thành), phần E6 của mục 7 (Quang Anh) |
| T4 25/11 | Bảo → cả nhóm | báo cáo ghép đủ; phân người review chéo |
| T4 25/11, sau buổi học | Thành → Bảo | cột % của mục 10 |
| T5 26/11, 20:00 | Bảo → Quang Anh | `reports/report.pdf` qua PR |
| T6 27/11, trước 21:00 | Quang Anh → Thành | file zip, sau Run all lần hai và tag `v1.0` |
| T7 28/11 | Thành → thầy | zip tải lên Drive của thầy |

#### Tiêu chí chấm → việc → người

| Tiêu chí (trọng số) | Đề đòi (đề §7) | Việc chính | Người | Tuần |
|---|---|---|---|---|
| Hoàn thành pipeline truyền thống (40%) | đủ EDA, tiền xử lý, trích đặc trưng, huấn luyện, đánh giá | EDA bảy mục, làm sạch, điền thiếu, LR, SVM, cây (Thành); runner và CV, cấu hình, mã hoá, E8, E9, đánh giá trên test (Quang Anh); co giãn, PCA, MLP (Bảo) | cả nhóm | W3–W4 |
| Chất lượng phân tích, thí nghiệm (25%) | so nhiều cấu hình, giải thích kết quả, ưu và nhược điểm | ablation E1a–E4, E8, E9 có thanh sai số và 3–5 câu giải thích; E5; E6 với CI bootstrap và McNemar; E10; chi phí (thời gian fit, số chiều) | cả nhóm; Quang Anh tổng hợp E6 | W4–W6 |
| Chất lượng báo cáo (20%) | cấu trúc rõ, bảng, hình, bảng phân công, % đóng góp | 11 mục cùng References và Appendix; hình có chú thích tự đọc được; bảng đóng góp ba số cộng lại 100% | Bảo ghép; mỗi người mục của mình; Thành mục 10 | W4–W6 |
| Đủ sản phẩm (10%) | Run all chạy được, thư mục rõ, file đặc trưng đúng định dạng | notebook Run all trên runtime mới; zip có `notebooks/`, `modules/`, `reports/`, `features/`; `.npy`, `.h5` dạng CSR, manifest | Quang Anh; Bảo (file đặc trưng) | W3–W6 |
| Tinh thần làm việc nhóm (5%) | minh chứng: ảnh, video, biên bản | biên bản mọi buổi họp, ghi hình, PR có review chéo, nhật ký giờ công | Thành; cả nhóm | cả kỳ |
| Pipeline deep learning (+5%) | có pipeline deep learning để so với truyền thống | E7 TabNet, thầy đã nhận (kế hoạch §2.2, câu 14): pipeline riêng, so trên cùng tập test, có CI và McNemar | Bảo | W3–W6 |
| Repo GitHub (+5%) | repo gọn, README đủ mục | repo public từ 23/11; README bảy mục; link repo trong notebook và trong báo cáo | Quang Anh; Bảo (link trong báo cáo) | W5–W6 |

Điểm BTL chặn ở 10 kể cả điểm cộng (thầy trả lời email thứ nhất của nhóm, kế hoạch §2.1 câu 10). Hai phần cộng chỉ bù chỗ bị trừ, nên không lấy giờ của phần bắt buộc để làm phần cộng (kế hoạch §3.2).

#### Hỏi việc tuần này

Mỗi file cá nhân có mục `## W3` tới `## W6`, cùng tiêu đề và ngày như bảng lịch ở trên. Việc của tuần n gồm mục Wn trong ba file, dòng mốc, và các dòng của ranh giới cuối tuần n ở mục "Phải có trên `main`". Mã việc có dạng `<người>-<tuần>.<số>`: `TH` là Thành, `QA` là Quang Anh, `BA` là Bảo; `TA` là mã cũ của Tuấn Anh, chỉ còn trong ngoặc ở việc đã chuyển.
<!-- HISTORY-END -->
