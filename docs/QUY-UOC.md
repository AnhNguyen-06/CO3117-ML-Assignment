# Quy tắc chuyên môn và làm việc đã chốt — 09/11/2026

Nhóm 9, CO3117 HK261: Thành, Quang Anh, Bảo. Task 1 trên Kick (OpenML 41162).
Giảm phạm vi thí nghiệm, giữ quy trình PR, review và minh chứng đã thống nhất.
Đây là bộ quy tắc chung; lịch và phân công nằm trong [GIAO-VIEC.md](GIAO-VIEC.md),
tiến trình từ đầu dự án và checklist hiện hành ở [huong-dan/README.md](huong-dan/README.md).
Nhóm đã chốt hoàn thành **17/11/2026**. Bản đồng bộ ngày 10/11 vẫn chờ Quang Anh
duyệt trước khi merge `main`; nếu khác nhau, sửa thống nhất Markdown rồi xuất lại PDF.

## 1. Phạm vi chuyên môn

| Đợt | Phạm vi bắt buộc | Số cấu hình CV |
|---|---|---:|
| E0 | Hai Dummy và LR làm mức sàn | 3 |
| E1a | Mean, median, iterative; chỉ LR | 3 |
| E2 | One-hot min_frequency=10, ordinal, target cho cột nhiều mức; chỉ LR | 3 |
| E3 | None, Standard, MinMax [0, 1], MinMax [-1, 1]; LR và LinearSVC | 8 |
| E4 | Không PCA, PCA 90%, PCA 95% trên nhánh số; LR, LinearSVC, RF | 9 |
| E8 | Không thêm, price_ratios, group_stats, cả hai; LR và RF | 8 |
| E5 | LR 8, LinearSVC 6, RF 8; chỉ chạy sau khi chốt preprocessing, không tự cắt lưới | 22 |

Tổng 53 cấu hình chính, cộng 3 E0 là 56; mỗi cấu hình CV 5 fold.
Riêng E5 là 22 cấu hình, tương ứng 110 lượt fit. E1b giữ benchmark đã có;
TabNet/E7 là phần deep learning riêng, không cộng vào số cấu hình CV này.

- E8 không bật nhóm `usage`. So sánh bốn cấu hình để phân biệt tác dụng của
  tỉ số giá và thống kê nhóm. Không cần mở thêm lưới ngoài phạm vi này.
- RF của E2 đã chạy local được giữ làm tham khảo; không bắt chạy thêm. Trước
  khi dùng, phải bàn giao CSV, cấu hình và nguồn chạy, xác nhận tái lập.
- E9, E10, McNemar, SVC-RBF, MLP, dò Decision Tree/k-NN/NB và E5final không
  thuộc phạm vi bắt buộc. Không phát sinh việc test/báo cáo cho các phần đã bỏ.
- Bảo toàn code, test, CSV, hình và ghi chú mở rộng đã làm trên nhánh lưu trữ
  hoặc trong phần tham khảo có nguồn rõ ràng. Không xóa hay ghi đè công việc
  W4 local khi chuyển sang phạm vi mới; không trộn vào lưới bắt buộc.

## 2. Dữ liệu, CV và thứ tự chọn cấu hình

1. Giữ split chung: test 20%, phân tầng, seed 2026, chỉ số trong
   `configs/split_kick.json`. CV chỉ dùng 58.386 dòng train: StratifiedKFold
   5 fold, shuffle, seed 42. Mẫu con nếu có phải được ghi rõ; không đổi ngầm.
2. E1a/E2/E3/E4/E8 so trên cùng nền v0; mỗi đợt chỉ thay công đoạn đang xét.
   Imputer, encoder, scaling, PCA và FeatureBuilder phải fit trong từng fold.
   TargetEncoder cross-fit; thống kê nhóm không học từ validation/test.
3. **M1a, họp 12/11; defaults merge trước 13/11, 10:00:** hoàn tất preprocessing;
   nhóm chốt `defaults` từ E1a/E2/E3/E4/E8, ghi lý do từng khóa và commit.
   Chênh lệch dưới một fold std thì ưu tiên cách đơn giản hơn; đây là quy tắc
   lựa chọn của nhóm, không phải kiểm định ý nghĩa thống kê.
4. **M1b, 14/11, 23:59:** chạy E5 trên `defaults` đã chốt và đã merge ở M1a.
   Nếu M1a trễ, báo nhóm điều phối trong hạn hoàn thành 17/11; không dùng v0 rồi đổi
   preprocessing khi đem đi test. Không đổi preprocessing sau E5; nếu buộc
   đổi thì phải đánh giá lại E5 của pipeline mới trước E6.
5. Lưu cấu hình đầy đủ, seed, phiên bản/commit, mean và std qua fold, cảnh báo,
   số mẫu và thời gian fit trong CSV. CSV lưới ghi thêm, không xóa dòng cũ.
   Bảng báo cáo chỉ lấy đúng các dòng có preprocessing cuối; không chọn lẫn
   kết quả v0. Giữ metadata thật của kết quả cũ, không sửa hash để giả chạy lại.
6. E6 chỉ thực hiện sau E5: chọn cấu hình bằng CV, fit lại train, đánh giá mỗi
   mô hình đúng một lần trên cùng test. TabNet chọn bằng validation riêng
   trong train và so với các mô hình truyền thống trên cùng test đó.
   Dùng ngưỡng mặc định; không dò ngưỡng bằng test và không cần E10.
7. Báo accuracy, precision, recall, F1-macro; giữ ROC-AUC/AP mà runner đã có.
   Hiển thị độ bất định đúng nguồn: fold std của CV khác CI bootstrap trên test.
   E7 validation một lần không có fold std đo được; số 0 trong CSV không chứng
   minh mô hình ổn định. Diễn giải do người chạy tự viết, dựa trên số đo.

### Tiêu chí đã làm rõ ngày 10/11

- RF ở E5 giữ **8 cấu hình**, tổng E5 **22 cấu hình / 110 lượt fit**. Không tự
  bỏ trục `min_samples_leaf`, không tự bỏ RF khỏi E4/E8. Chậm thì báo nhóm điều
  phối thời gian/máy chạy; thay phạm vi phải có quyết định mới được ghi nhận.
- PCA: so cùng lúc **F1-macro CV, số chiều giữ lại và thời gian fit**. Nếu điểm
  gần ngang (trong một fold std), giải thích lựa chọn đơn giản hơn dựa trên
  chi phí và số bước/chiều; không mặc định bật PCA chỉ vì mức giảm trong một std.
- E8 phải báo tác dụng trên cả LR và RF. Nếu hai mô hình cho kết quả trái chiều,
  ghi rõ đánh đổi và lý do chốt defaults chung; không tự chọn nhóm chỉ vì nó tăng
  hơn một std trên một mô hình. Kết quả không cải thiện vẫn được báo trung thực.
- Dummy là đối chứng; không đặt điều kiện mọi mô hình bắt buộc phải vượt Dummy.
- Thử trên phiên bản `giam-tai` được ghi rõ là sơ bộ, có commit/config nguồn và
  thực hiện trên nhánh riêng theo mã việc; không cùng push trực tiếp nhánh chung.
  E5 vẫn phải chờ defaults được review/merge. Không bỏ review để giữ mốc 17/11.

## 3. Nhánh, PR và review chéo

- Làm trên nhánh riêng, mã việc theo phân công; chỉ stage file thuộc đầu việc.
  Không push thẳng `main`, không tự merge PR của mình, không tự merge vì đã
  chờ 24/48 giờ. Mọi PR vào `main` cần ít nhất một approval của người duyệt.
- Vòng review: **PR Thành → Bảo; PR Bảo → Quang Anh; PR Quang Anh → Thành**,
  kể cả PR notebook và PR bộ quy tắc này. Người duyệt phản hồi trong 48 giờ.
  Muốn merge trước họp Chủ nhật thì mở PR code muộn nhất tối thứ Sáu.
- PR chỉ thêm CSV/hình có thể mở tới trưa Chủ nhật và được review trong ngày;
  vẫn cần approval. Kiểm đúng cấu hình, nguồn số, tên file, không xóa kết quả cũ.
- Người duyệt đọc diff, kiểm tra giao diện và kiểm thử phù hợp; có lỗi thì sửa
  rồi duyệt lại. Trễ review hoặc kẹt quá một ngày thì báo nhóm để điều phối,
  không bỏ qua review. Không tự tắt bảo vệ nhánh `main`.
- Mỗi người sửa file được giao; đổi file chung/đổi chủ phải trao đổi và ghi
  trong PR. Quang Anh giữ notebook; người khác gửi ô cần tích hợp qua PR.
  Mỗi file Python dưới 200 dòng, mỗi hàm dưới 50 dòng như quy ước ban đầu.
- Đầu tuần dùng code đã có trên `main` và code nhánh của mình; phần người khác
  bàn giao phải merge trước mốc sử dụng. Giữ ranh giới tuần cho phần độc lập.
  **Ngoại lệ chuyên môn đã chốt: E5 nhận preprocessing từ M1a giữa tuần**,
  không phải đợi tuần sau. E6, ghép báo cáo và đóng gói cũng theo chuỗi phụ thuộc.
- Thành hoàn tất bản phân việc chi tiết trên `giam-tai`; Quang Anh kiểm lại
  chuyên môn và quy trình trước khi PR được duyệt, merge vào `main`. Chưa coi
  phân công mới đã có hiệu lực trên `main` khi nó chỉ đang nằm ở nhánh đề xuất.

## 4. Tiêu chí bàn giao và tái lập

- Dùng lại `.github/pull_request_template.md`: mã việc, phạm vi, lệnh kiểm tra,
  kết quả, môi trường, ô notebook và người duyệt; không để template chưa điền.
- Một việc chỉ tính hoàn tất khi code/kết quả được review và merge, chạy được
  trên Colab runtime mới, đủ CSV/hình và 3–5 câu diễn giải của người phụ trách.
  Kết quả local là bàn giao sơ bộ; ghi rõ chưa xác nhận Colab nếu chưa thử.
- Notebook Run all không lỗi, không mount Drive, tải dữ liệu từ link công khai,
  tự cài dependency cần thiết; ghi ngày, phiên bản và thời gian thử thật.
  PR notebook xóa output; bản notebook trong zip nộp giữ output cuối đã kiểm.
- Hình lấy từ CSV qua `plotting.py`, lưu `reports/figures/`; chú thích có mẫu,
  metric và ý nghĩa thanh sai số. Không bắt mô hình/đặc trưng mới phải thắng.
- File đặc trưng `.npy`/`.h5` phải có trong zip hoặc link tải rõ ràng; ma trận
  truyền thống fit preprocessing trên train, test chỉ transform. Bài nộp giữ
  bốn thư mục `notebooks/`, `modules/`, `reports/`, `features/` và PDF báo cáo.
- Giữ mục tiêu cả hai phần điểm cộng: TabNet có so sánh đúng và repo public,
  README đủ thông tin, link repo nằm trong notebook và báo cáo.
- Trước khi public, soát lịch sử repo theo đầu việc cũ QA-5.6; xử lý các phát
  hiện thật trước khi phát hành. Tag `v1.0` phải trỏ tới commit có PDF, notebook
  và README đã review. Không dời tag đã push; cần sửa thì tạo phiên bản mới.

## 5. Giờ công, AI và minh chứng

- Giữ `reports/evidence/hours/<tên>.csv`, kể cả lịch sử Tuấn Anh. Mỗi người
  tổng hợp giờ thực tế theo đầu việc cuối tuần, kèm link PR/commit; không cần
  ghi từng thao tác. Không xóa log đã có, không tự điền giờ thay người khác.
- Dùng AI thì thêm dòng nêu công cụ, file và cách dùng vào `ai-usage-log.md`.
  Giữ quy định báo cáo do nhóm tự viết; việc xin xác nhận lời cho phép dùng AI
  viết code theo trao đổi cũ là việc nhóm cần làm rõ với thầy, không tự suy diễn.
- Giữ biên bản từng buổi họp và ảnh/link minh chứng truy cập được. Ghi quyết
  định, người phụ trách, hạn, tình trạng mốc và các thay đổi phạm vi. Không xóa
  biên bản lịch sử để làm như mọi việc đã hoàn thành theo kế hoạch mới.
- Bảng phân công và phần trăm đóng góp lấy từ công việc thực tế, PR, giờ công
  và biên bản; nhóm thống nhất trước báo cáo cuối, không quy đổi máy móc từ giờ.

## 6. Hạn và việc cần xác nhận

- **17/11/2026 là hạn hoàn thành nhóm đã chốt**, gồm báo cáo, Run all, tag và zip.
  18–25/11 chỉ dự phòng. **25/11 là hạn nộp nội bộ muộn nhất**, không phải hạn
  do đề PDF xác nhận. Hạn và lịch tiến độ chính thức theo LMS; Thành ghi nguồn,
  ngày xem. Nếu sớm hơn thì nhóm cập nhật lịch, không tự cắt lưới hoặc giả định gia hạn.
- Báo cáo tiến độ định kỳ theo lịch thầy công bố (§7), đăng ký nhóm ba người
  trên Google Sheet (§6), nộp đúng nơi thầy chỉ định (§8) vẫn phải thực hiện.
- Email báo nhóm còn ba người và hạn 10/11 ở lịch cũ là việc nội bộ, không phải
  một hạn gửi email quy định trong PDF. Xác nhận tình trạng thực tế trong kế hoạch.
- Thành sẽ lập lại lịch chi tiết, các mốc review, bàn giao, Run all, tag và zip.
  Không tự đưa nhánh `giam-tai` vào `main` trước bước kiểm tra và approval nêu trên.
