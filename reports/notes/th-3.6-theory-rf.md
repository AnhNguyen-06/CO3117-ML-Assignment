# Tóm tắt Lý thuyết Random Forest và Xử lý Giá trị thiếu trong Mô hình Cây

> Tài liệu chuẩn bị cho Mục 2 (Nguyên lý mô hình) và Mục 5.1 (Xử lý thiếu) của Báo cáo BTL CO3117.  
> Tác giả: Cao Đức Thành (Mã việc: `TH-3.6`)  
> Nguồn tham khảo:
> - Slide môn học: `Slides/Chap2/Decision_Tree.pdf` (tr. 65–68), `ensemble-learning.pdf` (tr. 4–9)
> - Giáo trình: Andreas C. Müller & Sarah Guido, *Introduction to Machine Learning with Python*, O'Reilly (tr. 97–105)
> - Tài liệu Scikit-Learn 1.4+: *Tree Missing Value Support*

---

## 1. Bagging (Bootstrap Aggregating) – Nền tảng của Random Forest

### 1.1. Nguyên lý và Quy trình
Bagging (Leo Breiman, 1996) là kỹ thuật học kết hợp (ensemble learning) nhằm giảm phương sai (variance reduction) của các bộ học cơ sở (base learners) mà không làm tăng độ lệch (bias).

1. **Lấy mẫu Bootstrap (Bootstrap Sampling):**
   - Từ tập huấn luyện gốc $D$ gồm $N$ mẫu, tạo ra $M$ tập con huấn luyện $D_1, D_2, \dots, D_M$ bằng cách lấy mẫu ngẫu nhiên có hoàn lại (sampling with replacement) với kích thước đúng bằng $N$.
   - Xác suất một mẫu không được chọn vào tập bootstrap là:
     $$\lim_{N \to \infty} \left(1 - \frac{1}{N}\right)^N = \frac{1}{e} \approx 36.8\%$$
     Khoảng 36.8% mẫu này được gọi là **Out-of-Bag (OOB)**, có thể dùng để đánh giá độ lỗi kiểm định chéo tự nhiên mà không cần tập validation riêng.

2. **Huấn luyện độc lập:** Huấn luyện $M$ mô hình cơ sở $h_1(x), h_2(x), \dots, h_M(x)$ độc lập trên từng tập mẫu $D_m$.
3. **Tổng hợp (Aggregation):**
   - Hồi quy: Lấy trung bình dự đoán $\hat{y} = \frac{1}{M} \sum_{m=1}^M h_m(x)$.
   - Phân loại: Bỏ phiếu đa số (hard voting) hoặc lấy trung bình xác suất (soft voting):
     $$P(Y=k|x) = \frac{1}{M} \sum_{m=1}^M P_{h_m}(Y=k|x)$$

### 1.2. Phân tích Bias - Variance
Xét trường hợp các bộ học cơ sở có cùng phương sai $\sigma^2$ và hệ số tương quan từng cặp là $\rho$:
$$\text{Var}\left(\frac{1}{M} \sum_{m=1}^M h_m(x)\right) = \rho \sigma^2 + \frac{1 - \rho}{M} \sigma^2$$
- Khi $M \to \infty$, thành phần thứ hai triệt tiêu về 0, nhưng phương sai tối thiểu bị chặn dưới bởi $\rho \sigma^2$.
- Cây quyết định phát triển sâu (deep decision tree) có đặc tính: **Bias rất thấp nhưng Variance rất cao** (dễ khớp quá mức vào nhiễu). Do đó, cây quyết định là ứng viên lý tưởng nhất cho Bagging.

---

## 2. Mô hình Random Forest (Müller & Guido, tr. 97–105)

### 2.1. Khử tương quan giữa các cây (Decorrelating Trees)
Trong Bagging thông thường, nếu tập dữ liệu tồn tại một vài đặc trưng rất mạnh (dominant features), hầu hết các cây đều sẽ chọn đặc trưng đó tại nút gốc (root node). Điều này làm các cây con có cấu trúc rất giống nhau, dẫn tới hệ số tương quan $\rho$ cao, hạn chế hiệu quả giảm phương sai.

Random Forest giải quyết triệt để vấn đề này bằng **hai tầng ngẫu nhiên hoá (two levels of randomness)**:
1. **Ngẫu nhiên mẫu (Bootstrap rows):** Mỗi cây học trên một tập con bootstrap khác nhau.
2. **Ngẫu nhiên đặc trưng (Random feature subsets):** Tại mỗi nút phân chia (split node), thuật toán không tìm thuộc tính tối ưu trên toàn bộ $p$ đặc trưng, mà chỉ chọn ngẫu nhiên một tập con gồm $m$ đặc trưng (thông thường $m = \lfloor\sqrt{p}\rfloor$ cho bài toán phân loại).
Nhờ đó, các cây bị ép buộc phải khai thác các đặc trưng khác nhau, làm giảm mạnh hệ số tương quan $\rho$, tối ưu hoá phương sai của mô hình kết hợp.

### 2.2. Ưu và nhược điểm thực tế
- **Ưu điểm:**
  - Độ chính xác vượt trội, ít bị overfitting so với cây đơn lẻ.
  - Không nhạy cảm với tỷ lệ co giãn dữ liệu (feature scaling) hay phân phối đơn điệu.
  - Cung cấp thước đo trực quan về tầm quan trọng của đặc trưng (`feature_importances_`) thông qua tổng độ giảm chỉ số Gini (mean decrease in impurity).
- **Nhược điểm:**
  - Kém trực quan và mất tính giải thích trực tiếp (hộp đen) so với một cây quyết định đơn lẻ.
  - Tốn bộ nhớ và thời gian tính toán hơn khi số lượng cây $n\_estimators$ lớn.
  - Kém hiệu quả trên dữ liệu thưa, số chiều cực lớn (sparse text data).

---

## 3. Xử lý Giá trị thiếu trong Mô hình Cây (`Decision_Tree.pdf`, tr. 65–68)

### 3.1. Các phương pháp kinh điển
1. **Loại bỏ bản ghi (Dropping records):** Lãng phí thông tin, đặc biệt trong dữ liệu tabular thực tế khi nhiều mẫu có khuyết rải rác ở các cột khác nhau.
2. **Điền khuyết thống kê (Mean/Median/Mode):** Đơn giản nhưng làm méo mó phương sai và có thể làm mất tín hiệu thiếu mang tính dự báo (informative missingness).
3. **Thuật toán C4.5 (Fractional Weighting):**
   - Khi tính Information Gain, chỉ dùng các mẫu có quan sát giá trị của thuộc tính $A$.
   - Khi phân nhánh, mẫu bị thiếu $A$ sẽ được phân bổ đồng thời vào tất cả các nhánh con với trọng số bằng tỷ lệ tần suất quan sát của các nhánh con đó.
4. **Thuật toán CART (Surrogate Splits):**
   - Học các "phân nhánh thay thế" (surrogate splits): Tìm đặc trưng khác có mức độ đồng thuận phân chia mẫu cao nhất với đặc trưng chính.
   - Khi dự đoán, nếu mẫu bị thiếu đặc trưng chính, cây sẽ dùng phân nhánh thay thế để định tuyến mẫu.

### 3.2. Cơ chế Missing Value Support trong Scikit-Learn hiện đại (`nan_ok=True`)
Từ Scikit-Learn 1.3+ (DecisionTree) và 1.4+ (RandomForest):
- **Trong quá trình huấn luyện:** Khi đánh giá một ngưỡng phân chia tại một nút, thuật toán thử nghiệm cả hai kịch bản: (1) gửi tất cả các giá trị thiếu `NaN` sang nhánh con bên trái, hoặc (2) gửi toàn bộ sang nhánh con bên phải. Kịch bản nào làm tăng tối đa lượng giảm độ vẩn đục (Gini reduction) sẽ được ghi nhớ làm hướng mặc định cho `NaN` tại nút đó.
- **Trong quá trình dự đoán:** Nếu một mẫu có giá trị `NaN` ở thuộc tính kiểm tra, nó sẽ được chuyển theo nhánh mặc định đã học (hoặc nhánh có số lượng mẫu huấn luyện lớn hơn nếu không có split phân biệt).
- **Ý nghĩa thực nghiệm đối với bài toán Kick:**
  - Cho phép Random Forest và Decision Tree tiếp nhận trực tiếp `NaN` mà không bắt buộc phải điền khuyết trước qua imputer.
  - Đây là cơ sở khoa học để thiết kế thí nghiệm Ablation `E1a`: so sánh giữa Pipeline dùng Imputer (Mean, Median, KNN, Iterative) với cấu hình cây nhận trực tiếp `NaN` (`nan_ok=True`).
