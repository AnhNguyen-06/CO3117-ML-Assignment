# Bảng phát hiện EDA → Quyết định thiết kế Pipeline

> **Giai đoạn:** EDA tập Train (CO3117 Học máy, BTL Kick dataset)  
> **Người thực hiện:** Thành (`TH-3.3`)  
> **Nguồn phát hiện:** Phân tích thực nghiệm trên 58,386 dòng tập train (seed 2026).

| STT | Khía cạnh dữ liệu (EDA Finding) | Phát hiện thực nghiệm | Quyết định trong Pipeline |
|---|---|---|---|
| 1 | **Phân bố nhãn mục tiêu (IsBadBuy/Kick)** | Tỉ lệ xe kick trên tập train là 12.3% (mất cân bằng tỉ lệ xấp xỉ 1:7). | Không dùng Accuracy làm độ đo chính; tối ưu F1-macro và PR-AUC/ROC-AUC; dùng class_weight='balanced' cho Logistic Regression/Random Forest hoặc tinh chỉnh ngưỡng quyết định ở E10. |
| 2 | **Trùng lặp thông tin WheelTypeID vs WheelType** | WheelTypeID là mã số tương ứng 1-1 với WheelType (1: Alloy, 2: Covers, 3: Special) và giá trị 0 chỉ có 4 dòng ứng với NaN ở WheelType. | Loại bỏ cột WheelTypeID trong hàm clean() để triệt tiêu dư thừa dữ liệu. |
| 3 | **Giá trị thiếu trá hình ở 8 cột giá MMR** | Cả 8 cột giá MMR có các dòng mang giá trị 0 hoặc 1 (khớp đúng 828 dòng ở nhóm Acquisition và 504 dòng ở nhóm Current). | Chuyển các giá trị MMR <= 1.0 thành NaN trong hàm clean() trước khi đưa vào các bước Imputer của pipeline. |
| 4 | **Tương quan giữa việc thiếu dữ liệu WheelType và nhãn Kick** | Xe bị thiếu thông tin WheelType có tỉ lệ kick lên tới 70.04%, trong khi xe có Alloy là 11.07% và Covers là 8.08%. | Tại thí nghiệm xử lý thiếu E1a, điền thiếu danh mục bằng constant_missing (tạo mức riêng 'Missing') để giữ trọn tín hiệu dự đoán mạnh thay vì dùng most_frequent (xoá mất tín hiệu). |
| 5 | **Hiện tượng đa cộng tuyến giữa các cột giá MMR** | Hệ số tương quan tuyến tính Pearson giữa 8 cột giá MMR cực kỳ cao (dao động từ 0.863 đến 0.990). | Ở thí nghiệm kỹ thuật đặc trưng E8 và chọn đặc trưng E9, tạo đặc trưng chênh lệch (Retail - Auction), thử nghiệm PCA rút gọn chiều hoặc L1 feature selection để giảm đa cộng tuyến. |
| 6 | **Cột danh mục có nhiều mức phân loại (High Cardinality)** | Model có 1,014 mức (53% mức hiếm < 10 dòng), SubModel có 838 mức (57% hiếm), Trim có 132 mức (34% hiếm). | Không áp dụng One-Hot Encoding trực tiếp (tránh bùng nổ chiều ma trận); sử dụng Ordinal Encoding có handle_unknown='use_encoded_value' hoặc Target Encoding ở module encoding. |
| 7 | **Phân phối & Ngoại lai các cột số** | WarrantyCost có độ lệch phải cao (skew = 2.06); các cột giá MMR và VehBCost có tỷ lệ ngoại lai theo quy tắc IQR dưới 1.5%. | So sánh StandardScaler và RobustScaler ở E3; mô hình cây (Decision Tree, Random Forest) ít bị ảnh hưởng bởi scale và ngoại lai nên là ứng viên vững chắc. |
| 8 | **Xu hướng thời gian (PurchDate)** | Khoảng thời gian mua xe trải dài từ 05/01/2009 đến 30/12/2010; tỉ lệ kick biến thiên nhẹ theo quý (từ 9.45% ở 2009Q2 đến 14.61% ở 2010Q1). | Trích xuất năm, quý, tháng mua trong FeatureBuilder (E8) để cung cấp đặc trưng xu hướng mùa vụ cho mô hình. |
| 9 | **Kiểm tra tính nhất quán cột suy diễn (VehicleAge)** | VehicleAge khớp 99.99% với (PurchYear - VehYear), độ lệch tối đa là 1 năm do chênh lệch tháng trong năm. | Giữ nguyên VehicleAge làm thước đo độ tuổi xe tại thời điểm mua đấu giá, không cần tái tính toán. |
| 10 | **Cột nghi vấn rò rỉ thông tin nhãn (Data Leakage Suspects)** | 4 cột MMRCurrent* ghi nhận mức giá tại thời điểm 'current day' (sau thời điểm mua đấu giá). | Đưa vào ablation test ở E8/E9 để so sánh hiệu năng khi có/không có 4 cột này, kiểm tra xem có hiện tượng rò rỉ tương lai hay không. |
