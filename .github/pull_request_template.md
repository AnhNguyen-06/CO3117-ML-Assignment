## Việc

Mã việc và người phụ trách: …
Theo bộ quy tắc `docs/QUY-UOC.md` trong nhánh PR.

## Thay đổi và kết quả

- Phạm vi và file đã thay đổi: …
- Cấu hình/CSV/hình hoặc link minh chứng: …
- Lệnh kiểm tra, môi trường và kết quả: …

## Kiểm tra trước khi xin duyệt

- [ ] Không dùng test để chọn cấu hình; test thật chỉ đánh giá một lần ở E6
- [ ] Các bước có fit nằm trong pipeline của từng fold, không rò rỉ validation
- [ ] E5 dùng preprocessing đã chốt; E6 dùng đúng cấu hình được CV chọn
- [ ] Seed cố định, có nguồn cấu hình/commit; không xóa dòng kết quả lưới cũ
- [ ] Hình lấy từ CSV bằng plotting.py, có metric, số mẫu và thanh sai số rõ ràng
- [ ] Kiểm thử phù hợp đã qua; Python dưới 200 dòng/file và 50 dòng/hàm
- [ ] Chỉ sửa file được giao hoặc đã thỏa thuận; notebook do Quang Anh tích hợp
- [ ] Colab runtime mới đã thử (ngày, phiên bản, thời gian: …); nếu chưa, ghi rõ chưa hoàn tất
- [ ] Có 3–5 câu diễn giải do người phụ trách tự viết cho phần thí nghiệm
- [ ] Đã ghi nhật ký AI nếu dùng; giờ công tổng hợp cuối tuần kèm link PR

Mục không áp dụng: ghi rõ mục nào và lý do; không tick thay cho chưa thực hiện.

## Ô notebook cần thêm (nếu có)

```python
# …
```

Người duyệt: PR Thành → Bảo; PR Bảo → Quang Anh; PR Quang Anh → Thành.
Chỉ merge khi có approval; không tự merge vì đã hết 24/48 giờ.
