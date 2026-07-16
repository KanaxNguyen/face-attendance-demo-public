# Phạm vi và kiểm thử

## Các ràng buộc bắt buộc

1. Email và mật khẩu phải hợp lệ trước khi mở dashboard.
2. Role và record scope được kiểm tra lại trên server cho mọi route.
3. Sinh viên chỉ điểm danh môn đã enrollment và schedule entry `OPEN`.
4. Face identity phải map với chính student record của session đăng nhập.
5. Tất cả POST dùng same-origin CSRF token.
6. Camera frame có giới hạn MIME, byte size và pixel count.
7. Mỗi sinh viên chỉ có một record trên một schedule entry tại database boundary.
8. Giảng viên có thể điểm danh tay không qua face/liveness/session-status, nhưng không thể thao tác lớp không được gán.
9. Ảnh yêu cầu thủ công chỉ truy cập được bởi sinh viên sở hữu hoặc giảng viên phụ trách, sau đó tự xóa khi xử lý.
10. Ba ảnh góc mặt khi điểm danh tự động chỉ được phục vụ cho giảng viên phụ trách đúng môn; tên file không được trả trong API danh sách lớp.

## Smoke checks

- Seed tạo đúng 2 môn, 6 buổi và 1 buổi `OPEN`.
- Tài khoản sinh viên/giảng viên xác thực bằng password hash.
- Dashboard sinh viên có 3 buổi đã chốt và 3 record có mặt.
- Insert attendance lần đầu thành công; lần thứ hai trả record cũ.
- Tất cả Jinja template compile và tất cả Python module qua `py_compile`.

## Giới hạn demo

- FAP sync, SSO, campus network, geofence và email recovery không được kết nối thật.
- Thẻ vị trí `FPT University Hà Nội` và Wi-Fi `ĐH_FPT 2` chỉ mô phỏng trạng thái giao diện; server không nhận GPS/SSID và không dùng chúng làm điều kiện ghi nhận.
- Haar-based blink/smile không phải production PAD.
- Hai thử thách và thời gian quét dài hơn làm tăng ma sát với ảnh tĩnh nhưng vẫn không chống được video replay/deepfake chuyên dụng.
- Reset và phím `Q` chỉ hoạt động khi `DEMO_MODE=1`. Reset xóa mọi attendance record/manual request trên cả hai portal nhưng không xóa tài khoản, lịch hay biometric gallery. Bản ghi bypass dùng method `DEMO_BYPASS`, `liveness_verified=0` và không được trình bày như kết quả xác thực thật ở portal giảng viên.
- SQLite và process-local rate limit không phù hợp triển khai nhiều instance.
- Cần consent, retention policy, encryption at rest, audited admin workflow và PAD chuyên dụng trước khi dùng thật.
