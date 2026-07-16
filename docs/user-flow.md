# User flow

## Sinh viên

```mermaid
flowchart TD
    A[Nhập email + mật khẩu được cấp] --> B{Hợp lệ?}
    B -- Không --> A
    B -- Có --> C[Tổng quan cá nhân]
    C --> D[Xem buổi hiện tại + lịch tuần]
    D --> E{Buổi OPEN và chưa điểm danh?}
    E -- Không --> F[Xem trạng thái / lịch sử]
    E -- Có --> G[Bắt đầu điểm danh]
    G --> H[Cấp quyền camera]
    H --> I[Làm theo hướng dẫn chất lượng]
    I --> J[Giữ yên cho 3 lần khớp]
    J --> K[Chớp mắt hoặc mỉm cười]
    K --> L{Hợp lệ?}
    L -- Không --> N[Yêu cầu điểm danh bằng tay]
    N --> O[Chụp ảnh hiện tại]
    O --> P[Chờ giảng viên đối chiếu]
    P --> Q{Giảng viên chấp nhận?}
    Q -- Có --> M
    Q -- Không --> C
    L -- Có --> M[Biên nhận thành công]
    M --> C
```

Người dùng không phải chọn lớp từ danh sách dài, tạo session, nhập mã hay đăng nhập lại bằng khuôn mặt. Nút chính luôn gắn với duy nhất buổi đang mở trong lịch cá nhân.

## Giảng viên

```mermaid
flowchart TD
    A[Đăng nhập email + mật khẩu] --> B[Xem lịch giảng dạy]
    B --> C{Có yêu cầu bằng tay?}
    C -- Có --> D[Xem ảnh dataset và ảnh hiện tại]
    D --> E{Cùng một người?}
    E -- Có --> F[Xác nhận có mặt]
    E -- Không --> G[Từ chối]
    C -- Không --> H[Chọn một buổi và xem roster]
    H --> I[Xem ảnh thẻ và chọn Present hoặc Absent]
    I --> F
```

Nút điểm danh trực tiếp của giảng viên không yêu cầu face match, liveness, yêu cầu từ sinh viên hay phiên `OPEN`. Server chỉ giữ kiểm tra phân quyền lớp và ràng buộc chống bản ghi trùng.
