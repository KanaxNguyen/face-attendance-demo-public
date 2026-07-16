# System flow

## Kiến trúc demo

```mermaid
flowchart LR
    U[Trình duyệt sinh viên] -->|HTTPS / localhost| W[Flask web app]
    T[Trình duyệt giảng viên] -->|Chỉ đọc kết quả| W
    W --> A[Email + password session]
    W --> S[Schedule gate]
    S -->|Dữ liệu local| DB[(SQLite)]
    W --> R[Face verification service]
    R --> M[MTCNN + FaceNet]
    R --> L[Active liveness]
    M --> G[(Encrypted/private gallery artifact)]
    R -->|Chỉ metadata kết quả| DB
    U -->|Yêu cầu bằng tay| Q[(Ảnh hiện tại lưu tạm)]
    T -->|So sánh dataset / hiện tại| Q
    T -->|Chấp nhận hoặc từ chối| DB
    T -->|Xóa sau khi duyệt| Q
    F[FAP sync badge - UI demo] -. không kết nối thật .-> S
```

FAP/SSO không nằm trong dependency runtime. Lịch được seed từ ảnh người dùng cung cấp và badge “đã đồng bộ” chỉ dùng cho demo UX.

## Decision pipeline

```mermaid
flowchart TD
    A[POST khung hình + schedule entry] --> B{Session đăng nhập?}
    B -- Không --> X[Từ chối]
    B -- Có --> C{Sinh viên đăng ký môn và buổi OPEN?}
    C -- Không --> X
    C -- Có --> D{Chưa có attendance record?}
    D -- Không --> Y[Trả về ALREADY_ATTENDED]
    D -- Có --> E{Chính xác 1 khuôn mặt?}
    E -- Không --> R1[NO_FACE / MULTIPLE_FACES]
    E -- Có --> F{Chất lượng đạt?}
    F -- Không --> R2[LOW_QUALITY]
    F -- Có --> G[MTCNN alignment + FaceNet embedding]
    G --> H{Top-1 ≥ calibrated threshold và margin ≥ 0.05?}
    H -- Không --> R3[UNKNOWN]
    H -- Có --> I{Khớp tài khoản hiện tại?}
    I -- Không --> R4[SELF_MISMATCH]
    I -- Có --> J{Đủ 5 giây + 3 góc mặt?}
    J -- Chưa --> A
    J -- Đủ --> K[Đảo ngẫu nhiên thứ tự blink + smile]
    K --> L{Hoàn thành đủ 2 yêu cầu, 2 giây/yêu cầu?}
    L -- Không --> R5[LIVENESS_FAILED / retry]
    L -- Có --> M[Lưu 3 crop góc mặt + INSERT attendance record]
    M --> N[Success receipt]
```

## Dữ liệu được lưu

SQLite lưu email hash/password, hồ sơ, môn học, lịch, enrollment, metadata điểm danh, tên ba file ảnh góc mặt và trạng thái yêu cầu thủ công. Luồng tự động không lưu video hay embedding; khi thành công chỉ lưu ba aligned face chính diện/trái/phải để giảng viên phụ trách đối chiếu. Yêu cầu thủ công lưu tạm aligned face và xóa file ngay sau quyết định. Gallery `.pkl`, portrait tham chiếu và ảnh điểm danh là dữ liệu nhạy cảm phải được bảo vệ ngoài demo.
