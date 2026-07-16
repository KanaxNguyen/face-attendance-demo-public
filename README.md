# FPTU Face Attendance

Project demo sinh viên tự điểm danh bằng khuôn mặt theo đúng thời khóa biểu. Ứng dụng được viết bằng Flask, SQLite, MTCNN, FaceNet và OpenCV.

> Đây là demo học thuật chạy cục bộ, không phải hệ thống sinh trắc học sản xuất. Bản public này không chứa embedding, nhãn danh tính, ảnh khuôn mặt, video, database điểm danh hoặc secret. Chỉ sử dụng dữ liệu sinh trắc học do bạn có quyền hợp pháp để xử lý.

## Trải nghiệm đã hoàn thiện

- Chỉ đăng nhập bằng email và mật khẩu được cấp; không đăng nhập bằng khuôn mặt.
- Hai vai trò rõ ràng: sinh viên tự điểm danh, giảng viên chỉ theo dõi kết quả.
- Thời khóa biểu demo khớp ảnh FAP tuần `13/07–19/07/2026`.
- Chỉ hai môn trong lịch được phép điểm danh: `DPL302m` và `DSR301m`.
- Nút đồng bộ FAP là trạng thái UX demo; không gọi API hay sử dụng tài khoản FAP thật.
- Giao diện responsive, hỗ trợ sáng/tối, tương phản cao và thao tác bàn phím.
- Màn hình điểm danh hiển thị xác nhận khuôn viên `FPT University Hà Nội` và Wi-Fi `ĐH_FPT 2` dưới dạng UX mô phỏng; ứng dụng chưa đọc GPS/SSID thật và hai trạng thái này không tham gia quyết định phía server.
- Trong `DEMO_MODE`, nút Reset cạnh công tắc sáng/tối xuất hiện ở cả hai portal và xóa toàn bộ kết quả/yêu cầu điểm danh trên phía sinh viên lẫn giảng viên, nhưng giữ nguyên tài khoản, dataset và thời khóa biểu. Tại màn hình camera, phím `Q` chạy hoạt ảnh xác thực đầy đủ rồi ghi bản ghi `DEMO_BYPASS`; nó không chạy nhận diện hay liveness thật và luôn được gắn nhãn rõ ở phía giảng viên.
- Nhận diện tự động không lưu luồng video; embedding không được trả về giao diện.
- Danh tính phải khớp ổn định tối thiểu 5 giây và thu đủ ba góc `chính diện`/`quay trái`/`quay phải`, sau đó bắt buộc hoàn thành cả chớp mắt và mỉm cười theo thứ tự ngẫu nhiên; mỗi yêu cầu có giai đoạn xác nhận 2 giây.
- Sau khi điểm danh tự động thành công, ba ảnh góc mặt đã căn chỉnh được lưu trong vùng dữ liệu cục bộ có phân quyền để giảng viên đối chiếu cạnh ảnh dataset ngay trên danh sách lớp; video và embedding không được lưu.
- Sinh viên có thể gửi yêu cầu điểm danh bằng tay kèm ảnh hiện tại. Giảng viên xem song song ảnh dataset và ảnh yêu cầu; ảnh tạm tự xóa sau khi duyệt.
- Danh sách lớp hiển thị ảnh thẻ tham chiếu và hai nút `Present`/`Absent` trên mỗi sinh viên. Giảng viên có thể đổi trạng thái mà không cần face match, liveness, yêu cầu trước hay phiên `OPEN`.

## Tài khoản demo

| Vai trò | Email | Mật khẩu |
|---|---|---|
| Sinh viên | `student1@fpt.edu.vn` | `FPTU@2026` |
| Giảng viên | `lecturer@fpt.edu.vn` | `Lecturer@2026` |

Các khuôn mặt còn lại trong gallery cục bộ được gán lần lượt cho `student2@fpt.edu.vn`, `student3@fpt.edu.vn`…, cùng mật khẩu `FPTU@2026`.

## Thời khóa biểu demo

| Ngày | Slot | Môn | Phòng | Thời gian | Trạng thái |
|---|---:|---|---|---|---|
| 13/07/2026 | 1 | DPL302m | BE-311 | 07:30–09:50 | Đã chốt |
| 15/07/2026 | 1 | DPL302m | BE-314 | 07:30–09:50 | Đã chốt |
| 15/07/2026 | 2 | DSR301m | BE-314 | 10:00–12:20 | Đã chốt |
| 16/07/2026 | 2 | DPL302m | BE-315 | 10:00–12:20 | Đang mở để demo |
| 17/07/2026 | 1 | DSR301m | BE-314 | 07:30–09:50 | Sắp tới |
| 17/07/2026 | 2 | DPL302m | BE-314 | 10:00–12:20 | Sắp tới |

## Luồng chống gian lận được giữ lại

```text
Khung hình camera
  → Chính xác một khuôn mặt
  → Kiểm tra confidence, kích thước, ánh sáng và độ nhòe
  → Căn chỉnh theo mắt và tạo FaceNet embedding 512 chiều
  → Top-1 ≥ ngưỡng đã hiệu chỉnh (artifact hiện tại: 0.64)
  → Khoảng cách Top-1/Top-2 ≥ 0.05
  → Khớp ổn định tối thiểu 5 giây và thu đủ ảnh chính diện, quay trái, quay phải
  → Khuôn mặt phải thuộc chính tài khoản đang đăng nhập
  → Tài khoản phải đăng ký môn và phiên phải đang mở
  → Hai thử thách bắt buộc theo thứ tự ngẫu nhiên: chớp mắt và mỉm cười
  → Xác nhận từng yêu cầu trong 2 giây và phải có chuyển động theo thời gian
  → Lưu ba crop góc mặt để giảng viên phụ trách đối chiếu cạnh ảnh dataset
  → UNIQUE(schedule_entry_id, student_id) chặn điểm danh trùng
```

Active liveness bằng Haar cascade chỉ là hàng rào demo chống ảnh tĩnh. Nó có thử thách ngẫu nhiên, yêu cầu chuyển trạng thái biểu cảm và chuyển động theo thời gian, nhưng không đủ để chống video replay, deepfake hoặc presentation attack tinh vi. GPS và tên Wi-Fi đang hiển thị chỉ là UX mô phỏng, không làm tăng mức bảo mật thực tế.

Phím `Q` là đường tắt trình diễn có chủ đích, không phải cơ chế dự phòng bảo mật. Khi `DEMO_MODE=0`, server từ chối cả Reset và bypass dù giao diện hoặc request được gọi thủ công.

## Dataset và model cục bộ

- `models/student_database.pkl`: gallery embedding 512 chiều do người dùng tự cung cấp; file bị Git ignore.
- `models/optimal_threshold.pkl`: ngưỡng được hiệu chỉnh cục bộ; file bị Git ignore.
- `models/reference_faces/`: crop tham chiếu do người dùng tự tạo; toàn bộ thư mục bị Git ignore.
- `face_recognition.py`: MTCNN, alignment, FaceNet, quality gate và open-set matching.
- `liveness.py`: cử chỉ sống và kiểm tra chuyển động theo thời gian.
- `scripts/enroll_from_video.py`: pipeline enrollment video có xoay theo metadata, lọc pose/chất lượng, loại embedding ngoại lệ, kiểm tra trùng danh tính và ghi gallery nguyên tử.

## Chạy project

Python 3.10–3.12 được khuyến nghị.

```powershell
cd face-attendance-demo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:FLASK_SECRET_KEY = "replace-with-a-long-random-local-secret"
python app.py
```

Trước khi chạy, hãy đặt artifact do chính bạn tạo vào `models/student_database.pkl`, `models/optimal_threshold.pkl` và các ảnh tham chiếu tương ứng trong `models/reference_faces/`. Xem [models/README.md](models/README.md) để biết định dạng yêu cầu.

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000). Lần khởi động đầu có thể chậm do FaceNet nạp model. Camera trình duyệt được phép trên localhost.

Database demo ở `data/attendance.db` được tạo tự động và không commit. Khi schema cũ được phát hiện, demo tự tạo lại dữ liệu theo flow mới; model và gallery không bị thay đổi.

## Tài liệu luồng

- [System flow](docs/system-flow.md)
- [User flow](docs/user-flow.md)
- [Phạm vi và kiểm thử](docs/verification.md)
