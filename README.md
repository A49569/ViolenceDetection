# Nhận Diện Bạo Lực Học Đường Trong Video Giám Sát (AnomalyCLIP V7)

Gói triển khai độc lập (CLI & Website Demo) cho mô hình nhận diện hành vi bạo lực học đường và xô xát tay không sử dụng **CLIP ViT-B/16** kết hợp **AnomalyCLIP**.

## 1. Cấu trúc thư mục

```text
violence_detector_bundle/
├── app.py                  # Backend FastAPI xử lý video nền + cập nhật tiến trình %
├── 1.py                    # Script chạy suy luận nhanh bằng dòng lệnh (CLI)
├── static/
│   └── index.html          # Giao diện Website Demo
├── src/                    # Mã nguồn AnomalyCLIP (commit 4ab074c7)
├── weights/
│   ├── anomalyclip_labels.csv
│   └── fold0.pt ... fold4.pt   # Tải riêng từ GitHub Releases / Google Drive
├── model_config.json       # Cấu hình suy luận (threshold, crop_box, tta_offsets...)
├── labels.csv              # Metadata 600 video của bộ dữ liệu dataset_500
├── requirements.txt        # Danh sách thư viện Python
└── run_web.bat             # Khởi chạy nhanh Website Demo trên Windows
```

## 2. Cài đặt

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Tải trọng số mô hình (`weights/`) và dữ liệu

Do trọng số và bộ dữ liệu video vượt giới hạn đẩy trực tiếp lên GitHub:

- **Trọng số mô hình (`fold0.pt` – `fold4.pt`, ~77.89 MB/tệp, tổng ~389.46 MB):** Tải từ mục **GitHub Releases** (hoặc Google Drive) và đặt vào thư mục `weights/`.
- **Bộ dữ liệu `dataset_500` (600 video: 300 Fight / 300 Non-Fight, ~6.1 GB):** Metadata đã có sẵn trong `labels.csv`; video gốc lưu tại Google Drive / Kaggle Datasets / Hugging Face Datasets *(điền link tại đây)*.

## 4. Chạy Website Demo

1. Nhấp đúp `run_web.bat` (hoặc chạy lệnh):
   ```bash
   venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
2. Mở trình duyệt tại `http://127.0.0.1:8000`.
3. Nhấn **Chọn video** → **Bắt đầu phân tích**. Hệ thống tự động cắt viền logo/phụ đề (`crop_box`), áp dụng ngưỡng mô hình (`threshold` trong `model_config.json`), hiển thị thanh tiến trình `0% – 100%`, xuất video H.264 gắn cảnh báo, biểu đồ xác suất và bảng mốc thời gian sự kiện.

## 5. Chạy bản dòng lệnh (CLI)

Đổi biến `video_path` trong `1.py` thành đường dẫn video cần kiểm tra rồi chạy:

```bash
venv\Scripts\python.exe 1.py
```

Kết quả sẽ được xuất thành tệp `*_demo.mp4`.
