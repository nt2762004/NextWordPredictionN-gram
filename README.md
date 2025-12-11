# Mô hình Ngôn ngữ N-gram & Dự đoán Từ

Dự án này xây dựng một mô hình ngôn ngữ thống kê dựa trên N-gram (Unigram, Bigram, Trigram) để thực hiện tác vụ dự đoán từ tiếp theo cho tiếng Việt. Dự án bao gồm quy trình từ thu thập, tiền xử lý dữ liệu, xây dựng mô hình đến triển khai ứng dụng demo với Streamlit.

Dữ liệu được sử dụng là tập hợp các bài viết tiếng Việt được phân loại theo nhiều chủ đề khác nhau (Âm nhạc, Ẩm thực, Bất động sản, v.v.).

## Cấu trúc Thư mục

```
├── NextWordPrediction.ipynb      # Notebook chính: xử lý dữ liệu, huấn luyện và đánh giá mô hình
├── app.py                        # Ứng dụng Streamlit để demo dự đoán từ
├── README.md                     # File mô tả dự án
├── TrainData/                    # Thư mục chứa dữ liệu huấn luyện (các file .txt phân loại theo chủ đề)
└── NgramCounts/                  # Thư mục chứa kết quả đầu ra
    ├── unigrams.txt              # Thống kê tần suất từ đơn
    ├── bigrams.txt               # Thống kê tần suất cặp từ
    ├── trigrams.txt              # Thống kê tần suất bộ 3 từ
    └── ngram_model.pkl           # File mô hình đã huấn luyện (được lưu khi chạy xong file ipynb để dùng cho app)
```

### 1. `NextWordPrediction.ipynb` (Huấn luyện Mô hình N-gram)
Notebook này thực hiện toàn bộ quy trình xây dựng mô hình ngôn ngữ.

*   **Mục tiêu:** Xây dựng mô hình N-gram có khả năng tính xác suất của câu và dự đoán từ tiếp theo.
*   **Các bước chính:**
    *   **Thu thập dữ liệu:** Đọc các file văn bản từ thư mục `TrainData`, xử lý encoding UTF-16 và gộp nội dung theo từng thể loại.
    *   **Tiền xử lý (Preprocessing):**
        *   Chuyển văn bản về chữ thường.
        *   Loại bỏ ký tự đặc biệt, số và dấu câu.
        *   Chuẩn hóa khoảng trắng.
    *   **Đếm N-gram:**
        *   Tạo và đếm tần suất xuất hiện của Unigrams, Bigrams, và Trigrams.
        *   Lưu kết quả thống kê ra các file `.txt`.
        *   **Lưu mô hình:** Xuất các bộ đếm ra file `ngram_model.pkl` để tái sử dụng.
    *   **Tính toán xác suất:**
        *   Cài đặt hàm tính xác suất có sử dụng kỹ thuật **Laplace Smoothing** để xử lý các từ chưa gặp (OOV).
        *   Tính xác suất của một câu hoàn chỉnh.
    *   **Đánh giá (Evaluation):**
        *   Tính độ hoang mang (**Perplexity**) để đánh giá chất lượng mô hình trên các câu thử nghiệm.
    *   **Dự đoán (Prediction):**
        *   Cài đặt hàm dự đoán từ tiếp theo dựa trên ngữ cảnh (1 hoặc 2 từ trước đó).

### 2. `app.py` (Ứng dụng Demo Streamlit)
File này chứa mã nguồn cho giao diện web đơn giản để người dùng tương tác với mô hình.

*   **Mục tiêu:** Cung cấp giao diện trực quan để thử nghiệm tính năng dự đoán từ.
*   **Chức năng:**
    *   **Load Model:** Tự động tải mô hình `ngram_model.pkl` đã được tạo từ notebook (không cần huấn luyện lại).
    *   **Giao diện:** Cho phép người dùng nhập một chuỗi văn bản và chọn số lượng từ gợi ý (Top K).
    *   **Dự đoán:** Hiển thị các từ tiếp theo có khả năng xuất hiện cao nhất cùng với độ tin cậy (xác suất).

## Yêu cầu cài đặt và chạy giao diện

```bash
pip install streamlit
```

Để chạy app.py.
```bash
streamlit run app.py
```