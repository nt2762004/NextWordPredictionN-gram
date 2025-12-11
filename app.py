import streamlit as st
import os
import re
import pickle
from collections import Counter

# --- Cấu hình trang ---
st.set_page_config(page_title="Dự đoán từ tiếp theo", page_icon="🔮")

st.title("🔮 Demo Dự đoán từ tiếp theo (N-gram)")
st.markdown("""
Ứng dụng này sử dụng mô hình ngôn ngữ N-gram (Unigram, Bigram, Trigram) để dự đoán từ tiếp theo.
Mô hình được load từ file `NgramCounts/ngram_model.pkl` (được tạo từ Notebook).
""")

# --- Các hàm xử lý ---

def preprocess_text(text):
    """Tiền xử lý văn bản: chuyển thường, xóa ký tự đặc biệt, số, khoảng trắng thừa."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource
def load_model(model_path):
    """Load mô hình đã được huấn luyện và lưu bằng pickle."""
    if not os.path.exists(model_path):
        return None, None, None, f"⚠️ Không tìm thấy file mô hình tại `{model_path}`.\nVui lòng chạy file Notebook `NextWordPrediction.ipynb` để tạo file model trước."
    
    try:
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        # Kiểm tra xem data có đúng định dạng không
        if not all(k in data for k in ["unigrams", "bigrams", "trigrams"]):
             return None, None, None, "⚠️ File model không đúng định dạng (thiếu keys)."
             
        return data["unigrams"], data["bigrams"], data["trigrams"], None
    except Exception as e:
        return None, None, None, f"⚠️ Lỗi khi đọc file model: {e}"

def predict_next_words(context, unigrams, bigrams, trigrams, top_k=3):
    """Dự đoán từ tiếp theo dựa trên context."""
    tokens = preprocess_text(context).split()
    if not tokens:
        return []
    
    candidates = {}
    
    # Ưu tiên 1: Dùng Trigram (cần 2 từ trước đó)
    if len(tokens) >= 2:
        context_tuple = tuple(tokens[-2:]) # Lấy 2 từ cuối
        # Tìm các trigram bắt đầu bằng 2 từ này: (w1, w2, w3) -> khớp (w1, w2)
        candidates = {gram: count for gram, count in trigrams.items() if gram[:2] == context_tuple}
        
        if candidates:
            total_count = sum(candidates.values())
            sorted_candidates = sorted(
                [(gram[2], count / total_count) for gram, count in candidates.items()],
                key=lambda x: x[1],
                reverse=True
            )
            return sorted_candidates[:top_k]

    # Ưu tiên 2: Dùng Bigram (cần 1 từ trước đó) - Fallback nếu không tìm thấy trigram hoặc câu ngắn
    if len(tokens) >= 1:
        context_tuple = tuple(tokens[-1:]) # Lấy 1 từ cuối
        # Tìm các bigram bắt đầu bằng từ này: (w1, w2) -> khớp (w1)
        candidates = {gram: count for gram, count in bigrams.items() if gram[:1] == context_tuple}
        
        if candidates:
            total_count = sum(candidates.values())
            sorted_candidates = sorted(
                [(gram[1], count / total_count) for gram, count in candidates.items()],
                key=lambda x: x[1],
                reverse=True
            )
            return sorted_candidates[:top_k]
            
    return []

# --- Giao diện chính ---

model_path = os.path.join("NgramCounts", "ngram_model.pkl")

# Load model
unigrams, bigrams, trigrams, error = load_model(model_path)

if error:
    st.error(error)
    st.info("👉 **Hướng dẫn:** Mở file `NextWordPrediction.ipynb` và chạy cell tạo N-grams để sinh ra file `ngram_model.pkl`.")
    st.stop()

# Hiển thị thông tin model
with st.expander("Thông tin mô hình"):
    st.write(f"- Số lượng Unigrams: {len(unigrams):,}")
    st.write(f"- Số lượng Bigrams: {len(bigrams):,}")
    st.write(f"- Số lượng Trigrams: {len(trigrams):,}")

# Khu vực nhập liệu
st.subheader("Nhập văn bản")
col1, col2 = st.columns([3, 1])
with col1:
    user_input = st.text_input("Nhập câu của bạn:", placeholder="Ví dụ: Khoa học", key="input_text")
with col2:
    top_k = st.number_input("Số từ gợi ý:", min_value=1, max_value=20, value=5)

# Xử lý dự đoán
if user_input:
    predictions = predict_next_words(user_input, unigrams, bigrams, trigrams, top_k)
    
    st.subheader("Kết quả dự đoán:")
    if predictions:
        for word, prob in predictions:
            st.success(f"**{word}** (Độ tin cậy: {prob:.2%})")
    else:
        st.warning("Không tìm thấy từ tiếp theo phù hợp trong dữ liệu huấn luyện.")
else:
    st.info("Hãy nhập một vài từ để bắt đầu dự đoán.")
