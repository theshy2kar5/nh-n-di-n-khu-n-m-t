# ============================================================
#  CẤU HÌNH HỆ THỐNG MỞ KHOÁ BẰNG KHUÔN MẶT
# ============================================================

# --- Chủ sở hữu (owner) ---
# Đây là tên user_name đã dùng khi thu thập dữ liệu.
# Chỉ khi nhận diện đúng người này, hệ thống mới mở khoá.
OWNER_NAME = "back"   # <--- ĐỔI thành tên của bạn

# --- Cấu hình gửi email thông báo ---
EMAIL_SENDER   = "chovyy2k@gmail.com"       # <--- Email của bạn (người gửi)
EMAIL_PASSWORD = "zdqc zofc rhqf acld"          # <--- Mật khẩu ứng dụng Gmail (App Password)
EMAIL_RECEIVER = "chovyy2k@gmail.com"       # <--- Email nhận thông báo (có thể giống người gửi)

# --- Ngưỡng tin cậy của LBPH (thấp = chắc hơn) ---
CONFIDENCE_THRESHOLD = 50   # Dưới 50 → nhận diện được; trên 50 → Unknown

# --- Thời gian chờ giữa các lần gửi email (giây) ---
EMAIL_COOLDOWN = 30   # Tránh gửi liên tục mỗi frame
