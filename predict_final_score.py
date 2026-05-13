import pandas as pd
import torch


path = "/kaggle/input/datasets/thienbao1604/train2/TRAIN2.xlsx"
df = pd.read_excel(path)

# Kiểm tra tên cột
print(df.head())
print(df.columns)

# Lấy điểm giữa kỳ và điểm cuối kỳ
X = torch.tensor(df["midterm"].values, dtype=torch.float32).reshape(-1, 1)
Y = torch.tensor(df["final"].values, dtype=torch.float32).reshape(-1, 1)

# =========================
# Khởi tạo tham số mô hình
# =========================

W = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
b = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)

learning_rate = 0.01
epochs = 10000

# =========================
# Huấn luyện mô hình
# =========================

for epoch in range(epochs):
    # ----- Forward Pass -----
    Y_pred = torch.matmul(X, W) + b

    # ----- Loss Function -----
    loss = torch.mean((Y_pred - Y) ** 2)

    # ----- Backward Pass -----
    loss.backward()

    # ----- Gradient Descent -----
    with torch.no_grad():
        W -= learning_rate * W.grad
        b -= learning_rate * b.grad

    # Reset gradient
    W.grad.zero_()
    b.grad.zero_()

    # In loss sau mỗi 1000 epoch
    if (epoch + 1) % 1000 == 0:
        print(f"Epoch {epoch+1:5d} | Loss = {loss.item():.6f}")

# =========================
# Kết quả mô hình
# =========================

print("\n=== KET QUA HUAN LUYEN ===")
print(f"W = {W.item():.6f}")
print(f"b = {b.item():.6f}")
print(f"Mo hinh du doan:")
print(f"final = {W.item():.6f} * midterm + {b.item():.6f}")

# =========================
# 5. Dự đoán điểm cuối kỳ
# =========================

while True:
    user_input = input("\nNhap diem giua ky, hoac 'q' de thoat: ")

    if user_input.lower() == "q":
        print("Da thoat chuong trinh.")
        break

    try:
        midterm_score = float(user_input)
    except ValueError:
        print("Vui long nhap mot so hop le.")
        continue

    if midterm_score < 0 or midterm_score > 10:
        print("Diem giua ky nen nam trong khoang 0 den 10.")
        continue

    x_new = torch.tensor([[midterm_score]], dtype=torch.float32)

    with torch.no_grad():
        final_pred = torch.matmul(x_new, W) + b

    final_pred = final_pred.item()

    # Giới hạn điểm dự đoán trong khoảng 0-10
    final_pred = max(0, min(10, final_pred))

    print(f"Du doan diem cuoi ky: {final_pred:.2f}")