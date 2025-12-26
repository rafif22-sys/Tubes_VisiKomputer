from ultralytics import YOLO

# Load model awal
model = YOLO("yolov8n.pt")

# Mulai training
model.train(
    data="data.yaml",   # dataset kamu
    epochs=100,          # jumlah epoch
    imgsz=640,          # sesuai preprocessing kamu
    batch=16,           # bisa kecilkan ke 8 jika RAM/VRAM kecil
    device="cpu"        # ganti ke 0 kalau nanti pakai GPU Nvidia
)
