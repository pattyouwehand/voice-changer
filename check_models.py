import torch
import os

BASE_DIR = os.path.abspath(os.curdir)
MODEL_DIR = os.path.join(BASE_DIR, "models")
HUBERT_PATH = os.path.join(BASE_DIR, "rvc", "assets", "hubert", "hubert_base.pt")
RMVPE_PATH = os.path.join(BASE_DIR, "rvc", "assets", "rmvpe", "rmvpe.pt")

def check_model(path):
    print(f"Checking {path}...")
    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        return
    try:
        torch.load(path, map_location="cpu", weights_only=False)
        print(f"✅ Loaded successfully: {path}")
    except Exception as e:
        print(f"❌ Failed to load {path}: {e}")

if __name__ == "__main__":
    check_model(HUBERT_PATH)
    check_model(RMVPE_PATH)
    check_model(os.path.join(MODEL_DIR, "test.pth"))
