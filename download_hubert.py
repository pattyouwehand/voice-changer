import os
import requests

RVC_DOWNLOAD_LINK = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/"
BASE_DIR = os.path.abspath(os.curdir)
HUBERT_DIR = os.path.join(BASE_DIR, "rvc", "assets", "hubert")
RMVPE_DIR = os.path.join(BASE_DIR, "rvc", "assets", "rmvpe")

def dl_model(link, model_name, dir_name):
    print(f"Downloading {model_name} to {dir_name}...")
    os.makedirs(dir_name, exist_ok=True)
    url = f"{link}{model_name}"
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        downloaded = 0
        with open(os.path.join(dir_name, model_name), "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0 and downloaded % (1024*1024) == 0:
                    print(f"Downloaded {downloaded/1024/1024:.1f} MB...", end='\r')
    print("\nDownload complete!")

if __name__ == "__main__":
    dl_model(RVC_DOWNLOAD_LINK, "hubert_base.pt", HUBERT_DIR)
    dl_model(RVC_DOWNLOAD_LINK, "rmvpe.pt", RMVPE_DIR)
