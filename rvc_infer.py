import subprocess
from config import MODEL_PATH, INDEX_PATH, WAV_AUDIO, OUTPUT_AUDIO

def run_rvc():
    result = subprocess.run([
        "venv/Scripts/python",
        "rvc/infer-web.py",
        "--model_path", MODEL_PATH,
        "--index_path", INDEX_PATH,
        "--input_path", WAV_AUDIO,
        "--output_path", OUTPUT_AUDIO
    ])

    if result.returncode != 0:
        raise RuntimeError("RVC crashte")

    print("Stem conversie klaar")

