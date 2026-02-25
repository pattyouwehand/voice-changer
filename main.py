import torch
from utils import setup_pytorch_compatibility

# Configure PyTorch for RVC
setup_pytorch_compatibility()

import os
import glob
import subprocess
import sys
import soundfile as sf
from play import play_audio

# --- basis paden ---
BASE_DIR = os.path.abspath(os.getcwd())
RVC_DIR = os.path.join(BASE_DIR, "rvc")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# --- voeg rvc toe aan python path ---
sys.path.append(RVC_DIR)

# --- Change working directory to RVC (fix for config paths) ---
print(f"📂 Changing working directory to: {RVC_DIR}")
os.chdir(RVC_DIR)

# --- BELANGRIJK: environment voor RVC ---
os.environ["weight_root"] = MODEL_DIR
os.environ["index_root"] = MODEL_DIR
os.environ["outside_index_root"] = MODEL_DIR
os.environ["rmvpe_root"] = os.path.join(RVC_DIR, "assets", "rmvpe")

# RVC imports
from infer.modules.vc.modules import VC
from configs.config import Config

MODEL_PATH = os.path.join(MODEL_DIR, "test.pth")
INDEX_PATH = os.path.join(MODEL_DIR, "model.index")

print("MODEL:", MODEL_PATH)
print("MODEL BESTAAT:", os.path.exists(MODEL_PATH))

# --- map audio maken ---
os.makedirs(AUDIO_DIR, exist_ok=True)

# --- Zoek audio ---
audio_files = glob.glob(os.path.join(AUDIO_DIR, "*"))
if not audio_files:
    raise FileNotFoundError(f"Geen audio bestand gevonden in {AUDIO_DIR}")

input_file = audio_files[0]
print(f"Gevonden audio: {input_file}")

# --- WAV conversie ---
INPUT_WAV = os.path.join(AUDIO_DIR, "input.wav")

if not input_file.lower().endswith(".wav"):
    print("🔄 Converteer naar WAV...")
    subprocess.run([
        "ffmpeg", "-y", "-i", input_file, INPUT_WAV
    ], check=True)
else:
    INPUT_WAV = input_file

# --- output auto nummering ---
base_output = os.path.join(AUDIO_DIR, "output")
ext = ".wav"
i = 0
while True:
    OUTPUT_WAV = f"{base_output}{'' if i==0 else f'({i})'}{ext}"
    if not os.path.exists(OUTPUT_WAV):
        break
    i += 1

print("RVC config laden...")
config = Config()
vc = VC(config)

def convert_voice(input_audio, output_audio, model_path, index_path):
    input_audio = os.path.abspath(input_audio)
    output_audio = os.path.abspath(output_audio)
    model_path = os.path.abspath(model_path)
    index_path = os.path.abspath(index_path)

    print("RVC laden...")
    sid = 0
    vc.get_vc(os.path.basename(model_path))

    print("Audio converteren...")
    info, (tgt_sr, audio_opt) = vc.vc_single(
        sid=sid,
        input_audio_path=input_audio,
        f0_up_key=0,
        f0_file=None,
        f0_method="rmvpe",
        file_index=index_path,
        file_index2="",
        index_rate=0.75,
        filter_radius=3,
        resample_sr=0,
        rms_mix_rate=0.25,
        protect=0.33
    )
    print(f"DEBUG: info: {info}")

    if audio_opt is None:
        print("❌ Fout bij conversie (audio_opt is None)")
        sys.exit(1)

    print(f"DEBUG: audio_opt shape: {audio_opt.shape}")
    sf.write(output_audio, audio_opt, tgt_sr)
    print("Conversie klaar:", output_audio)

# --- run ---
convert_voice(INPUT_WAV, OUTPUT_WAV, MODEL_PATH, INDEX_PATH)

play_audio(OUTPUT_WAV)

print("Alles klaar!")
