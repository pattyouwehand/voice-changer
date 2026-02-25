import sounddevice as sd
from scipy.io.wavfile import write

def record_audio(path="audio/input.wav", seconds=5):
    fs = 44100
    print("🎤 Opname gestart...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()
    write(path, fs, audio)
    print("✅ Opname opgeslagen:", path)

if __name__ == "__main__":
    record_audio()
