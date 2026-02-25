import sounddevice as sd
from scipy.io.wavfile import read

def play_audio(path="audio/output.wav"):
    fs, data = read(path)
    print("🔊 Afspelen...")
    sd.play(data, fs)
    sd.wait()
    print("✅ Klaar met afspelen")

if __name__ == "__main__":
    play_audio()
