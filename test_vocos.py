# import torch
import torchaudio
import soundfile as sf
from vocos import Vocos

def load_causal_model():
    config_path = "configs/vocos_causal.yaml"           # your config file
    checkpoint_path = "logs/vocos_checkpoint_last.ckpt" # CHANGE this to your ckpt path

    model = Vocos.from_hparams(config_path)
    raw = torch.load(checkpoint_path, map_location="cpu")

    # If PL checkpoint
    if "state_dict" in raw:
        model.load_state_dict(raw["state_dict"], strict=False)
    else:
        model.load_state_dict(raw, strict=False)

    model.eval()
    return model

def main():

    vocos = load_causal_model()

    wav_path = r"C:\Users\Shaik\OneDrive\Desktop\paper\vocos\.venv\data\LibriTTS\dev-clean\84\121123\84_121123_000007_000001.wav"

    wav, sr = torchaudio.load(wav_path)

    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr != 24000:
        wav = torchaudio.functional.resample(wav, sr, 24000)
        sr = 24000

    wav = wav / (wav.abs().max() + 1e-9)

    with torch.no_grad():
        wav_hat = vocos(wav)

    sf.write("input.wav", wav.squeeze().numpy(), sr)
    sf.write("output_vocos_causal.wav", wav_hat.squeeze().numpy(), sr)

    print("Saved input.wav and output_vocos_causal.wav")

if __name__ == "__main__":
    main()
