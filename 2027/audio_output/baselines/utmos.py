## UTMOS baseline for IWSLT shared task on evaluating S2S translation.
## via the tarepan SpeechMOS implementation (v1.2.0)

from utils import Data

def run(data: Data) -> list[float]:
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictor = torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)
    predictor = predictor.to(device)
    predictor.eval()
    
    import torchaudio
    import soundfile as sf
    scores = []
    for line in data:
        wav, sr = sf.read(line['tgt_audio_path'], dtype='float32', always_2d=True)
        wav = torch.from_numpy(wav.T)
        wav = wav.mean(dim=0, keepdim=True)  ## stereo -> mono
        wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.to(device)
        with torch.no_grad():
            score = predictor(wav, 16000)
        scores.append(float(score))
    return scores
    
