## Pragmatic similarity features for IWSLT audio-output baselines.
## Settings follow Marcel de Korte's Pragmatic_Similarity_Computation
## (github.com/mdekorte/Pragmatic_Similarity_Computation), based on code by Andy Segura.

import torch
import torchaudio
import soundfile as sf

def load_model(device):
    bundle = torchaudio.pipelines.HUBERT_LARGE
    model = bundle.get_model().to(device)
    model.eval()
    return model

PAD_SECONDS = 1.5  # silence added to both ends, as in the original
PAD_FRAMES = 75    # = 1.5 s / 20 ms per HuBERT frame

def extract(model, path, device):
    wav, sr = sf.read(path, dtype='float32', always_2d=True)
    wav = torch.from_numpy(wav.T)
    wav = wav.mean(dim=0, keepdim=True)  ## stereo -> mono
    wav = torchaudio.functional.resample(wav, sr, 16000)
    pad = torch.zeros(1, int(PAD_SECONDS * 16000))
    wav = torch.cat([pad, wav, pad], dim=1).to(device)
    with torch.inference_mode():
        layers, _ = model.extract_features(wav)
    layer = layers[23][:, PAD_FRAMES:-PAD_FRAMES, :]
    return layer.mean(dim=1).squeeze(0).cpu()

## The 103 English feature indices from the original feature_selection.py (english_winners),
## found by the original authors with a greedy search for pragmatically useful features.
ENGLISH_WINNERS = [0, 2, 41, 54, 63, 67, 102, 155, 159, 172, 173, 193, 197, 248,
                   261, 280, 286, 350, 358, 431, 459, 482, 488, 528, 603, 616,
                   618, 707, 708, 715, 717, 731, 792, 799, 804, 809, 824, 828,
                   870, 878, 880, 900, 903, 959, 45, 113, 120, 121, 204, 206,
                   246, 269, 411, 453, 510, 559, 602, 656, 666, 929, 972, 973,
                   1013, 1016, 13, 17, 105, 134, 136, 185, 188, 474, 578, 622,
                   651, 882, 925, 162, 410, 577, 628, 750, 758, 866, 869,
                   952, 963, 965, 50, 168, 436, 470, 513, 527, 557, 660,
                   732, 514, 661, 694, 698, 935, 937]

def select_english(features):
    return features[ENGLISH_WINNERS]

def build_mlp():
    return torch.nn.Sequential(
        torch.nn.Linear(1024, 500), torch.nn.ReLU(),
        torch.nn.Linear(500, 250), torch.nn.ReLU(),
        torch.nn.Linear(250, 125), torch.nn.ReLU(),
        torch.nn.Linear(125, len(ENGLISH_WINNERS)),
    )
