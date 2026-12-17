## Pragmatic similarity baseline for IWSLT audio-output track.
## Spanish->English only (trained on DRAL); see README.
## Score = cosine(MLP(source features), selected target features).

from utils import Data

WEIGHTS_REPO = 'IWSLT/iwslt2027-metrics-pragmatic-es-en'
WEIGHTS_FILE = 'pragmatic_es_en.pt'

def run(data: Data) -> list[float]:
    import torch
    import pragmatic_features as pf
    from huggingface_hub import hf_hub_download
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    hubert = pf.load_model(device)
    mlp = pf.build_mlp()
    weights = hf_hub_download(repo_id=WEIGHTS_REPO, filename=WEIGHTS_FILE)
    mlp.load_state_dict(torch.load(weights, map_location='cpu'))
    mlp = mlp.to(device)
    mlp.eval()

    src_cache = {}  ## only compute features once per audio sample
    scores = []
    for line in data:
        src_path = line['src_audio_path']
        if src_path not in src_cache:
            src_cache[src_path] = pf.extract(hubert, src_path, device)
        tgt = pf.select_english(pf.extract(hubert, line['tgt_audio_path'], device))
        with torch.no_grad():
            pred = mlp(src_cache[src_path].to(device)).cpu()
        score = torch.nn.functional.cosine_similarity(pred, tgt, dim=0)
        scores.append(float(score))
    return scores
