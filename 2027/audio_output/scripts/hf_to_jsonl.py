## Download a config of the IWSLT 2027 audio-output train/dev data from HF
## and write it as wav files + a JSONL that the baselines can read.

import argparse
import datasets
import json
import os

args = argparse.ArgumentParser()
args.add_argument('-c', '--config', type=str, required=True)  # e.g. topi
args.add_argument('-s', '--split', type=str, required=True)   # e.g. dev
args.add_argument('-o', '--output', type=str, required=True)  # output folder
parsed = args.parse_args()

ds = datasets.load_dataset('IWSLT/iwslt2027-metrics-audio-output-train-dev', parsed.config, split=parsed.split)
ds = ds.cast_column('src_audio', datasets.Audio(decode=False))
ds = ds.cast_column('tgt_audio', datasets.Audio(decode=False))

out_dir = os.path.join(parsed.output, parsed.config)
audio_dir = os.path.join(out_dir, 'audio')
os.makedirs(audio_dir, exist_ok=True)

def save(audio):
    path = os.path.join(audio_dir, os.path.basename(audio['path']))
    with open(path, 'wb') as f:
        f.write(audio['bytes'])
    return os.path.abspath(path)

with open(os.path.join(out_dir, parsed.split + '.jsonl'), 'w') as f:
    for row in ds:
        row['src_audio_path'] = save(row.pop('src_audio'))
        row['tgt_audio_path'] = save(row.pop('tgt_audio'))
        f.write(json.dumps(row) + '\n')
