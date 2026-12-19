# Baselines for the audio-output track

## 1. Install dependencies

`pip3 install -r requirements`

Note: this will install the most recent torch.  If `torch.cuda.is_available()` is `False` on a machine with GPUs, you may have a mismatched torch version.  Check "CUDA Version" using `nvidia-smi` and e.g. for CUDA 12.6, reinstall with `--index-url https://download.pytorch.org/whl/cu126`

## 2. How to run baselines

`python3 baselines -m <method> -i <input>.jsonl -o <output>`

This outputs one score per line, which is the submission format.  Audio paths in the JSONL are relative ones and resolve from the directory you run in.

## 3. Available baselines

### UTMOS

A predictor for general speech synthesis quality.  The input is one audio sample, and the output is a score from 1-5.  The source audio is not used and the translation quality is not evaluated.  Specifically this is the UTMOS22 strong learner loaded through [tarepan's SpeechMOS](https://github.com/tarepan/SpeechMOS).

UTMOS was trained on BVCC, which is one of the training datasets for this task as well.  BVCC is English synthesized and natural speech only, so it may not generalize well to other languages.  BVCC audio was also downsampled to 16kHz and volume-normalized to −26 dBov using sv56.  The UTMOS code downsamples automatically, but unnormalized audio may be "out of domain" for UTMOS.  The BVCC data downloader script in the HuggingFace repository downloads and runs scripts which do sv56 normalization so see that for an example.

Citation: Saeki et al., "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022", [Interspeech 2022](https://www.isca-archive.org/interspeech_2022/saeki22c_interspeech.html)

### Pragmatic

Estimates **pragmatic fidelity** (tone, feeling, intent) of a translation, based on the TOPI Challenge's feature-mapping baseline and [code](https://github.com/mdekorte/Pragmatic_Similarity_Computation) by Marcel de Korte.  HuBERT-Large layer 24 features are averaged over frames, and an MLP maps the source features (Spanish) to predicted English features, of a set of 103 most salient features selected by a greedy algorithm.  The score is the cosine between the prediction and the actual target's features.

Note that this metric is **reference-free**, whereas the TOPI Challenge used a **reference-based** metric comparing the output to a human re-enactment of the translated speech with the correct pragmatic expression.

Note also that this metric is **Spanish->English only,** because the MLP is trained on DRAL (paired data of Spanish and English human speech).  It is therefore not applicable to this task's German and Chinese output, but is mainly provided as a starting point for participants to try adapting to other languages.

One more point to note is that on the DRAL test, matched pairs have an average score of 0.81, and *mismatched* pairs have an average score of 0.75, which is a kind of random-chance lower bound for this metric.

The weights of the pretrained MLP are provided [here](https://huggingface.co/IWSLT/iwslt2027-metrics-pragmatic-es-en), and the baseline code fetches them automatically.  `train_pragmatic.py` re-runs the training on DRAL, which you would need to download first:

```
wget https://www.cs.utep.edu/nigel/dral/DRAL-16kHz.tgz
tar -xzf DRAL-16kHz.tgz DRAL16kHz/fragments-short
python3 baselines/train_pragmatic.py --dral <path>/DRAL16kHz/fragments-short -o <path>/pragmatic_es_en.pt
```

Use the following commands to get the TOPI evaluation data and run the baseline:

```
python3 scripts/hf_to_jsonl.py -c topi -s dev -o <somewhere>/hf_data
python3 baselines -m pragmatic -i <somewhere>/hf_data/topi/dev.jsonl -o <somewhere>/out/pragmatic_topi_hf.txt
```

Citations:

Ward, Segura, Ceballos & Marco, "Towards a general-purpose model of perceived pragmatic similarity", [Interspeech 2024](https://www.isca-archive.org/interspeech_2024/ward24_interspeech.html)

Ward et al., "The Interspeech 2026 Challenge on Transfer of Pragmatic Intent in Speech-to-Speech Translation", [Interspeech 2026](https://www.isca-archive.org/interspeech_2026/ward26_interspeech.html)

Ward, Avila, Rivas & Marco, Dialogs Re-enacted Across Languages, [LDC2024S08](https://catalog.ldc.upenn.edu/LDC2024S08), 2024.
