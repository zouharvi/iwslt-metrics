# Baselines for the audio-output track

## 1. Install dependencies

`pip3 install -r requirements`

Note: this will install the most recent torch.  If `torch.cuda.is_available()` is `False` on a machine with GPUs, you may have a mismatched torch version.  Check "CUDA Version" using `nvidia-smi` and e.g. for CUDA 12.6, reinstall with `--index-url https://download.pytorch.org/whl/cu126`

## 2. How to run baselines

`python3 baselines -m <method> -i <input>.jsonl -o <output>`

This outputs one score per line, which is the submission format.  Audio paths in the JSONL are relative ones and resolve from the directory you run in.

## 3. Available baselines

### UTMOS

A predictor for general speech synthesis quality.  The input is one audio sample.  The source audio is not used and the translation quality is not evaluated.  Outputs a score from 1-5.  Specifically this is the UTMOS22 strong learner loaded through [tarepan's SpeechMOS](https://github.com/tarepan/SpeechMOS).

UTMOS was trained on BVCC, which is one of the training datasets for this task as well.  BVCC is English synthesized speech only, so it may not generalize well to other languages.

Citation: Saeki et al., "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022", Interspeech 2022. [ISCA Archive](https://www.isca-archive.org/interspeech_2022/saeki22c_interspeech.html)
