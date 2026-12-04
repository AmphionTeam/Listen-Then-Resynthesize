# Listen, Then Resynthesize: Streaming Target Speaker Extraction with Target-Aware Semantic Conditioning

[![arXiv Paper](https://img.shields.io/badge/arXiv-2612.05293-b31b1b)](https://arxiv.org/abs/2612.05293)
[![Model](https://img.shields.io/badge/Model-Hugging_Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/eelx/LTR-STSE)
[![Demo Page](https://img.shields.io/badge/Demo-Page-8A2BE2)](https://eelx0110.github.io/LTR-TSE-Demo/)

## Overview

This repository contains the official inference and evaluation code of **"Listen, Then Resynthesize: Streaming
Target Speaker Extraction with Target-Aware Semantic Conditioning."**

The system recognizes the target speaker and then resynthesizes their speech:

- **Thinker**: an enrollment-conditioned streaming speech recognizer. A block-causal
  encoder reads the enrollment and the mixture chunks, and the LLM transcribes the target speaker chunk by chunk,
  closing each chunk with an end-of-chunk token.
- **Talker**: a codec language model that generates the target speech
  frame by frame from three inputs, namely the recognized text, the mixture codec tokens, and target-aware semantic
  features taken from the thinker (its encoder output and LLM layer 14 at each audio position).

A single model supports six streaming chunk sizes from 80 ms to 2 s as well as offline inference.

## Requirements

- Linux, Python 3.11, an NVIDIA GPU
- Tested with PyTorch 2.10 (CUDA 12.8) and transformers 4.57.6

```bash
conda create -n ltr-tse python=3.11
conda activate ltr-tse
pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# qwen-tts pins an older transformers release; install it without dependencies
pip install qwen-tts==0.1.1 --no-deps
```

## Checkpoints

Download the checkpoint from [Hugging Face](https://huggingface.co/eelx/LTR-STSE) into `checkpoints/`:

```bash
hf download eelx/LTR-STSE --local-dir checkpoints
```

It holds:

| File | Content |
|---|---|
| `model.safetensors` | thinker and talker weights |
| `config.json` | model configuration |

The pretrained base models [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) and
[Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) provide the tokenizers, the
codec and the speaker encoder. They are downloaded from Hugging Face on first use, or can be passed as local
directories with `--asr` and `--tts`.

## Inference

The input is a mixture and an enrollment utterance of the target speaker, both resampled to 16 kHz mono if needed.
The first 5 s of the enrollment are used. The output is the target speech at 16 kHz with the length of the mixture.

### Streaming

The mixture is processed in chunks. Each chunk holds `C` new frames of 80 ms, and the thinker additionally reads `L`
lookahead frames beyond the chunk before it transcribes it. The chunk size is `(C + L) x 80 ms`. After each chunk,
the thinker emits the chunk's text and the talker generates the chunk's `C` output frames, which are decoded to
speech right away. Only audio that has arrived by the end of the chunk and its lookahead is used.

`--chunk-size` selects one of the settings evaluated in the paper; the default is 560 ms.

| `--chunk-size` | 80 | 160 | 400 | 560 | 800 | 2000 | offline |
|---|---|---|---|---|---|---|---|
| `C` (new frames) | 1 | 1 | 3 | 5 | 8 | 23 | entire input |
| `L` (lookahead frames) | 0 | 1 | 2 | 2 | 2 | 2 | 0 |

```bash
python infer.py --ckpt checkpoints --mix mixture.wav --enroll enrollment.wav --out outputs/560ms.wav
```

Other settings can be given directly as `--chunk C --lookahead L`. For example, `--chunk 7 --lookahead 0` is a
560-ms chunk without lookahead. The model has no chunk-size input; the same checkpoint serves every setting.

`infer.py` also reports the real-time factor (RTF, computation time divided by audio duration) and the first-packet
latency (the arrival of the first chunk and its lookahead plus the computation of its speech). On a single NVIDIA
A800 GPU:

| Chunk size | 80 ms | 160 ms | 400 ms | 560 ms | 800 ms | 2000 ms |
|---|---|---|---|---|---|---|
| RTF | 0.676 | 0.666 | 0.426 | 0.378 | 0.350 | 0.318 |
| First-packet latency (s) | 0.208 | 0.283 | 0.566 | 0.770 | 1.076 | 2.611 |

### Offline

```bash
python infer.py --ckpt checkpoints --mix mixture.wav --enroll enrollment.wav \
    --chunk-size offline --out outputs/offline.wav
```

### A list of mixtures

A tab-separated list with one `id`, mixture path and enrollment path per line is processed one mixture at a time.
The outputs are written to `<out-dir>/<id>.wav`, the recognized texts to `<out-dir>/text.json`, and the timing of
each mixture to `<out-dir>/timing.json`.

```bash
python infer.py --ckpt checkpoints --list list.tsv --out-dir outputs/560ms --chunk-size 560
```

Inference runs in fp32 with TF32 disabled, as in the paper; `--precision bf16` is also available.

### Python

```python
import soundfile as sf
from ltr_tse import CHUNK_PRESETS, StreamingTSE, prepare_enrollment

model = StreamingTSE("checkpoints")
# 16 kHz mono inputs
mix, _ = sf.read("mixture.wav", dtype="float32")
enr, _ = sf.read("enrollment.wav", dtype="float32")
C, L = CHUNK_PRESETS[560]
wav, text, timing = model.extract(mix, prepare_enrollment(enr), chunk=C, lookahead=L)
sf.write("outputs/560ms.wav", wav, 16000)
print(text, timing["rtf"], timing["first_packet"])
```

## Evaluation

We evaluate on the Libri2Mix clean test set released with
[LauraTSE](https://github.com/Beilong-Tang/LauraTSE), with target speaker `s1` and enrollment `aux_s1` of each of the
3000 mixtures.

**Test data.**

```bash
mkdir -p data && cd data
wget -O libri2mix_test.tar.gz \
  "https://huggingface.co/datasets/Beilong/libri2mix_clean_target/resolve/main/libri2mix_test.tar.gz?download=true"
tar xzf libri2mix_test.tar.gz && cd ..
python evaluation/make_list.py --testset data/libri2mix_test --out data/libri2mix_test.tsv
```

**Evaluation models.** Whisper-large-v3, WavLM-base-plus-sv, HuBERT-base and WeSpeaker ResNet221-LM are downloaded
from Hugging Face automatically. DNSMOS and NISQA are taken from their official repositories:

```bash
mkdir -p models
wget -O models/sig_bak_ovr.onnx \
  https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
git clone https://github.com/gabrielmittag/NISQA.git models/NISQA
```

**Run.**

```bash
python infer.py --ckpt checkpoints --list data/libri2mix_test.tsv --out-dir outputs/560ms --chunk-size 560
python evaluation/evaluate.py --est outputs/560ms --testset data/libri2mix_test \
    --dnsmos models/sig_bak_ovr.onnx --nisqa-dir models/NISQA --out scores/560ms.json
```

| Metric | Description |
|---|---|
| DNSMOS SIG / BAK / OVL | DNSMOS P.835 |
| NISQA | NISQA v2 overall MOS |
| SpeechBERT | SpeechBERTScore precision with HuBERT-base layer 11, against the clean target |
| dWER | Whisper-large-v3 transcript of the output against that of the clean target ([evaluation/data/libri2mix_test_dwer_ref.json](evaluation/data/libri2mix_test_dwer_ref.json), see below) |
| WER | Whisper-large-v3 transcript of the output against the ground-truth transcript inside the mixture ([evaluation/data/libri2mix_test_wer_ref.json](evaluation/data/libri2mix_test_wer_ref.json), see below) |
| SIM | speaker similarity to the clean target with WavLM-base-plus-sv and WeSpeaker ResNet221-LM |

The WER reference is built from the LibriSpeech test-clean transcripts: Qwen3-ForcedAligner gives word-level
timestamps for each target utterance, and the words that end within the mixture are kept, since Libri2Mix min mode
truncates the sources to the shorter one. The dWER reference holds the Whisper-large-v3 transcripts of the clean
targets used in the paper, so that dWER does not depend on how the clean targets are decoded on another GPU; pass
`--dwer-ref none` to transcribe them instead. Transcripts are normalized with Whisper's English text normalizer, and dWER and WER are computed over the whole test
set. Results of the released checkpoint, as reported in the paper (small differences may arise from floating-point
rounding on other GPUs or software versions):

| Chunk size | SIG | BAK | OVL | NISQA | SpeechBERT | dWER | WER | SIM WavLM | SIM WeSpeaker |
|---|---|---|---|---|---|---|---|---|---|
| 80 ms | 3.602 | 4.064 | 3.308 | 4.080 | 0.852 | 0.226 | 0.248 | 0.965 | 0.858 |
| 160 ms | 3.610 | 4.074 | 3.320 | 4.123 | 0.905 | 0.095 | 0.120 | 0.971 | 0.871 |
| 400 ms | 3.615 | 4.080 | 3.327 | 4.127 | 0.916 | 0.070 | 0.098 | 0.972 | 0.874 |
| 560 ms | 3.614 | 4.081 | 3.327 | 4.130 | 0.918 | 0.065 | 0.091 | 0.972 | 0.875 |
| 800 ms | 3.614 | 4.081 | 3.327 | 4.139 | 0.920 | 0.058 | 0.086 | 0.972 | 0.874 |
| 2000 ms | 3.615 | 4.081 | 3.328 | 4.141 | 0.925 | 0.045 | 0.073 | 0.972 | 0.876 |
| offline | 3.615 | 4.085 | 3.330 | 4.135 | 0.927 | 0.040 | 0.067 | 0.973 | 0.876 |

## Citation

```bibtex
@misc{li2026listenresynthesizestreamingtarget,
      title={Listen, Then Resynthesize: Streaming Target Speaker Extraction with Target-Aware Semantic Conditioning},
      author={Xu Li and Yanglin Zhang and Mingdong Yu and Zhizheng Wu},
      year={2026},
      eprint={2612.05293},
      archivePrefix={arXiv},
      primaryClass={eess.AS},
      url={https://arxiv.org/abs/2612.05293},
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The model weights are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The pretrained base models Qwen3-ASR-0.6B and
Qwen3-TTS-12Hz-0.6B-Base are licensed under Apache-2.0. The WER and dWER reference transcripts in `evaluation/data` are derived
from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).
