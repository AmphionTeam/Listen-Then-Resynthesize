#!/usr/bin/env python3
"""Streaming and offline target speaker extraction.

Single mixture:
  python infer.py --ckpt CKPT_DIR --mix mix.wav --enroll enroll.wav --out out.wav
A list of mixtures (tab-separated "id<TAB>mixture.wav<TAB>enrollment.wav" per line):
  python infer.py --ckpt CKPT_DIR --list test.tsv --out-dir outputs/560ms

--chunk-size takes one of the paper's settings (80, 160, 400, 560, 800, 2000 ms; default 560) or "offline". Any
other setting can be given as --chunk C --lookahead L: C new 80-ms frames per chunk plus L lookahead frames, a chunk
size of (C + L) x 80 ms. Each mixture is processed chunk by chunk; the real-time factor (RTF) and the first-packet
latency are reported.
"""
import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ltr_tse.model import CHUNK_PRESETS, SR, StreamingTSE, prepare_enrollment


def load16(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    if sr != SR:
        w = torchaudio.functional.resample(torch.from_numpy(w), sr, SR).numpy()
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint directory (model.safetensors, config.json) or HF repo id")
    ap.add_argument("--asr", default="Qwen/Qwen3-ASR-0.6B", help="Qwen3-ASR-0.6B directory or HF repo id")
    ap.add_argument("--tts", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base", help="Qwen3-TTS-12Hz-0.6B-Base directory or HF repo id")
    ap.add_argument("--mix", help="mixture wav")
    ap.add_argument("--enroll", help="enrollment wav of the target speaker (its first 5 s are used)")
    ap.add_argument("--out", help="output wav (with --mix)")
    ap.add_argument("--list", help="tab-separated list: id, mixture wav, enrollment wav")
    ap.add_argument("--out-dir", help="output directory (with --list): <id>.wav, text.json and timing.json")
    ap.add_argument("--chunk-size", default="560", help="80, 160, 400, 560, 800, 2000 (ms) or offline; default 560")
    ap.add_argument("--chunk", type=int, help="new 80-ms frames per chunk (overrides --chunk-size; 0 = offline)")
    ap.add_argument("--lookahead", type=int, default=0, help="lookahead 80-ms frames per chunk (with --chunk)")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"], help="fp32 with TF32 off, as in the paper")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.chunk is not None:
        C, L = args.chunk, (args.lookahead if args.chunk else 0)
    elif args.chunk_size == "offline":
        C, L = 0, 0
    else:
        C, L = CHUNK_PRESETS[int(args.chunk_size)]
    print(f"chunk size: {'offline' if not C else f'{(C + L) * 80} ms (C={C}, L={L})'}", flush=True)
    model = StreamingTSE(args.ckpt, args.asr, args.tts, args.precision, args.device)

    if args.mix:
        mix, enr = load16(args.mix), prepare_enrollment(load16(args.enroll))
        model.warmup(mix, enr, C, L)
        wav, text, t = model.extract(mix, enr, C, L)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        sf.write(args.out, wav, SR, subtype="PCM_16")
        print(f"recognized text: {text}\nRTF {t['rtf']:.3f}, first-packet latency {t['first_packet']:.3f} s\n"
              f"wrote {args.out}")
        return

    rows = [l.rstrip("\n").split("\t") for l in open(args.list) if l.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    text_path, time_path = os.path.join(args.out_dir, "text.json"), os.path.join(args.out_dir, "timing.json")
    texts = json.load(open(text_path)) if os.path.exists(text_path) else {}
    timing = json.load(open(time_path)) if os.path.exists(time_path) else {}
    todo = [r for r in rows if not os.path.exists(os.path.join(args.out_dir, f"{r[0]}.wav"))]
    if todo:
        model.warmup(load16(todo[0][1]), prepare_enrollment(load16(todo[0][2])), C, L)
    for i, (uid, mix_path, enr_path) in enumerate(todo):
        wav, text, t = model.extract(load16(mix_path), prepare_enrollment(load16(enr_path)), C, L)
        sf.write(os.path.join(args.out_dir, f"{uid}.wav"), wav, SR, subtype="PCM_16")
        texts[uid], timing[uid] = text, t
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            json.dump(texts, open(text_path, "w"), indent=0, ensure_ascii=False)
            json.dump(timing, open(time_path, "w"), indent=0)
            print(f"{i + 1}/{len(todo)} done", flush=True)
    if timing:
        T = list(timing.values())
        print(f"RTF {sum(t['compute'] for t in T) / sum(t['duration'] for t in T):.3f}, "
              f"mean first-packet latency {np.mean([t['first_packet'] for t in T]):.3f} s over {len(T)} mixtures")


if __name__ == "__main__":
    main()
