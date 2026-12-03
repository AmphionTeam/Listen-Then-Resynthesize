#!/usr/bin/env python3
"""Main-table metrics on the Libri2Mix test set released with LauraTSE (3000 mixtures, target s1).

  python evaluation/evaluate.py --est outputs/560ms --testset data/libri2mix_test \
      --dnsmos models/sig_bak_ovr.onnx --nisqa-dir NISQA --out scores/560ms.json

Every metric compares the output <est>/<id>.wav with the clean target <testset>/s1/<id>.wav:
  DNSMOS      P.835 SIG / BAK / OVL, official ONNX model, non-personalized polynomials; clips shorter than 9.01 s are
              repeated to 9.01 s as in the official script
  NISQA       NISQA v2 overall MOS (weights/nisqa.tar)
  SpeechBERT  SpeechBERTScore precision, HuBERT-base (facebook/hubert-base-ls960) layer 11
  dWER        Whisper-large-v3 transcript of the output against that of the clean target
              (evaluation/data/libri2mix_test_dwer_ref.json, the clean-target transcripts used in the paper;
              --dwer-ref none transcribes the clean targets instead)
  WER         Whisper-large-v3 transcript of the output against the ground-truth words that end inside the mixture
              (evaluation/data/libri2mix_test_wer_ref.json)
  SIM         WavLM-base-plus-sv cosine similarity; WeSpeaker ResNet221-LM cosine similarity mapped to (cos + 1) / 2
Transcripts are normalized with Whisper's EnglishTextNormalizer; dWER and WER are corpus-level (total errors / total
reference words).
"""
import argparse
import json
import os
import sys
import tempfile
import time
from multiprocessing import get_context

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    assert sr == 16000, (path, sr)
    return w


# ---------------- CPU workers: DNSMOS and WeSpeaker
W = {}
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])


def cpu_init(dnsmos_path, wespeaker_path):
    import torch
    import onnxruntime as ort
    torch.set_num_threads(4)
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 4, 1
    W["dns"] = ort.InferenceSession(dnsmos_path, so, providers=["CPUExecutionProvider"])
    W["wesp"] = ort.InferenceSession(wespeaker_path, so, providers=["CPUExecutionProvider"])


def dnsmos(w):
    dns = W["dns"]
    n = int(9.01 * 16000)
    while len(w) < n:
        w = np.append(w, w)
    hops = int(np.floor(len(w) / 16000) - 9.01) + 1
    s = []
    for h in range(max(1, hops)):
        seg = w[h * 16000:h * 16000 + n]
        if len(seg) < n:
            continue
        raw = dns.run(None, {dns.get_inputs()[0].name: seg.astype(np.float32)[None]})[0][0]
        s.append([P_SIG(raw[0]), P_BAK(raw[1]), P_OVR(raw[2])])
    return np.mean(s, 0)


def wesp_emb(w):
    import torch
    import torchaudio
    x = torch.from_numpy(w)[None] * (1 << 15)
    fb = torchaudio.compliance.kaldi.fbank(x, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0,
                                           sample_frequency=16000, window_type="hamming", use_energy=False)
    fb = fb - fb.mean(0, keepdim=True)
    s = W["wesp"]
    e = s.run(None, {s.get_inputs()[0].name: fb[None].numpy().astype(np.float32)})[0][0]
    return e / (np.linalg.norm(e) + 1e-8)


def cpu_metrics(job):
    tid, est_path, ref_path = job
    e, ref = load(est_path), load(ref_path)
    sig, bak, ovr = dnsmos(e)
    return tid, {"sig": float(sig), "bak": float(bak), "ovl": float(ovr),
                 "sim_wespeaker_cos": float(wesp_emb(e) @ wesp_emb(ref))}


def edit_counts(norm, ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return int(d[len(h)]), len(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--est", required=True, help="directory of outputs <id>.wav (16 kHz)")
    ap.add_argument("--testset", required=True, help="libri2mix_test directory (mix_clean, s1, aux_s1)")
    ap.add_argument("--out", required=True, help="output json (per-utterance and aggregate scores)")
    ap.add_argument("--dnsmos", required=True, help="DNSMOS P.835 sig_bak_ovr.onnx")
    ap.add_argument("--nisqa-dir", required=True, help="clone of github.com/gabrielmittag/NISQA")
    ap.add_argument("--wespeaker", default="Wespeaker/wespeaker-voxceleb-resnet221-LM",
                    help="voxceleb_resnet221_LM.onnx, or the HF repo holding it")
    ap.add_argument("--whisper", default="openai/whisper-large-v3")
    ap.add_argument("--wavlm", default="microsoft/wavlm-base-plus-sv")
    ap.add_argument("--hubert", default="facebook/hubert-base-ls960")
    ap.add_argument("--wer-ref", default=os.path.join(HERE, "data", "libri2mix_test_wer_ref.json"))
    ap.add_argument("--dwer-ref", default=os.path.join(HERE, "data", "libri2mix_test_dwer_ref.json"),
                    help="Whisper-large-v3 transcripts of the clean targets; 'none' transcribes them")
    ap.add_argument("--workers", type=int, default=16, help="CPU processes for DNSMOS and WeSpeaker")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import (AutoFeatureExtractor, HubertModel, WavLMForXVector, WhisperForConditionalGeneration,
                              WhisperProcessor)
    from whisper_normalizer.english import EnglishTextNormalizer

    wesp_path = args.wespeaker
    if not wesp_path.endswith(".onnx"):
        from huggingface_hub import hf_hub_download
        wesp_path = hf_hub_download(wesp_path, "voxceleb_resnet221_LM.onnx")
    ids = sorted(f[:-4] for f in os.listdir(args.est) if f.endswith(".wav"))
    est = lambda t: os.path.join(args.est, f"{t}.wav")
    ref = lambda t: os.path.join(args.testset, "s1", f"{t}.wav")
    gt = json.load(open(args.wer_ref))
    dref = None if args.dwer_ref.lower() == "none" else json.load(open(args.dwer_ref))
    dev = torch.device("cuda")
    t0 = time.time()
    pool = get_context("spawn").Pool(args.workers, initializer=cpu_init, initargs=(args.dnsmos, wesp_path))
    cpu_res = pool.imap_unordered(cpu_metrics, [(t, est(t), ref(t)) for t in ids], chunksize=4)
    per = {t: {} for t in ids}

    # --- Whisper-large-v3: dWER and WER
    norm = EnglishTextNormalizer()
    wp = WhisperProcessor.from_pretrained(args.whisper)
    wm = WhisperForConditionalGeneration.from_pretrained(args.whisper, dtype=torch.float16).to(dev).eval()

    @torch.no_grad()
    def transcribe(wavs):
        feats = wp(list(wavs), sampling_rate=16000, return_tensors="pt").input_features.to(dev, torch.float16)
        out = wm.generate(feats, language="en", task="transcribe", max_new_tokens=220)
        return wp.batch_decode(out, skip_special_tokens=True)

    for k in range(0, len(ids), 16):
        c = ids[k:k + 16]
        h_refs = [dref[t] for t in c] if dref is not None else transcribe([load(ref(t)) for t in c])
        for t, h_ref, h_est in zip(c, h_refs, transcribe([load(est(t)) for t in c])):
            e1, n1 = edit_counts(norm, h_ref, h_est)
            e2, n2 = edit_counts(norm, gt[t], h_est)
            per[t].update({"hyp": h_est, "err_d": e1, "nref_d": n1, "err": e2, "nref": n2})
    del wm
    torch.cuda.empty_cache()
    print(f"whisper done {time.time() - t0:.0f} s", flush=True)

    # --- WavLM speaker similarity and SpeechBERTScore (fp32, one utterance at a time)
    sv_fe = AutoFeatureExtractor.from_pretrained(args.wavlm)
    sv = WavLMForXVector.from_pretrained(args.wavlm).to(dev).eval()
    hub = HubertModel.from_pretrained(args.hubert).to(dev).eval()

    @torch.no_grad()
    def xvec(w):
        inp = sv_fe(w, sampling_rate=16000, return_tensors="pt").to(dev)
        return F.normalize(sv(**inp).embeddings[0], dim=-1)

    @torch.no_grad()
    def hub11(w):
        return hub(torch.from_numpy(w)[None].to(dev).float(), output_hidden_states=True).hidden_states[11][0]

    with torch.no_grad():
        for t in ids:
            e, r = load(est(t)), load(ref(t))
            g, h = hub11(e), hub11(r)
            sim = (g @ h.T) / (g.norm(dim=-1)[:, None] * h.norm(dim=-1)[None, :])
            per[t].update({"sim_wavlm": float(xvec(e) @ xvec(r)), "speechbert": float(sim.max(1).values.mean())})
    print(f"wavlm / speechbert done {time.time() - t0:.0f} s", flush=True)

    # --- NISQA v2
    sys.path.insert(0, args.nisqa_dir)
    from nisqa.NISQA_model import nisqaModel
    with tempfile.TemporaryDirectory() as td:
        for t in ids:
            os.symlink(os.path.abspath(est(t)), os.path.join(td, f"{t}.wav"))
        nm = nisqaModel({"mode": "predict_dir", "pretrained_model": os.path.join(args.nisqa_dir, "weights", "nisqa.tar"),
                         "data_dir": td, "output_dir": None, "csv_file": None, "csv_deg": None,
                         "num_workers": 0, "bs": 16, "ms_channel": None, "tr_bs_val": 16, "tr_num_workers": 0})
        df = nm.predict()
        for f, m in zip(df["deg"], df["mos_pred"]):
            per[os.path.basename(f)[:-4]]["nisqa"] = float(m)

    for t, p in cpu_res:
        per[t].update(p)
    pool.close()

    mean = lambda k: float(np.mean([p[k] for p in per.values()]))
    agg = {"n": len(per), "sig": mean("sig"), "bak": mean("bak"), "ovl": mean("ovl"), "nisqa": mean("nisqa"),
           "speechbert": mean("speechbert"),
           "dwer": sum(p["err_d"] for p in per.values()) / max(1, sum(p["nref_d"] for p in per.values())),
           "wer": sum(p["err"] for p in per.values()) / max(1, sum(p["nref"] for p in per.values())),
           "sim_wavlm": mean("sim_wavlm"), "sim_wespeaker": (mean("sim_wespeaker_cos") + 1) / 2}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"agg": agg, "per": per}, open(args.out, "w"), indent=1)
    cols = ["sig", "bak", "ovl", "nisqa", "speechbert", "dwer", "wer", "sim_wavlm", "sim_wespeaker"]
    print("SIG    BAK    OVL    NISQA  SBERT  dWER   WER    WavLM  WeSpeaker")
    print("  ".join(f"{agg[c]:.3f}" for c in cols))


if __name__ == "__main__":
    main()
