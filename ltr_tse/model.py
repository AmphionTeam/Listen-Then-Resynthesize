"""Streaming target speaker extraction: thinker (streaming recognizer) + talker (codec language model).

Inference runs chunk by chunk over a batch:
  thinker: append the chunk's audio tokens (and its lookahead) to the key-value cache; LLM layer `llm_layer` at those
           positions, together with the encoder output, gives the talker features F_k; then decode text greedily
           until <eoc>.
  talker : the chunk's new text tokens join the text queue; generate the chunk's C codec frames (first codebook
           greedy, remaining codebooks greedy through the multi-token prediction module).
The encoder and the codec encoder run once over the whole input with chunk-causal masks, which gives the same outputs
as running them chunk by chunk; the codec decoder is causal, so decoding all frames at the end equals streaming
decoding.
"""
import json
import os

import numpy as np
import torch
import torchaudio
from transformers.cache_utils import DynamicCache

from .talker import NQ, V, StreamTalker
from .thinker import ENR_TOK, N_WORD, StreamThinker

ENROLL_SEC = 5.0
SR = 16000

# chunk size in ms -> (C new frames, L lookahead frames) of 80 ms; the configurations evaluated in the paper
CHUNK_PRESETS = {80: (1, 0), 160: (1, 1), 400: (3, 2), 560: (5, 2), 800: (8, 2), 2000: (23, 2)}


def local_path(path):
    """A local directory as is; a Hugging Face repo id is downloaded (or taken from the cache)."""
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download
    return snapshot_download(path)


def prepare_enrollment(w):
    """The first 5 s of the enrollment utterance, zero-padded to 5 s."""
    n = int(ENROLL_SEC * SR)
    return np.pad(w[:n], (0, max(0, n - len(w)))).astype(np.float32)


class _Cache:
    """Incremental decoding state of one causal LM over a left/hole-padded batch."""

    def __init__(self, model, x, mask):
        self.model, self.mask, self.kv = model, mask, DynamicCache()
        self.npos = mask.sum(1)
        self.out = model(inputs_embeds=x, attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp(min=0),
                         past_key_values=self.kv, use_cache=True)

    def step(self, x, m, hidden=False):
        self.mask = torch.cat([self.mask, m], 1)
        pos = (self.npos[:, None] + m.cumsum(1) - 1).clamp(min=0)
        self.npos = self.npos + m.sum(1)
        return self.model(inputs_embeds=x, attention_mask=self.mask, position_ids=pos, past_key_values=self.kv,
                          use_cache=True, output_hidden_states=hidden)


class StreamingTSE:
    def __init__(self, ckpt_dir, asr_path="Qwen/Qwen3-ASR-0.6B", tts_path="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                 precision="fp32", device="cuda:0"):
        """ckpt_dir holds model.safetensors and config.json. precision "fp32" (TF32 off, as in the paper) or "bf16"."""
        from safetensors.torch import load_file
        from qwen_tts import Qwen3TTSTokenizer
        ckpt_dir, asr_path, tts_path = local_path(ckpt_dir), local_path(asr_path), local_path(tts_path)
        cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
        self.dtype = torch.float32 if precision == "fp32" else torch.bfloat16
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision != "fp32"
        self.dev = torch.device(device)
        sd = load_file(os.path.join(ckpt_dir, "model.safetensors"))
        self.thinker = StreamThinker(asr_path, llm_layer=cfg["llm_layer"])
        self.thinker.thinker.load_state_dict({k[8:]: v.float() for k, v in sd.items() if k.startswith("thinker.")})
        self.thinker = self.thinker.to(self.dev, self.dtype).eval()
        self.talker = StreamTalker(tts_path, feat_dim=cfg["feat_dim"], text_hidden=cfg["text_hidden"])
        missing, unexpected = self.talker.load_state_dict(
            {k[7:]: v for k, v in sd.items() if k.startswith("talker.")}, strict=False)
        # the codec, the speaker encoder and the text embedding stay as in the pretrained Qwen3-TTS model
        assert not unexpected and all(k.startswith("front.") or "text_embedding" in k for k in missing), \
            (missing[:4], unexpected[:4])
        self.talker = self.talker.to(self.dev, self.dtype).eval()
        self.codec_dec = Qwen3TTSTokenizer.from_pretrained(f"{tts_path}/speech_tokenizer", device_map=device)
        self.max_tok = cfg.get("max_text_tokens_per_chunk", 24)

    def _pad(self, xs):
        n = max(len(x) for x in xs)
        out = torch.zeros(len(xs), n, device=self.dev)
        for i, x in enumerate(xs):
            out[i, :len(x)] = torch.as_tensor(x, device=self.dev)
        return out, [len(x) for x in xs]

    def _left_pad(self, seqs):
        L = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), L, seqs[0].shape[-1], device=self.dev, dtype=self.dtype)
        m = torch.zeros(len(seqs), L, dtype=torch.long, device=self.dev)
        for i, s in enumerate(seqs):
            x[i, L - len(s):], m[i, L - len(s):] = s, 1
        return x, m

    @torch.inference_mode()
    def _codes(self, mixes, enrolls, C, L):
        """Codec frames and recognized text for a batch. C new frames per chunk (None = offline), L lookahead frames."""
        dev, DT, thinker, talker = self.dev, self.dtype, self.thinker, self.talker
        tm, head, emb = thinker.thinker.model, thinker.thinker.lm_head, thinker.thinker.model.get_input_embeddings()
        T_, CP = talker.talker, talker.talker.code_predictor
        thinker.look = L
        B = len(mixes)
        mix, nm = self._pad(mixes)
        enr, ne = self._pad(enrolls)
        mel, T = thinker.mel(mix, nm)
        mel_e, Te = thinker.mel(enr, ne)
        Te = [min(t, ENR_TOK) for t in Te]
        enc, enc_e = thinker.encode(mel.to(DT), T, C, mel_e.to(DT), Te)
        mix_codes = talker.front.codes(mix, nm)
        enr_codes = talker.front.codes(enr, ne)
        spk = talker.front.xvec(enr, ne).to(DT)
        N = max(T)
        Ci = N if C is None else C
        # thinker prefix
        pa, pb = torch.tensor(thinker.pre_a, device=dev), torch.tensor(thinker.pre_b, device=dev)
        th = _Cache(tm, *self._left_pad([torch.cat([emb(pa), enc_e[i, :Te[i]], emb(pb)]) for i in range(B)]))
        # talker prefix (all but its last position, which is fed together with frame 0's text and condition)
        c = talker.consts(dev)
        tpad = c[3]
        pre = [talker.prefix(c, spk[i], enr_codes[i]) for i in range(B)]
        ta = _Cache(T_.model, *self._left_pad([p[:-1] for p in pre]))
        last_in = torch.stack([p[-1] for p in pre])
        mixc = torch.zeros(B, N, NQ, dtype=torch.long, device=dev)
        for i in range(B):
            mixc[i, :len(mix_codes[i])] = mix_codes[i][:N]
        feats = torch.zeros(B, N, enc.shape[-1] * 2, device=dev, dtype=DT)
        hyp = [[] for _ in range(B)]
        queue = [[] for _ in range(B)]
        out = torch.zeros(B, N, NQ, dtype=torch.long, device=dev)
        prev = None
        for j in range(-(-N // Ci)):
            a, b_ = j * Ci, min(N, (j + 1) * Ci)
            n_in = torch.tensor([max(0, min(T[i], b_) - a) for i in range(B)], device=dev)
            Lc = b_ - a
            # thinker: the chunk's audio tokens, then greedy text until <eoc>
            xa = torch.zeros(B, Lc, enc.shape[-1], device=dev, dtype=DT)
            ma = torch.zeros(B, Lc, dtype=torch.long, device=dev)
            for i in range(B):
                k = int(n_in[i])
                if k:
                    xa[i, :k], ma[i, :k] = enc[i, a:a + k], 1
            o = th.step(xa, ma, hidden=True)
            feats[:, a:b_] = torch.cat([xa, o.hidden_states[thinker.llm_layer]], -1)
            h = o.last_hidden_state
            last = h[torch.arange(B, device=dev), (n_in - 1).clamp(min=0)]
            active = n_in > 0
            new = [[] for _ in range(B)]
            new_h = [[] for _ in range(B)]
            for _ in range(max(self.max_tok, Lc)):
                nxt = head(last).argmax(-1)
                feed = active & (nxt != thinker.eoc) & (nxt != thinker.im_end)
                for i in torch.nonzero(feed).flatten().tolist():
                    new[i].append(int(nxt[i]))
                    new_h[i].append(last[i])
                if not bool(feed.any()):
                    break
                active = feed
                last = th.step(emb(torch.where(feed, nxt, thinker.eoc))[:, None], feed.long()[:, None]).last_hidden_state[:, 0]
            th.step(emb(torch.full((B,), thinker.eoc, device=dev))[:, None], (n_in > 0).long()[:, None])
            for i in range(B):
                hyp[i] += new[i]
                queue[i] += [(t, hv) for t, hv in zip(new[i], new_h[i]) if t < N_WORD]
            # talker: the chunk's frames
            for k in range(a, b_):
                got = [queue[i].pop(0) if queue[i] else (-1, None) for i in range(B)]
                tid = torch.tensor([g[0] for g in got], device=dev)
                hid = torch.stack([g[1] if g[1] is not None else torch.zeros_like(h[0, 0]) for g in got])
                text = talker.text_track(tid, tpad, hid)
                cond = talker.cond(feats[:, k], mixc[:, k])
                x = (last_in if k == 0 else talker.codec_sum(prev)) + text + cond
                hh = ta.step(x[:, None], torch.ones(B, 1, dtype=torch.long, device=dev)).last_hidden_state[:, -1]
                g = [T_.codec_head(hh)[:, :V].float().argmax(-1)]
                cc = DynamicCache()
                e = torch.stack([hh, T_.model.codec_embedding(g[0])], 1)
                for q in range(1, NQ):
                    oo = CP.model(inputs_embeds=CP.small_to_mtp_projection(e), past_key_values=cc, use_cache=True).last_hidden_state
                    g.append(CP.lm_head[q - 1](oo[:, -1]).float().argmax(-1))
                    e = CP.model.codec_embedding[q - 1](g[-1])[:, None]
                prev = torch.stack(g, -1)
                out[:, k] = prev
        return [out[i, :T[i]] for i in range(B)], [thinker.tok.decode(hh) for hh in hyp]

    def extract(self, mixes, enrolls, chunk=5, lookahead=2):
        """mixes, enrolls: lists of 16 kHz mono float32 arrays (enrollments already cut by prepare_enrollment).
        chunk = C new 80-ms frames per chunk (0 or None = offline), lookahead = L frames.
        Returns (list of 16 kHz waveforms of the mixture lengths, list of recognized texts)."""
        C = chunk or None
        codes, texts = self._codes(mixes, enrolls, C, lookahead if C else 0)
        wavs, sr = self.codec_dec.decode([{"audio_codes": c} for c in codes])
        outs = []
        for m, w in zip(mixes, wavs):
            y = torchaudio.functional.resample(torch.from_numpy(w).float(), sr, SR).numpy()
            outs.append(np.pad(y, (0, max(0, len(m) - len(y))))[:len(m)])
        return outs, texts
