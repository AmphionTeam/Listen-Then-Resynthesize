"""Streaming target speaker extraction: thinker (streaming recognizer) + talker (codec language model).

The mixture is processed chunk by chunk. For chunk c with C new frames and L lookahead frames:
  thinker: the convolutional front-end and the encoder process the chunk's audio tokens together with the L lookahead
           tokens, on the key-value cache of the enrollment and the earlier chunks (only the chunk's keys / values
           are cached, so later chunks never see the lookahead copies); the LLM appends the audio tokens, LLM layer
           `llm_layer` at those positions together with the encoder output gives the talker features F_k, and the
           LLM then decodes text greedily until <eoc>.
  talker : the chunk's new text tokens join the text queue, the codec encoder turns the chunk's mixture audio into
           codec tokens, and the talker generates the chunk's C codec frames (first codebook greedy, remaining
           codebooks greedy through the multi-token prediction module); the codec decoder turns them into speech.
Only audio that has arrived by the end of the chunk and its lookahead is read. Offline inference processes the whole
mixture as one chunk. The LLMs run on static key-value caches with CUDA graphs.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from transformers.cache_utils import Cache

from .codec import StreamDecoder, StreamEncoder
from .talker import NQ, V, StreamTalker
from .thinker import CTX, ENR_TOK, N_WORD, StreamThinker

ENROLL_SEC = 5.0
SR = 16000
FRAME = 1280  # 16 kHz samples per 80-ms frame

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


class StaticKV(Cache):
    """Preallocated keys / values per layer; update() writes at cache_position and returns the whole buffer."""

    def __init__(self, n_layers, kvh, hd, L, dtype, dev):
        self.k = [torch.zeros(1, kvh, L, hd, dtype=dtype, device=dev) for _ in range(n_layers)]
        self.v = [torch.zeros(1, kvh, L, hd, dtype=dtype, device=dev) for _ in range(n_layers)]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        cp = cache_kwargs["cache_position"]
        self.k[layer_idx].index_copy_(2, cp, key_states)
        self.v[layer_idx].index_copy_(2, cp, value_states)
        return self.k[layer_idx], self.v[layer_idx]

    def get_seq_length(self, layer_idx=0):
        raise RuntimeError("StaticKV: always pass cache_position")


def _kv_shape(model):
    c = model.config
    hd = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
    return len(model.layers), c.num_key_value_heads, hd


class _TalkerRunner:
    """Talker on a static key-value cache. One output frame = talker step + first-codebook head + the 15 steps of the
    multi-token prediction module (+ the codec-embedding sum feeding the next frame), replayed as one CUDA graph."""

    def __init__(self, talker, Lt, dtype, dev):
        self.tk, self.T, self.CP = talker, talker.talker, talker.talker.code_predictor
        self.Lt, self.dt, self.dev = Lt, dtype, dev
        self.neg = torch.finfo(dtype).min
        self.tkv = StaticKV(*_kv_shape(self.T.model), Lt, dtype, dev)
        self.Lc = NQ + 1
        self.ckv = StaticKV(*_kv_shape(self.CP.model), self.Lc, dtype, dev)
        self.base = torch.zeros(1, self.T.config.hidden_size, dtype=dtype, device=dev)  # text + condition of the frame
        self.prev = torch.zeros(1, NQ, dtype=torch.long, device=dev)  # previous frame's codes
        self.cpos = torch.zeros(1, dtype=torch.long, device=dev)
        self.tmask = torch.full((1, 1, 1, Lt), self.neg, dtype=dtype, device=dev)
        self.codes = torch.zeros(NQ, dtype=torch.long, device=dev)
        self.cp_pos = [torch.tensor([0, 1], device=dev)] + [torch.tensor([q], device=dev) for q in range(2, NQ)]
        m2 = torch.full((1, 1, 2, self.Lc), self.neg, dtype=dtype, device=dev)
        m2[..., 0, 0] = 0
        m2[..., 1, :2] = 0
        self.cp_mask = [m2] + [self._row(q) for q in range(2, NQ)]
        self.graph = None

    def _row(self, q):
        m = torch.full((1, 1, 1, self.Lc), self.neg, dtype=self.dt, device=self.dev)
        m[..., : q + 1] = 0
        return m

    def prefill(self, x):
        """Talker prefix (1, n, H) into the cache."""
        n = x.shape[1]
        cp = torch.arange(n, device=self.dev)
        m = torch.full((1, 1, n, self.Lt), self.neg, dtype=self.dt, device=self.dev)
        m[..., :n] = torch.triu(torch.full((n, n), self.neg, dtype=self.dt, device=self.dev), 1)
        self.T.model(inputs_embeds=x, position_ids=cp[None], cache_position=cp, attention_mask=m,
                     past_key_values=self.tkv, use_cache=True)
        self.tmask.fill_(self.neg)
        self.tmask[..., :n] = 0
        self.cpos.fill_(n)

    def _frame(self, x):
        T, CP = self.T, self.CP
        self.tmask.index_fill_(-1, self.cpos, 0.0)
        hh = T.model(inputs_embeds=x[:, None], position_ids=self.cpos[None], cache_position=self.cpos,
                     attention_mask=self.tmask, past_key_values=self.tkv, use_cache=True).last_hidden_state[:, -1]
        g = [T.codec_head(hh)[:, :V].float().argmax(-1)]
        e = torch.stack([hh, T.model.codec_embedding(g[0])], 1)
        for q in range(1, NQ):
            cp = self.cp_pos[q - 1]
            mk = self.cp_mask[q - 1]
            oo = CP.model(inputs_embeds=CP.small_to_mtp_projection(e), position_ids=cp[None], cache_position=cp,
                          attention_mask={"full_attention": mk, "sliding_attention": mk}, past_key_values=self.ckv,
                          use_cache=True).last_hidden_state
            g.append(CP.lm_head[q - 1](oo[:, -1]).float().argmax(-1))
            e = CP.model.codec_embedding[q - 1](g[-1])[:, None]
        c = torch.stack(g, -1)[0]
        self.codes.copy_(c)
        self.prev.copy_(c[None])
        self.cpos.add_(1)

    def first(self, x):
        """Frame 0, whose input (prefix end + text + condition) is built outside."""
        self._frame(x)
        return self.codes.clone()

    def _next(self):
        self._frame(self.base + self.tk.codec_sum(self.prev))

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        save = (self.cpos.clone(), self.tmask.clone(), self.prev.clone(), [k.clone() for k in self.tkv.k],
                [v.clone() for v in self.tkv.v])
        with torch.cuda.stream(s):
            for _ in range(2):
                self._next()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._next()
        self.cpos.copy_(save[0])
        self.tmask.copy_(save[1])
        self.prev.copy_(save[2])
        for l in range(len(self.tkv.k)):
            self.tkv.k[l].copy_(save[3][l])
            self.tkv.v[l].copy_(save[4][l])

    def next(self, base):
        self.base.copy_(base)
        self.graph.replay()
        return self.codes.clone()


class _ThinkerRunner:
    """Thinker LLM on a static key-value cache with CUDA graphs: the chunk step (the previous chunk's <eoc> and the
    chunk's audio tokens in one call; returns LLM layer `llm_layer`, the last hidden state and its argmax) and the
    one-token decoding step. Graphs are captured per input length on first use; a partial last chunk runs eagerly."""

    def __init__(self, thinker, Lk, dtype, dev):
        self.th, self.tm = thinker, thinker.thinker.model
        self.head, self.emb = thinker.thinker.lm_head, thinker.thinker.model.get_input_embeddings()
        self.Lk, self.dt, self.dev = Lk, dtype, dev
        self.neg = torch.finfo(dtype).min
        self.kv = StaticKV(*_kv_shape(self.tm), Lk, dtype, dev)
        self.ar = torch.arange(Lk, device=dev)
        self.cpos = torch.zeros(1, dtype=torch.long, device=dev)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.x, self.out, self.graphs = {}, {}, {}

    def fwd(self, x, hidden):
        q = x.shape[1]
        pos = self.cpos + torch.arange(q, device=self.dev)
        m = torch.where(self.ar[None] <= pos[:, None], 0.0, self.neg).to(self.dt)[None, None]
        o = self.tm(inputs_embeds=x, position_ids=pos[None], cache_position=pos, attention_mask=m,
                    past_key_values=self.kv, use_cache=True, output_hidden_states=hidden)
        self.cpos.add_(q)
        last = o.last_hidden_state[:, -1]
        return (o.hidden_states[self.th.llm_layer][0] if hidden else None), last, self.head(last).argmax(-1)

    def prefill(self, x):
        self.cpos.zero_()
        self.fwd(x, False)

    def _run(self, key, fn, inp):
        if key not in self.graphs:
            self.x[key] = inp.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            c0 = self.cpos.clone()
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.out[key] = fn()
            self.graphs[key] = g
            self.cpos.copy_(c0)  # slots written by the warm-up are rewritten before they are ever unmasked
        self.x[key].copy_(inp)
        self.graphs[key].replay()
        return self.out[key]

    def chunk(self, x, C):
        """x (1, q, H): [<eoc>] + the chunk's audio tokens."""
        key = ("chunk", x.shape[1])
        if x.shape[1] - 1 > C or x.shape[1] < C:  # partial last chunk
            return self.fwd(x, True)
        return self._run(key, lambda: self.fwd(self.x[key], True), x)

    def decode(self, tid):
        self.tok.fill_(tid)
        return self._run(("dec",), lambda: self.fwd(self.emb(self.x[("dec",)]), False), self.tok)


class StreamingTSE:
    def __init__(self, ckpt_dir, asr_path="Qwen/Qwen3-ASR-0.6B", tts_path="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                 precision="fp32", device="cuda:0", thinker_cache=1024, talker_cache=512):
        """ckpt_dir holds model.safetensors and config.json. precision "fp32" (TF32 off, as in the paper) or "bf16"."""
        from safetensors.torch import load_file
        from qwen_tts import Qwen3TTSTokenizer
        ckpt_dir, asr_path, tts_path = local_path(ckpt_dir), local_path(asr_path), local_path(tts_path)
        cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
        self.dt = torch.float32 if precision == "fp32" else torch.bfloat16
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision != "fp32"
        self.dev = torch.device(device)
        sd = load_file(os.path.join(ckpt_dir, "model.safetensors"))
        self.thinker = StreamThinker(asr_path, llm_layer=cfg["llm_layer"])
        self.thinker.thinker.load_state_dict({k[8:]: v.float() for k, v in sd.items() if k.startswith("thinker.")})
        self.thinker = self.thinker.to(self.dev, self.dt).eval()
        self.talker = StreamTalker(tts_path, feat_dim=cfg["feat_dim"], text_hidden=cfg["text_hidden"])
        missing, unexpected = self.talker.load_state_dict(
            {k[7:]: v for k, v in sd.items() if k.startswith("talker.")}, strict=False)
        # the codec, the speaker encoder and the text embedding stay as in the pretrained Qwen3-TTS model
        assert not unexpected and all(k.startswith("front.") or "text_embedding" in k for k in missing), \
            (missing[:4], unexpected[:4])
        self.talker = self.talker.to(self.dev, self.dt).eval()
        del sd
        self.max_tok = cfg.get("max_text_tokens_per_chunk", 24)
        at = self.thinker.thinker.audio_tower
        self.at, self.H = at, at.layers[0].self_attn.num_heads
        self.pos_emb = at.positional_embedding.positional_embedding.to(self.dt)
        codec = Qwen3TTSTokenizer.from_pretrained(f"{tts_path}/speech_tokenizer", device_map=device)
        self.enc_codec, self.dec_codec = StreamEncoder(codec.model), StreamDecoder(codec.model.decoder)
        self.th_run = _ThinkerRunner(self.thinker, thinker_cache, self.dt, self.dev)
        self.ta_run = _TalkerRunner(self.talker, talker_cache, self.dt, self.dev)

    def warmup(self, mix, enrollment, chunk=5, lookahead=2):
        """One pass that captures the CUDA graphs for this chunk setting, so that later timings exclude it."""
        self.extract(mix, enrollment, chunk, lookahead)

    def _sync(self):
        torch.cuda.synchronize(self.dev)
        return time.perf_counter()

    # ---------------------------------------------------------------- streaming encoder
    def _enc_layers(self, h, kv):
        at, H, L = self.at, self.H, h.shape[1]
        for li, layer in enumerate(at.layers):
            y = layer.self_attn_layer_norm(h)
            a = layer.self_attn
            q, k, v = (p(y).view(1, L, H, -1).transpose(1, 2) for p in (a.q_proj, a.k_proj, a.v_proj))
            if kv[li] is not None:
                k, v = torch.cat([kv[li][0], k], 2), torch.cat([kv[li][1], v], 2)
            kv[li] = (k, v)
            o = F.scaled_dot_product_attention(q, k, v)
            h = h + a.out_proj(o.transpose(1, 2).reshape(1, L, -1))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        return at.proj2(at.act(at.proj1(at.ln_post(h))))

    def _enc_layers_look(self, h, hr, kv):
        """Chunk tokens h (1, n, D) and lookahead tokens hr (1, r, D) attend to the cache, the chunk and hr; only the
        chunk's keys / values join the cache. Returns the chunk's outputs."""
        n = h.shape[1]
        if hr is None or hr.shape[1] == 0:
            return self._enc_layers(h, kv)
        at, H = self.at, self.H
        h = torch.cat([h, hr], 1)
        Lq = h.shape[1]
        for li, layer in enumerate(at.layers):
            y = layer.self_attn_layer_norm(h)
            a = layer.self_attn
            q, k, v = (p(y).view(1, Lq, H, -1).transpose(1, 2) for p in (a.q_proj, a.k_proj, a.v_proj))
            kc, vc = (k, v) if kv[li] is None else (torch.cat([kv[li][0], k], 2), torch.cat([kv[li][1], v], 2))
            kv[li] = (kc[:, :, :kc.shape[2] - (Lq - n)], vc[:, :, :vc.shape[2] - (Lq - n)])
            o = F.scaled_dot_product_attention(q, kc, vc)
            h = h + a.out_proj(o.transpose(1, 2).reshape(1, Lq, -1))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        return at.proj2(at.act(at.proj1(at.ln_post(h[:, :n]))))

    def _conv_window(self, mel, a, C):
        at = self.at
        lo, hi = 8 * a - CTX, 8 * (a + C)
        w = mel[:, :, max(0, lo):hi]
        w = F.pad(w, (max(0, -lo), hi - max(0, lo) - w.shape[-1]))
        h = F.gelu(at.conv2d1(w[:, None]))
        h = F.gelu(at.conv2d2(h))
        h = F.gelu(at.conv2d3(h))
        b, c, f, t = h.shape
        return at.conv_out(h.permute(0, 3, 1, 2).reshape(b, t, c * f))[:, -C:]

    def _enc_chunk(self, mix, n16, N, a, b, C, look):
        """Front-end tokens of chunk tokens a..b-1 and of up to `look` lookahead tokens, computed from the mixture
        audio available at that point."""
        lk = look if N > C else 0
        r = min(lk, N - b) if b - a == C else 0
        avail = min(n16, (b + r) * FRAME + 40)
        mel, _ = self.thinker.mel(mix[None, :avail], [avail])
        x = self._conv_window(mel.to(self.dt), a, C + lk)
        return x[:, :b - a], x[:, C:C + r], r

    # ---------------------------------------------------------------- stream
    @torch.inference_mode()
    def extract(self, mix, enrollment, chunk=5, lookahead=2):
        """mix: 16 kHz mono float32 array; enrollment: the output of prepare_enrollment. chunk = C new 80-ms frames
        per chunk (0 = offline), lookahead = L frames.
        Returns (16 kHz speech with the length of the mixture, recognized text, timing). Timing: compute time, the
        real-time factor and the first-packet latency, i.e. the arrival of the first chunk and its lookahead plus its
        computation."""
        dev, DT, th, ta = self.dev, self.dt, self.thinker, self.talker
        emb = th.thinker.model.get_input_embeddings()
        mix = torch.from_numpy(np.asarray(mix, dtype=np.float32)).to(dev)
        enr = torch.from_numpy(np.asarray(enrollment, dtype=np.float32)).to(dev)
        n16 = len(mix)
        N = -(-n16 // FRAME)
        offline = not chunk
        C = N if offline else chunk
        look = 0 if offline else lookahead
        t0 = self._sync()
        # enrollment: encoder cache and LLM prompt; talker prefix
        mel_e, Te = th.mel(enr[None], [len(enr)])
        Te = min(Te[0], ENR_TOK)
        he = th.conv(mel_e.to(DT), None)[:, :Te]
        kv = [None] * len(self.at.layers)
        enc_e = self._enc_layers(he + self.pos_emb[:Te] + self.at.enr_seg.to(DT), kv)
        pa, pb = torch.tensor(th.pre_a, device=dev), torch.tensor(th.pre_b, device=dev)
        eoc_e = emb(torch.tensor([[th.eoc]], device=dev))
        x0 = torch.cat([emb(pa), enc_e[0], emb(pb)])[None]
        TR, KR = self.ta_run, self.th_run
        KR.prefill(x0)
        enr_codes = ta.front.codes(enr[None], [len(enr)])[0]
        spk = ta.front.xvec(enr[None], [len(enr)]).to(DT)[0]
        c = ta.consts(dev)
        tpad = c[3]
        pre = ta.prefix(c, spk, enr_codes)
        assert len(pre) + N + 1 <= TR.Lt, "input too long for the talker cache"
        TR.prefill(pre[:-1][None])
        last_in = pre[-1][None]
        prep = self._sync() - t0
        self.dec_codec.reset()
        self.enc_codec.reset()
        queue, hyp = [], []
        codes = torch.zeros(N, NQ, dtype=torch.long, device=dev)
        wav, comp = [], []
        for j in range(-(-N // C)):
            a, b = j * C, min(N, (j + 1) * C)
            L = b - a
            t = self._sync()
            x, xr, r = self._enc_chunk(mix, n16, N, a, b, C, look)
            E = ENR_TOK
            xa = self._enc_layers_look(x + self.pos_emb[E + a:E + b], xr + self.pos_emb[E + b:E + b + r], kv)
            # thinker LLM: the chunk's audio tokens, then greedy text until <eoc>
            new, new_h = [], []
            assert int(KR.cpos) + L + 1 + max(self.max_tok, L) + 1 <= KR.Lk, "input too long for the thinker cache"
            xin = xa if j == 0 else torch.cat([eoc_e, xa], 1)
            hs, last, am = KR.fwd(xin, True) if offline else KR.chunk(xin, C)
            feats = torch.cat([xa[0], hs[-L:]], -1)
            for _ in range(max(self.max_tok, L)):
                nxt = int(am)
                if nxt in (th.eoc, th.im_end):
                    break
                new.append(nxt)
                new_h.append(last[0].clone())
                _, last, am = KR.decode(nxt)
            hyp += new
            queue += [(tid, hv) for tid, hv in zip(new, new_h) if tid < N_WORD]
            # talker: text track and condition of the chunk's frames, then the frames
            mc = self.enc_codec.step(mix, a * FRAME, b * FRAME, C)
            got = [queue.pop(0) if queue else (-1, None) for _ in range(L)]
            tid = torch.tensor([g[0] for g in got], device=dev)
            hid = torch.stack([g[1] if g[1] is not None else torch.zeros_like(last[0]) for g in got])
            base = ta.text_track(tid, tpad, hid) + ta.cond(feats[:L], mc[:L])
            for k in range(a, b):
                if k == 0:
                    codes[k] = TR.first(last_in + base[0][None])
                    if TR.graph is None:
                        TR.capture()
                else:
                    codes[k] = TR.next(base[k - a][None])
            wav.append(self.dec_codec.step(codes[a:b].T[None], C)[0, 0])  # 24 kHz
            comp.append(self._sync() - t)
        dur = n16 / SR
        lk = look if N > C else 0
        arrive = [min(dur, ((j + 1) * C + lk) * 0.08) + 0.0025 for j in range(len(comp))]
        ready, rdy = [], 0.0
        for aj, cj in zip(arrive, comp):
            rdy = max(aj, rdy) + cj
            ready.append(rdy)
        y = torchaudio.functional.resample(torch.cat(wav).float()[None], 24000, SR)[0].cpu().numpy()
        y = np.pad(y, (0, max(0, n16 - len(y))))[:n16]
        timing = {"duration": dur, "prepare": prep, "compute": sum(comp), "rtf": sum(comp) / dur,
                  "first_packet": ready[0]}
        return y, th.tok.decode(hyp), timing
