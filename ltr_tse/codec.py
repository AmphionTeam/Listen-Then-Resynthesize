"""Chunk-wise streaming of the Qwen3-TTS-12Hz codec: the encoder turns the mixture into codec tokens and the decoder
turns the generated codec frames into speech, one chunk at a time. Chunked processing equals one-shot processing.

Every piece of state lives in a preallocated buffer, so a chunk of C frames always runs the same kernels on the same
addresses and is replayed as a CUDA graph:
  * causal conv: state = the last p inputs; forward = conv(cat(state, x)), state <- tail
  * causal transposed conv: the overlap tail is carried into the next chunk
  * transformers: static key-value cache and explicit additive masks (encoder causal; decoder causal with the
    sliding window of its pre-transformer)
The first chunk and a partial last chunk run eagerly on the same buffers.
"""
import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache


class StaticKV(Cache):
    """Preallocated keys / values per layer; update() writes at cache_position and returns the whole buffer (an
    additive mask passed alongside hides unwritten slots)."""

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


class _Graphs:
    """Per-key CUDA graphs of fn(input buffer); restore() resets the state advanced by the two warm-up runs."""

    def __init__(self):
        self.g, self.inp, self.out = {}, {}, {}

    def run(self, key, fn, inp, save, restore):
        if key not in self.g:
            self.inp[key] = inp.clone()
            st = save()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    restore(st)
                    fn(self.inp[key])
            torch.cuda.current_stream().wait_stream(s)
            restore(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.out[key] = fn(self.inp[key])
            self.g[key] = g
            restore(st)
        self.inp[key].copy_(inp)
        self.g[key].replay()
        return self.out[key]


def _patch(mod, cls, fwd, owner):
    for m in mod.modules():
        if isinstance(m, cls):
            orig = m.forward
            m.forward = (lambda *a, m=m, orig=orig, **k: fwd(m, a[0]) if owner.on else orig(*a, **k))


class StreamEncoder:
    """16 kHz mixture -> codec tokens, chunk by chunk (equal to the offline codes)."""
    RS_L, RS_LA = 16, 16  # 16 kHz samples of left context / lookahead for the 16 -> 24 kHz resampling

    def __init__(self, codec_model, nq=16, max_frames=600):
        from transformers.models.mimi.modeling_mimi import MimiConv1d
        from torchaudio.functional.functional import _get_sinc_resample_kernel
        self.M, self.nq, self.dev = codec_model.encoder, nq, codec_model.device
        self.rk, self.rw = _get_sinc_resample_kernel(16000, 24000, 8000, device=self.dev, dtype=torch.float32)
        self.on, self.st, self.first = False, {}, True
        _patch(self.M.encoder, MimiConv1d, self._conv, self)
        _patch(self.M.downsample, MimiConv1d, self._conv, self)
        self.p = {id(m): int(m.padding_total) for m in list(self.M.encoder.modules()) + [self.M.downsample]
                  if isinstance(m, MimiConv1d)}
        tr = self.M.encoder_transformer
        c = tr.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.Lk = 2 * max_frames  # the encoder transformer runs at 25 Hz
        self.kv = StaticKV(len(tr.layers), c.num_key_value_heads, hd, self.Lk, self.M.dtype, self.dev)
        self.ar = torch.arange(self.Lk, device=self.dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.G = _Graphs()

    def reset(self):
        self.first = True
        self.pos.zero_()

    def _conv(self, m, x):
        k = id(m)
        p = self.p[k]
        if self.first:  # initial state as the one-shot causal padding: zeros / replicate of the first sample
            init = x[..., :1].expand(-1, -1, p) if m.pad_mode == "replicate" else x.new_zeros(x.shape[0], x.shape[1], p)
            if k not in self.st:
                self.st[k] = init.clone()
            else:
                self.st[k].copy_(init)
        xx = torch.cat([self.st[k], x], -1) if p else x
        if p:
            self.st[k].copy_(xx[..., xx.shape[-1] - p:])
        return m.conv(xx)

    def _resample(self, x):
        n = x.shape[-1]
        y = F.conv1d(F.pad(x[None], (self.rw, self.rw + 2))[:, None], self.rk, stride=2)
        return y.transpose(1, 2).reshape(-1)[: -(-3 * n // 2)]

    def _core(self, y):
        M = self.M
        self.on = True
        try:
            h = M.encoder(y, padding_cache=None).transpose(1, 2)
            q = h.shape[1]
            pos = self.pos + torch.arange(q, device=self.dev)
            m = torch.where(self.ar[None] <= pos[:, None], 0.0, torch.finfo(h.dtype).min).to(h.dtype)[None, None]
            for layer in M.encoder_transformer.layers:
                h = layer(h, attention_mask=m, position_ids=pos[None], past_key_values=self.kv, cache_position=pos)[0]
            self.pos.add_(q)
            h = M.downsample(h.transpose(1, 2), padding_cache=None)
            return M.quantizer.encode(h, M.config.num_quantizers).transpose(0, 1)[0, :self.nq].T.long()
        finally:
            self.on = False

    def _save(self):
        return self.pos.clone(), {k: v.clone() for k, v in self.st.items()}

    def _restore(self, s):
        self.pos.copy_(s[0])
        for k, v in s[1].items():
            self.st[k].copy_(v)

    @torch.inference_mode()
    def step(self, mix, a, b, C):
        """mix (n,) 16 kHz (reads samples < b + RS_LA), [a, b) whole 1280-sample frames -> codes ((b - a) / 1280, nq)."""
        s, e = max(0, a - self.RS_L), min(len(mix), b + self.RS_LA)
        y = self._resample(mix[s:e].float())
        o, m = (a - s) * 3 // 2, (b - a) * 3 // 2
        y = F.pad(y[o:o + m], (0, max(0, o + m - len(y))))[None, None].to(self.M.dtype)
        if self.first or (b - a) != C * 1280:
            out = self._core(y)
            self.first = False
            return out
        return self.G.run(("enc", C), self._core, y, self._save, self._restore).clone()


class StreamDecoder:
    """Codec frames -> 24 kHz speech, chunk by chunk (equal to one-shot decoding up to rounding)."""

    def __init__(self, dec, max_frames=600):
        from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as Q
        self.dec, self.dev = dec, next(dec.parameters()).device
        self.on, self.st, self.first = False, {}, True
        _patch(dec, Q.Qwen3TTSTokenizerV2CausalConvNet, self._conv, self)
        _patch(dec, Q.Qwen3TTSTokenizerV2CausalTransConvNet, self._tconv, self)
        tr = dec.pre_transformer
        c = tr.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.win = c.sliding_window
        self.Lk = max_frames
        dt = next(tr.parameters()).dtype
        self.kv = StaticKV(c.num_hidden_layers, c.num_key_value_heads, hd, self.Lk, dt, self.dev)
        self.ar = torch.arange(self.Lk, device=self.dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.G = _Graphs()

    def reset(self):
        self.first = True
        self.pos.zero_()

    def _conv(self, m, x):
        p, k = m.padding, id(m)
        if self.first:
            if k not in self.st:
                self.st[k] = x.new_zeros(x.shape[0], x.shape[1], p)
            else:
                self.st[k].zero_()
        xx = torch.cat([self.st[k], x], -1)
        self.st[k].copy_(xx[..., xx.shape[-1] - p:])
        return m.conv(xx).contiguous()

    def _tconv(self, m, x):
        y = m.conv(x)
        s, k = m.conv.stride[0], id(m)
        keep = x.shape[-1] * s
        t = y.shape[-1] - keep
        b = m.conv.bias[None, :, None] if m.conv.bias is not None else y.new_zeros(1, y.shape[1], 1)
        if self.first:
            if k not in self.st:
                self.st[k] = b.expand(y.shape[0], -1, t).clone()
            else:
                self.st[k].copy_(b.expand(y.shape[0], -1, t))
        head = torch.cat([y[..., :t] + self.st[k] - b, y[..., t:keep]], -1)
        self.st[k].copy_(y[..., keep:])
        return head.contiguous()

    def _core(self, codes):
        d = self.dec
        self.on = True
        try:
            h = d.quantizer.decode(codes)
            h = d.pre_conv(h).transpose(1, 2)
            q = h.shape[1]
            pos = self.pos + torch.arange(q, device=self.dev)
            ok = self.ar[None] <= pos[:, None]
            neg = torch.finfo(h.dtype).min
            full = torch.where(ok, 0.0, neg).to(h.dtype)[None, None]
            slide = torch.where(ok & (self.ar[None] > pos[:, None] - self.win), 0.0, neg).to(h.dtype)[None, None]
            h = d.pre_transformer(inputs_embeds=h, position_ids=pos[None], cache_position=pos, past_key_values=self.kv,
                                  use_cache=True, attention_mask={"full_attention": full, "sliding_attention": slide}).last_hidden_state
            self.pos.add_(q)
            h = h.permute(0, 2, 1)
            for blocks in d.upsample:
                for block in blocks:
                    h = block(h)
            for block in d.decoder:
                h = block(h)
            return h.clamp(min=-1, max=1)
        finally:
            self.on = False

    def _save(self):
        return self.pos.clone(), {k: v.clone() for k, v in self.st.items()}

    def _restore(self, s):
        self.pos.copy_(s[0])
        for k, v in s[1].items():
            self.st[k].copy_(v)

    @torch.inference_mode()
    def step(self, codes, C):
        """codes (1, 16, L) -> speech (1, 1, L * 1920) at 24 kHz."""
        if self.first or codes.shape[-1] != C:
            out = self._core(codes)
            self.first = False
            return out
        return self.G.run(("dec", C), self._core, codes, self._save, self._restore).clone()
