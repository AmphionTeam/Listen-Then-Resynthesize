"""Thinker: an enrollment-conditioned streaming speech recognizer initialized from Qwen3-ASR-0.6B.

The mixture arrives in chunks of C audio tokens (one token = 80 ms); C = None means offline. Everything computed for
chunk c uses audio up to the end of chunk c plus L lookahead tokens of the next chunk, so the chunk size is
(C + L) x 80 ms.
  - log-mel: Whisper features, with the "max - 8" floor taken over the running (causal) maximum.
  - convolutional front-end: per chunk, on [16 mel frames of left context | chunk | L lookahead tokens].
  - encoder: [enrollment | mixture] in one sequence. A mixture token attends to the enrollment, its own chunk and all
    earlier chunks. With lookahead, chunk c also gets a copy R_c of the first L tokens of chunk c+1 that only chunk c
    attends to, so every encoder output equals that of a chunk-wise streaming encoder.
  - LLM: after a prompt holding the enrollment tokens, the audio tokens of each chunk are followed by that chunk's
    text and an end-of-chunk token <eoc>.
Features for the talker: the encoder output and LLM layer `llm_layer` at the mixture positions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

EOC = "<|fim_pad|>"
CTX = 16  # mel frames of left context for the convolutional front-end
ENR_TOK = 64  # encoder slots for the (<= 5 s) enrollment
N_WORD = 151643  # token ids below this are ordinary text tokens, shared with the Qwen3-TTS talker vocabulary


class StreamThinker(nn.Module):
    def __init__(self, asr_path, llm_layer=14):
        super().__init__()
        from qwen_asr import Qwen3ASRModel
        m = Qwen3ASRModel.from_pretrained(asr_path, dtype=torch.float32, device_map="cpu")
        self.thinker = m.model.thinker
        self.tok = m.processor.tokenizer
        fe = m.processor.feature_extractor
        self.register_buffer("mel_fb", torch.from_numpy(np.asarray(fe.mel_filters, dtype=np.float32)), persistent=False)
        self.register_buffer("window", torch.hann_window(fe.n_fft), persistent=False)
        self.n_fft, self.hop = fe.n_fft, fe.hop_length
        self.llm_layer = llm_layer
        self.look = 0  # lookahead tokens per chunk (streaming only)
        at = self.thinker.audio_tower
        at.enr_seg = nn.Parameter(torch.zeros(at.config.d_model))  # enrollment segment vector
        t = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        self.pre_a = t("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>")
        self.pre_b = t("<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>")
        self.eoc = self.tok.convert_tokens_to_ids(EOC)
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        del m

    def mel(self, wav, n16):
        """wav (B, N) 16 kHz (zero padded), n16 lengths -> log-mel (B, 128, 8 T), token counts T_b = ceil(n / 1280)."""
        T = [-(-int(n) // 1280) for n in n16]
        Tm = max(T)
        x = F.pad(wav, (0, Tm * 1280 - wav.shape[1])) if wav.shape[1] < Tm * 1280 else wav[:, :Tm * 1280]
        st = torch.stft(x.float(), self.n_fft, self.hop, window=self.window.float(), return_complex=True)
        mag = st[..., :-1].abs() ** 2
        logm = torch.clamp(self.mel_fb.float().T @ mag, min=1e-10).log10()
        run = logm.amax(1).cummax(-1).values  # causal running maximum over time
        logm = torch.maximum(logm, (run - 8.0)[:, None])
        return (logm + 4.0) / 4.0, T

    def conv(self, mel, C, look=0):
        """mel (B, 128, 8 Tm) -> front-end tokens (B, Tm, D), computed per chunk of C tokens with CTX mel frames of
        left context (C None: one window). With look = L > 0 also returns the lookahead tokens of every chunk."""
        at = self.thinker.audio_tower
        B, _, n = mel.shape
        Tm = n // 8
        C = Tm if C is None or C >= Tm else C
        nC = -(-Tm // C)
        L = look
        x = F.pad(mel, (CTX, nC * C * 8 + 8 * L - n))
        w = x.unfold(-1, 8 * (C + L) + CTX, 8 * C)
        w = w.permute(0, 2, 1, 3).reshape(B * nC, 1, mel.shape[1], 8 * (C + L) + CTX)
        h = F.gelu(at.conv2d1(w))
        h = F.gelu(at.conv2d2(h))
        h = F.gelu(at.conv2d3(h))
        b, c, f, t = h.shape
        h = at.conv_out(h.permute(0, 3, 1, 2).reshape(b, t, c * f))
        hc = h[:, t - L - C:t - L].reshape(B, nC * C, -1)[:, :Tm]
        if not L:
            return hc
        return hc, h[:, t - L:].reshape(B, nC * L, -1)

    def encode(self, mel, T, C, mel_e, Te):
        """Enrollment-conditioned block-causal encoder -> (mixture (B, Tm, D), enrollment (B, ENR_TOK, D))."""
        at = self.thinker.audio_tower
        dev = mel.device
        Tm = mel.shape[-1] // 8
        Cc = Tm if C is None or C >= Tm else C
        L = self.look if Cc < Tm else 0
        nC = -(-Tm // Cc)
        hm = self.conv(mel, C, L)
        if L:
            hm, hr = hm
        he = self.conv(mel_e, None)
        E = ENR_TOK
        he = F.pad(he, (0, 0, 0, max(0, E - he.shape[1])))[:, :E]
        pos = at.positional_embedding.positional_embedding.to(hm.dtype)
        parts = [he + pos[:E] + at.enr_seg.to(hm.dtype), hm + pos[E:E + Tm]]
        ci = [torch.full((E,), -1, device=dev), torch.arange(Tm, device=dev) // Cc]
        if L:  # R_c: copies of tokens (c+1)C .. (c+1)C+L-1 at their own positions, chunk id c
            pr = ((torch.arange(nC, device=dev)[:, None] + 1) * Cc + torch.arange(L, device=dev)[None]).reshape(-1)
            parts.append(hr + pos[(E + pr).clamp(max=pos.shape[0] - 1)])
            ci.append(torch.arange(nC, device=dev).repeat_interleave(L))
        h = torch.cat(parts, 1)
        ci = torch.cat(ci)
        B, Ltot = h.shape[:2]
        isr = torch.arange(Ltot, device=dev) >= E + Tm
        allow = (~isr[None, :] & (ci[None, :] <= ci[:, None])) | (isr[None, :] & (ci[None, :] == ci[:, None]))
        ar = torch.arange(Ltot, device=dev)[None]
        te = torch.tensor([min(t, E) for t in Te], device=dev)[:, None]
        tm = torch.tensor(T, device=dev)[:, None]
        valid = (ar < te) | ((ar >= E) & (ar < E + tm))
        if L:
            valid = valid | (isr[None] & (torch.cat([torch.zeros(E + Tm, dtype=torch.long, device=dev), pr])[None] < tm))
        mask = (allow[None] & valid[:, None, :])[:, None]
        H = at.layers[0].self_attn.num_heads
        for layer in at.layers:
            y = layer.self_attn_layer_norm(h)
            a = layer.self_attn
            q, k, v = (p(y).view(B, Ltot, H, -1).transpose(1, 2) for p in (a.q_proj, a.k_proj, a.v_proj))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            h = h + a.out_proj(o.transpose(1, 2).reshape(B, Ltot, -1))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        out = at.proj2(at.act(at.proj1(at.ln_post(h))))
        return out[:, E:E + Tm], out[:, :E]
