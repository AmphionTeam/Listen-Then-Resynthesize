"""Talker: a codec language model initialized from Qwen3-TTS-12Hz-0.6B-Base. It emits the target speaker's
16-codebook 12.5 Hz codec frames, one frame per mixture frame (output length = mixture length).

Input at the position that predicts output frame k (summed tracks):
  codec track: sum of the 16 codebook embeddings of output frame k-1 (the prefix end for k = 0)
  text track : the next queued thinker text token with its predictive state, else the padding token. Tokens the
               thinker emits for chunk j join a FIFO queue at frame j*C, and one token leaves per frame.
  condition  : feat_proj(thinker features of frame k) + mix_proj(mixture codec embedding of frame k).
Prefix (the pretrained voice-cloning layout without text): role tokens, [think, think_bos, english, think_eos,
speaker embedding, pad], codec bos and the codec frames of the enrollment.
"""
import torch
import torch.nn as nn
import torchaudio

NQ, V = 16, 2048  # codebooks per frame, codebook size


class Frontend(nn.Module):
    """Frozen Qwen3-TTS codec encoder and speaker encoder (mixture codes, enrollment codes, speaker embedding)."""

    def __init__(self, tts):
        super().__init__()
        self.codec = tts.model.speech_tokenizer.model
        self.spk_enc = tts.model.speaker_encoder
        self.requires_grad_(False)

    @torch.no_grad()
    def codes(self, w16, n16):
        """(B, N) 16 kHz -> list of (ceil(n / 1280), 16) codec frames."""
        y = torchaudio.functional.resample(w16.float(), 16000, 24000)
        n24 = [-(-int(n) * 3 // 2) for n in n16]
        y = y[:, :max(n24)]
        mask = torch.zeros_like(y, dtype=torch.long)
        for i, n in enumerate(n24):
            mask[i, :n] = 1
            y[i, n:] = 0
        out, step = [], 8
        for a in range(0, len(n16), step):
            c = self.codec.encode(y[a:a + step].to(self.codec.dtype), mask[a:a + step], return_dict=True).audio_codes
            out += [x.long() for x in c]
        return [c[: -(-int(n) // 1280)] for c, n in zip(out, n16)]

    @torch.no_grad()
    def xvec(self, w16, n16):
        """Speaker embeddings, batched over items of equal length (no padding)."""
        from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
        y = torchaudio.functional.resample(w16.float(), 16000, 24000)
        groups = {}
        for i, n in enumerate(n16):
            groups.setdefault(-(-int(n) * 3 // 2), []).append(i)
        out = [None] * len(n16)
        for n24, idx in groups.items():
            mel = mel_spectrogram(y[idx, :n24].clamp(-1, 1), n_fft=1024, num_mels=128,
                                  sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
            e = self.spk_enc(mel.to(next(self.spk_enc.parameters()).dtype))
            for j, i in enumerate(idx):
                out[i] = e[j]
        return torch.stack(out).float()


class StreamTalker(nn.Module):
    def __init__(self, tts_path, feat_dim=2048, text_hidden=1024):
        super().__init__()
        from qwen_tts import Qwen3TTSModel
        tts = Qwen3TTSModel.from_pretrained(tts_path, device_map="cpu", dtype=torch.float32, attn_implementation="sdpa")
        self.talker = tts.model.talker
        self.cfg = tts.model.config
        self.front = Frontend(tts)
        tc = self.cfg.talker_config
        H = tc.hidden_size
        self.ids = {"think": tc.codec_think_id, "think_bos": tc.codec_think_bos_id, "think_eos": tc.codec_think_eos_id,
                    "english": tc.codec_language_id["english"], "pad": tc.codec_pad_id, "bos": tc.codec_bos_id}
        self.tts_ids = [self.cfg.tts_bos_token_id, self.cfg.tts_eos_token_id, self.cfg.tts_pad_token_id]
        self.role_ids = [self.cfg.im_start_token_id, self.cfg.assistant_token_id, 198]
        self.feat_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, H), nn.SiLU(), nn.Linear(H, H))
        self.mix_proj = nn.Linear(H, H)
        self.text_hproj = nn.Sequential(nn.LayerNorm(text_hidden), nn.Linear(text_hidden, H))
        del tts

    def codec_sum(self, codes):
        e = self.talker.model.codec_embedding(codes[..., 0])
        for i in range(1, NQ):
            e = e + self.talker.code_predictor.model.codec_embedding[i - 1](codes[..., i])
        return e

    def text_embed(self, ids):
        return self.talker.text_projection(self.talker.model.text_embedding(ids))

    def consts(self, dev):
        cid = lambda names: torch.tensor([self.ids[n] for n in names], device=dev)
        role = self.text_embed(torch.tensor(self.role_ids, device=dev))
        tbos, teos, tpad = self.text_embed(torch.tensor(self.tts_ids, device=dev))
        tags = self.talker.model.codec_embedding(cid(["think", "think_bos", "english", "think_eos"]))
        cpad, cbos = self.talker.model.codec_embedding(cid(["pad", "bos"]))
        return role, tbos, teos, tpad, tags, cpad, cbos

    def prefix(self, c, spk, enr):
        """(L_p, H); its last position predicts output frame 0."""
        role, tbos, teos, tpad, tags, cpad, cbos = c
        pre = torch.cat([tags, spk[None].to(tags.dtype), cpad[None]]) + torch.cat([tpad.expand(5, -1), tbos[None]])
        cod = torch.cat([cbos[None], self.codec_sum(enr)]) + tpad
        return torch.cat([role, pre, cod])

    def cond(self, feat, mix):
        return self.feat_proj(feat) + self.mix_proj(self.codec_sum(mix))

    def text_track(self, ids, tpad, hid):
        """ids (n,) with -1 = padding token; hid (n, text_hidden) predictive states of the thinker."""
        ids = torch.as_tensor(ids, device=tpad.device)
        e = self.text_embed(ids.clamp(min=0)) + self.text_hproj(hid.to(tpad.dtype))
        return torch.where((ids >= 0)[:, None], e, tpad)
