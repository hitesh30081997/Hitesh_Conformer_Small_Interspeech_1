"""
Conformer-CTC-Small encoder  +  NeMo SLURP Transformer decoder  (end-to-end SLU).

The decoder is a line-by-line PyTorch re-implementation of NeMo's
TransformerEmbedding / TransformerDecoder (post-LN) / TokenClassifier as used in
`slu_conformer_transformer_large_slurp`, so it has no hidden NeMo API coupling.
NeMo is only used to download/load the pretrained ASR model.
"""
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import SLUConfig

NEG_INF = -10000.0  # NeMo's additive mask value


# ----------------------------------------------------------------------------- utils
def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B,) -> (B, T) bool, True = valid position."""
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


# ----------------------------------------------------------------------------- SpecAugment
class SpecAugment(nn.Module):
    """Same parameters/semantics as nemo SpectrogramAugmentation (freq + time masks)."""

    def __init__(self, freq_masks=2, time_masks=10, freq_width=27, time_width=0.05):
        super().__init__()
        self.freq_masks, self.time_masks = freq_masks, time_masks
        self.freq_width, self.time_width = freq_width, time_width

    @torch.no_grad()
    def forward(self, spec: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # spec: (B, F, T)
        if not self.training:
            return spec
        spec = spec.clone()
        B, Fdim, _ = spec.shape
        for b in range(B):
            T = int(lengths[b])
            for _ in range(self.freq_masks):
                w = int(torch.randint(0, self.freq_width + 1, (1,)))
                f0 = int(torch.randint(0, max(1, Fdim - w), (1,)))
                spec[b, f0:f0 + w, :] = 0.0
            tw = max(1, int(self.time_width * T)) if isinstance(self.time_width, float) else self.time_width
            for _ in range(self.time_masks):
                w = int(torch.randint(0, tw + 1, (1,)))
                t0 = int(torch.randint(0, max(1, T - w), (1,)))
                spec[b, :, t0:t0 + w] = 0.0
        return spec


# ----------------------------------------------------------------------------- NeMo-style decoder
class FixedPositionalEncoding(nn.Module):
    def __init__(self, hidden_size: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, hidden_size)
        pos = torch.arange(0.0, max_len).unsqueeze(1)
        div = torch.exp((-math.log(10000.0) / hidden_size) * torch.arange(0.0, hidden_size, 2))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe.div_(math.sqrt(hidden_size))  # as in NeMo
        self.register_buffer("pos_enc", pe, persistent=False)

    def forward(self, position_ids):
        return F.embedding(position_ids, self.pos_enc)


class TransformerEmbedding(nn.Module):
    """token emb + fixed sinusoidal pos emb + token-type emb -> LayerNorm -> dropout"""

    def __init__(self, vocab_size, hidden_size, max_len=512, num_token_types=1, dropout=0.0):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = FixedPositionalEncoding(hidden_size, max_len)
        self.token_type_embedding = nn.Embedding(num_token_types, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ids):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device).unsqueeze(0).expand(B, L)
        x = self.token_embedding(ids) + self.position_embedding(pos)
        x = x + self.token_type_embedding(torch.zeros_like(ids))
        return self.dropout(self.layer_norm(x))


class MultiHeadAttention(nn.Module):
    """NeMo MultiHeadAttention: q/k pre-divided by d_head**0.25, additive -10000 mask."""

    def __init__(self, hidden, heads, score_dropout=0.0, layer_dropout=0.0):
        super().__init__()
        assert hidden % heads == 0, "hidden size must be divisible by heads"
        self.h, self.dh = heads, hidden // heads
        self.scale = math.sqrt(math.sqrt(self.dh))
        self.query_net = nn.Linear(hidden, hidden)
        self.key_net = nn.Linear(hidden, hidden)
        self.value_net = nn.Linear(hidden, hidden)
        self.out_projection = nn.Linear(hidden, hidden)
        self.attn_dropout = nn.Dropout(score_dropout)
        self.layer_dropout = nn.Dropout(layer_dropout)

    def _split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)

    def forward(self, q, k, v, additive_mask):
        Q = self._split(self.query_net(q)) / self.scale
        K = self._split(self.key_net(k)) / self.scale
        V = self._split(self.value_net(v))
        scores = Q @ K.transpose(-1, -2)
        if additive_mask is not None:
            scores = scores + additive_mask.to(scores.dtype)
        p = self.attn_dropout(torch.softmax(scores, dim=-1))
        ctx = (p @ V).transpose(1, 2).reshape(q.size(0), q.size(1), -1)
        return self.layer_dropout(self.out_projection(ctx))


class PositionWiseFF(nn.Module):
    def __init__(self, hidden, inner, dropout=0.0):
        super().__init__()
        self.dense_in = nn.Linear(hidden, inner)
        self.dense_out = nn.Linear(inner, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.dense_out(F.relu(self.dense_in(x))))


class TransformerDecoderBlock(nn.Module):
    """Post-LN: SelfAttn->+res->LN -> CrossAttn->+res->LN -> FFN->+res->LN (NeMo pre_ln=False)."""

    def __init__(self, hidden, inner, heads, score_do, layer_do, ffn_do):
        super().__init__()
        self.first_sub_layer = MultiHeadAttention(hidden, heads, score_do, layer_do)
        self.layer_norm_1 = nn.LayerNorm(hidden, eps=1e-5)
        self.second_sub_layer = MultiHeadAttention(hidden, heads, score_do, layer_do)
        self.layer_norm_2 = nn.LayerNorm(hidden, eps=1e-5)
        self.third_sub_layer = PositionWiseFF(hidden, inner, ffn_do)
        self.layer_norm_3 = nn.LayerNorm(hidden, eps=1e-5)

    def forward(self, x, self_mask, enc, enc_mask):
        x = self.layer_norm_1(self.first_sub_layer(x, x, x, self_mask) + x)
        x = self.layer_norm_2(self.second_sub_layer(x, enc, enc, enc_mask) + x)
        return self.layer_norm_3(self.third_sub_layer(x) + x)


class TransformerDecoder(nn.Module):
    def __init__(self, num_layers, hidden, inner, heads, score_do=0.0, layer_do=0.0, ffn_do=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerDecoderBlock(hidden, inner, heads, score_do, layer_do, ffn_do) for _ in range(num_layers)]
        )

    @staticmethod
    def build_masks(dec_mask: torch.Tensor, enc_mask: torch.Tensor):
        # dec_mask/enc_mask: (B, L)/(B, T) bool valid
        L = dec_mask.size(1)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dec_mask.device))
        self_ok = causal[None, None] & dec_mask[:, None, None, :]
        self_add = (~self_ok).float() * NEG_INF                      # (B,1,L,L)
        cross_add = (~enc_mask[:, None, None, :]).float() * NEG_INF  # (B,1,1,T)
        return self_add, cross_add

    def forward(self, dec_states, dec_mask, enc_states, enc_mask):
        self_add, cross_add = self.build_masks(dec_mask, enc_mask)
        x = dec_states
        for layer in self.layers:
            x = layer(x, self_add, enc_states, cross_add)
        return x


class TokenClassifier(nn.Module):
    """NeMo TokenClassifier with num_layers=1 == single Linear + log_softmax."""

    def __init__(self, hidden, num_classes):
        super().__init__()
        self.mlp = nn.Linear(hidden, num_classes)

    def forward(self, x):
        return torch.log_softmax(self.mlp(x).float(), dim=-1)


# ----------------------------------------------------------------------------- full model
class ConformerSLU(nn.Module):
    def __init__(self, cfg: SLUConfig, vocab_size: int, pad_id: int, bos_id: int, eos_id: int,
                 asr_model=None):
        super().__init__()
        self.cfg = cfg
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id

        if asr_model is None:
            import nemo.collections.asr as nemo_asr
            asr_model = nemo_asr.models.ASRModel.from_pretrained(cfg.pretrained_asr, map_location="cpu")

        # pretrained pieces (we keep references to sub-modules only)
        self.preprocessor = asr_model.preprocessor
        self.encoder = asr_model.encoder
        self.ctc_head = asr_model.decoder                     # frozen forever
        self._asr_tokenizer = asr_model.tokenizer             # plain attribute, not a module
        self.ctc_blank = asr_model.decoder.num_classes_with_blank - 1
        enc_dim = int(asr_model.cfg.encoder.d_model)          # 176 for conformer-ctc-small

        self.spec_augment = SpecAugment(cfg.freq_masks, cfg.time_masks, cfg.freq_width, cfg.time_width)

        hid = cfg.decoder_hidden or enc_dim
        self.bridge = nn.Identity() if hid == enc_dim else nn.Sequential(nn.Linear(enc_dim, hid),
                                                                         nn.LayerNorm(hid, eps=1e-5))
        self.embedding = TransformerEmbedding(vocab_size, hid, cfg.max_seq_len, 1, cfg.embedding_dropout)
        self.decoder = TransformerDecoder(cfg.decoder_layers, hid, cfg.decoder_inner, cfg.decoder_heads,
                                          cfg.attn_score_dropout, cfg.attn_layer_dropout, cfg.ffn_dropout)
        self.classifier = TokenClassifier(hid, vocab_size)

        self.trainable_enc_layers: List[int] = []
        self.set_stage(0)

    # ------------------------------------------------------------------ freezing
    @property
    def n_enc_layers(self) -> int:
        return len(self.encoder.layers)

    def stage_layer_ids(self, stage: int) -> Tuple[List[int], List[int]]:
        """returns (last_layer_ids, extra_layer_ids) trainable at a given stage"""
        L = self.n_enc_layers
        last = [L - 1] if stage >= 1 else []
        extra = list(range(L - 1 - self.cfg.n_extra_layers, L - 1)) if stage >= 2 else []
        return last, extra

    def set_stage(self, stage: int):
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.ctc_head.parameters():
            p.requires_grad = False
        for p in self.preprocessor.parameters():
            p.requires_grad = False
        last, extra = self.stage_layer_ids(stage)
        self.trainable_enc_layers = last + extra
        for i in self.trainable_enc_layers:
            for p in self.encoder.layers[i].parameters():
                p.requires_grad = True
        self.stage = stage
        self.train(self.training)  # re-apply BN/dropout modes

    def train(self, mode: bool = True):
        super().train(mode)
        # frozen parts stay in eval: BatchNorm stats in conv modules and dropout untouched
        self.encoder.eval()
        self.ctc_head.eval()
        if mode:
            for i in self.trainable_enc_layers:
                self.encoder.layers[i].train()
        return self

    def param_groups(self):
        dec = [p for n, p in self.named_parameters()
               if n.split(".")[0] in ("bridge", "embedding", "decoder", "classifier")]
        last, extra = self.stage_layer_ids(2)
        g_last = [p for i in last for p in self.encoder.layers[i].parameters()]
        g_extra = [p for i in extra for p in self.encoder.layers[i].parameters()]
        return dec, g_last, g_extra

    # ------------------------------------------------------------------ encoder
    def encode(self, audio, audio_len):
        with torch.no_grad():
            feats, feat_len = self.preprocessor(input_signal=audio, length=audio_len)
            feats = self.spec_augment(feats, feat_len)
        if self.stage == 0 or not self.training:
            with torch.no_grad():
                enc, enc_len = self.encoder(audio_signal=feats, length=feat_len)
        else:
            enc, enc_len = self.encoder(audio_signal=feats, length=feat_len)
        return enc, enc_len  # (B, D, T), (B,)

    def ctc_log_probs(self, enc):
        return self.ctc_head(encoder_output=enc)  # (B, T, V+1)

    # ------------------------------------------------------------------ training forward
    def forward(self, audio, audio_len, tgt, tgt_len):
        """tgt = [bos, ..., eos] padded. Returns decoder log-probs, enc, enc_len."""
        enc, enc_len = self.encode(audio, audio_len)
        mem = self.bridge(enc.transpose(1, 2))                # (B, T, H)
        mem_mask = lengths_to_mask(enc_len, mem.size(1))
        dec_in = tgt[:, :-1]
        dec_mask = lengths_to_mask(tgt_len - 1, dec_in.size(1))
        h = self.decoder(self.embedding(dec_in), dec_mask, mem, mem_mask)
        return self.classifier(h), enc, enc_len

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def _memory(self, audio, audio_len):
        enc, enc_len = self.encode(audio, audio_len)
        mem = self.bridge(enc.transpose(1, 2))
        return enc, enc_len, mem, lengths_to_mask(enc_len, mem.size(1))

    @torch.no_grad()
    def _step(self, ys, mem, mem_mask):
        dec_mask = torch.ones_like(ys, dtype=torch.bool)
        h = self.decoder(self.embedding(ys), dec_mask, mem, mem_mask)
        return self.classifier(h[:, -1])  # (N, V)

    @torch.no_grad()
    def greedy(self, audio, audio_len, max_len=None):
        max_len = max_len or self.cfg.max_seq_len
        _, _, mem, mem_mask = self._memory(audio, audio_len)
        B = mem.size(0)
        ys = torch.full((B, 1), self.bos_id, dtype=torch.long, device=mem.device)
        scores = torch.zeros(B, device=mem.device)
        done = torch.zeros(B, dtype=torch.bool, device=mem.device)
        lengths = torch.zeros(B, device=mem.device)
        for _ in range(max_len - 1):
            lp = self._step(ys, mem, mem_mask)
            best_lp, nxt = lp.max(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
            scores += torch.where(done, torch.zeros_like(best_lp), best_lp)
            lengths += (~done).float()
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == self.eos_id
            if done.all():
                break
        out = []
        for b in range(B):
            seq = [t for t in ys[b, 1:].tolist() if t not in (self.pad_id,)]
            if self.eos_id in seq:
                seq = seq[:seq.index(self.eos_id)]
            out.append((seq, float(scores[b]), float(scores[b] / max(lengths[b], 1))))
        return out

    @torch.no_grad()
    def beam_search(self, audio, audio_len, beam=4, nbest=4, len_pen=0.0, max_len=200):
        """Per-utterance beam search. Returns, for each utterance, an n-best list of
        (token_ids, total_logprob, avg_logprob) sorted best-first."""
        enc, enc_len, mem_all, mask_all = self._memory(audio, audio_len)
        results = []
        for b in range(mem_all.size(0)):
            mem, mmask = mem_all[b:b + 1], mask_all[b:b + 1]
            beams = [([self.bos_id], 0.0)]
            finished = []
            for _ in range(max_len):
                ys = torch.tensor([s for s, _ in beams], device=mem.device)
                lp = self._step(ys, mem.expand(len(beams), -1, -1), mmask.expand(len(beams), -1))
                cand = []
                topv, topi = lp.topk(beam, dim=-1)
                for k, (seq, sc) in enumerate(beams):
                    for v, i in zip(topv[k].tolist(), topi[k].tolist()):
                        cand.append((seq + [i], sc + v))
                cand.sort(key=lambda x: x[1], reverse=True)
                beams = []
                for seq, sc in cand:
                    if seq[-1] == self.eos_id:
                        finished.append((seq, sc))
                    else:
                        beams.append((seq, sc))
                    if len(beams) == beam:
                        break
                if len(finished) >= nbest and (not beams or max(s for _, s in finished) > beams[0][1]):
                    break
                if not beams:
                    break
            finished += beams  # unfinished hypotheses as fallback

            def norm(item):
                seq, sc = item
                L = len(seq) - 1
                return sc / (((5 + L) / 6) ** len_pen) if len_pen else sc

            finished.sort(key=norm, reverse=True)
            nb = []
            for seq, sc in finished[:nbest]:
                toks = [t for t in seq[1:] if t != self.eos_id]
                nb.append((toks, sc, sc / max(len(seq) - 1, 1)))
            results.append(nb)
        return results, enc, enc_len

    @torch.no_grad()
    def ctc_transcripts(self, enc, enc_len) -> List[str]:
        """Greedy CTC transcript from the (frozen) pretrained CTC head."""
        lp = self.ctc_log_probs(enc)
        ids = lp.argmax(-1)
        out = []
        for b in range(ids.size(0)):
            prev, toks = None, []
            for t in ids[b, : int(enc_len[b])].tolist():
                if t != prev and t != self.ctc_blank:
                    toks.append(t)
                prev = t
            out.append(self._asr_tokenizer.ids_to_text(toks))
        return out
