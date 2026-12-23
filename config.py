"""
All hyper-parameters in one place.

Decoder / embedding / classifier values are copied from NVIDIA NeMo's
`examples/slu/speech_intent_slot/configs/conformer_transformer_large_bpe.yaml`
(the config behind `slu_conformer_transformer_large_slurp`):

    embedding : TransformerEmbedding, max_sequence_length=512, num_token_types=1,
                embedding_dropout=0.0, learn_positional_encodings=False (sinusoidal)
    decoder   : TransformerDecoder, num_layers=3, hidden_size=512 (= Conformer-Large d_model),
                inner_size=2048, num_attention_heads=8, all dropouts 0.0, post-LN, ReLU
    classifier: TokenClassifier, num_layers=1, log_softmax=True
    tokenizer : SentencePiece unigram on the semantics strings, vocab 58 (incl. pad/bos/eos)
    optim     : AdamW, lr 3e-4, betas (0.9, 0.98), wd 0, cosine, 2000 warm-up steps, min_lr 1e-5
    specaug   : freq_masks=2, time_masks=10, freq_width=27, time_width=0.05

Conformer-CTC-Small has d_model=176, so a Linear(176 -> 512) "bridge" feeds the
encoder states into the unchanged 512-wide decoder. Set `decoder_hidden=None` to
build the decoder at the encoder width instead (what NeMo itself would do).
"""
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class SLUConfig:
    # ---------------- pretrained encoder ----------------
    pretrained_asr: str = "stt_en_conformer_ctc_small"
    sample_rate: int = 16000

    # ---------------- decoder (NeMo SLURP-large values) ----------------
    decoder_hidden: Optional[int] = 512          # None -> use encoder d_model (176)
    decoder_layers: int = 3
    decoder_inner: int = 2048
    decoder_heads: int = 8
    attn_score_dropout: float = 0.0
    attn_layer_dropout: float = 0.0
    ffn_dropout: float = 0.0
    embedding_dropout: float = 0.0
    max_seq_len: int = 512
    label_smoothing: float = 0.0

    # ---------------- tokenizer ----------------
    tokenizer_model: str = "tokenizer_slu/tokenizer.model"
    vocab_size: int = 58

    # ---------------- data ----------------
    train_manifest: str = "data/train_slu.json"
    val_manifest: str = "data/devel_slu.json"
    batch_size: int = 16
    num_workers: int = 4
    max_duration: float = 11.0
    min_duration: float = 0.0

    # ---------------- SpecAugment ----------------
    freq_masks: int = 2
    time_masks: int = 10
    freq_width: int = 27
    time_width: float = 0.05

    # ---------------- staged fine-tuning ----------------
    max_epochs: int = 40
    # epochs [0, stage1_epoch): encoder fully frozen, only bridge+decoder train
    stage1_epoch: int = 5
    # epochs [stage1_epoch, stage2_epoch): last Conformer block trainable
    stage2_epoch: int = 10
    # epochs [stage2_epoch, end): last 3 Conformer blocks trainable
    n_extra_layers: int = 10

    decoder_lr: float = 3e-4             # NeMo value
    last_layer_lr: float = 5e-5          # "very low"
    extra_layers_lr: float = 1e-5        # "even lower"
    min_lr_ratio: float = 1e-5 / 3e-4    # cosine floor (NeMo min_lr 1e-5 relative to 3e-4)
    warmup_steps: int = 2000             # decoder warm-up (NeMo value)
    encoder_warmup_steps: int = 500      # warm-up for each newly unfrozen group
    betas: tuple = (0.9, 0.98)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    amp: bool = True

    # Auxiliary CTC loss on the transcript through the frozen pretrained CTC head.
    # Only active once encoder layers are trainable; it anchors the encoder to its
    # ASR knowledge and keeps the CTC transcript usable for the validator.
    ctc_aux_weight: float = 0.3

    # ---------------- decoding ----------------
    beam_size: int = 8            # NeMo trains with greedy; model card evaluates with beam 32
    len_pen: float = 0.0
    nbest: int = 4

    out_dir: str = "exp/conformer_small_slu"
    seed: int = 1234

    def to_dict(self):
        return asdict(self)
