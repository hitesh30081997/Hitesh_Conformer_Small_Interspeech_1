# Conformer-CTC-Small → end-to-end SLU (intent + slots)

This project puts the decoder from NeMo's `slu_conformer_transformer_large_slurp` model on top of `stt_en_conformer_ctc_small`. It also adds a knowledge-base validator that accepts, re-prompts or rejects each output before anything gets executed.

```
audio ─► preprocessor ─► Conformer-Small encoder (16 blocks, d=176) ──┬─► frozen CTC head ─► transcript ─┐
                                                                      └─► Linear 176→512 + LN (bridge)   │
                                                                          ─► 3-layer Transformer decoder │
                                                                          ─► "{'scenario':..,'action':..,│
                                                                              'entities':[..]}"  N-best  │
                                                                                         │               │
                                                       knowledge base (from train data) ─► validator ◄───┘
                                                                                         │
                                                                     ACCEPT / REPROMPT / REJECT
```

## Decoder: same as the NeMo SLURP-Large decoder
The decoder settings are copied from `conformer_transformer_large_bpe.yaml`:
- 3-layer post-LN Transformer decoder, hidden 512, FFN 2048, 8 heads, dropout 0
- sinusoidal TransformerEmbedding, max length 512
- a 1-layer TokenClassifier with log-softmax
- a SentencePiece unigram tokenizer with 58 tokens, trained on the semantics strings
- AdamW at 3e-4, betas (0.9, 0.98), cosine schedule with 2000 warm-up steps and a 1e-5 floor
- SpecAugment with 2 frequency masks and 10 time masks

The Large encoder outputs 512 dimensions and Small outputs 176. A small linear bridge (176→512) feeds Small's output into the decoder. If you'd rather build the decoder at width 176, pass `--decoder_hidden 0`. That makes it smaller and is what NeMo itself does, since NeMo sets the decoder width to `d_model`.

## Staged fine-tuning (train.py)
| epochs | trainable | LR |
|---|---|---|
| 0–4 | bridge + decoder only (encoder frozen) | 3e-4 |
| 5–9 | + last Conformer block | 1e-5 (own warm-up + cosine) |
| 10+ | + 2 blocks below it | 2e-6 (own warm-up + cosine) |

- Frozen blocks stay in `eval()`, so their BatchNorm statistics and dropout never change.
- Once encoder blocks start training, an auxiliary CTC loss (weight 0.1) runs through the frozen pretrained CTC head. It keeps the encoder close to its ASR knowledge and keeps the transcript usable for the validator.
- To unfreeze all 3 blocks together at epoch 5, pass `--stage2_epoch 5`.

## Run
```bash
pip install -r requirements.txt
# 1. data (SLURP)  -> data/train_all_slu.json, devel_slu.json, test_slu.json
python prepare_slurp.py --anno_dir slurp/dataset/slurp --audio_dir slurp_audio --out_dir data
# 2. train (the tokenizer is built automatically on the first run)
python train.py --train data/train_all_slu.json --val data/devel_slu.json --epochs 40
# 3. knowledge base, straight from your SLURP-format .jsonl files (learned only from your data)
python knowledge_base.py --slurp my_data/train.jsonl --out kb.pkl --report kb_report.json
# 4. choose validator thresholds on dev, then use
python infer.py --ckpt exp/conformer_small_slu/best.pt --kb kb.pkl --calibrate data/devel_slu.json --limit 2000
python infer.py --ckpt exp/conformer_small_slu/best.pt --kb kb.pkl --interactive
```
To use your own data, write manifests with one JSON object per line, containing `audio_filepath`, `duration`, `semantics` (a Python-dict string in the format above) and `text` (the transcript).

## What the validator checks
For each N-best hypothesis it checks:
1. The output parses as a semantics dict.
2. Decoder confidence, measured as exp(mean token log-prob).
3. The intent exists in the domain.
4. The intent agrees with the CTC transcript, using kNN over training utterances. This uses sentence-transformers if installed, otherwise char n-grams.
5. Out-of-domain detection: too few of the heard words appear in your data, or the transcript is less similar to your sentences than a threshold calibrated on your data. Out-of-domain input is never accepted.
6. The slot type has been seen with this intent before.
7. The filler is plausible for its slot type: a known value, built from words seen in that slot's values, or a near spelling match. For slot types with only a few distinct values in your data (like a device list), an unknown value blocks the command. For open types (like names), it is only flagged.
8. The filler is grounded, meaning it fuzzy-matches what the CTC head heard.
9. Required slots are present (for example, `alarm_set` needs a `time`).

The N-best list is then re-ranked by model score plus KB score.

- ACCEPT: the command runs.
- REPROMPT: you get a targeted message, such as "I'm not sure about the time ('eight pm'). I heard 'wake me up at seven am'. Please repeat the command."
- REJECT: out of domain or unusable.

The interactive loop asks again up to 3 times.

**Generalising without retraining:**
- `kb.add_example(text, semantics)` followed by `kb.build_index(); kb.save(...)` adds new phrasings or filler values.
- No slot rules are built in. If you want them, write `slot_rules.json` (`{"my_slot": ["regex", ...]}`) and pass `--slot_rules`.
- Check `kb_report.json` to see what was learned: intents, slots per intent, required slots, slot values and slot openness.
- Install `sentence-transformers` for paraphrase-robust intent checks.
