"""
Inference + knowledge-base validation + re-prompt loop.

  # one or more files
  python infer.py --ckpt exp/conformer_small_slu/best.pt --kb kb.pkl --audio a.wav b.wav

  # interactive: type a wav path (or 'mic' if sounddevice is installed); re-asks up to 3 times
  python infer.py --ckpt exp/conformer_small_slu/best.pt --kb kb.pkl --interactive

  # pick validator thresholds on the dev set (coverage vs. accuracy of accepted commands)
  python infer.py --ckpt exp/conformer_small_slu/best.pt --kb kb.pkl --calibrate data/devel_slu.json
"""
import argparse
import json
import os

import numpy as np
import torch

from config import SLUConfig
from data import SemanticsTokenizer, load_audio
from knowledge_base import KnowledgeBase
from model import ConformerSLU
from semantics import intent_of, parse_semantics
from validator import Decision, SemanticValidator, ValidatorConfig


class SpokenCommandUnderstanding:
    def __init__(self, ckpt_path: str, kb_path: str, device=None, asr_model=None,
                 vcfg: ValidatorConfig = ValidatorConfig()):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_d = ck["cfg"]
        cfg_d["betas"] = tuple(cfg_d["betas"])
        self.cfg = SLUConfig(**cfg_d)
        self.tok = SemanticsTokenizer(self.cfg.tokenizer_model)
        self.model = ConformerSLU(self.cfg, self.tok.vocab_size, self.tok.pad_id, self.tok.bos_id, self.tok.eos_id,
                                  asr_model=asr_model)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.validator = SemanticValidator(KnowledgeBase.load(kb_path), vcfg)

    @torch.no_grad()
    def understand_waveforms(self, wavs):
        lens = torch.tensor([len(w) for w in wavs])
        audio = torch.zeros(len(wavs), int(lens.max()))
        for i, w in enumerate(wavs):
            audio[i, : len(w)] = torch.as_tensor(w)
        audio, lens = audio.to(self.device), lens.to(self.device)
        nbests, enc, enc_len = self.model.beam_search(audio, lens, beam=self.cfg.beam_size, nbest=self.cfg.nbest,
                                                      len_pen=self.cfg.len_pen)
        transcripts = self.model.ctc_transcripts(enc, enc_len)
        out = []
        for nb, tr in zip(nbests, transcripts):
            hyps = [(self.tok.decode(ids), avg) for ids, _tot, avg in nb]
            out.append(self.validator.validate(hyps, tr))
        return out

    def understand(self, path: str) -> Decision:
        return self.understand_waveforms([load_audio(path, self.cfg.sample_rate)])[0]


def record_mic(seconds=5.0, sr=16000):
    import sounddevice as sd
    print(f"  recording {seconds:.0f}s ...")
    x = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return x[:, 0]


def interactive(slu: SpokenCommandUnderstanding, max_attempts=3):
    print("Enter a wav path, 'mic' to record, or 'q' to quit.")
    while True:
        for attempt in range(1, max_attempts + 1):
            src = input(f"\ncommand (attempt {attempt}/{max_attempts}) > ").strip()
            if src in ("q", "quit", "exit"):
                return
            try:
                wav = record_mic() if src == "mic" else load_audio(src, slu.cfg.sample_rate)
            except Exception as e:
                print("  could not read audio:", e)
                continue
            d = slu.understand_waveforms([wav])[0]
            print(d)
            if d.status == "ACCEPT":
                print("  >> executing:", json.dumps(d.frame))
                break
            if d.status == "REJECT":
                break
        else:
            print("  Too many unclear attempts - please try again later or rephrase.")


def calibrate(slu: SpokenCommandUnderstanding, manifest: str, limit=None, batch=8):
    """Reports accuracy on ACCEPTED utterances vs. how many get accepted, for several
    accept_score thresholds, so you can choose the operating point."""
    rows = [json.loads(l) for l in open(manifest)][:limit]
    root = os.path.dirname(os.path.abspath(manifest))
    recs = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        wavs = [load_audio(r["audio_filepath"] if os.path.isabs(r["audio_filepath"])
                           else os.path.join(root, r["audio_filepath"]), slu.cfg.sample_rate) for r in chunk]
        for r, d in zip(chunk, slu.understand_waveforms(wavs)):
            ref, _ = parse_semantics(r["semantics"])
            hyp = d.details["hypotheses"][0]
            exact = intent_of(hyp["frame"]) == intent_of(ref) and \
                sorted((e["type"], e["filler"]) for e in hyp["frame"]["entities"]) == \
                sorted((e["type"], e["filler"]) for e in ref["entities"])
            recs.append((hyp["score"], d.status, exact))
    print(f"\n{len(recs)} utterances | overall exact-frame accuracy {np.mean([r[2] for r in recs]):.3f}")
    print(" thr   accepted   exact-acc(accepted)   exact-acc(rejected/reprompted)")
    for thr in [0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
        acc = [e for s, _, e in recs if s >= thr]
        rej = [e for s, _, e in recs if s < thr]
        print(f" {thr:.2f}   {len(acc)/len(recs):7.1%}   {np.mean(acc) if acc else 0:18.3f}"
              f"   {np.mean(rej) if rej else 0:24.3f}")
    print("status counts:", {s: sum(1 for _, st, _ in recs if st == s) for s in ("ACCEPT", "REPROMPT", "REJECT")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kb", required=True)
    ap.add_argument("--audio", nargs="*")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--calibrate", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--accept_score", type=float, default=ValidatorConfig.accept_score)
    ap.add_argument("--min_confidence", type=float, default=ValidatorConfig.min_confidence)
    a = ap.parse_args()
    slu = SpokenCommandUnderstanding(a.ckpt, a.kb, vcfg=ValidatorConfig(accept_score=a.accept_score,
                                                                         min_confidence=a.min_confidence))
    if a.calibrate:
        calibrate(slu, a.calibrate, a.limit)
    if a.audio:
        for p in a.audio:
            print(p, "\n", slu.understand(p))
    if a.interactive:
        interactive(slu)
