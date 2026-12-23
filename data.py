"""Manifest dataset + semantics tokenizer.

Manifest = one JSON object per line:
  {"audio_filepath": "wavs/x.wav", "duration": 3.2,
   "semantics": "{'scenario': 'alarm', 'action': 'set', 'entities': [{'type': 'time', 'filler': 'seven am'}]}",
   "text": "wake me up at seven am"}
`text` (the transcript) is optional; it is used for the auxiliary CTC loss and the knowledge base.
"""
import json
import os
from typing import List

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


class SemanticsTokenizer:
    """SentencePiece unigram tokenizer with pad/bos/eos (NeMo-style, vocab 58)."""

    def __init__(self, model_path: str):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.pad_id, self.bos_id, self.eos_id = self.sp.pad_id(), self.sp.bos_id(), self.sp.eos_id()
        assert min(self.pad_id, self.bos_id, self.eos_id) >= 0, "tokenizer must define pad/bos/eos"

    @property
    def vocab_size(self):
        return self.sp.get_piece_size()

    def encode(self, text: str) -> List[int]:
        return [self.bos_id] + self.sp.encode(text) + [self.eos_id]

    def decode(self, ids: List[int]) -> str:
        ids = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.decode(ids)


def build_tokenizer(manifests: List[str], out_dir: str, vocab_size: int = 58):
    """Train the semantics tokenizer on the `semantics` field of the train manifest(s)."""
    import sentencepiece as spm
    os.makedirs(out_dir, exist_ok=True)
    txt = os.path.join(out_dir, "semantics.txt")
    with open(txt, "w") as fo:
        for m in manifests:
            for line in open(m):
                fo.write(json.loads(line)["semantics"].lower().strip() + "\n")
    spm.SentencePieceTrainer.train(
        input=txt, model_prefix=os.path.join(out_dir, "tokenizer"), vocab_size=vocab_size,
        model_type="unigram", character_coverage=1.0, hard_vocab_limit=False,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3, split_digits=True,
    )
    return os.path.join(out_dir, "tokenizer.model")


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    wav, file_sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if file_sr != sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    return wav


class SLUDataset(Dataset):
    """Tokenises everything once in the main process and keeps only plain Python data,
    so it pickles cleanly into DataLoader workers (Python 3.14 uses 'forkserver' by default)."""

    def __init__(self, manifest, tokenizer: SemanticsTokenizer, asr_tokenizer=None,
                 sample_rate=16000, max_duration=11.0, min_duration=0.0):
        self.root, self.sr = os.path.dirname(os.path.abspath(manifest)), sample_rate
        self.items = []
        for line in open(manifest):
            d = json.loads(line)
            if not (min_duration <= d.get("duration", 0.0) <= max_duration):
                continue
            txt = d.get("text", "")
            self.items.append({
                "path": d["audio_filepath"] if os.path.isabs(d["audio_filepath"])
                else os.path.join(self.root, d["audio_filepath"]),
                "sem_ids": tokenizer.encode(d["semantics"].lower().strip()),
                "tr_ids": list(asr_tokenizer.text_to_ids(txt.lower())) if (asr_tokenizer and txt) else [],
                "semantics": d["semantics"],
                "text": txt,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d = self.items[i]
        wav = torch.from_numpy(load_audio(d["path"], self.sr))
        return (wav, torch.tensor(d["sem_ids"], dtype=torch.long), torch.tensor(d["tr_ids"], dtype=torch.long),
                d["semantics"], d["text"])


class Collate:
    """Top-level (picklable) collate function."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        wavs, sems, trs, sem_str, txt = zip(*batch)
        B = len(batch)
        al = torch.tensor([w.numel() for w in wavs])
        audio = torch.zeros(B, int(al.max()))
        for b, w in enumerate(wavs):
            audio[b, : w.numel()] = w
        sl = torch.tensor([s.numel() for s in sems])
        sem = torch.full((B, int(sl.max())), self.pad_id, dtype=torch.long)
        for b, s in enumerate(sems):
            sem[b, : s.numel()] = s
        tl = torch.tensor([t.numel() for t in trs])
        tr = torch.zeros(B, max(1, int(tl.max())), dtype=torch.long)
        for b, t in enumerate(trs):
            tr[b, : t.numel()] = t
        return audio, al, sem, sl, tr, tl, list(sem_str), list(txt)


def make_collate(pad_id: int):
    return Collate(pad_id)
