"""
Build manifests for SLURP in the same "semantics" format as NeMo's process_slurp_data.py.

Download first (≈ 6 GB audio):
  https://zenodo.org/record/4274930/files/slurp_real.tar.gz
  https://zenodo.org/record/4274930/files/slurp_synth.tar.gz
  https://github.com/pswietojanski/slurp  -> dataset/slurp/{train,train_synthetic,devel,test}.jsonl

Usage:
  python prepare_slurp.py --anno_dir slurp/dataset/slurp --audio_dir slurp_audio --out_dir data
(audio_dir must contain slurp_real/ and slurp_synth/ with the .flac files)

For your OWN data, just write manifests with the same keys (audio_filepath, duration,
semantics, text) and skip this script.
"""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import soundfile as sf

SR = 16000
ENT_RE = re.compile(r"\[([^\[\]:]+?)\s*:\s*([^\[\]]+?)\]")


def parse_entities(sentence_annotation: str):
    return [{"type": t.strip().lower(), "filler": f.strip().lower()} for t, f in ENT_RE.findall(sentence_annotation)]


def to_wav(args):
    src, dst = args
    if not os.path.exists(dst):
        import librosa
        y, _ = librosa.load(src, sr=SR)
        sf.write(dst, y, SR)
    info = sf.info(dst)
    return info.frames / info.samplerate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno_dir", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out_dir, "wavs", "slurp_real"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "wavs", "slurp_synth"), exist_ok=True)

    done = []
    for split in ["train", "train_synthetic", "devel", "test"]:
        jl = os.path.join(a.anno_dir, f"{split}.jsonl")
        if not os.path.exists(jl):
            print(f"{split}.jsonl not found - skipped")
            continue
        rows, jobs = [], []
        for line in open(jl):
            if not line.strip():
                continue
            obj = json.loads(line)
            sem = str({"scenario": obj["scenario"], "action": obj["action"],
                       "entities": parse_entities(obj["sentence_annotation"])})
            folder = "slurp_synth" if "synthetic" in split else "slurp_real"
            for rec in obj["recordings"]:
                src = os.path.join(a.audio_dir, folder, rec["file"])
                if not os.path.exists(src):                      # own data: all audio in one folder
                    src = os.path.join(a.audio_dir, rec["file"])
                rel = os.path.join("wavs", folder, os.path.splitext(rec["file"])[0] + ".wav")
                jobs.append((src, os.path.join(a.out_dir, rel)))
                rows.append({"audio_filepath": rel, "semantics": sem, "text": obj["sentence"].lower(),
                             "intent": f"{obj['scenario']}_{obj['action']}", "slurp_id": obj["slurp_id"]})
        with ProcessPoolExecutor(a.workers) as ex:
            durs = list(ex.map(to_wav, jobs, chunksize=64))
        out = os.path.join(a.out_dir, f"{split}_slu.json")
        with open(out, "w") as fo:
            for r, d in zip(rows, durs):
                r["duration"] = round(d, 3)
                fo.write(json.dumps(r) + "\n")
        print(f"{split}: {len(rows)} utterances -> {out}")
        done.append(split)

    # NeMo trains on real + synthetic together
    with open(os.path.join(a.out_dir, "train_all_slu.json"), "w") as fo:
        for s in [x for x in ("train", "train_synthetic") if x in done]:
            fo.writelines(open(os.path.join(a.out_dir, f"{s}_slu.json")).readlines())
    print("wrote", os.path.join(a.out_dir, "train_all_slu.json"))


if __name__ == "__main__":
    main()
