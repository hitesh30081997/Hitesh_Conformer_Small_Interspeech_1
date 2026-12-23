"""
Domain knowledge base built ONLY from your own data. Nothing is hard-coded:
every intent, slot type, slot value and word comes from your annotations.

Input: standard SLURP .jsonl files, one utterance per line, e.g.
  {"slurp_id": 1, "sentence": "wake me up at five am this week",
   "sentence_annotation": "wake me up at [time : five am] [date : this week]",
   "intent": "alarm_set", "scenario": "alarm", "action": "set",
   "entities": [...], "tokens": [...], "recordings": [...]}
(Only `sentence`, `sentence_annotation` and `scenario`/`action` (or `intent`) are used.)
The NeMo-style manifests from prepare_slurp.py work too (--manifests).

What it learns:
  * intent inventory (scenario_action) and frequencies
  * P(slot type present | intent) and "required" slots per intent
  * known filler values per slot type             -> exact match
  * word vocabulary per slot type                 -> unseen but well-formed fillers
                                                     ("nine fifteen" is fine if "nine" and "fifteen"
                                                     occur in your time fillers)
  * char-n-gram index of filler values            -> spelling / ASR variants
  * example sentences per intent                  -> kNN intent check + out-of-domain detection
  * OPTIONAL regex rules per slot type from a json file you write (none by default)

  python knowledge_base.py --slurp slurp/train.jsonl slurp/train_synthetic.jsonl --out kb.pkl --report kb_report.json
"""
import argparse
import json
import pickle
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from semantics import intent_of, parse_semantics

ENT_RE = re.compile(r"\[\s*([^\[\]:]+?)\s*:\s*([^\[\]]+?)\s*\]")
WORD_RE = re.compile(r"[\w']+")


def parse_slurp_obj(obj: Dict) -> Optional[Tuple[str, Dict]]:
    """One SLURP record -> (sentence, frame) or None if it has no intent."""
    if "scenario" in obj and "action" in obj:
        scenario, action = obj["scenario"], obj["action"]
    elif "intent" in obj and "_" in obj["intent"]:
        scenario, action = obj["intent"].split("_", 1)
    else:
        return None
    ann = obj.get("sentence_annotation", "")
    ents = [{"type": t.strip().lower(), "filler": f.strip().lower()} for t, f in ENT_RE.findall(ann)]
    return obj.get("sentence", "").lower().strip(), {"scenario": scenario.lower(), "action": action.lower(),
                                                     "entities": ents}


def read_slurp_jsonl(path: str) -> Iterable[Tuple[str, Dict]]:
    """Yields (sentence, frame) from a standard SLURP jsonl file."""
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = parse_slurp_obj(json.loads(line))
        if r is None:
            print(f"  skip {path}:{n} (no scenario/action/intent)")
            continue
        yield r


class Embedder:
    """Sentence embeddings for utterance similarity. sentence-transformers if installed
    (better on paraphrases), else char-n-gram TF-IDF fitted on your sentences."""

    def __init__(self, model_name: Optional[str] = "sentence-transformers/all-MiniLM-L6-v2"):
        self.name, self.st, self.tfidf = model_name, None, None
        if model_name:
            try:
                from sentence_transformers import SentenceTransformer
                self.st = SentenceTransformer(model_name)
            except Exception:
                self.st, self.name = None, None

    def fit(self, texts: List[str]):
        if self.st is None:
            self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(texts)
        return self

    def __call__(self, texts: List[str]) -> np.ndarray:
        if self.st is not None:
            return self.st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        v = self.tfidf.transform(texts).toarray()
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def __getstate__(self):  # never pickle transformer weights
        d = self.__dict__.copy()
        d["st"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self.name:
            tf = self.tfidf
            self.__init__(self.name)
            self.tfidf = tf


class KnowledgeBase:
    def __init__(self, max_examples_per_intent: int = 300, required_ratio: float = 0.9,
                 slot_rules: Optional[Dict[str, List[str]]] = None, embedder: Optional[Embedder] = None):
        self.intent_counts = Counter()
        self.scenario_actions = defaultdict(set)
        self.intent_slot_present = defaultdict(Counter)   # intent -> type -> #utterances containing it
        self.slot_fillers = defaultdict(Counter)          # type -> filler -> count
        self.slot_words = defaultdict(Counter)            # type -> word -> count
        self.examples: List[str] = []
        self.example_intents: List[str] = []
        self.max_ex, self.required_ratio = max_examples_per_intent, required_ratio
        self.slot_rules = {k: [re.compile(p) for p in v] for k, v in (slot_rules or {}).items()}
        self.embedder = embedder or Embedder()
        self._ex_seen, self._ex_per_intent = set(), Counter()
        self.vocab = Counter()            # every word of your sentences -> out-of-domain check
        self.ood_sim_threshold = None     # calibrated in build_index() from your own sentences
        self.filler_vec, self.filler_mat, self.ex_mat = {}, {}, None

    # ------------------------------------------------------------------ building
    def add_frame(self, text: str, frame: Dict):
        it = intent_of(frame)
        self.intent_counts[it] += 1
        self.scenario_actions[frame["scenario"]].add(frame["action"])
        for e in frame["entities"]:
            self.slot_fillers[e["type"]][e["filler"]] += 1
            self.slot_words[e["type"]].update(WORD_RE.findall(e["filler"]))
        for t in {e["type"] for e in frame["entities"]}:
            self.intent_slot_present[it][t] += 1
        text = (text or "").lower().strip()
        self.vocab.update(WORD_RE.findall(text))
        if text and (text, it) not in self._ex_seen and self._ex_per_intent[it] < self.max_ex:
            self._ex_seen.add((text, it))
            self._ex_per_intent[it] += 1
            self.examples.append(text)
            self.example_intents.append(it)

    def add_example(self, text: str, semantics: str):
        """Add one utterance given a NeMo-style semantics string (call build_index() afterwards)."""
        frame, ok = parse_semantics(semantics)
        if ok:
            self.add_frame(text, frame)

    def add_slurp_record(self, obj: Dict):
        """Add one SLURP record (dict, as in the jsonl). Call build_index() afterwards."""
        r = parse_slurp_obj(obj)
        if r:
            self.add_frame(*r)

    def build_index(self):
        self.filler_vec, self.filler_mat = {}, {}
        for t, cnt in self.slot_fillers.items():
            vals = list(cnt.keys())
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(vals)
            m = vec.transform(vals).toarray()
            self.filler_vec[t] = vec
            self.filler_mat[t] = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
        if self.examples:
            self.embedder.fit(self.examples)
            self.ex_mat = self.embedder(self.examples)
            # leave-one-out nearest-neighbour similarity of in-domain sentences -> OOD threshold
            idx = np.random.default_rng(0).permutation(len(self.examples))[:5000]
            S = self.ex_mat[idx] @ self.ex_mat.T
            S[np.arange(len(idx)), idx] = -1.0
            nn_sim = S.max(1)
            self.ood_sim_threshold = float(0.8 * np.percentile(nn_sim, 5)) if len(idx) > 1 else None
        return self

    @classmethod
    def from_slurp(cls, jsonl_files: List[str], **kw):
        kb = cls(**kw)
        for p in jsonl_files:
            for text, frame in read_slurp_jsonl(p):
                kb.add_frame(text, frame)
        return kb.build_index()

    @classmethod
    def from_manifests(cls, manifests: List[str], **kw):
        kb = cls(**kw)
        for m in manifests:
            for line in open(m):
                d = json.loads(line)
                kb.add_example(d.get("text", ""), d["semantics"])
        return kb.build_index()

    # ------------------------------------------------------------------ queries
    def known_intent(self, intent: str) -> bool:
        return intent in self.intent_counts

    def slot_given_intent(self, intent: str, slot_type: str, alpha: float = 0.5) -> float:
        n = self.intent_counts.get(intent, 0)
        return (self.intent_slot_present[intent].get(slot_type, 0) + alpha) / (n + 2 * alpha) if n else 0.0

    def slot_seen_with_intent(self, intent: str, slot_type: str) -> bool:
        return self.intent_slot_present.get(intent, {}).get(slot_type, 0) > 0

    def required_slots(self, intent: str, min_support: int = 20) -> List[str]:
        n = self.intent_counts.get(intent, 0)
        if n < min_support:
            return []
        return [t for t, c in self.intent_slot_present[intent].items() if c / n >= self.required_ratio]

    def slot_openness(self, slot_type: str) -> float:
        """distinct values / occurrences: ~0 = closed set (device names), high = open (person names)."""
        c = self.slot_fillers.get(slot_type)
        return len(c) / max(sum(c.values()), 1) if c else 1.0

    def vocab_coverage(self, text: str) -> float:
        words = WORD_RE.findall(text.lower())
        return sum(w in self.vocab for w in words) / len(words) if words else 0.0

    def is_out_of_domain(self, text: str, knn: Dict, min_coverage: float = 0.5) -> bool:
        if not text.strip() or knn.get("max_sim") is None:
            return False
        low_sim = self.ood_sim_threshold is not None and knn["max_sim"] < self.ood_sim_threshold
        return low_sim or self.vocab_coverage(text) < min_coverage

    def filler_plausibility(self, slot_type: str, filler: str) -> float:
        """How much `filler` looks like a value of `slot_type`, learned from your data:
        1.0 exact known value | 0.9 matches a rule you supplied |
        else max(word coverage * 0.9, char-n-gram similarity to nearest known value)."""
        if slot_type not in self.slot_fillers:
            return 0.0
        if filler in self.slot_fillers[slot_type]:
            return 1.0
        if any(rx.search(filler) for rx in self.slot_rules.get(slot_type, [])):
            return 0.9
        words = WORD_RE.findall(filler)
        cov = sum(w in self.slot_words[slot_type] for w in words) / len(words) if words else 0.0
        v = self.filler_vec[slot_type].transform([filler]).toarray()
        v = v / (np.linalg.norm(v) + 1e-9)
        return max(0.9 * cov, float((self.filler_mat[slot_type] @ v[0]).max()))

    def knn_intents(self, text: str, k: int = 10) -> Dict:
        if self.ex_mat is None or not text.strip():
            return {"max_sim": None, "dist": {}}
        q = self.embedder([text.lower()])[0]
        sims = self.ex_mat @ q
        top = np.argsort(-sims)[:k]
        dist = Counter()
        for i in top:
            dist[self.example_intents[i]] += max(float(sims[i]), 0.0)
        z = sum(dist.values()) or 1.0
        return {"max_sim": float(sims[top[0]]), "dist": {kk: v / z for kk, v in dist.most_common()}}

    # ------------------------------------------------------------------ io / inspection
    def save(self, path):
        d = self.__dict__.copy()
        d["slot_rules"] = {k: [r.pattern for r in v] for k, v in self.slot_rules.items()}
        d["embedder"] = self.embedder.__getstate__()      # plain dict -> loadable from any script
        d["slot_fillers"], d["slot_words"] = dict(self.slot_fillers), dict(self.slot_words)
        d["intent_slot_present"], d["scenario_actions"] = dict(self.intent_slot_present), dict(self.scenario_actions)
        with open(path, "wb") as f:
            pickle.dump(d, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        kb = cls.__new__(cls)
        kb.__dict__.update(d)
        kb.slot_rules = {k: [re.compile(p) for p in v] for k, v in d["slot_rules"].items()}
        emb = Embedder.__new__(Embedder)
        emb.__setstate__(d["embedder"])
        kb.embedder = emb
        kb.slot_fillers = defaultdict(Counter, d["slot_fillers"])
        kb.slot_words = defaultdict(Counter, d["slot_words"])
        kb.intent_slot_present = defaultdict(Counter, d["intent_slot_present"])
        kb.scenario_actions = defaultdict(set, d["scenario_actions"])
        kb.vocab = Counter(d.get("vocab", {}))
        return kb

    def report(self, top_values: int = 15) -> Dict:
        """Human-readable view of what was learned - check it before trusting the validator."""
        return {
            "intents": {it: {"count": n,
                             "slots": {t: round(c / n, 3) for t, c in self.intent_slot_present[it].most_common()},
                             "required_slots": self.required_slots(it)}
                        for it, n in self.intent_counts.most_common()},
            "slot_types": {t: {"distinct_values": len(c), "occurrences": sum(c.values()), "top_values": [v for v, _ in c.most_common(top_values)]}
                           for t, c in sorted(self.slot_fillers.items())},
            "rules": {k: [r.pattern for r in v] for k, v in self.slot_rules.items()},
            "slot_openness": {t: round(self.slot_openness(t), 3) for t in sorted(self.slot_fillers)},
            "ood_similarity_threshold": self.ood_sim_threshold,
            "vocabulary_size": len(self.vocab),
        }

    def summary(self):
        return (f"{len(self.intent_counts)} intents, {len(self.slot_fillers)} slot types, "
                f"{sum(len(v) for v in self.slot_fillers.values())} filler values, {len(self.examples)} exemplars, "
                f"embedder={'sentence-transformers' if self.embedder.st is not None else 'char-tfidf'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--slurp", nargs="+", help="standard SLURP .jsonl files (train, train_synthetic, ...)")
    src.add_argument("--manifests", nargs="+", help="NeMo-style manifests from prepare_slurp.py")
    ap.add_argument("--out", default="kb.pkl")
    ap.add_argument("--report", default="kb_report.json")
    ap.add_argument("--slot_rules", default=None, help="OPTIONAL json {slot_type: [regex, ...]} written by you")
    ap.add_argument("--required_ratio", type=float, default=0.9,
                    help="slot is 'required' for an intent if present in >= this fraction of its utterances")
    ap.add_argument("--no_st", action="store_true", help="don't use sentence-transformers")
    a = ap.parse_args()
    kw = dict(slot_rules=json.load(open(a.slot_rules)) if a.slot_rules else None,
              required_ratio=a.required_ratio,
              embedder=Embedder(None if a.no_st else "sentence-transformers/all-MiniLM-L6-v2"))
    kb = KnowledgeBase.from_slurp(a.slurp, **kw) if a.slurp else KnowledgeBase.from_manifests(a.manifests, **kw)
    kb.save(a.out)
    json.dump(kb.report(), open(a.report, "w"), indent=2)
    print("saved", a.out, "|", kb.summary(), "| report ->", a.report)
