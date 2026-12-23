"""Parse the flattened semantics string and compute SLU metrics."""
import ast
import re
from collections import Counter
from typing import Dict, List, Tuple

_ENT_RE = re.compile(r"'type':\s*'([^']*)',\s*'filler':\s*'([^']*)'")
_KEY_RE = {k: re.compile(rf"'{k}':\s*'([^']*)'") for k in ("scenario", "action")}


def parse_semantics(s: str) -> Tuple[Dict, bool]:
    """Returns (frame, well_formed). Falls back to regex salvage on malformed output."""
    try:
        d = ast.literal_eval(s)
        if isinstance(d, dict) and isinstance(d.get("scenario"), str) and isinstance(d.get("action"), str):
            ents = d.get("entities", [])
            if isinstance(ents, list) and all(isinstance(e, dict) and "type" in e and "filler" in e for e in ents):
                return {"scenario": d["scenario"], "action": d["action"],
                        "entities": [{"type": str(e["type"]), "filler": str(e["filler"])} for e in ents]}, True
    except Exception:
        pass
    frame = {k: (m.group(1) if (m := r.search(s)) else "none") for k, r in _KEY_RE.items()}
    frame["entities"] = [{"type": t, "filler": f} for t, f in _ENT_RE.findall(s)]
    return frame, False


def intent_of(frame: Dict) -> str:
    return f"{frame['scenario']}_{frame['action']}"


class SLUMetrics:
    """Intent accuracy + span-level slot P/R/F1 on exact (type, filler) match."""

    def __init__(self):
        self.n = self.intent_ok = self.wellformed = 0
        self.tp = self.fp = self.fn = 0

    def update(self, preds: List[str], refs: List[str]):
        for p, r in zip(preds, refs):
            pf, ok = parse_semantics(p)
            rf, _ = parse_semantics(r)
            self.n += 1
            self.wellformed += ok
            self.intent_ok += intent_of(pf) == intent_of(rf)
            pe = Counter((e["type"], e["filler"]) for e in pf["entities"])
            re_ = Counter((e["type"], e["filler"]) for e in rf["entities"])
            tp = sum((pe & re_).values())
            self.tp += tp
            self.fp += sum(pe.values()) - tp
            self.fn += sum(re_.values()) - tp

    def compute(self):
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        return {"intent_acc": self.intent_ok / max(self.n, 1),
                "slot_p": p, "slot_r": r, "slot_f1": 2 * p * r / max(p + r, 1e-9),
                "well_formed": self.wellformed / max(self.n, 1)}
