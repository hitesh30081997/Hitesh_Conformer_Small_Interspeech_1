"""
Post-processing "sanity layer": checks every hypothesis of the SLU model against the
knowledge base before anything is executed, re-ranks the N-best list, and decides

    ACCEPT    -> run the command
    REPROMPT  -> ask the user to say it again (with a targeted message)
    REJECT    -> out of domain / unusable, refuse politely

Checks per hypothesis
  1. well-formed semantics string
  2. model confidence (mean token log-prob of the decoder)
  3. intent exists in the domain
  4. intent <-> utterance agreement (kNN over training utterances, using the CTC transcript)
  5. out-of-domain: heard words / similarity unlike your data (never accepted)
  6. slot <-> intent compatibility (slot type ever seen with this intent?)
  7. filler plausibility for its slot type (known value / known words / fuzzy) - blocking for closed types
  8. filler grounding: is the filler actually in what was said (fuzzy match to CTC transcript)
  9. required slots present (e.g. alarm_set nearly always has a time)
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from knowledge_base import KnowledgeBase
from semantics import intent_of, parse_semantics

try:
    from rapidfuzz import fuzz

    def _partial(a, b):
        return fuzz.partial_ratio(a, b) / 100.0
except ImportError:  # pragma: no cover
    from difflib import SequenceMatcher

    def _partial(a, b):
        if not a or not b:
            return 0.0
        if a in b:
            return 1.0
        best, n = 0.0, len(a)
        for i in range(max(1, len(b) - n + 1)):
            best = max(best, SequenceMatcher(None, a, b[i:i + n]).ratio())
        return best


@dataclass
class ValidatorConfig:
    min_confidence: float = 0.60      # exp(mean token logprob) below -> reprompt
    reject_confidence: float = 0.25   # below this and OOD-ish -> reject
    min_vocab_coverage: float = 0.5   # < this share of heard words in your data's vocabulary -> out of domain
    closed_slot_openness: float = 0.2 # slot types with fewer distinct values than this ratio are "closed"
    min_intent_agreement: float = 0.15  # kNN probability of predicted intent
    min_filler_plausibility: float = 0.45
    min_grounding: float = 0.75
    accept_score: float = 0.65        # overall score threshold
    trust_confidence: float = 0.90    # soft issues are tolerated only above this confidence
    rerank_weight: float = 1.0        # weight of KB score when re-ranking the N-best
    weights: Dict[str, float] = field(default_factory=lambda: {
        "confidence": 0.35, "intent_agreement": 0.25, "slots": 0.40})


@dataclass
class Decision:
    status: str                      # ACCEPT | REPROMPT | REJECT
    frame: Optional[Dict]
    semantics: str
    score: float
    confidence: float
    message: str
    issues: List[str]
    details: Dict

    def __str__(self):
        s = f"[{self.status}] score={self.score:.2f} conf={self.confidence:.2f}\n  frame: {self.frame}\n  -> {self.message}"
        if self.issues:
            s += "\n  issues: " + "; ".join(self.issues)
        return s


class SemanticValidator:
    def __init__(self, kb: KnowledgeBase, cfg: ValidatorConfig = ValidatorConfig()):
        self.kb, self.cfg = kb, cfg

    # ------------------------------------------------------------------ one hypothesis
    def score_hypothesis(self, semantics: str, avg_logprob: float, transcript: str, knn: Dict) -> Dict:
        c = self.cfg
        frame, ok = parse_semantics(semantics)
        intent = intent_of(frame)
        conf = math.exp(avg_logprob)
        hard, soft = [], []

        if not ok:
            hard.append("malformed model output")
        if not self.kb.known_intent(intent):
            hard.append(f"unknown intent '{intent}'")

        agree = knn["dist"].get(intent, 0.0) if knn["max_sim"] is not None else 1.0
        if knn["max_sim"] is not None and agree < c.min_intent_agreement:
            top = next(iter(knn["dist"]), None)
            soft.append(f"utterance looks like '{top}', not '{intent}'")

        slot_scores, slot_info = [], []
        seen_types = set()
        for e in frame["entities"]:
            t, f = e["type"], e["filler"]
            seen_types.add(t)
            compat = self.kb.slot_seen_with_intent(intent, t)
            plaus = self.kb.filler_plausibility(t, f)
            ground = _partial(f, transcript.lower()) if transcript else 1.0
            s = (0.5 * plaus + 0.5 * ground) * (1.0 if compat else 0.2)
            closed = self.kb.slot_openness(t) < c.closed_slot_openness   # learned from your data
            implausible = plaus < c.min_filler_plausibility
            slot_scores.append(s)
            slot_info.append({"type": t, "filler": f, "compatible": compat, "plausibility": round(plaus, 3),
                              "grounding": round(ground, 3), "score": round(s, 3), "closed_type": closed,
                              "blocking": bool((implausible and closed) or (transcript and ground < c.min_grounding))})
            if not compat:
                hard.append(f"slot '{t}' never occurs with intent '{intent}'")
            if implausible:
                soft.append(f"'{f}' does not look like a valid {t}")
            if transcript and ground < c.min_grounding:
                soft.append(f"'{f}' was not heard in the audio")

        missing = [t for t in self.kb.required_slots(intent) if t not in seen_types]
        if missing:
            soft.append("missing " + ", ".join(missing))

        slot_score = sum(slot_scores) / len(slot_scores) if slot_scores else (0.6 if missing else 1.0)
        w = c.weights
        score = w["confidence"] * conf + w["intent_agreement"] * agree + w["slots"] * slot_score
        if hard:
            score *= 0.3
        return {"semantics": semantics, "frame": frame, "intent": intent, "confidence": conf,
                "avg_logprob": avg_logprob, "agreement": agree, "slot_score": slot_score, "slots": slot_info,
                "missing": missing, "hard": hard, "soft": soft, "score": score}

    # ------------------------------------------------------------------ N-best -> decision
    def validate(self, nbest: List[Tuple[str, float]], transcript: str = "") -> Decision:
        """nbest: [(semantics_string, avg_token_logprob), ...] best-first from the model."""
        c = self.cfg
        knn = self.kb.knn_intents(transcript) if transcript else {"max_sim": None, "dist": {}}
        scored = [self.score_hypothesis(s, lp, transcript, knn) for s, lp in nbest]
        # re-rank: model log-prob + KB score (KB-constrained decoding)
        for h in scored:
            h["rank_score"] = h["avg_logprob"] + c.rerank_weight * math.log(max(h["score"], 1e-6))
        scored.sort(key=lambda h: h["rank_score"], reverse=True)
        best = scored[0]
        heard = f" I heard: \"{transcript}\"." if transcript else ""
        details = {"transcript": transcript, "knn": knn, "hypotheses": scored}
        issues = best["hard"] + best["soft"]

        ood = self.kb.is_out_of_domain(transcript, knn, c.min_vocab_coverage) if transcript else False
        details["out_of_domain"] = ood
        malformed_all = all("malformed model output" in h["hard"] for h in scored)
        # out of domain is never accepted: rejected, or re-prompted if the model itself is very sure
        # (the CTC transcript may be the one that is wrong)
        ood_reject = ood and (best["confidence"] < c.trust_confidence or bool(best["soft"])
                              or any(x["blocking"] for x in best["slots"]))
        if malformed_all or ood_reject or (best["hard"] and best["confidence"] < c.reject_confidence):
            return Decision("REJECT", None, best["semantics"], best["score"], best["confidence"],
                            "Sorry, I can't help with that request." + heard, issues, details)

        blocking = any(x["blocking"] for x in best["slots"])
        soft_blocks = bool(best["soft"]) and (best["confidence"] < c.trust_confidence or blocking
                                              or bool(best["missing"]))
        if ood or best["hard"] or best["confidence"] < c.min_confidence or best["score"] < c.accept_score \
                or soft_blocks:
            msg = self._reprompt_message(best, transcript)
            return Decision("REPROMPT", best["frame"], best["semantics"], best["score"], best["confidence"],
                            msg, issues, details)

        return Decision("ACCEPT", best["frame"], best["semantics"], best["score"], best["confidence"],
                        f"OK: {best['intent'].replace('_', ' ')} "
                        + ", ".join(f"{e['type']}={e['filler']}" for e in best["frame"]["entities"]),
                        issues, details)

    @staticmethod
    def _reprompt_message(h, transcript):
        heard = f' I heard "{transcript}".' if transcript else ""
        if h["missing"]:
            return f"I understood '{h['intent'].replace('_', ' ')}' but need the {', '.join(h['missing'])}.{heard} " \
                   "Please say the full command again."
        bad = [s for s in h["slots"] if not s["compatible"] or s["blocking"]]
        if bad:
            return f"I'm not sure about the {bad[0]['type']} ('{bad[0]['filler']}').{heard} Please repeat the command."
        return f"Sorry, I didn't catch that clearly.{heard} Please say the command again."
