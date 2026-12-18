"""Combine independent lexical and semantic candidate lists."""
import re
from .search import Search, codes, classify
from .semantic import Encoder

def reciprocal_ranks(*lists, k=10):
    scores = {}
    for ranking in lists:
        for position, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1 / (k + position)
    return scores

def expand(text):
    # An invoice lock could also mean a document lock. Require a period cue.
    period = r"\b(month|period|january|february|march|april|may|june|july|august|september|october|november|december)\b"
    if (re.search(period, text) and re.search(r"\b(locked|closed)\b", text)
            and re.search(r"\b(invoice|bill|ledger)\b", text)):
        return text + " closed accounting month bill posting"
    return text

class Hybrid(Search):
    name = "bm25-minilm-l6-v2-rrf"

    def __init__(self):
        super().__init__()
        self.encoder = Encoder(self.docs)
        self.indices = {id(doc): i for i, doc in enumerate(self.docs)}

    def rank(self, text, baseline=False):
        if baseline:
            return super().rank(text, True)
        return self.rank_with_gap(text)[0]

    def rank_with_gap(self, text):
        text = expand(text.lower())
        lexical = super().rank(text)
        sparse = {self.indices[id(d)]: score for score,d,_ in lexical}
        similarities = self.encoder.similarities(text)
        dense = [int(i) for i in (-similarities).argsort()[:15] if similarities[i] >= .32]
        fused = reciprocal_ranks(sparse, dense)
        query_codes = codes(text)
        domain = classify(text)
        leader = next(iter(sparse), None)
        candidates = []
        for i, rrf in fused.items():
            doc = self.docs[i]
            if self.blocked(text, doc):
                continue
            exact = bool(query_codes & codes(doc["text"]))
            if self.opposed(text, doc):
                candidates.append((-1, 0, doc, False))
                continue
            sim = float(similarities[i])
            lexical_score = sparse.get(i, 0.0)
            # Rank agreement only orders candidates. Raw evidence controls abstention.
            priority = rrf + .22 * exact + .035 * (domain != "other" and domain == doc["module"])
            if i == leader and lexical_score >= 12:
                priority += .055
            if sim >= .60:
                priority += .06
            evidence = max(lexical_score, 24 * sim if sim >= .55 else 0)
            if not exact and sim < .46 and not (i == leader and lexical_score >= 12 and sim >= .32):
                evidence = min(evidence, 8)
            candidates.append((priority, evidence, doc, exact))
        candidates.sort(key=lambda row: -row[0])
        gap = 100 * (candidates[0][0] - candidates[1][0]) if len(candidates)>1 else 100
        return [(value, doc, exact) for _,value,doc,exact in candidates], gap


