"""Sparse retrieval. Only historical tickets and module notes enter this index."""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

INDEX = Path("index/docs.json")
PREFIX = dict(fin="finance", inv="inventory", sal="sales", prc="procurement",
              hr="hr_payroll", sys="other")
DOMAINS = {
    "finance": "finance bank cash ledger voucher payment accounting petty balance bill tax",
    "inventory": "inventory stock batch serial warehouse shelf store valuation pallet tool",
    "sales": "sales rate customer delivery discount dispatch salesperson packing invoice",
    "procurement": "procurement buyer supplier vendor purchase buying requisition po",
    "hr_payroll": "employee staff salary attendance leave payroll payslip badge hr wages",
    "other": "portal audit ticket profile attachment login"
}
STOP = set("the a an to in on at i of and for is it with my our this that has have was are be from but can we please pls help check again since today still after when only now do does its need".split())
ALIASES = dict(box="carton", boxes="carton", cartons="carton", pieces="piece", counts="count", vendor="supplier", salary="pay", wages="pay", posting="post",
               posted="post", valuation="value", duplicate="double", twice="double",
               doubled="double", blank="empty", previous="old", incorrect="wrong",
               buying="purchase", surplus="extra", excess="extra", parts="part", product="part", products="part",
               voided="cancel", rejected="refuses", reject="refuses", expired="use-by",
               date="day", dates="day", prices="rate", price="rate", dispatch="delivery", saved="save", cancelled="cancel")

def terms(text):
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [ALIASES.get(w, w) for w in words if w not in STOP]

def codes(text):
    return set(re.findall(r"\b[a-z]{2,6}(?:-[a-z]+)*-\d{3,}\b", text.lower()))

def content(t):
    return " ".join(t.get(k) or "" for k in ("subject", "description", "attachments_text"))

def classify(text, hint=None):
    for code in sorted(codes(text)):
        prefix = code.split("-")[0]
        if prefix in PREFIX:
            return PREFIX[prefix]
    words = set(terms(text))
    scores = {m: len(words.intersection(terms(v))) + .2 * (m == hint)
              for m, v in DOMAINS.items()}
    return max(scores, key=scores.get) if max(scores.values()) else "other"

def build(path):
    docs = []
    for t in json.loads(Path(path).read_text(encoding="utf8")):
        text = " ".join([content(t), t["root_cause"], *t["error_codes"], *t["config_keys"]])
        docs.append(dict(id=t["ticket_id"], text=text, module=classify(text, t.get("module")),
                         dev=t["resolved_by_role"] == "developer" or "developer only" in t["solution"].lower(), cause=t["root_cause"],
                         answer=t["solution"], steps=t["resolution_steps"]))
    for file in sorted(Path("data/modules").glob("*.txt")):
        for line in file.read_text(encoding="utf8").splitlines():
            if line.startswith("- ") and ":" in line:
                issue, answer = line[2:].split(":", 1)
                docs.append(dict(id="MOD-" + file.stem.upper(), text=issue, module=file.stem,
                                 dev=False, cause=issue, answer=answer.strip(), steps=[answer.strip()]))
    INDEX.parent.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps(docs, indent=2), encoding="utf8")

def grams(words):
    return {w[i:i+3] for w in words for i in range(len(w)-2)}

class Search:
    def __init__(self):
        self.docs = json.loads(INDEX.read_text(encoding="utf8"))
        self.postings = defaultdict(list)
        self.lengths = []
        self.trigrams = []
        for i, doc in enumerate(self.docs):
            words = terms(doc["text"])
            self.lengths.append(len(words))
            self.trigrams.append(grams(words))
            for word, count in Counter(words).items():
                self.postings[word].append((i, count))
        self.mean = sum(self.lengths) / len(self.docs)

    @staticmethod
    def opposed(text, doc):
        refused = re.search(r"\b(refus\w*|reject\w*|declin\w*|(?:not|never) accept|send back)\b", text.lower())
        return refused and re.search(r"should be accepted|agreed to accept", doc["text"].lower())

    @staticmethod
    def blocked(text, doc):
        absent = set(re.findall(r"\b(?:no|without) (\w+)", text.lower()))
        contradiction = absent.intersection(terms(doc["cause"])) - {"day", "payment", "name", "number"}
        return bool(contradiction and not doc["id"].startswith("MOD-"))

    def rank(self, text, baseline=False):
        query = set(terms(text))
        qgrams = grams(query)
        errors = codes(text)
        scores = Counter()
        for word in sorted(query):
            matches = self.postings.get(word, [])
            weight = math.log((len(self.docs) + 1) / (len(matches) + .5))
            for i, count in matches:
                # BM25 with k1=1.2 and b=0.75
                norm = .25 + .75 * self.lengths[i] / self.mean
                scores[i] += weight * count * 2.2 / (count + 1.2 * norm)
        domain = classify(text)
        results = []
        for i, bm in scores.most_common(15):
            doc = self.docs[i]
            overlap = len(qgrams & self.trigrams[i]) / max(1, len(qgrams | self.trigrams[i]))
            exact = bool(errors & codes(doc["text"]))
            # Negative intent can contradict a historical fix even with the same error code.
            opposite = self.opposed(text, doc)
            same_domain = domain != "other" and domain == doc["module"]
            score = bm + 10 * overlap + 15 * exact + 4 * same_domain
            # Do not assume an object exists when the requester explicitly denies it.
            if self.blocked(text, doc):
                continue
            if opposite and not baseline:
                score = 0
                exact = False
            if baseline:
                score = bm
            results.append((score, doc, exact))
        return sorted(results, key=lambda x: -x[0])

