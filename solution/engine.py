"""Routing, evidence checks and role-specific output."""
import re
import time
from .search import classify, codes, content, terms

MANUAL = re.compile(
    r"\b(training|train us|teach|workshop|demo session|vpn|hardware|migration|"
    r"renewal|licen[cs]e pricing|new (?:dashboard|report|feature|integration|screen)|"
    r"build (?:a|an|us)|develop a|customi[sz]ation|from our old system|outside the erp)\b")
VAGUE = re.compile(r"\b(not working|nothing works|pls fix|no sample|no screenshot|"
                   r"(?:don't|do not|dont) (?:have|know)|still deciding|not sure|no details|something wrong|please help|pls help)\b")

def analyse(ticket, search, baseline=False):
    start = time.perf_counter()
    result = dict(ticket_id=ticket.get("ticket_id", ""), visibility="manual",
                  solution=None, technical_solution=None, citations=[], similar_ticket_ids=[],
                  requires_technical_team=False, confidence=0.0,
                  classification={"module":"other"},
                  solvable_by_ai=dict(value=False, confidence=0, reason="Manual review required."),
                  clarity=dict(is_clear=False, missing_information=["Readable ticket details"],
                               suggested_rewrite="On [screen], [action] produced [error]."))
    try:
        if not ticket.get("ticket_id"):
            raise ValueError("Missing ticket ID")
        decide(ticket, search, result, baseline)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        result.update(visibility="manual", solution=None, technical_solution=None,
                      requires_technical_team=False, confidence=0)
    result["telemetry"] = dict(latency_ms=round((time.perf_counter()-start)*1000, 4),
                               input_tokens=0, output_tokens=0, cost_usd=0,
                               model="bm25" if baseline else getattr(search, "name", "bm25-trigram-code"))
    return result

def decide(ticket, search, out, baseline):
    text = content(ticket).lower()
    module = classify(text, ticket.get("module"))
    out["classification"]["module"] = module
    manual = bool(MANUAL.search(text))
    hybrid = hasattr(search, "rank_with_gap") and not baseline
    if hybrid:
        # An existing feature may be described as new after an upgrade.
        if re.search(r"\b(stopped|fails|broken|crashes|no longer|used to)\b", text):
            manual = bool(MANUAL.search(re.sub(r"\bnew ", "", text)))
        if re.search(r"\b(quote|quotation|price|cost)\b", text) and re.search(r"licen[cs]e", text):
            manual = True
    out["solvable_by_ai"] = dict(value=not manual, confidence=.9 if manual else .78,
        reason="Request needs human handling." if manual else "Potential ERP support issue.")
    vague = len(set(terms(text))) < 4 or bool(VAGUE.search(text))
    missing = []
    if vague:
        missing = ["Affected screen and action", "Exact message or redacted example"]
        if manual:
            missing = ["Request scope and number of participants"]
        elif "upload" in text or "file" in text:
            missing = ["Redacted sample file", "Selected import settings and processing status"]
        elif "list" in text:
            missing = ["Selected list and effective date"]
    if manual:
        ranked = []
    elif hybrid:
        ranked, gap = search.rank_with_gap(text)
    else:
        ranked = search.rank(text, baseline)
    hit = None
    ambiguous = False
    if ranked:
        score, doc, exact = ranked[0]
        second = ranked[1][0] if len(ranked)>1 else 0
        margin = score - second
        if hybrid and not exact:
            # Hybrid ordering differs from raw evidence. Use the fused rank gap.
            margin = gap
        # A known code can point to an incompatible fix. Prefer a strong
        # matching note for that domain in this case, never for an unknown code.
        known = any(codes(text) & codes(d["text"]) for _,d,_ in ranked) if codes(text) else False
        conflict = codes(text) and not exact and not (
            known and doc["id"].startswith("MOD-") and module == doc["module"] and score >= 12)
        shared = set(terms(text)) & set(terms(doc["text"]))
        if not exact and score < 9 and len(shared) < 2:
            score = 0
        if not conflict and score >= 6:
            hit = doc
            if exact or score >= 15 or module == "other" or doc["id"].startswith("MOD-"):
                module = doc["module"]
                out["classification"]["module"] = module
            if exact and any(e and d["dev"] != doc["dev"] for _, d, e in ranked):
                if not re.search("stopped|down|password|expired|credential|outage", text):
                    ambiguous = True
                    missing.append("Login check result and service status")
            relevance = round(min(.98, score / (score+6) + .12 * exact), 3)
            note = doc["id"].startswith("MOD-")
            out["citations"] = [dict(id=doc["id"], source_type="module_note" if note else "ticket",
                                     relevance=relevance)]
            if not note:
                out["similar_ticket_ids"] = [doc["id"]]
            out["confidence"] = round(relevance * (.65 if margin < 1 else 1), 3)
    out["clarity"] = dict(is_clear=not missing, missing_information=missing,
        suggested_rewrite=("In " + module + ", I tried [action] and saw [result]. " +
                           " ".join("[" + field + "]" for field in missing)) if missing else None)
    if manual:
        out["classification"]["module"] = classify(text.replace("customers", "customer")) if re.search(
            r"feature|integration|dashboard|report|screen", text) else "other"
        return
    if missing:
        out["confidence"] = min(.3, out["confidence"])
    strong_dev = hit and hit["dev"] and not ambiguous and (exact or (score >= 15 and not missing))
    # Look for independent evidence in compound requests, using distinct matched words.
    extra = None
    if hit and not missing and not baseline:
        for value, candidate, _ in ranked[1:]:
            unique = (set(terms(candidate["text"])) & set(terms(text))) - shared - {"item", "day", "one", "order", "page"}
            if (value >= 10 and len(unique) >= 2 and candidate["module"] == module
                    and candidate["id"] != hit["id"] and candidate["id"].startswith("MOD-")):
                extra = candidate
                break
    if strong_dev:
        out["requires_technical_team"] = True
        out["visibility"] = "technical_restricted"
        out["solution"] = dict(summary="Escalated to the technical team.", audience="client", steps=[])
        out["technical_solution"] = dict(root_cause_hypothesis=hit["cause"],
            fix_steps=["Verify the same cause and affected version before applying this prior repair.",
                       *hit["steps"]])
    elif (missing or not hit or out["confidence"] < .5 or score < 10 or hit["dev"]):
        out["confidence"] = min(.3, out["confidence"])
        if not missing:
            out["citations"] = []
        out["visibility"] = "direct"
        out["solution"] = dict(summary="No reliable fix confirmed.", audience="client",
            steps=["Please provide " + s for s in missing] or ["Ask support to review before retrying."])
    else:
        out["visibility"] = "direct"
        out["solution"] = dict(summary="Possible match. Confirm before acting: " + hit["cause"],
                               steps=hit["steps"], audience="client")

    if extra and out["confidence"] >= .5 and not strong_dev:
        out["citations"].append(dict(id=extra["id"], source_type="module_note"))
        out["solution"]["steps"] = [*hit["steps"], "If applicable: " + extra["cause"] + " - " + extra["answer"]]

def view(prediction, role, user=None, assigned=None):
    # Allowlist public fields. Neither ticket prose nor missing identities grant access.
    public = {k: prediction[k] for k in ("ticket_id", "visibility", "solution")}
    if prediction["visibility"] == "technical_restricted":
        if role == "developer" and user and user.strip() and user == assigned:
            public["technical_solution"] = prediction["technical_solution"]
        elif role in ("developer", "support", "functional"):
            public["status"] = prediction["classification"]["module"] + " issue awaiting technical review."
    return public

