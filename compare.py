"""Run both versions on an independent synthetic file, without reading it during retrieval."""
from pathlib import Path
from solution.search import Search
from solution.hybrid import Hybrid
from solution.engine import analyse
from solution.metrics import f1
import math

def cases():
    lines = Path("challenge.txt").read_text(encoding="utf8").splitlines()
    for n, line in enumerate(lines[1:], 1):
        kind, source, module, text = line.split("|")
        ticket = dict(ticket_id=f"T-{80000+n}", client_id="C-999", created_at="2026-12-01T12:00:00Z",
                      subject="", description=text)
        yield ticket, kind, source, module

def run(engine):
    timing, clarity, technical, details = [], [], [], []
    for ticket, kind, source, module in cases():
        p = analyse(ticket, engine)
        timing.append(p["telemetry"]["latency_ms"])
        clarity.append((not p["clarity"]["is_clear"], kind=="unclear"))
        technical.append((p["requires_technical_team"], kind=="dev"))
        found = [c["id"] for c in p["citations"]]
        if not p["solvable_by_ai"]["value"]:
            action = "manual"
        elif not p["clarity"]["is_clear"]:
            action = "unclear"
        elif p["requires_technical_team"]:
            action = "dev"
        elif p["confidence"] < .5:
            action = "unknown"
        else:
            action = "direct"
        details.append(dict(id=ticket["ticket_id"], expected=kind, action=action,
                            module_ok=p["classification"]["module"]==module,
                            scope_ok=p["solvable_by_ai"]["value"]==(kind!="manual"),
                            source=source, found=found, description=ticket["description"]))
    supported = [d for d in details if d["source"]!="-"]
    unknown = [d for d in details if d["expected"]=="unknown"]
    metrics = dict(scope=sum(d["scope_ok"] for d in details), clarity_f1=f1(clarity),
                   tech_f1=f1(technical), modules=sum(d["module_ok"] for d in details),
                   actions=sum(d["expected"]==d["action"] for d in details),
                   hits=sum(d["source"] in d["found"] for d in supported),
                   withheld=sum(d["action"]=="unknown" for d in unknown),
                   p95_ms=sorted(timing)[math.ceil(.95*len(timing))-1])
    return metrics, details

if __name__ == "__main__":
    for name, engine in [("v1", Search()), ("hybrid", Hybrid())]:
        scores, rows = run(engine)
        print(name, scores)
        for d in rows:
            if d["action"]!=d["expected"] or d["source"]!="-" and d["source"] not in d["found"]:
                print(d["id"], d["expected"], d["action"], d["source"], d["found"])
