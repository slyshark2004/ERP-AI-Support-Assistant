import math
from .engine import analyse

def f1(pairs):
    tp = sum(a and b for a,b in pairs)
    denominator = sum(int(a)+int(b) for a,b in pairs)
    return 2*tp/denominator if denominator else 1.0

def evaluate(rows, search, baseline=False):
    unclear, technical, times = [], [], []
    correct = hits = eligible = cost = 0
    for row in rows:
        p = analyse(row["input"], search, baseline)
        g = row["gold"]
        ok = p["solvable_by_ai"]["value"] == g["solvable_by_ai"]
        correct += ok
        unclear.append((not p["clarity"]["is_clear"], not g["is_clear"]))
        technical.append((p["requires_technical_team"], g["requires_technical_team"]))
        ids = {c["id"] for c in p["citations"]}
        refs = set(g["relevant_source_ids"])
        if refs:
            eligible += 1
            hits += bool(refs & ids)
        cost += p["telemetry"]["cost_usd"]
        times.append(p["telemetry"]["latency_ms"])
        checks = dict(scope=ok, clarity=len(set(unclear[-1]))==1,
                      routing=len(set(technical[-1]))==1, citation=not refs or refs & ids,
                      module=p["classification"]["module"]==g["module"])
        errors = [k for k,v in checks.items() if not v]
        if errors:
            print(p["ticket_id"], *errors, "retrieved", sorted(ids))
    n = len(rows)
    print("p95 seconds:", sorted(times)[math.ceil(.95*n)-1]/1000)
    metrics = dict(solvability_accuracy=correct/n, clarity_f1=f1(unclear),
                   technical_routing_f1=f1(technical), citation_hit_rate=hits/eligible if eligible else 0,
                   avg_cost_usd_per_ticket=cost/n)
    return {key: round(value,4) for key,value in metrics.items()}
