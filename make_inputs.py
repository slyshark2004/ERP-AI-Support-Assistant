"""Create JSONL input without gold labels and include a separate demo for view."""
import json
from pathlib import Path

rows = json.loads(Path("data/tickets/practice_tickets.json").read_text(encoding="utf8"))
demo = dict(ticket_id="T-90001", client_id="C-099", created_at="2026-12-01T12:00:00Z",
            subject="Stock valuation", description="INV-VAL-900 stock value run blocked for hours.")
with open("my_tickets.jsonl", "w", encoding="utf8") as f:
    for row in rows:
        print(json.dumps(row["input"]), file=f)
    print(json.dumps(demo), file=f)
