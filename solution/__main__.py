"""Command-line entry point. Run from the repository root."""
import argparse
import json
from pathlib import Path
from .engine import analyse, view
from .metrics import evaluate
from .search import Search, build

def get_search(legacy=False):
    if legacy:
        return Search()
    from .hybrid import Hybrid
    return Hybrid()

def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index").add_argument("--tickets", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--legacy", action="store_true")
    test = commands.add_parser("evaluate")
    test.add_argument("--gold", required=True, type=Path)
    test.add_argument("--out", required=True, type=Path)
    test.add_argument("--baseline", action="store_true")
    test.add_argument("--legacy", action="store_true")
    show = commands.add_parser("view")
    show.add_argument("--predictions", required=True)
    show.add_argument("--ticket-id", required=True)
    show.add_argument("--role", required=True, choices=["client","support","functional","developer"])
    show.add_argument("--user")
    show.add_argument("--assigned-to")
    args = parser.parse_args()
    if args.command == "index":
        build(args.tickets)
    elif args.command == "predict":
        search = get_search(args.legacy)
        with open(args.input, encoding="utf-8-sig") as src, open(args.output,"w",encoding="utf8") as dest:
            for line in src:
                try:
                    ticket = json.loads(line)
                except ValueError:
                    ticket = {}
                if not isinstance(ticket, dict) or not ticket:
                    ticket = {}
                print(json.dumps(analyse(ticket, search)), file=dest)
    elif args.command == "evaluate":
        rows = json.loads(args.gold.read_text(encoding="utf-8-sig"))
        metrics = evaluate(rows, get_search(args.legacy or args.baseline), args.baseline)
        record = dict(schema_version="1.0", candidate_name="Shreyansh Tandey",
                      dataset=args.gold.name, n_tickets=len(rows), metrics=metrics)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
        print(json.dumps(metrics))
    else:
        with open(args.predictions, encoding="utf8") as src:
            for line in src:
                prediction = json.loads(line)
                if prediction["ticket_id"] == args.ticket_id:
                    print(json.dumps(view(prediction, args.role, args.user, args.assigned_to), indent=2))
                    return
        parser.error("Ticket ID not found")

if __name__ == "__main__":
    main()
