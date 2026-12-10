"""Run an experiment, resume it with the same settings, or inspect its decisions."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from urllib.parse import urlsplit

from .journal import open_journal
from .model import Endpoint, Fixture, ModelError
from .policy import policy_space
from .runner import digest
from .search import Experiment, trace_id
from .stream import STREAM_TASKS
from .symbolic import Symbolic
from .tasks import TASKS


def integer_range(low, high):
    def parse(value):
        number = int(value)
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"expected an integer from {low} to {high}")
        return number
    return parse


def runtime_hash():
    package = Path(__file__).parent
    return digest({path.name: sha256(path.read_bytes()).hexdigest()
                   for path in sorted(package.glob("*.py"))})


def write_report(directory, report):
    output = directory / "report.json"
    temporary = directory / "report.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(output)
    return output


def run(args):
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("search seeds must be unique")
    tasks = TASKS if args.suite == "scalar" else STREAM_TASKS
    if args.backend == "fixture" and args.suite != "scalar":
        raise ValueError("fixture mode requires the scalar suite")
    provider = args.backend in {"endpoint", "hybrid"}
    if args.token_ceiling is not None and args.backend != "endpoint":
        raise ValueError("token ceiling requires an endpoint solver")
    if args.proposal_catalog and not provider:
        raise ValueError("proposal catalog requires an endpoint proposer")
    if args.json_mode and not provider:
        raise ValueError("JSON mode requires an endpoint solver or proposer")
    if len(args.seeds) > 1 and args.pilot:
        raise ValueError("a pilot takes exactly one seed")
    model = proposer = Fixture(tasks)
    if provider:
        url = urlsplit(args.base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ValueError("use an HTTP(S) base URL without credentials, query, or fragment")
        if args.backend == "endpoint":
            if not args.solver:
                raise ValueError("--solver is required with --backend endpoint")
            model = Endpoint(args.base_url, args.solver, args.timeout, args.seed_requests,
                             args.max_completion_tokens, args.json_mode)
        else:
            if args.solver or not args.proposer or args.pilot:
                raise ValueError("hybrid runs require --proposer and use the symbolic solver")
            model = Symbolic()
        proposer = Endpoint(args.base_url, args.proposer or args.solver, args.timeout,
                            args.seed_requests, args.max_completion_tokens, args.json_mode)
    elif args.solver or args.proposer or args.seed_requests:
        raise ValueError("model and provider seed options require an endpoint")
    if args.backend == "symbolic":
        model = proposer = Symbolic()
    config = {
        "seeds": args.seeds, "budget": args.budget, "dev_trials": args.dev_trials,
        "test_trials": args.test_trials, "backend": args.backend,
        "solver": model.model if args.backend != "fixture" else "fixture",
        "proposer": proposer.model if args.backend != "fixture" else "fixture",
        "provider_seed_requested": args.seed_requests,
        "json_mode": args.json_mode, "proposal_catalog": args.proposal_catalog,
        "suite": args.suite, "call_cap": args.call_cap, "token_ceiling": args.token_ceiling,
        "adaptive": args.adaptive, "pilot": args.pilot,
        "base_url": args.base_url if provider else None,
        "max_completion_tokens": args.max_completion_tokens if provider else None,
    }
    manifest = config | {
        "runtime_sha256": runtime_hash(),
        "benchmark_sha256": digest([asdict(task) for task in tasks]),
        "python": ".".join(map(str, sys.version_info[:3])),
        "task_counts": {split: sum(task.split == split for task in tasks)
                        for split in ("dev", "validation", "test")},
        "synthetic": args.backend == "fixture",
    }
    if manifest["synthetic"]:
        print("Fixture mode: synthetic outcomes for integration verification.", file=sys.stderr)
    with open_journal(args.run_dir, manifest) as journal:
        experiment = Experiment(tasks, model, proposer, journal, config | {"workers": args.workers})
        report = experiment.pilot() if args.pilot else experiment.run()
        output = write_report(args.run_dir, {"manifest": manifest} | report)
    label = {"fixture": "Synthetic fixture", "endpoint": "Endpoint", "symbolic": "Offline symbolic",
             "hybrid": "Endpoint proposer with symbolic solver"}
    print(f"{label[args.backend]} results")
    unit = "solver/planner calls" if args.backend in {"symbolic", "hybrid"} else "model calls"
    for method, values in report.get("test", {"dev": report.get("pilot_dev")}).items():
        print(f"  {method:<8} {values['solved']:>3}/{values['trials']:<3} solved  "
              f"{values['model_calls']:>4} {unit}  "
              f"{values['tokens'] if values['tokens'] is not None else 'unknown'} tokens")
    print(output)


def inspect(args):
    report = json.loads((args.run_dir / "report.json").read_text())
    if report["manifest"]["synthetic"]:
        print("Fixture mode: synthetic decisions.")
    for decision in report.get("decisions", []):
        if args.method and decision["key"].split("/")[1] != args.method:
            continue
        print(f"{decision['key']}  {'promoted' if decision['promoted'] else 'retained incumbent'}  "
              f"{decision['source']}")
        if decision["hypothesis"]:
            print(f"  {decision['hypothesis']}")
        if decision.get("fallback_reason"):
            print(f"  Fallback: {decision['fallback_reason']}")
        print(f"  {json.dumps(decision['candidate'], sort_keys=True)}")
        if decision["evidence"]:
            print(f"  Evidence: {', '.join(decision['evidence'])}")


def show_trace(args):
    path = (args.run_dir / "journal.sqlite3").resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        for (encoded,) in connection.execute("SELECT payload FROM records WHERE namespace = 'rollout'"):
            row = json.loads(encoded)
            if trace_id(row) == args.trace_id:
                print(json.dumps(row, indent=2, sort_keys=True))
                return
    raise ValueError(f"trace ID not found: {args.trace_id}")


def parser():
    root = argparse.ArgumentParser(prog="harnesslab", description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    experiment = sub.add_parser("run", help="run or resume the budget-matched experiment")
    experiment.add_argument("--run-dir", type=Path, required=True)
    experiment.add_argument("--backend", choices=("fixture", "symbolic", "endpoint", "hybrid"), default="fixture")
    experiment.add_argument("--base-url", default="https://api.openai.com/v1")
    experiment.add_argument("--solver", help="model identifier for solving and replanning")
    experiment.add_argument("--proposer", help="model identifier for search proposals (defaults to solver)")
    experiment.add_argument("--seed-requests", action="store_true", help="send seeds if supported by the provider")
    experiment.add_argument("--suite", choices=("scalar", "streams"), default="scalar")
    experiment.add_argument("--adaptive", action="store_true", help="search state-dependent policies and add a global-policy control")
    experiment.add_argument("--pilot", action="store_true", help="run only the development baseline")
    experiment.add_argument("--call-cap", type=integer_range(1, 8), default=6,
                            help="maximum solver and planner calls per rollout")
    experiment.add_argument("--token-ceiling", type=integer_range(100, 1000000),
                            help="discard an over-ceiling reply and stop; providers can still bill that reply")
    experiment.add_argument("--proposal-catalog", action="store_true",
                            help="restrict all search arms to a bounded action catalog with schema-constrained proposals")
    experiment.add_argument("--json-mode", action="store_true", help="request JSON-object output at supported endpoints")
    experiment.add_argument("--max-completion-tokens", type=integer_range(32, 16000), default=512)
    experiment.add_argument("--timeout", type=integer_range(1, 600), default=90)
    experiment.add_argument("--workers", type=integer_range(1, 32), default=2)
    experiment.add_argument("--budget", type=integer_range(1, len(policy_space()) - 1), default=4)
    experiment.add_argument("--dev-trials", type=integer_range(1, 20), default=1)
    experiment.add_argument("--test-trials", type=integer_range(1, 20), default=2)
    experiment.add_argument("--seeds", nargs="+", type=integer_range(0, 2**31 - 1), default=[17, 31, 47])
    experiment.set_defaults(handler=run)

    details = sub.add_parser("inspect", help="print the proposal and promotion history")
    details.add_argument("--run-dir", type=Path, required=True)
    details.add_argument("--method", choices=("trace", "scores", "random", "trace_global"))
    details.set_defaults(handler=inspect)

    trace = sub.add_parser("trace", help="read the saved rollout behind an evidence ID")
    trace.add_argument("--run-dir", type=Path, required=True)
    trace.add_argument("trace_id")
    trace.set_defaults(handler=show_trace)
    return root


def main():
    args = parser().parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError, sqlite3.Error, ModelError) as exc:
        print(f"harnesslab: {exc}", file=sys.stderr)
        return 1
    return 0
