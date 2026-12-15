"""Point d'entrée CLI du moteur MLOps (S4).

Usage :
  python -m engine.run run california-housing
  python -m engine.run run california-housing --tests-failed
  python -m engine.run approve <run_id> --comment "OK"
  python -m engine.run reject <run_id> --comment "Biais trop élevé"
  python -m engine.run list
  python -m engine.run show <run_id>
"""
import argparse
import json
import sys

from engine.orchestrator import decide, get_run, list_runs, run_pipeline


def _print_summary(state: dict) -> None:
    print(f"run_id : {state.get('run_id')}")
    print(f"status : {state.get('status')}")
    if state.get("metrics"):
        print(f"metrics : {json.dumps(state['metrics'])}")
    if state.get("qa_summary"):
        print(f"summary ({state['qa_summary']['provider']}): {state['qa_summary']['summary']}")
    if state.get("gate_decision"):
        print(f"gate_passed : {state['gate_decision']['passed']}")
        if state["gate_decision"]["reasons"]:
            print(f"reasons : {state['gate_decision']['reasons']}")
    if state.get("error"):
        print(f"error : {state['error']}")
    decisions = [f"{d['agent']}:{d['action']}" for d in state.get("decisions", [])]
    print(f"decisions ({len(decisions)}): {decisions}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Orchestrateur MLOps (S4)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Exécuter le pipeline jusqu'à la gate")
    p_run.add_argument("dataset", help="Nom du dataset dans raw/ (ex: adult)")
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument(
        "--tests-failed",
        action="store_true",
        help="Signaler au Quality Gate que les tests CI ont échoué",
    )

    for action in ("approve", "reject"):
        p = sub.add_parser(action, help=f"{action} un run en attente")
        p.add_argument("run_id")
        p.add_argument("--comment", default="")
        if action == "approve":
            p.add_argument("--deploy", action="store_true", help="Déclencher l'Agent Release après approbation")

    sub.add_parser("list", help="Lister les runs enregistrés")

    p_show = sub.add_parser("show", help="Afficher le détail complet d'un run")
    p_show.add_argument("run_id")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "run":
            state = run_pipeline(args.dataset, run_id=args.run_id, tests_passed=not args.tests_failed)
            _print_summary(state)
            if state.get("status") in ("failed", "rejected_by_gate"):
                sys.exit(1)
        elif args.cmd in ("approve", "reject"):
            deploy = bool(getattr(args, "deploy", False))
            state = decide(args.run_id, approved=(args.cmd == "approve"), comment=args.comment, enable_release=deploy)
            _print_summary(state)
            if state.get("status") == "failed":
                sys.exit(1)
        elif args.cmd == "list":
            for r in list_runs():
                print(f"{r.get('run_id')}\t{r.get('dataset_name')}\t{r.get('status')}\t{r.get('updated_at')}")
        elif args.cmd == "show":
            print(json.dumps(get_run(args.run_id), indent=2, ensure_ascii=False))
    except ValueError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
