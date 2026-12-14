"""Lance le pipeline LangGraph en local jusqu'à la gate, ou reprend un run interrompu.

Usage :
  python -m scripts.run_pipeline run adult
  python -m scripts.run_pipeline approve <run_id> --comment "OK"
  python -m scripts.run_pipeline reject <run_id> --comment "Biais trop élevé"
"""
import argparse
import json

from engine.orchestrator import resume_pipeline, run_pipeline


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
    print(f"decisions ({len(state.get('decisions', []))}): {[d['agent'] + ':' + d['action'] for d in state.get('decisions', [])]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrateur MLOps (S4)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Exécuter le pipeline jusqu'à la gate")
    p_run.add_argument("dataset", help="Nom du dataset dans raw/ (ex: adult)")
    p_run.add_argument("--run-id", default=None)

    for action in ("approve", "reject"):
        p = sub.add_parser(action, help=f"{action} un run en attente")
        p.add_argument("run_id")
        p.add_argument("--comment", default="")

    args = parser.parse_args()
    if args.cmd == "run":
        _print_summary(run_pipeline(args.dataset, run_id=args.run_id))
    else:
        _print_summary(resume_pipeline(args.run_id, approved=(args.cmd == "approve"), comment=args.comment))


if __name__ == "__main__":
    main()