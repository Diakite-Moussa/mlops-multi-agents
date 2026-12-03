"""Valide un contrat YAML.

Usage : python -m scripts.validate_contract contracts/example.yaml
"""
import sys

from engine.contract import ContractError, load_contract

if len(sys.argv) != 2:
    sys.exit("usage : python -m scripts.validate_contract <contrat.yaml>")
try:
    c = load_contract(sys.argv[1])
except (ContractError, FileNotFoundError) as e:
    print(f"CONTRAT INVALIDE\n{e}")
    sys.exit(1)
print(f"contrat valide : {c.name} ({c.task}, cible={c.target}, métrique={c.metric_primary})")
