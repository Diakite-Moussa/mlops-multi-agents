# MLOps Multi-Agents

Moteur MLOps **générique** : on dépose un dataset tabulaire (CSV) avec son contrat YAML dans MinIO, et quatre agents spécialisés, orchestrés par LangGraph, produisent, testent et déploient un modèle après approbation humaine. Le moteur (`engine/`) ne change jamais d'un dataset à l'autre.

Projet 4, Cloud & IA, Université Mundiapolis.

## Architecture

```
MinIO (raw) -> Data -> Training -> QA -> Quality Gate -> [Approbation humaine] -> Release -> Kubernetes
                 |         |        |
                 +---------+--------+--> MinIO (datasets, modèles, rapports) + MLflow
```

| Agent | Rôle | Droits |
|---|---|---|
| **Data** | Qualité, nettoyage journalisé, hash SHA-256, versionnement | Lit `raw/`, écrit `datasets/` |
| **Training** | Pipeline scikit-learn dynamique, seeds fixées, suivi MLflow | Lit `datasets/`, écrit les modèles candidats |
| **QA** | Non-régression, robustesse, dérive, équité | Lecture seule, écrit `qa_report.json` |
| **Release** | Build, déploiement progressif, rollback | Seul à détenir le kubeconfig, après approbation |

Un échec d'agent arrête le pipeline et notifie. Le quality gate est déclaratif (`contracts/gate.yaml`, surchargeable via `gate_overrides` dans chaque contrat).

## État d'avancement

| Sprint | Contenu | État |
|---|---|---|
| S0 | Socle : dépôt, infra, contrat YAML, stockage MinIO, datasets de test | Terminé |
| S1 | Agent Data | Terminé |
| S2 | Agent Training | Terminé |
| S3 | Agent QA | Terminé |
| S4 | Quality Gate + orchestration LangGraph | Terminé |
| S5 | Registre + Release + Kubernetes | À faire |
| S6 | CI/CD (GitHub Actions) | À faire |
| S7 | IHM de suivi et d'approbation | À faire |
| S8 | Comparaison agentique vs classique | À faire |
| S9 | Durcissement, dataset « surprise », démo | À faire |
| S10 | Rapport et soutenance | À faire |

## Contrat de dataset

Chaque dataset est décrit par un contrat validé par Pydantic (`engine/contract.py`) :

```yaml
dataset:
  name: clients
  file: clients.csv
  target: churn
  task: classification          # ou regression
  id_columns: [client_id]
  sensitive_features: [gender]  # optionnel
  metric_primary: f1
  gate_overrides: {}            # optionnel
```

Le contrat refuse les champs inconnus, vérifie que la métrique correspond à la tâche (classification : `accuracy`, `f1`, `precision`, `recall`, `roc_auc` ; régression : `rmse`, `mae`, `r2`) et contrôle les surcharges du gate.

Contrats fournis dans `contracts/` : `adult`, `titanic`, `california-housing`, plus `example` et les seuils par défaut du Quality Gate (`contracts/gate.yaml`).

## Organisation MinIO

```
raw/<nom>/                  dataset brut + contract.yaml
datasets/<nom>/<hash>/      clean.csv, quality_report.json
models/<nom>/<version>/     model.joblib, metadata.json
reports/<nom>/<run_id>/     qa_report.json, release_report.json
mlflow/                     artefacts MLflow
```

## Démarrage rapide

### 1. Installation

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash) ; Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # puis changer les mots de passe
```

### 2. Infrastructure locale (MinIO, MLflow, PostgreSQL)

```bash
docker compose --env-file .env -f infra/docker-compose.yml up -d --build
```

- MinIO console : http://localhost:9001
- MLflow : http://localhost:5000

### 3. Image `mc` et comptes des agents

```bash
docker build -t local/mc infra/mc          # client MinIO (mc) utilisé par le script ci-dessous
bash scripts/setup_agent_accounts.sh       # crée agent-data, agent-training, agent-qa et agent-release (idempotent)
```

Les identifiants des agents viennent du `.env` (`AGENT_*_USER` / `AGENT_*_PASSWORD`). Sans ces comptes, les agents refusent de démarrer : il n'y a volontairement aucun repli sur le compte root. Les tests de permissions (`tests/test_agent_permissions.py`) se sautent tant que les comptes n'existent pas.

### 4. Buckets et datasets de test

```bash
python -m scripts.init_storage          # crée les buckets (idempotent)
python -m scripts.prepare_datasets      # dépose adult, titanic, california-housing dans raw/
```

Les datasets sont téléchargés via scikit-learn (OpenML), sans compte ni clé API.

### 5. Valider un contrat

```bash
python -m scripts.validate_contract contracts/example.yaml
```

### 6. Exécuter le pipeline (LangGraph + Quality Gate)

```bash
python -m engine.run run california-housing
python -m engine.run approve <run_id> --comment "Validation"
python -m engine.run reject <run_id> --comment "Motif du rejet"
python -m engine.run list
python -m engine.run show <run_id>
```

*(Alias équivalent : `python -m scripts.run_pipeline ...` ; option `--tests-failed` disponible pour la CI en S6.)*

L'état des runs est persisté dans SQLite (`CHECKPOINT_DB_PATH`, par défaut `logs/checkpoints.db`) et exposé en Python via `engine/orchestrator/api.py` (`list_runs`, `get_run`, `decide`). La synthèse QA utilise Groq (`GROQ_API_KEY` optionnelle, envoi des métriques agrégées uniquement — aucune ligne brute) avec repli déterministe automatique (`LLM_PROVIDER=none` pour désactiver tout appel externe).

## Tests

```bash
pytest -q                          # tous les tests (le test d'intégration se saute si MinIO est éteint)
pytest -m "not integration"        # sans infrastructure
```

## Structure du dépôt

```
engine/        moteur générique (contrat, stockage, agents, gate, orchestrateur)
contracts/     contrats YAML des datasets et configuration du Quality Gate (`gate.yaml`)
scripts/       outils en ligne de commande
tests/         tests unitaires et d'intégration
infra/         docker-compose, Dockerfiles (MinIO, mc, MLflow)
docs/          protocole de comparaison (metrics.md)
k8s/ serving/ ui/ experiments/   prévus pour S5 à S8
.github/       workflows CI/CD (S6)
```

## Sécurité

- Un compte MinIO par agent, avec politiques minimales : fait pour Data, Training, QA et Release (`infra/minio/policies/`), vérifié par les tests.
- Un seul kubeconfig, côté Release, avec RBAC limité à un namespace (prévu, S5).
- Release refuse de démarrer sans `approval=true` dans l'état (prévu, S5).
- Secrets séparés dans GitHub Actions (prévu, S6).

## Documentation

- [Protocole de comparaison agentique vs classique](docs/metrics.md)