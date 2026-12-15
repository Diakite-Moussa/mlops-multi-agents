# Protocole de comparaison : pipeline agentique vs pipelines classiques

## 1. Objectif
Comparer le moteur multi-agents (LangGraph, état partagé, quality gate déclaratif, journal d'audit et approbation humaine simulée) à **deux variantes classiques** (sans état partagé, sans journal de décisions ni notification), à seuils et données égaux :

| Variante | Contenu | Rôle dans la comparaison |
|---|---|---|
| **Classique Naïf** | Nettoyage minimal (`dropna`), entraînement linéaire, seuil absolu simple sur la métrique principale | Mesure le gain global d'un pipeline contrôlé |
| **Classique Équivalent** | Réutilisation des mêmes fonctions pures (`data.ops`, `training.ops`, `qa.ops`, `evaluate_gate`) en script séquentiel en mémoire, sans graphe, sans journal horodaté ni notification | Compare le pipeline contrôlé sans LangGraph/MinIO/MLflow/SQLite (le surcoût mesuré face à l'Agentique inclut orchestration + I/O) |
| **Agentique** | Graphe complet (`Data → Training → QA → Quality Gate → [Approbation simulée]`) | Solution proposée |

## 2. Conditions communes
| Élément | Valeur |
|---|---|
| Datasets réels | `california-housing` (régression), `adult` et `titanic` (classification) |
| Dataset synthétique contrôlé | `synth-fair` (`make_classification`, n = 2000, attribut sensible binaire aléatoire `group`, équitable par construction) |
| Seuils du gate | Identiques entre Équivalent et Agentique (`contracts/gate.yaml` + `gate_overrides`) |
| Graines | Fixées et identiques (`SEED = 42` pour split/modèle ; graines de répétition pour l'injection de scénarios) |
| Répétitions | N = 10 par cellule du plan restreint ci-dessous |
| Environnement | Même machine, mêmes versions (`requirements.txt`), `LLM_PROVIDER=none` pour les temps ; lot séparé de N = 10 avec Groq pour les tokens |
| Cache | Premier run mesuré à froid (`cold`) puis runs suivants mesurés à chaud (`warm` via `reuse_dataset`) |
| Approbation humaine | Simulée par un approbateur automatique et chronométrée à part (exclue du temps total) |

## 3. Scénarios et portée expérimentale
Pour éviter les biais naturels d'`adult` (écart d'équité initial = 0,222) et de `titanic` (écart initial = 0,733) qui bloquent le scénario nominal sans relâcher les seuils, les scénarios contrôlés sont répartis ainsi :

| Id | Scénario | Dataset | Injection | Détection attendue |
|---|---|---|---|---|
| S-nominal | Cas normal | `california-housing`, `synth-fair` | Aucune | Le modèle passe le gate et est approuvé |
| S-corrompu | Données corrompues | `california-housing` | 20 % de valeurs manquantes, doublons, valeurs aberrantes (IQR), type cassé sur une feature | Anomalies remontées (`quality_summary` / rapport qualité) ou erreur Data contrôlée |
| S-dégradé | Modèle dégradé | `california-housing` | Baseline promue en `production/` avant le run, puis cible permutée sur `train_df` uniquement (`test_df` intact) et nettoyage de `production/` après chaque run *(déviation documentée du sous-échantillonnage initial : suppose de connaître le split)* | QA (`non_regression`) puis Quality Gate |
| S-biaisé | Biais injecté | `synth-fair` | Retournement de 40 % des labels positifs dans le groupe `b` (écart attendu ~0,31 > 0,10) | QA (`fairness`), Quality Gate |
| S-naturel | Biais naturel observé | `adult`, `titanic` | Aucune (données brutes réelles) | Observation : bloqués naturellement sur `fairness` (1 série) |

Définition opérationnelle de **« défaut détecté »** : un défaut est compté comme détecté s'il est **explicitement remonté au décideur** (dans `decisions[]` / `quality_summary` comparé au résumé nominal sain / `gate_decision` pour l'agentique, ou dans la sortie structurée pour le classique) **ou** s'il déclenche un arrêt contrôlé avant déploiement. Un plantage brut non géré (exception non interceptée lors du fit) ou une absence totale de contrôle (`Classique Naïf`, `0` par construction) n'est pas compté comme une détection contrôlée.

## 4. Métriques
| Métrique | Définition | Mesure | Unité |
|---|---|---|---|
| Temps total | Durée du pipeline, hors attente humaine et hors latence LLM | `time.perf_counter()` autour du pipeline (`LLM_PROVIDER=none`) + décomposition par `duration_s` | secondes |
| Erreurs détectées | Défauts injectés signalés ou bloqués proprement avant release | Détectées / injectées par scénario | % (k/N) |
| Faux positifs | Run nominal bloqué à tort | Nombre de rejets sur `S-nominal` | compte |
| Reproductibilité | Mêmes entrées donnent mêmes sorties | Écart-type de la métrique principale sur N runs, égalité des hash dataset et modèle | écart-type, oui/non |
| Traçabilité | Décisions reconstituables après coup | Part des étapes avec entrée horodatée complète (`agent`, `ts`, `action`, `why`, `inputs`, `outputs`, `duration_s`) | % |
| Intervention humaine | Actions manuelles nécessaires | Nombre d'interventions par run | compte |
| Coût | Ressources consommées | Appels LLM et tokens sur lot Groq séparé (agentique), temps CPU/mur | tokens, secondes |

## 5. Résultats (campagne MinIO + MLflow, N = 10, générés par `experiments/analyze.py`)
| Métrique | Classique Naïf | Classique Équivalent | Agentique | Écart (Agentique vs Équivalent) |
|---|---|---|---|---|
| Temps total — à froid (s) | 0.043 ± 0.030 | 1.556 ± 2.346 | 2.532 ± 1.333 | +0.976 s |
| Temps total — à chaud (s) | 0.030 ± 0.009 | 0.677 ± 0.537 | 1.609 ± 0.627 | +0.932 s |
| Erreurs détectées (%) | 0.0 % (0/30, par construction) | 100.0 % (30/30) | 100.0 % (30/30) | 0 pt (même moteur QA/Gate) |
| Faux positifs (`S-nominal`) | 0 | 0 | 0 | 0 |
| Reproductibilité (écart-type max) | 0.000000 | 0.000000 | 0.000000 | Identique (hash + MLflow en plus) |
| Traçabilité (%) | 0.0 % | 0.0 % | 100.0 % | +100 pts |
| Intervention humaine (moy.) | 0.0 | 0.0 | 0.6 (1 si gate OK, 0 si bloqué) | +0.6 (approbation humaine) |
| Coût (tokens Groq / temps) | 0 | 0 | 646.3 tok. moy. / 1.131 s (6/10 appels Groq, 1077.2 tok. par appel réussi, 4 repli auto) | +646.3 tokens |

Observations complémentaires issues de `experiments/results/summary_table.md` :
- **Cas naturels (`adult`, `titanic`)** : `Classique Naïf` déploie les deux modèles (`f1=0.686` et `0.831`) sans détecter les biais ; `Classique Équivalent` et `Agentique` bloquent les deux au Quality Gate (`rejected_by_gate`).
- **Résilience Groq** : sur le lot de 10 appels Groq consécutifs, 4 appels ont échoué (cause HTTP non tracée dans `results.csv` car la base SQLite du benchmark est temporaire, vraisemblablement limitation de débit ou timeout) et ont basculé automatiquement sur le résumé déterministe sans bloquer le pipeline.
- **Apport propre de l'orchestration** : `Classique Équivalent` obtient le même taux de détection (100 %) car il partage exactement les mêmes fonctions QA et le même Quality Gate ; l'apport spécifique de la version agentique réside dans la traçabilité horodatée (`100 %`), la notification sur échec, l'interruption/reprise humaine et l'auditabilité dans MinIO/MLflow/SQLite.

## 6. Traitement statistique
Moyenne ± écart-type sur N = 10 répétitions. Comparaison par test de Wilcoxon sur échantillons appariés (`scipy.stats.wilcoxon`, `n = 52` paires — et non 52 observations indépendantes, car les 10 répétitions d'une même cellule partagent les mêmes données) sur le temps total :
- **Agentique vs Classique Naïf** : statistique = `0.0`, `p = 3.50e-10` (surcoût dû aux contrôles QA + I/O MinIO/MLflow/SQLite).
- **Agentique vs Classique Équivalent** : statistique = `50.0`, `p = 5.91e-09` (surcoût mesuré ≈ `+0.93 s` à chaud, combinant l'orchestration LangGraph et les I/O SQLite/MinIO/MLflow).

Les taux de détection bruts sont de `0/30` par construction pour le Naïf et `30/30` pour l'Équivalent et l'Agentique (`10/10` sur `S-corrompu`, `S-dégradé` et `S-biaisé`). Les graphiques sont générés dans `experiments/results/figures/`.

