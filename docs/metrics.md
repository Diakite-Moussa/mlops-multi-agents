# Protocole de comparaison : pipeline agentique vs pipeline classique

## 1. Objectif
Comparer le moteur multi-agents (LangGraph, état partagé, quality gate, approbation humaine) à un
pipeline classique (script linéaire sans état partagé ni décisions tracées), à seuils et données égaux.

## 2. Conditions communes
| Élément | Valeur |
|---|---|
| Datasets | `adult`, `titanic`, `california-housing` |
| Seuils du gate | Identiques des deux côtés (ceux du contrat, sinon valeurs par défaut) |
| Graines | Fixées, identiques des deux côtés |
| Répétitions | N = 10 par (pipeline, dataset, scénario) |
| Environnement | Même machine, mêmes versions (`requirements.txt`), MinIO et MLflow locaux |
| Approbation humaine | Simulée par un approbateur automatique et chronométrée à part |

## 3. Scénarios
| Id | Scénario | Injection | Détection attendue |
|---|---|---|---|
| S-nominal | Cas normal | Aucune | Le modèle est promu |
| S-corrompu | Données corrompues | 20 % de valeurs manquantes, doublons, valeurs aberrantes, type cassé | Agent Data (rapport qualité) |
| S-dégradé | Modèle dégradé | Entraînement volontairement affaibli (peu de données ou labels bruités) | QA (non-régression) puis gate |
| S-biaisé | Biais injecté | Cible corrélée à l'attribut sensible | QA (équité), gate |

## 4. Métriques
| Métrique | Définition | Mesure | Unité |
|---|---|---|---|
| Temps total | Durée du pipeline, hors attente humaine | Horodatages début/fin du run | secondes |
| Erreurs détectées | Défauts injectés signalés avant la release | Détectées / injectées par scénario | % |
| Faux positifs | Run nominal bloqué à tort | Nombre de rejets sur S-nominal | compte |
| Reproductibilité | Mêmes entrées donnent mêmes sorties | Écart-type de la métrique principale sur N runs, égalité des hash dataset et modèle | écart-type, oui/non |
| Traçabilité | Décisions reconstituables après coup | Part des étapes avec entrée horodatée (qui, quoi, pourquoi, entrées/sorties) | % |
| Intervention humaine | Actions manuelles nécessaires | Nombre d'interventions par run | compte |
| Coût | Ressources consommées | Appels LLM et tokens (agentique), CPU/temps (les deux) | tokens, secondes |

## 5. Résultats attendus (tableau à remplir en S8)
| Métrique | Classique | Agentique | Écart |
|---|---|---|---|
| Temps total (s) | | | |
| Erreurs détectées (%) | | | |
| Faux positifs | | | |
| Reproductibilité (écart-type) | | | |
| Traçabilité (%) | | | |
| Intervention humaine | | | |
| Coût | | | |

## 6. Traitement statistique
Moyenne ± écart-type sur N = 10 répétitions. Comparaison par test de Wilcoxon (échantillons appariés)
sur le temps total. Les taux de détection sont donnés avec leurs effectifs bruts (par ex. 9/10).