## Synthèse comparative (S8)

| Métrique | Classique Naïf | Classique Équivalent | Agentique |
|---|---|---|---|
| Temps total — à froid (s) | 0.043 ± 0.030 | 1.556 ± 2.346 | 2.532 ± 1.333 |
| Temps total — à chaud (s) | 0.030 ± 0.009 | 0.677 ± 0.537 | 1.609 ± 0.627 |
| Erreurs détectées (%) | 0.0 % (0/30) | 100.0 % (30/30) | 100.0 % (30/30) |
| Faux positifs (S-nominal) | 0 | 0 | 0 |
| Reproductibilité (écart-type max) | 0.000000 | 0.000000 | 0.000000 |
| Traçabilité (%) | 0.0 % | 0.0 % | 100.0 % |
| Intervention humaine (moy.) | 0.0 | 0.0 | 0.6 |
| Coût Groq (tokens moy.) | 0 | 0 | 646.3 (1.131 s) |

### Tests de Wilcoxon (temps appariés, hors LLM)
- Agentique vs Naïf : {'n': 52, 'statistic': 0.0, 'p_value': 3.503864964208263e-10}
- Agentique vs Équivalent : {'n': 52, 'statistic': 50.0, 'p_value': 5.90875946718203e-09}

### Détail par (pipeline, dataset, scénario)
| Pipeline | Dataset | Scénario | N | Temps (s) | Détectées | Faux positifs | Écart-type métrique |
|---|---|---|---:|---:|---:|---:|---:|
| Classique Naïf | california-housing | S-nominal | 10 | 0.035 ± 0.022 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Équivalent | california-housing | S-nominal | 10 | 0.368 ± 0.041 | 0.0 % (0/10) | 0 | 0.000000 |
| Agentique | california-housing | S-nominal | 10 | 1.687 ± 0.907 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Naïf | california-housing | S-corrompu | 10 | 0.019 ± 0.004 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Équivalent | california-housing | S-corrompu | 10 | 0.395 ± 0.009 | 100.0 % (10/10) | 0 | 0.000000 |
| Agentique | california-housing | S-corrompu | 10 | 1.231 ± 0.084 | 100.0 % (10/10) | 0 | 0.000000 |
| Classique Naïf | california-housing | S-dégradé | 10 | 0.027 ± 0.003 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Équivalent | california-housing | S-dégradé | 10 | 2.181 ± 1.363 | 100.0 % (10/10) | 0 | 0.000000 |
| Agentique | california-housing | S-dégradé | 10 | 2.903 ± 0.474 | 100.0 % (10/10) | 0 | 0.000000 |
| Classique Naïf | synth-fair | S-nominal | 10 | 0.036 ± 0.003 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Équivalent | synth-fair | S-nominal | 10 | 0.407 ± 0.036 | 0.0 % (0/10) | 0 | 0.000000 |
| Agentique | synth-fair | S-nominal | 10 | 1.265 ± 0.067 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Naïf | synth-fair | S-biaisé | 10 | 0.039 ± 0.009 | 0.0 % (0/10) | 0 | 0.000000 |
| Classique Équivalent | synth-fair | S-biaisé | 10 | 0.474 ± 0.165 | 100.0 % (10/10) | 0 | 0.000000 |
| Agentique | synth-fair | S-biaisé | 10 | 1.423 ± 0.216 | 100.0 % (10/10) | 0 | 0.000000 |
