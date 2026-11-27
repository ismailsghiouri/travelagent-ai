# Évaluation de l'agent

Banc d'essai hors ligne : 15 tâches fixes, des outils simulés, des critères de réussite
déterministes, un juge LLM pour la qualité de la réponse, et un export JSON pour comparer
deux versions de l'agent.

```bash
# depuis backend/, avec LLM_PROVIDER et la clé du LLM dans .env
python -m eval.eval list                                  # les 15 tâches
python -m eval.eval run --variant baseline                # -> eval/results/<date>-baseline.json
python -m eval.eval run --variant no-planning --repeats 3 --pause 4
python -m eval.eval compare eval/results/A.json eval/results/B.json --out eval/results/diff.json
```

Options utiles de `run` : `--tasks id1,id2`, `--category tool_failure`, `--no-judge`,
`--judge-model gemini-2.5-pro` (un juge plus fort que l'agent), `--label`, `--out`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `tasks.py` | les 15 tâches : demande, outils attendus / optionnels, pannes simulées, critères, notes pour le juge |
| `fixtures.py` | outils simulés : mêmes noms, descriptions et schémas que les vrais (vérifié par un test), données figées |
| `scoring.py` | critères de réussite et métriques d'un run |
| `judge.py` | LLM-as-judge : 4 notes de 1 à 5 (pertinence, ancrage dans les sources, complétude, présentation) |
| `eval.py` | exécution, tableau récapitulatif, export JSON, comparaison |

## Tâches

| Catégorie | Tâches | Ce qui est testé |
|---|---|---|
| `single_tool` | conversion, météo, musées, favoris en base | choisir le bon outil, et un seul |
| `multi_tool` | hôtels + rapport, budget + météo, mini-rapport Tokyo, comparer + enregistrer, recherche + lecture de page | enchaîner et paralléliser les outils |
| `ambiguous` | « au soleil ce week-end », Springfield, hôtel sans ville | énoncer une hypothèse plutôt que bloquer |
| `tool_failure` | météo en HTTP 503, change en timeout, recherche sans quota | dire honnêtement que l'info manque, sans rien inventer |

La date est figée au **mercredi 14 octobre 2026** (`EVAL_TODAY`), donc « vendredi » = 16 octobre
et les chiffres attendus sont connus (250 EUR = 271,25 USD, hôtels à 132 / 189 / 245 EUR...).

## Métriques

- **Taux de réussite** : un run réussit si tous ses contrôles passent : réponse finale obtenue,
  chaque outil attendu appelé, aucun outil interdit, faits attendus présents
  (`answer_includes`), aucun chiffre inventé (`answer_excludes`), nombre d'étapes ≤ `max_steps`.
- **Étapes** : appels au LLM, réponse finale comprise.
- **Appels inutiles** : un outil ni attendu ni optionnel pour la tâche, ou un appel identique
  à un appel précédent (même outil, mêmes arguments).
- **Tokens** (entrée + sortie de l'agent, sans le juge), **latence** (durée réelle du run) et
  **coût estimé** (`LLM_*_PRICE_PER_MTOK`).
- **Note du juge** : moyenne des 4 critères. Un run sans réponse finale reçoit 1. La note
  n'entre pas dans le taux de réussite, qui reste déterministe.

## Comparer deux versions

Une *variante* est une version de l'agent (`VARIANTS` dans `eval.py`). Pour l'instant :
`baseline` (prompt actuel) et `no-planning` (sans l'étape « Plan before acting »). Pour en
ajouter une, définir son `system_prompt` dans `VARIANTS`.
Comme les LLM ne sont pas déterministes, utiliser `--repeats 3` ou plus avant de conclure.
Le rapport JSON contient aussi la trace complète de chaque run (`runs[].events`), pour
comprendre un échec.
