# TravelAgent AI

[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Next.js 14](https://img.shields.io/badge/Next.js-14-black)
![mypy strict](https://img.shields.io/badge/mypy-strict-2a6db2)

**Un agent autonome de planification de voyage, dont la boucle d'agent est écrite à la main
sur le tool calling natif du LLM — sans LangChain ni aucun framework d'agent.**

On lui écrit en langage naturel :

> « Trouve-moi des hôtels à Paris pour vendredi, compare les prix et prépare un résumé »

L'agent décide seul quels outils appeler (recherche web, lecture de page, météo, taux de
change, lieux, base de données, rapport), les enchaîne ou les exécute en parallèle, puis
rend une réponse sourcée en français. Chaque étape est diffusée en direct dans l'interface
et enregistrée en base pour être rejouée.

<!-- Remplacer par le GIF de démo une fois enregistré : ![Démo de TravelAgent AI](docs/demo.gif) -->
> 🎬 _GIF de démo à venir (`docs/demo.gif`)._

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [La boucle d'agent](#la-boucle-dagent)
- [Garde-fous](#garde-fous)
- [Outils](#outils)
- [Évaluation](#évaluation)
- [Choix techniques](#choix-techniques)
- [Démarrage](#démarrage)
- [Qualité et CI](#qualité-et-ci)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Fonctionnalités

- **Agent autonome** : planifie, appelle plusieurs outils (en parallèle quand ils sont
  indépendants), lit les résultats, corrige ses arguments en cas d'erreur, conclut.
- **Trace en direct** : l'API diffuse chaque événement de la boucle en Server-Sent Events ;
  le frontend affiche une timeline (réflexion, appel d'outil, résultat, durée, cache).
- **Historique rejouable** : chaque demande et chacune de ses étapes sont persistées dans
  PostgreSQL, avec les tokens consommés, le coût estimé et la durée.
- **Mémoire** : l'agent enregistre les hôtels et lieux retenus (`save_item`) et peut
  interroger son propre historique en SQL, en lecture seule (`query_database`).
- **Deux fournisseurs LLM** derrière une même interface : Gemini (défaut) ou Ollama en local.
- **Banc d'évaluation** : 15 tâches avec outils simulés, critères déterministes et
  LLM-as-judge, pour comparer deux versions de l'agent chiffres à l'appui.

## Architecture

```mermaid
flowchart LR
    U([Utilisateur]) --> FE["Frontend<br/>Next.js 14 · TypeScript · Tailwind"]
    FE -- "POST /tasks<br/>(flux SSE)" --> API["API FastAPI"]
    FE -- "GET /tasks, /tasks/{id}" --> API

    subgraph Backend["Backend · Python 3.11 · async"]
        API --> REC["TaskRecorder<br/>persistance au fil de l'eau"]
        REC --> LOOP["Agent.run<br/>boucle d'agent"]
        LOOP <--> LLM{{"LLMProvider<br/>(interface commune)"}}
        LLM -.-> GEM["Gemini<br/>function calling"]
        LLM -.-> OLL["Ollama<br/>/api/chat + tools"]
        LOOP <--> REG["ToolRegistry<br/>validation · timeout · cache"]
    end

    REG --> T1["web_search<br/>Tavily"]
    REG --> T2["fetch_page<br/>HTTP (anti-SSRF)"]
    REG --> T3["get_weather<br/>Open-Meteo"]
    REG --> T4["convert_currency<br/>Frankfurter"]
    REG --> T5["find_places<br/>Nominatim + Overpass"]
    REG --> T6["query_database<br/>SQL lecture seule"]
    REG --> T7["save_item"]
    REG --> T8["generate_report<br/>Markdown local"]

    REC --> DB[("PostgreSQL<br/>tasks · steps · saved_items · tool_cache")]
    REG <--> DB
    T6 -- "rôle read-only" --> DB
    T7 --> DB
```

Le code est découpé pour que chaque couche ne connaisse que l'interface de la suivante :

| Dossier | Rôle |
|---|---|
| [backend/app/agent/](backend/app/agent/) | la boucle (`loop.py`), ses événements, le prompt système, l'enregistreur de runs |
| [backend/app/llm/](backend/app/llm/) | interface `LLMProvider`, types internes indépendants du fournisseur, Gemini, Ollama, faux client scripté |
| [backend/app/tools/](backend/app/tools/) | interface `Tool`, registre, cache, et les 8 outils |
| [backend/app/db/](backend/app/db/) | modèles SQLAlchemy async, session, rôle PostgreSQL lecture seule |
| [backend/migrations/](backend/migrations/) | migrations Alembic, appliquées au démarrage du conteneur |
| [backend/eval/](backend/eval/) | banc d'évaluation hors ligne |
| [frontend/src/](frontend/src/) | Next.js App Router : console de l'agent, timeline, historique |

## La boucle d'agent

Tout le cœur du projet tient dans un seul fichier,
[backend/app/agent/loop.py](backend/app/agent/loop.py), qui se lit de haut en bas :

```mermaid
flowchart TD
    A["1 · Messages = prompt système + historique + demande"] --> B["2 · LLM.chat(messages, schémas des outils)"]
    B -->|erreur LLM| E1["ErrorEvent llm_error"]
    B -->|texte| F["FinalAnswerEvent — fin"]
    B -->|tool calls| G{"Garde-fous<br/>étapes · tokens · boucle"}
    G -->|dépassé| E2["ErrorEvent — fin"]
    G -->|ok| H["3 · Exécuter les appels en parallèle<br/>validation Pydantic · timeout · cache"]
    H --> I["4 · Ajouter le message assistant<br/>+ un message tool par résultat"]
    I --> B
```

1. **Construire les messages** : prompt système (avec la date du jour, pour résoudre
   « vendredi » en date ISO), historique de la conversation, demande de l'utilisateur.
2. **Appeler le LLM** avec les JSON Schemas des outils, dérivés automatiquement des modèles
   Pydantic d'arguments. La couche LLM convertit les types internes vers le format natif
   (Gemini `functionDeclarations`, Ollama `tools`) et inversement.
3. **Réponse texte** → c'est la réponse finale, le run se termine.
4. **Tool calls** → la boucle trace la décision (`ThoughtEvent`), vérifie les garde-fous,
   puis exécute tous les appels de la réponse **en parallèle** (`asyncio.gather`) : le LLM
   les a écrits sans voir aucun résultat, ils sont donc indépendants.
5. Les résultats sont réinjectés comme messages `tool` et on revient à l'étape 2.

La boucle est un **générateur asynchrone** : chaque étape produit un événement typé
(`thought`, `tool_call`, `tool_result`, `final_answer`, `error`). Le même flux sert à la
diffusion SSE vers l'UI, à la persistance (une ligne `steps` par événement) et à
l'évaluation. Le dernier événement est toujours `final_answer` ou `error`.

## Garde-fous

| Risque | Garde-fou |
|---|---|
| L'agent tourne sans fin | `AGENT_MAX_STEPS` appels au LLM par demande ; à la dernière étape, les outils demandés ne sont même pas exécutés |
| Coût qui explose | `AGENT_MAX_TOKENS` : budget total (entrée + sortie, tous appels) |
| Boucle sur le même appel | 3 appels identiques consécutifs (même outil, mêmes arguments) arrêtent le run |
| Outil lent ou bloqué | timeout par outil (`TOOL_TIMEOUT_SECONDS`, surchargeable par outil) |
| Outil en erreur | **jamais d'exception qui casse la boucle** : outil inconnu, arguments invalides, timeout, erreur HTTP ou bug deviennent un résultat `ok=false` lisible par le LLM, qui peut corriger ses arguments ou expliquer qu'une information manque |
| Contexte saturé | résultats d'outils tronqués (4 000 caractères, `FETCH_PAGE_MAX_CHARS` pour les pages) |
| Hallucinations | le prompt interdit tout chiffre non issu d'un outil et impose une section « Sources » ; l'évaluation le vérifie (`answer_excludes`) |
| SQL dangereux | `query_database` : `SELECT` uniquement (vérifié avant envoi), rôle PostgreSQL limité à `SELECT` sur 3 tables, transaction `READ ONLY`, timeout, `LIMIT` imposé |
| SSRF | `fetch_page` refuse les adresses privées / locales, vérifié à chaque redirection, taille téléchargée plafonnée |
| API publiques | Nominatim limité à 1 requête/s avec `User-Agent` identifiant ; cache des résultats en base |
| Base indisponible | cache et enregistrement « best-effort » : l'agent répond quand même |
| Client déconnecté | le run est annulé, la tâche reste `running` (interrompue) |

## Outils

| Outil | Service | Clé API | Remarques |
|---|---|---|---|
| `web_search` | Tavily | oui | quotas du plan gratuit |
| `fetch_page` | HTTP direct | non | texte nettoyé, anti-SSRF |
| `get_weather` | Open-Meteo | non | géocodage puis prévisions (~16 jours max) |
| `convert_currency` | Frankfurter | non | taux BCE, jours ouvrés |
| `find_places` | Nominatim + Overpass | non | 1 req/s, requêtes courtes |
| `query_database` | PostgreSQL | — | lecture seule ; désactivé sans `DATABASE_READONLY_URL` |
| `save_item` | PostgreSQL | — | lié à la tâche en cours, jamais mis en cache |
| `generate_report` | local | — | rapport Markdown, aucun appel réseau |

Chaque outil = un `name`, une `description` écrite pour le LLM, un modèle Pydantic
d'arguments et une méthode `async run`. Ajouter un outil, c'est une classe et une ligne
dans [factory.py](backend/app/tools/factory.py).

## Évaluation

Un agent qui « marche sur l'exemple de la démo » ne prouve rien. Le dossier
[backend/eval/](backend/eval/) contient un banc d'essai reproductible :

- **15 tâches** en 4 catégories : un seul outil, plusieurs outils, demandes ambiguës,
  pannes d'outils simulées (HTTP 503, timeout, quota épuisé) ;
- **outils simulés** aux mêmes schémas que les vrais (vérifié par un test), données figées
  et date figée, donc les bons chiffres sont connus ;
- **critères déterministes** : outils attendus appelés, aucun outil interdit, faits présents,
  aucun chiffre inventé, nombre d'étapes maximal ;
- **LLM-as-judge** : 4 notes de 1 à 5 (pertinence, ancrage dans les sources, complétude,
  présentation) ;
- **comparaison de variantes** : par exemple le prompt actuel contre le même prompt sans
  l'étape « planifier avant d'agir ».

```bash
cd backend
python -m eval.eval run --variant baseline --repeats 3
python -m eval.eval run --variant no-planning --repeats 3
python -m eval.eval compare eval/results/<baseline>.json eval/results/<no-planning>.json
```

### Résultats

> _À compléter avec la sortie de `python -m eval.eval compare` (modèle, date, nombre de
> répétitions)._

| Variante | Réussite | Étapes moy. | Appels d'outils moy. | Appels inutiles moy. | Tokens moy. | Latence moy. | Note du juge |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | – | – | – | – | – | – | – |
| `no-planning` | – | – | – | – | – | – | – |

Détails des tâches, des métriques et du format JSON : [backend/eval/README.md](backend/eval/README.md).

## Choix techniques

### Pourquoi pas LangChain (ni LangGraph, LlamaIndex, CrewAI, AutoGen)

C'est le choix central du projet :

- **Comprendre plutôt qu'assembler.** Une boucle d'agent, c'est quelques étapes :
  construire le prompt, appeler le LLM, parser les tool calls, exécuter, réinjecter,
  détecter la fin. Les écrire soi-même montre qu'on sait ce qui se passe sous le capot.
- **Le tool calling natif suffit.** Gemini et Ollama savent déjà produire des appels
  d'outils structurés ; un framework ajouterait une couche d'abstraction sans capacité
  nouvelle.
- **Débogage et traçabilité.** Chaque événement est un objet Pydantic que l'on contrôle :
  il est diffusé, persisté et évalué tel quel, sans callbacks ni état caché.
- **Garde-fous sur mesure.** Budget de tokens, détection de boucle, erreurs d'outils
  renvoyées au LLM : chacun tient en quelques lignes explicites et testées.
- **Peu de dépendances, typage strict.** `mypy --strict` passe sur tout le backend, ce qui
  serait difficile avec un framework très dynamique.

### Autres choix

| Choix | Pourquoi |
|---|---|
| **Gemini par défaut, Ollama en option** | Gemini Flash : bon tool calling, gratuit pour un prototype ; Ollama : tout en local. Une interface commune et des types internes indépendants du fournisseur rendent le changement trivial (`LLM_PROVIDER`). |
| **FastAPI + SSE** | Le flux d'événements est unidirectionnel : SSE suffit, sans WebSocket. Backend entièrement async (httpx, SQLAlchemy async, asyncpg). |
| **Pydantic v2 partout** | Arguments d'outils (et leur JSON Schema), événements, config, corps d'API : une seule source de vérité, validée à chaque frontière. |
| **PostgreSQL + Alembic** | Historique, étapes, favoris et cache ; schéma versionné. Le rôle lecture seule est créé par un script idempotent, pas par une migration, car il dépend de secrets. |
| **Cache des outils en base** | Même outil + mêmes arguments validés = réponse en cache : économise les quotas et accélère la démo. |
| **Tests sans réseau** | `respx` simule HTTP, un faux `LLMClient` scripté rejoue des réponses, SQLite remplace PostgreSQL : la CI n'a besoin d'aucun secret. |
| **Next.js 14 + Tailwind** | App Router, TypeScript strict, types de l'API déclarés explicitement côté client. |

## Démarrage

### Avec Docker (recommandé)

```bash
cp .env.example .env     # puis renseigner GEMINI_API_KEY, TAVILY_API_KEY et les mots de passe
docker compose up --build
```

- Interface : <http://localhost:3000>
- API : <http://localhost:8000> (documentation OpenAPI sur `/docs`)

Au démarrage, le backend applique les migrations et crée le rôle lecture seule. Les deux
images sont **multi-stage** : le backend installe ses dépendances dans un virtualenv copié
seul dans l'image finale ; le frontend utilise la sortie `standalone` de Next.js. Les deux
tournent avec un utilisateur non root.

Pour utiliser Ollama : `LLM_PROVIDER=ollama` et `OLLAMA_MODEL=<un modèle qui gère les
tools>` ; depuis Docker, le backend joint l'hôte via `host.docker.internal`.

### En local

```bash
# Backend (PostgreSQL requis, par ex. docker compose up postgres)
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
alembic upgrade head && python -m app.db.readonly_role
uvicorn app.main:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

### API

| Route | Rôle |
|---|---|
| `POST /tasks` `{"request": "..."}` | lance l'agent ; flux SSE : `task`, puis `thought`, `tool_call`, `tool_result`, `final_answer` ou `error` |
| `GET /tasks?limit=&offset=&status=` | historique, du plus récent au plus ancien |
| `GET /tasks/{id}` | une tâche et toutes ses étapes, pour la rejouer |
| `GET /health` | sonde de santé |

## Qualité et CI

La CI GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) lance à chaque
push et pull request :

- **backend** : `ruff check`, `ruff format --check`, `mypy --strict`, `pytest` ;
- **frontend** : ESLint, Prettier, `tsc --noEmit`, `next build` ;
- **docker** : construction des deux images.

```bash
cd backend  && pytest && mypy app eval && ruff check .
cd frontend && npm run lint && npx tsc --noEmit
```

## Limites

- **Dépendance au modèle** : la qualité des décisions varie selon le LLM ; les petits
  modèles Ollama gèrent moins bien les enchaînements d'outils.
- **Pas de réservation ni de prix en temps réel** : les prix d'hôtels viennent de la
  recherche web et des pages lues, pas d'une API de réservation ; ils peuvent être datés
  ou incomplets.
- **Météo limitée à ~16 jours**, taux de change BCE uniquement les jours ouvrés.
- **Quotas des API gratuites** (Tavily, Nominatim, Overpass) : le cache aide, mais une
  utilisation intensive les atteindra.
- **Pas d'authentification ni de multi-utilisateur** : l'historique et les favoris sont
  partagés par tous les utilisateurs de l'instance.
- **Réponse finale non streamée token par token** : on voit les étapes en direct, mais la
  réponse arrive d'un bloc.
- **Évaluation hors ligne** : outils simulés et 15 tâches ; elle mesure le raisonnement de
  l'agent, pas la fiabilité des vraies API. Les LLM n'étant pas déterministes, il faut
  plusieurs répétitions pour conclure.
- **Run interrompu non repris** : si le client se déconnecte, la tâche reste `running`.

## Pistes d'amélioration

- Streaming de la réponse finale token par token.
- Conversation multi-tours dans l'UI (la boucle accepte déjà un historique).
- Outils supplémentaires : vols, trains, API de réservation d'hôtels avec prix réels.
- Authentification et favoris par utilisateur.
- Résumé automatique des longs résultats d'outils plutôt qu'une simple troncature.
- Observabilité : export des traces vers OpenTelemetry.
- Évaluation en CI sur un sous-ensemble de tâches, avec un seuil de réussite minimal.
- Reprise ou nettoyage des tâches interrompues.
- Déploiement (images publiées sur un registre, hébergement du frontend et de l'API).
