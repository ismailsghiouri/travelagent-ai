# CLAUDE.md — TravelAgent AI

## Projet

**TravelAgent AI** est un agent autonome de planification de voyage (projet portfolio). L'utilisateur formule une demande en langage naturel, par exemple :

> « Trouve-moi des hôtels à Paris pour vendredi, compare les prix et prépare un résumé »

L'agent décide seul quels outils appeler (recherche web, météo, taux de change, lieux, base de données, rapport), enchaîne les appels, puis rend une réponse finale.

### Objectif pédagogique (règle n°1)

La boucle d'agent est **écrite à la main** et s'appuie sur le **tool calling natif du LLM**.

- **Interdit** : LangChain, LangGraph, LlamaIndex, CrewAI, AutoGen ou tout autre framework d'agent.
- Chaque étape de la boucle doit rester lisible et explicable : construire le prompt, appeler le LLM, parser les tool calls, exécuter les outils, réinjecter les résultats, détecter la fin.
- Préférer du code explicite et simple à une abstraction « magique ». Si une abstraction est ajoutée, elle doit se justifier en une phrase.

## Architecture

```
/
├── CLAUDE.md
├── README.md                 # présentation du projet (portfolio)
├── .github/workflows/ci.yml  # CI : ruff, mypy, pytest, lint/tsc/build frontend, images Docker
├── docker-compose.yml        # postgres + backend + frontend (Dockerfiles multi-stage)
├── .env.example              # toutes les variables, sans valeurs secrètes
├── backend/                  # Python 3.11, FastAPI
│   ├── pyproject.toml
│   ├── alembic.ini
│   ├── migrations/           # migrations Alembic (appliquées au démarrage du conteneur)
│   ├── app/
│   │   ├── main.py           # app FastAPI, routes
│   │   ├── schemas.py        # corps des requêtes/réponses de l'API
│   │   ├── config.py         # settings Pydantic lus depuis .env
│   │   ├── agent/
│   │   │   ├── loop.py       # LA boucle d'agent (cœur du projet)
│   │   │   ├── events.py     # événements émis par la boucle (trace d'un run)
│   │   │   ├── recorder.py   # persiste un run : table tasks + un step par événement
│   │   │   ├── messages.py   # types de messages internes (user/assistant/tool)
│   │   │   └── prompts.py    # prompt système
│   │   ├── llm/
│   │   │   ├── base.py       # interface commune LLMClient (Protocol/ABC)
│   │   │   ├── gemini.py     # implémentation Gemini (défaut)
│   │   │   └── ollama.py     # implémentation Ollama (option)
│   │   ├── tools/
│   │   │   ├── base.py       # interface Tool + registre
│   │   │   ├── cache.py      # cache en base des résultats d'outils
│   │   │   ├── factory.py    # construit le registre depuis les settings
│   │   │   ├── web_search.py # Tavily
│   │   │   ├── fetch_page.py # texte nettoyé d'une page web
│   │   │   ├── weather.py    # Open-Meteo
│   │   │   ├── currency.py   # Frankfurter
│   │   │   ├── places.py     # Nominatim + Overpass
│   │   │   ├── sql_query.py  # query_database : SQL en lecture seule (historique, favoris)
│   │   │   ├── save_item.py  # save_item : l'agent enregistre un hôtel/lieu retenu
│   │   │   └── report.py     # génération de rapport Markdown
│   │   └── db/
│   │       ├── models.py     # modèles SQLAlchemy (tool_cache, tasks, steps, saved_items)
│   │       ├── readonly_role.py  # crée/met à jour le rôle PostgreSQL lecture seule
│   │       └── session.py
│   ├── eval/                 # banc d'évaluation hors ligne (python -m eval.eval)
│   │   ├── tasks.py          # 15 tâches : outils attendus, pannes simulées, critères
│   │   ├── fixtures.py       # outils simulés (mêmes schémas que les vrais, données figées)
│   │   ├── scoring.py        # critères de réussite et métriques d'un run
│   │   ├── judge.py          # LLM-as-judge de la réponse finale
│   │   └── eval.py           # CLI run / compare / list, tableau + export JSON
│   └── tests/
└── frontend/                 # Next.js 14 (App Router), TypeScript, Tailwind
    └── src/
```

Cette arborescence est la **cible** : elle sert de référence pour placer les nouveaux fichiers.

### Boucle d'agent (`backend/app/agent/loop.py`)

1. Construire la liste de messages : prompt système + historique + demande utilisateur.
2. Appeler `LLMClient.chat(messages, tools)` avec les schémas JSON des outils.
3. Si la réponse contient des tool calls : valider les arguments (Pydantic), exécuter chaque outil, ajouter les résultats comme messages `tool`, revenir à l'étape 2.
4. Sinon : la réponse texte est la réponse finale.
5. Garde-fous obligatoires : nombre max d'itérations (`AGENT_MAX_STEPS`), timeout par outil, erreurs d'outil renvoyées au LLM sous forme de message (jamais d'exception qui casse la boucle).
6. Chaque étape (appel LLM, tool call, résultat, durée) est tracée pour pouvoir être affichée dans l'UI et persistée en base.

### Couche LLM

- Interface commune dans `llm/base.py` ; le reste du code ne connaît **que** cette interface.
- Les types internes (messages, tool calls, définitions d'outils) sont indépendants du fournisseur ; chaque implémentation convertit vers/depuis le format natif (Gemini function calling, Ollama `tools` sur `/api/chat`).
- Sélection par variable d'environnement `LLM_PROVIDER=gemini|ollama`. Gemini est le défaut.

### Outils

Chaque outil expose : un `name`, une `description` (pensée pour le LLM), un modèle Pydantic d'arguments (d'où est dérivé le JSON Schema) et une fonction `async` qui retourne un résultat sérialisable.

| Outil | Service | Clé API | Points d'attention |
|---|---|---|---|
| `web_search` | Tavily | oui (`TAVILY_API_KEY`) | quotas du plan gratuit |
| `get_weather` | Open-Meteo | non | géocoder la ville d'abord ; prévisions limitées à ~16 jours |
| `convert_currency` | Frankfurter | non | taux BCE, jours ouvrés uniquement |
| `fetch_page` | HTTP direct | non | uniquement des adresses publiques (anti-SSRF, vérifié à chaque redirection), taille téléchargée plafonnée, texte tronqué à `FETCH_PAGE_MAX_CHARS` |
| `find_places` | Nominatim + Overpass | non | Nominatim : `User-Agent` explicite obligatoire, max 1 req/s ; Overpass : requêtes courtes, timeout |
| `query_database` | PostgreSQL | — | **lecture seule** : uniquement `SELECT` (vérifié avant envoi), rôle read-only (`DATABASE_READONLY_URL`, `SELECT` sur `tasks`, `steps`, `saved_items` seulement), transaction `READ ONLY`, timeout, `LIMIT` imposé ; désactivé si `DATABASE_READONLY_URL` absent |
| `save_item` | PostgreSQL | — | écrit dans `saved_items`, lié à la tâche en cours ; jamais mis en cache |
| `generate_report` | local | — | produit du Markdown, pas d'appel réseau |

Les résultats réussis sont mis en cache en base (table `tool_cache`) : même outil + mêmes arguments validés = réponse en cache pendant `TOOL_CACHE_TTL_SECONDS`. Un outil peut s'exclure avec `cacheable = False`. Le cache est « best-effort » : une base indisponible ne fait jamais échouer un outil.

### Persistance

- `tasks` : une ligne par demande (statut `running|completed|failed`, réponse finale, tokens, coût estimé via `LLM_*_PRICE_PER_MTOK`, durée). Une tâche restée `running` a été interrompue.
- `steps` : un événement de la boucle par ligne (`position` = ordre, `payload` = l'événement JSON complet).
- `saved_items` : éléments retenus par l'agent via `save_item`.
- `TaskRecorder` (`agent/recorder.py`) enveloppe `Agent.run` et écrit au fil de l'eau ; comme le cache, c'est « best-effort » : une base indisponible n'empêche jamais de répondre.
- Le schéma vient des migrations Alembic. Le rôle lecture seule n'est **pas** une migration : `python -m app.db.readonly_role` (lancé au démarrage du conteneur) le crée ou le met à jour depuis `DATABASE_READONLY_URL`, de façon idempotente.

### API

- `POST /tasks` (`{"request": "..."}`) : lance l'agent et renvoie un flux **Server-Sent Events** : un événement `task` (`{"task_id": ...}`, `null` si la base est indisponible), puis un événement par événement de la boucle (`thought`, `tool_call`, `tool_result`, `final_answer` ou `error`), `data` = l'événement JSON. Si le client se déconnecte, le run est annulé et la tâche reste `running`. 503 si le LLM n'est pas configuré.
- `GET /tasks?limit=&offset=&status=` : historique, du plus récent au plus ancien (`items`, `total`).
- `GET /tasks/{id}` : une tâche et toutes ses étapes (`steps` = les événements, dans l'ordre), pour la rejouer.
- Base indisponible pendant une lecture : 503.

Tous les appels HTTP passent par `httpx.AsyncClient` avec timeout explicite. Les résultats d'outils renvoyés au LLM sont tronqués/résumés pour ne pas exploser le contexte.

## Conventions

- **Langue** : code, noms, commentaires, docstrings, commits et logs en **anglais**. Tout texte visible par l'utilisateur dans l'UI en **français**. Le prompt système demande au LLM de répondre en français.
- **Typage strict** :
  - Python : annotations partout, `mypy --strict` doit passer, pas de `Any` sans justification. Pydantic v2 pour toute donnée qui traverse une frontière (API, LLM, outils, config).
  - TypeScript : `"strict": true`, pas de `any`. Les types des réponses API sont définis explicitement côté frontend.
- **Tests** : `pytest` (+ `pytest-asyncio`). Les tests n'appellent **jamais** de vraie API externe ni de vrai LLM : mocker `httpx` (ex. `respx`) et utiliser un faux `LLMClient` scripté pour tester la boucle d'agent. Tout nouvel outil arrive avec ses tests.
- **Secrets** : uniquement dans `.env` (jamais commité). `.env.example` liste toutes les variables avec des valeurs factices et doit être mis à jour à chaque nouvelle variable. Aucune clé en dur dans le code ni dans `docker-compose.yml`.
- **Style** : `ruff` (lint + format) côté Python, ESLint + Prettier côté frontend.
- **Async** : backend entièrement asynchrone (FastAPI, httpx, SQLAlchemy async).

## Variables d'environnement

```
LLM_PROVIDER=gemini
LLM_INPUT_PRICE_PER_MTOK=0.30
LLM_OUTPUT_PRICE_PER_MTOK=2.50
GEMINI_API_KEY=
GEMINI_MODEL=
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=
TAVILY_API_KEY=
DATABASE_URL=postgresql+asyncpg://...
DATABASE_READONLY_URL=postgresql+asyncpg://...   # rôle POSTGRES_READONLY_USER / _PASSWORD
POSTGRES_READONLY_USER=travelagent_ro
POSTGRES_READONLY_PASSWORD=
NOMINATIM_USER_AGENT=TravelAgentAI/0.1 (contact@example.com)
FETCH_PAGE_MAX_CHARS=3000
TOOL_CACHE_TTL_SECONDS=3600
AGENT_MAX_STEPS=10
AGENT_MAX_TOKENS=100000
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Commandes utiles

```bash
# Tout lancer (créer .env d'abord : cp .env.example .env)
docker compose up --build
docker compose down

# Backend (depuis backend/)
pip install -e ".[dev]"
uvicorn app.main:app --reload
pytest
pytest tests/test_agent_loop.py -v
ruff check . && ruff format .
mypy app eval

# Évaluation (depuis backend/, appelle le vrai LLM ; outils simulés)
python -m eval.eval list
python -m eval.eval run --variant baseline          # rapport JSON dans eval/results/
python -m eval.eval compare eval/results/A.json eval/results/B.json

# Migrations (Alembic, depuis backend/)
alembic revision --autogenerate -m "message"
alembic upgrade head
python -m app.db.readonly_role   # rôle lecture seule de query_database

# Frontend (depuis frontend/)
npm install
npm run dev
npm run lint
npx tsc --noEmit
npm run format          # Prettier (npm run format:check pour vérifier)
```

Avant de considérer une tâche terminée : `pytest`, `mypy app eval` et `ruff check .` passent côté backend ; `npm run lint` et `npx tsc --noEmit` passent côté frontend.
