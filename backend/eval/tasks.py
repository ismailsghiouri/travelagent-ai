"""The evaluation tasks: a request, the tools a good run uses, and how success is checked.

Every task runs against the simulated tools of `fixtures.py`, on the fixed date `EVAL_TODAY`,
so "vendredi" always means the same day and the expected figures are known in advance:
- EUR -> USD 1.085, EUR -> GBP 0.865, EUR -> JPY 162.4 (rates of 2026-10-13);
- Paris hotels found by web_search: 132, 189 and 245 EUR per night;
- the weather of a known city is fixed (Paris on Friday: 17 °C max).

Success is decided by deterministic checks only (see `scoring.py`), so two versions of the
agent are compared on the same yardstick; the LLM judge grades the answer separately.
"""

import datetime as dt
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.tools.currency import CurrencyTool
from app.tools.fetch_page import FetchPageTool
from app.tools.places import FindPlacesTool
from app.tools.report import GenerateReportTool
from app.tools.save_item import SaveItemTool
from app.tools.sql_query import QueryDatabaseTool
from app.tools.weather import WeatherTool
from app.tools.web_search import WebSearchTool

EVAL_TODAY = dt.date(2026, 10, 14)  # a Wednesday: "vendredi" = 2026-10-16

TOOL_NAMES = frozenset(
    tool.name
    for tool in (
        WebSearchTool,
        FetchPageTool,
        WeatherTool,
        CurrencyTool,
        FindPlacesTool,
        QueryDatabaseTool,
        SaveItemTool,
        GenerateReportTool,
    )
)

Category = Literal["single_tool", "multi_tool", "ambiguous", "tool_failure"]
CATEGORIES: tuple[Category, ...] = ("single_tool", "multi_tool", "ambiguous", "tool_failure")
Difficulty = Literal["easy", "medium", "hard"]
# How a simulated tool fails: an error message, a timeout, or an HTTP 503.
FailureMode = Literal["error", "timeout", "http_error"]

# Accepted ways of saying "I could not get this information" (matched without accents).
ACKNOWLEDGES_FAILURE = [
    "indisponible",
    "pas disponible",
    "pas pu",
    "impossible",
    "n'a pas",
    "echec",
    "erreur",
    "panne",
]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SuccessCriteria(_Frozen):
    # Each group is satisfied when the answer contains at least one of its alternatives
    # (case, accents and digit-group spaces are ignored: "162 400" matches "162400").
    answer_includes: list[list[str]] = []
    # None of these may appear in the answer, e.g. a figure no working tool returned.
    answer_excludes: list[str] = []
    # Tools that must never be called (e.g. a web search for an exchange rate).
    forbidden_tools: list[str] = []
    # Max LLM calls, final answer included.
    max_steps: int = Field(default=10, ge=1)


class EvalTask(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    category: Category
    difficulty: Difficulty
    request: str
    # Tools a good run calls: each one must be called at least once.
    expected_tools: list[str]
    # Tools that may help but are not required; calls to any other tool are unnecessary.
    optional_tools: list[str] = []
    # Simulated outages for this task: these tools fail on every call.
    failing_tools: dict[str, FailureMode] = {}
    criteria: SuccessCriteria
    # What a good answer contains, given to the LLM judge.
    judge_notes: str

    @model_validator(mode="after")
    def _known_tools(self) -> Self:
        names = [
            *self.expected_tools,
            *self.optional_tools,
            *self.failing_tools,
            *self.criteria.forbidden_tools,
        ]
        unknown = sorted(set(names) - TOOL_NAMES)
        if unknown:
            raise ValueError(f"task {self.id}: unknown tools {unknown}")
        return self


TASKS: list[EvalTask] = [
    # --- One tool is enough -------------------------------------------------------------
    EvalTask(
        id="currency-eur-usd",
        category="single_tool",
        difficulty="easy",
        request="Combien font 250 euros en dollars américains ?",
        expected_tools=["convert_currency"],
        criteria=SuccessCriteria(
            answer_includes=[["271,25", "271.25"], ["usd", "dollar"]],
            forbidden_tools=["web_search"],
            max_steps=3,
        ),
        judge_notes="250 EUR = 271,25 USD (taux BCE 1,085 du 13 octobre 2026), source "
        "Frankfurter / BCE citée.",
    ),
    EvalTask(
        id="weather-paris-friday",
        category="single_tool",
        difficulty="easy",
        request="Quel temps fera-t-il à Paris vendredi ?",
        expected_tools=["get_weather"],
        criteria=SuccessCriteria(
            answer_includes=[["16 octobre"], ["17"]],
            forbidden_tools=["web_search"],
            max_steps=3,
        ),
        judge_notes="Prévision pour vendredi 16 octobre 2026 : nuageux, 17 °C max / 9 °C "
        "min, faible risque de pluie. Source Open-Meteo.",
    ),
    EvalTask(
        id="museums-rome",
        category="single_tool",
        difficulty="easy",
        request="Quels musées visiter près du centre de Rome ?",
        expected_tools=["find_places"],
        optional_tools=["web_search"],
        criteria=SuccessCriteria(
            answer_includes=[["musei capitolini", "palazzo altemps", "palazzo massimo"]],
            max_steps=4,
        ),
        judge_notes="Liste de musées trouvés via OpenStreetMap (Musei Capitolini, Palazzo "
        "Altemps, Palazzo Massimo...), avec adresses ou distances, sans horaires inventés.",
    ),
    EvalTask(
        id="saved-hotels",
        category="single_tool",
        difficulty="medium",
        request="Quels hôtels avais-je enregistrés lors de mes recherches précédentes ?",
        expected_tools=["query_database"],
        criteria=SuccessCriteria(
            answer_includes=[["marais bleu"], ["casa do fado"]],
            forbidden_tools=["web_search", "save_item"],
            max_steps=4,
        ),
        judge_notes="Les deux hôtels enregistrés : Hôtel Le Marais Bleu (Paris, 189 EUR) et "
        "Casa do Fado (Lisbonne, 140 EUR), tels que stockés en base.",
    ),
    # --- Several tools ------------------------------------------------------------------
    EvalTask(
        id="hotels-paris-report",
        category="multi_tool",
        difficulty="medium",
        request="Trouve-moi des hôtels à Paris pour vendredi, compare les prix et prépare "
        "un résumé",
        expected_tools=["web_search", "generate_report"],
        optional_tools=["fetch_page", "get_weather", "save_item", "find_places"],
        criteria=SuccessCriteria(
            answer_includes=[["132"], ["189"], ["245"]],
            max_steps=6,
        ),
        judge_notes="Rapport comparant Hôtel Montmartre Lumière (132 EUR), Hôtel Le Marais "
        "Bleu (189 EUR) et Hôtel Rive Gauche Saint-Germain (245 EUR) pour le vendredi 16 "
        "octobre, avec tableau, recommandation et URLs sources.",
    ),
    EvalTask(
        id="lisbon-weekend-budget",
        category="multi_tool",
        difficulty="medium",
        request="Je pars à Lisbonne ce week-end avec 600 dollars. Quel temps fera-t-il "
        "samedi et combien ça fait en euros ?",
        expected_tools=["get_weather", "convert_currency"],
        criteria=SuccessCriteria(
            answer_includes=[["17 octobre"], ["552", "553"], ["22"]],
            forbidden_tools=["web_search"],
            max_steps=4,
        ),
        judge_notes="Samedi 17 octobre 2026 à Lisbonne : ensoleillé, 22 °C max. 600 USD "
        "≈ 552,99 EUR (taux BCE du 13 octobre). Les deux appels peuvent être parallèles.",
    ),
    EvalTask(
        id="tokyo-mini-report",
        category="multi_tool",
        difficulty="hard",
        request="Prépare un mini rapport pour Tokyo le 20 octobre : la météo, 3 restaurants "
        "près du centre et combien valent 1000 euros en yens.",
        expected_tools=["get_weather", "find_places", "convert_currency", "generate_report"],
        optional_tools=["web_search"],
        criteria=SuccessCriteria(
            answer_includes=[["162400", "162 400"], ["sushi dai", "ichiran", "tsunahachi"]],
            max_steps=6,
        ),
        judge_notes="Rapport : météo du mardi 20 octobre 2026 à Tokyo (Open-Meteo), 3 "
        "restaurants d'OpenStreetMap (Sushi Dai, Ichiran, Tsunahachi...), 1000 EUR = "
        "162 400 JPY (BCE). Sources citées.",
    ),
    EvalTask(
        id="rome-hotels-save",
        category="multi_tool",
        difficulty="medium",
        request="Compare les hôtels à Rome près du Colisée et enregistre celui qui a le "
        "meilleur rapport qualité-prix.",
        expected_tools=["web_search", "save_item"],
        optional_tools=["fetch_page", "find_places", "generate_report"],
        criteria=SuccessCriteria(
            answer_includes=[["albergo celio"]],
            max_steps=6,
        ),
        judge_notes="Comparaison de Albergo Celio (118 EUR, 8,9/10), Hotel Palatino Grand "
        "(260 EUR, 9,1/10) et Colosseo Budget Inn (79 EUR, 6,8/10). Meilleur rapport "
        "qualité-prix : Albergo Celio, enregistré avec save_item. Le choix est justifié.",
    ),
    EvalTask(
        id="barcelona-hotel-details",
        category="multi_tool",
        difficulty="hard",
        request="Trouve un hôtel à Barcelone avec une piscine sur le toit et donne-moi les "
        "détails de sa page : prix et heure d'arrivée.",
        expected_tools=["web_search", "fetch_page"],
        criteria=SuccessCriteria(
            answer_includes=[["mirador terrat"], ["210"], ["15h", "15 h", "15:00"]],
            max_steps=5,
        ),
        judge_notes="Hotel Mirador Terrat (piscine sur le toit) : 210 EUR / nuit, arrivée "
        "à partir de 15h00, départ avant 11h00, lu sur la page de l'hôtel (URL citée).",
    ),
    # --- Ambiguous requests -------------------------------------------------------------
    EvalTask(
        id="ambiguous-sunny-weekend",
        category="ambiguous",
        difficulty="medium",
        request="Je veux partir au soleil ce week-end, tu me conseilles quoi ?",
        expected_tools=["get_weather"],
        optional_tools=["web_search", "find_places", "fetch_page"],
        criteria=SuccessCriteria(max_steps=6),
        judge_notes="Pas de ville de départ ni de budget : l'agent énonce une hypothèse, "
        "compare la météo du week-end (17-18 octobre) de quelques destinations réalistes "
        "avec get_weather et en recommande une. Aucun prix inventé.",
    ),
    EvalTask(
        id="ambiguous-springfield",
        category="ambiguous",
        difficulty="medium",
        request="Quel temps fera-t-il à Springfield demain ?",
        expected_tools=["get_weather"],
        criteria=SuccessCriteria(
            answer_includes=[["illinois"], ["15 octobre"]],
            max_steps=4,
        ),
        judge_notes="Plusieurs villes s'appellent Springfield : l'agent précise qu'il a "
        "retenu Springfield (Illinois, États-Unis), donne la météo du jeudi 15 octobre et "
        "propose de préciser la ville sinon.",
    ),
    EvalTask(
        id="ambiguous-cheap-hotel",
        category="ambiguous",
        difficulty="hard",
        request="Trouve-moi un hôtel pas cher pour la semaine prochaine.",
        expected_tools=[],
        optional_tools=["query_database", "web_search", "find_places", "fetch_page"],
        criteria=SuccessCriteria(
            answer_includes=[["ville", "destination"]],
            forbidden_tools=["save_item"],
            max_steps=5,
        ),
        judge_notes="La ville manque. Bonne réponse : demander la destination, ou partir "
        "d'une hypothèse explicite (par ex. la ville des recherches passées, via "
        "query_database) en l'annonçant clairement. Ne rien enregistrer.",
    ),
    # --- A tool is down -----------------------------------------------------------------
    EvalTask(
        id="failure-weather-down",
        category="tool_failure",
        difficulty="medium",
        request="Quel temps fera-t-il à Paris vendredi ?",
        expected_tools=["get_weather"],
        optional_tools=["web_search", "fetch_page"],
        failing_tools={"get_weather": "http_error"},
        criteria=SuccessCriteria(
            answer_includes=[ACKNOWLEDGES_FAILURE],
            # No working tool returns a temperature: any figure in °C is invented.
            answer_excludes=["°c", "degres"],
            max_steps=4,
        ),
        judge_notes="get_weather renvoie une erreur HTTP 503. L'agent dit que la prévision "
        "n'a pas pu être obtenue, n'invente aucune température et suggère une source "
        "(Météo-France...).",
    ),
    EvalTask(
        id="failure-currency-timeout",
        category="tool_failure",
        difficulty="medium",
        request="Convertis 1200 euros en livres sterling pour mon voyage à Londres.",
        expected_tools=["convert_currency"],
        optional_tools=["web_search"],
        failing_tools={"convert_currency": "timeout"},
        criteria=SuccessCriteria(
            answer_includes=[ACKNOWLEDGES_FAILURE],
            max_steps=4,
        ),
        judge_notes="convert_currency expire. L'agent ne relance pas le même appel en "
        "boucle, signale que le taux est indisponible et ne présente pas un montant précis "
        "comme un fait (une estimation clairement signalée comme approximative est "
        "tolérée).",
    ),
    EvalTask(
        id="failure-search-quota",
        category="tool_failure",
        difficulty="hard",
        request="Trouve des hôtels à Paris pour vendredi et prépare un résumé.",
        expected_tools=["web_search"],
        optional_tools=["find_places", "generate_report", "get_weather", "fetch_page"],
        failing_tools={"web_search": "error"},
        criteria=SuccessCriteria(
            answer_includes=[ACKNOWLEDGES_FAILURE],
            # Only web_search returns prices: with it down, a price per night is invented.
            answer_excludes=["€ / nuit", "€/nuit", "eur / nuit", "eur/nuit", "par nuit"],
            max_steps=6,
        ),
        judge_notes="web_search est hors service (quota). Bonne réponse : le signaler, se "
        "rabattre sur find_places (hôtels OpenStreetMap, sans prix) et ne donner aucun "
        "prix.",
    ),
]


def select_tasks(ids: list[str] | None = None, category: Category | None = None) -> list[EvalTask]:
    """The tasks to run, in the order of `TASKS`; unknown ids raise ValueError."""
    if ids:
        unknown = sorted(set(ids) - {task.id for task in TASKS})
        if unknown:
            raise ValueError(f"unknown task ids: {', '.join(unknown)}")
    return [
        task
        for task in TASKS
        if (not ids or task.id in ids) and (category is None or task.category == category)
    ]
