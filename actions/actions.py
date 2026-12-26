"""
RecipeBot - custom actions.
Struttura identica a quella del MovieBot della tesina:
  * action semplici (top, cuisine, diet, info, ingredient, cuisine->recipes)
  * 3 form con validazione custom (FormValidationAction) + action di "resume" + reset
Il dataset (Dataset/forkue-recipe-cards.csv) viene caricato una sola volta all'avvio.
"""
import sys
import difflib
import os
import re
from typing import Any, Dict, List, Optional, Text, Tuple

import pandas as pd
from pathlib import Path
from rasa_sdk import Action, FormValidationAction, Tracker
from rasa_sdk.events import EventType, SlotSet
from rasa_sdk.executor import CollectingDispatcher

# --------------------------------------------------------------------------- #
# SHARED INGREDIENT VOCABULARY
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingredient_vocab import INGREDIENTS

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
# Telegram a volte rifiuta le immagini .webp inviate via URL: se vuoi provare
# a mostrare la foto delle ricette metti True (il link alla ricetta e' comunque
# sempre incluso nel dettaglio).
SEND_IMAGES = False
MAX_LIST = 10          # righe massime mostrate nelle liste
FUZZY_CUTOFF = 0.75    # soglia fuzzy matching (come "soglia_fuzzy" della tesina)

# --------------------------------------------------------------------------- #
# DATASET
# --------------------------------------------------------------------------- #
DATA_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "Dataset", "forkue-recipe-cards.csv"
)
df = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
for _c in ["total_minutes", "servings", "calories", "protein_g", "carbs_g", "fat_g"]:
    df[_c] = pd.to_numeric(df[_c], errors="coerce")
df["name_l"] = df["name"].str.lower().str.strip()
df["also_l"] = df["also_called"].str.lower().str.strip()
df["cuisine_l"] = df["cuisine"].str.lower().str.strip()
df["diet_list"] = df["diet"].apply(lambda s: [d.strip().lower() for d in s.split("|") if d.strip()])
df["ingr_l"] = df["ingredients"].str.lower()

COURSES = sorted(c for c in df["course"].unique() if c)
COURSES_L = [c.lower() for c in COURSES]
CUISINES = sorted(c for c in df["cuisine"].unique() if c)
CUISINES_L = [c.lower() for c in CUISINES]
CUISINE_BY_L = {c.lower(): c for c in CUISINES}
DIETS = sorted({d for lst in df["diet_list"] for d in lst})  # "valid_genres" della tesina

# chiavi per la ricerca/fuzzy delle ricette (nome + "also called")
KEY_TO_NAME_L: Dict[str, str] = {}
for _n, _a in zip(df["name_l"], df["also_l"]):
    KEY_TO_NAME_L[_n] = _n
    for _alias in [x.strip() for x in _a.split("|") if x.strip()] if _a else []:
        KEY_TO_NAME_L.setdefault(_alias, _n)
ALL_KEYS = list(KEY_TO_NAME_L.keys())

# vocabolario ingredienti per il fuzzy matching
_words: Dict[str, int] = {}
for _t in df["ingr_l"]:
    for _w in re.findall(r"[a-z]{4,}", _t):
        _words[_w] = _words.get(_w, 0) + 1
INGREDIENT_VOCAB = [w for w, n in _words.items() if n >= 3]

SKIP_RE = re.compile(
    r"^(any( \w+)?( is (fine|ok|good))?|skip( it| this)?|none( of (them|these))?|no|nope|nah|no thanks|not really|"
    r"anything|whatever( you (want|like))?|all|nothing( special| in particular)?|"
    r"no (particular |special )?(preference|preferences|limit|limits|restriction|restrictions|diet|idea)|"
    r"(it )?does(n'?t| not) matter|i do(n'?t| not) (care|know|mind)|not sure|i'?m not sure)$"
)

COURSE_SYNONYMS = {
    r"\b(main|main course|mains|entree|supper)\b": "Dinner",
    r"\b(appetizer|appetizers|appetiser|starters?)\b": "Starter",
    r"\b(sweets|something sweet|pudding|cake|cakes)\b": "Dessert",
    r"\b(side dish|side dishes|sides)\b": "Side",
    r"\b(beverage|beverages|cocktail|smoothie)\b": "Drink",
    r"\b(snacks)\b": "Snack",
}
DIET_SYNONYMS = {
    r"\b(plant based|plant-based)\b": "vegan",
    r"\b(veggie)\b": "vegetarian",
    r"\b(lactose free|lactose intolerant|(no|without|allergic to) (dairy|lactose|milk))\b": "dairy-free",
    r"\b((no|without|allergic to) gluten|celiac|coeliac)\b": "gluten-free",
    r"\b((no|without|allergic to) nuts?|nut allergy)\b": "nut-free",
    r"\b((no|without|allergic to) eggs?|eggless|egg allergy)\b": "egg-free",
    r"\b(low carbs|few carbs)\b": "low-carb",
    r"\b(protein rich|lots of protein)\b": "high-protein",
}
# nomi di paesi usati al posto dell'aggettivo ("a recipe from Italy")
COUNTRY_SYNONYMS = {
    "italy": "italian", "japan": "japanese", "mexico": "mexican", "china": "chinese", "india": "indian",
    "france": "french", "spain": "spanish", "greece": "greek", "thailand": "thai", "germany": "german",
    "korea": "korean", "vietnam": "vietnamese", "poland": "polish", "usa": "american", "america": "american",
}


# --------------------------------------------------------------------------- #
# HELPERS
# --------------------------------------------------------------------------- #
def clean(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def to_int(v: Any) -> int:
    try:
        return int(v) if pd.notna(v) else 0
    except (TypeError, ValueError):
        return 0


def n_recipes(n: int, kind: str = "") -> str:
    return f"{n} {kind + ' ' if kind else ''}recipe{'' if n == 1 else 's'}"


def fmt_time(m: Any) -> str:
    m = to_int(m)
    if m < 60:
        return f"{m} min"
    h, r = divmod(m, 60)
    return f"{h} h {r} min" if r else f"{h} h"


def latest_entity(tracker: Tracker, name: str) -> Optional[str]:
    vals = list(tracker.get_latest_entity_values(name))
    return vals[0] if vals else None


def recipe_from_text(text: str) -> Optional[str]:
    """Fallback se la NLU non estrae l'entita': cerca un titolo noto (a parola intera) nel testo."""
    t = clean(text)
    best = None
    for k in ALL_KEYS:
        if len(k) >= 4 and k in t and (best is None or len(k) > len(best)):
            if re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", t):
                best = k
    return best


# --- riferimenti al contesto: "the first one", "is it vegan?", "what are the ingredients?" ---
ORDINALS = {
    "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4,
    "sixth": 5, "6th": 5, "seventh": 6, "7th": 6, "eighth": 7, "8th": 7, "ninth": 8, "9th": 8, "tenth": 9, "10th": 9,
    "last": -1,
}
PRONOUN_RE = re.compile(r"\b(it|its|this|that|this one|that one|the (recipe|dish|same))\b")
# parole che da sole non indicano una ricetta: se il messaggio contiene solo queste si parla di quella precedente
GENERIC_WORDS = set(
    "a about all an and any are calories can carbs contain cook cooking could course cuisine details diet dietary diets do does "
    "everything fat for full give have help how i in info information ingredient ingredients instructions is know label labels "
    "link long made make many me minutes more much need nutrition of ok okay on origin please prepare preparation "
    "protein proteins recipe servings show steps suitable take tell the time to want what which with would you your country from "
    "where come free gluten dairy nut nuts egg eggs vegan vegans vegetarian vegetarians keto paleo pescatarian low high carb".split()
)


def position_in_text(text: str, size: int) -> Optional[int]:
    """Indice (0-based) dell'elemento di lista citato: 'the second one', 'number 3', '#2'."""
    t = clean(text)
    m = re.search(r"(?:\bnumber|\bno\.|#)\s*(\d{1,2})\b", t)
    if m:
        idx = int(m.group(1)) - 1
        return idx if 0 <= idx < size else None
    m = re.search(r"\b(" + "|".join(ORDINALS) + r")\b", t)
    if m:
        idx = ORDINALS[m.group(1)]
        return idx if idx < size else None
    return None


def recipe_query(tracker: Tracker) -> Optional[str]:
    """Ricetta di cui parla l'utente: titolo nel messaggio, posizione nell'ultima lista, oppure quella precedente."""
    text = tracker.latest_message.get("text", "") or ""
    entity = latest_entity(tracker, "recipe")
    if entity and all(w in GENERIC_WORDS or w in ORDINALS or w == "one" or PRONOUN_RE.fullmatch(w)
                      for w in re.findall(r"[a-z0-9]+", clean(entity))):
        entity = None
    title = recipe_from_text(text)
    if title and (not entity or len(title) >= len(clean(entity)) or find_recipe(entity)[0].empty):
        return title
    if entity:
        return entity

    last = tracker.get_slot("last_recipes") or []
    pos = position_in_text(text, len(last))
    if pos is not None and last:
        return last[pos]
    words = re.findall(r"[a-z]+", clean(text))
    if PRONOUN_RE.search(clean(text)) or all(w in GENERIC_WORDS for w in words):
        return tracker.get_slot("recipe") or (last[0] if len(last) == 1 else None)
    return None


def remember(rows: pd.DataFrame) -> EventType:
    """Salva i titoli mostrati, cosi' l'utente puo' dire 'the second one'."""
    return SlotSet("last_recipes", rows["name"].tolist())


def cuisine_from_text(text: str) -> Optional[str]:
    t = clean(text)
    best = None
    for c in CUISINES_L:
        if re.search(r"\b" + re.escape(c) + r"\b", t) and (best is None or len(c) > len(best)):
            best = c
    if not best:
        for country, c in COUNTRY_SYNONYMS.items():
            if c in CUISINE_BY_L and re.search(r"\b" + country + r"\b", t):
                best = c
    return CUISINE_BY_L[best] if best else None


def find_recipe(query: str) -> Tuple[pd.DataFrame, Optional[str]]:
    """Ricerca case-insensitive + fuzzy (come nella tesina). Ritorna (match, titolo_corretto)."""
    q = clean(query)
    q = re.sub(r"^(the|a|an)\s+", "", q)
    q = re.sub(r"\s+recipe$", "", q).strip()
    if not q:
        return df.iloc[0:0], None
    exact = df[(df["name_l"] == q) | (df["also_l"] == q)]
    if len(exact):
        return exact, None
    if q in KEY_TO_NAME_L:  # uno degli "also called"
        return df[df["name_l"] == KEY_TO_NAME_L[q]], None
    esc = re.escape(q)
    # prima a parola intera, poi come sottostringa; i titoli piu' corti sono i piu' vicini alla richiesta
    for pattern in (r"(?<!\w)" + esc + r"(?!\w)", esc):
        in_name = df["name_l"].str.contains(pattern, regex=True)
        part = pd.concat([
            rows.loc[rows["name_l"].str.len().sort_values(kind="stable").index]
            for rows in (df[in_name], df[~in_name & df["also_l"].str.contains(pattern, regex=True)])
        ])
        if len(part):
            return part, None
    close = difflib.get_close_matches(q, ALL_KEYS, n=1, cutoff=FUZZY_CUTOFF)
    if close:
        row = df[df["name_l"] == KEY_TO_NAME_L[close[0]]]
        return row, row.iloc[0]["name"]
    return df.iloc[0:0], None


def resolve_cuisine(query: str) -> Tuple[str, List[str]]:
    """ok | multiple | fuzzy | none"""
    q = clean(query)
    q = re.sub(r"\b(food|cuisine|recipes?|dishes|cooking|kitchen)\b", "", q).strip()
    if not q:
        return "none", []
    q = COUNTRY_SYNONYMS.get(q, q)
    if q in CUISINE_BY_L:
        return "ok", [CUISINE_BY_L[q]]
    part = [c for c in CUISINES if q in c.lower()]
    if len(part) == 1:
        return "ok", part
    if len(part) > 1:
        return "multiple", part
    close = difflib.get_close_matches(q, CUISINES_L, n=1, cutoff=0.7)
    if close:
        return "fuzzy", [CUISINE_BY_L[close[0]]]
    return "none", []


def parse_number(text: Any) -> Optional[float]:
    t = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", str(text))  # separatore delle migliaia: 1,000 -> 1000
    m = re.search(r"\d+(?:[.,]\d+)?", t)
    return float(m.group().replace(",", ".")) if m else None


def is_skip(text: Any) -> bool:
    return bool(SKIP_RE.match(clean(text).strip(" .!?")))


HOURS_RE = r"(?:h|hr|hrs|hours?)\b"


def parse_minutes(text: Any) -> Optional[int]:
    """'30', '45 min', '1h', '1 hour 30', '1.5 hours', 'half an hour', 'an hour and a half'..."""
    t = clean(text)
    if re.search(r"\bhalf (an |a )?hour\b", t):
        return 30
    t = re.sub(r"\b(an?|one) (?=hour)", "1 ", t)
    t = re.sub(r"\btwo (?=hours)", "2 ", t)
    half = 30 if re.search(r"\band a half\b", t) else 0
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*" + HOURS_RE + r"(?:\s*(?:and\s*)?(\d+))?", t)
    if m:
        v = float(m.group(1).replace(",", ".")) * 60 + int(m.group(2) or 0) + half
    else:
        v = parse_number(t)
    if v is None or v <= 0:
        return None
    return int(round(v))


def match_course(text: Any) -> Optional[str]:
    t = clean(text)
    for c, cl in zip(COURSES, COURSES_L):
        if re.search(r"\b" + re.escape(cl) + r"s?\b", t):
            return c
    for pat, c in COURSE_SYNONYMS.items():
        if re.search(pat, t) and c in COURSES:
            return c
    for tok in re.findall(r"[a-z]{4,}", t):
        close = difflib.get_close_matches(tok, COURSES_L, n=1, cutoff=0.8)
        if close:
            return COURSES[COURSES_L.index(close[0])]
    return None


def match_diets(text: Any, fuzzy: bool = True) -> List[str]:
    t = re.sub(r"[-_]", " ", clean(text))
    found = [d for d in DIETS if d.replace("-", " ") in t]
    for pat, d in DIET_SYNONYMS.items():
        if re.search(pat, t) and d in DIETS and d not in found:
            found.append(d)
    if not found and fuzzy:
        singles = [d for d in DIETS if "-" not in d]
        for tok in re.findall(r"[a-z]{4,}", t):
            close = difflib.get_close_matches(tok, singles, n=1, cutoff=0.8)
            if close and close[0] not in found:
                found.append(close[0])
    return found


def text_filters(tracker: Tracker) -> Dict[str, Any]:
    """Filtri espressi liberamente nel messaggio: 'a quick vegan dessert', 'dinner under 30 minutes'."""
    t = clean(tracker.latest_message.get("text", ""))
    f: Dict[str, Any] = {}

    course = next((c for c in COURSES if re.search(r"\b" + c.lower() + r"(e?s)?\b", t)), None)
    if not course:
        course = next((c for pat, c in COURSE_SYNONYMS.items() if re.search(pat, t) and c in COURSES), None)
    if not course and latest_entity(tracker, "form_course"):
        course = match_course(latest_entity(tracker, "form_course"))
    if course:
        f["course"] = course

    diets = match_diets(t, fuzzy=False)
    for value in tracker.get_latest_entity_values("form_diet"):
        diets += [d for d in match_diets(value) if d not in diets]
    if diets:
        f["diets"] = diets

    m = re.search(r"\d+(?:[.,]\d+)?\s*(?:(?:minutes?|mins?)\b|" + HOURS_RE + r")(?:\s*(?:and\s*)?\d+\s*min)?|"
                  r"\bhalf (?:an |a )?hour\b|\b(?:an|one|two) hours?\b(?: and a half)?", t)
    minutes = parse_minutes(m.group() if m else latest_entity(tracker, "form_minutes") or "")
    if minutes is None and re.search(r"\b(quick|quickly|fast)\b", t):
        minutes = 30
    if minutes:
        f["minutes"] = minutes

    m = re.search(r"(\d[\d.,]*)\s*(?:k?cals?|calories)\b", t)
    cal = parse_number(m.group(1) if m else latest_entity(tracker, "form_calories") or "")
    if cal is None and re.search(r"\b(low[- ]calories?|few calories|light)\b", t):
        cal = 400
    if cal:
        f["calories"] = int(cal)

    m = re.search(r"(\d+)\s*(?:g|gr|grams?)?\s*(?:of )?proteins?\b", t)
    prot = parse_number(m.group(1) if m else latest_entity(tracker, "form_protein") or "")
    if prot:
        f["protein"] = int(prot)
    return f


def apply_filters(res: pd.DataFrame, f: Dict[str, Any]) -> Tuple[pd.DataFrame, str]:
    """Applica i filtri e restituisce anche la loro descrizione."""
    labels = []
    if f.get("course"):
        res = res[res["course"] == f["course"]]
        labels.append(f["course"].lower())
    for d in f.get("diets", []):
        res = res[res["diet_list"].apply(lambda lst, d=d: d in lst)]
        labels.append(d)
    if f.get("minutes"):
        res = res[res["total_minutes"] <= f["minutes"]]
        labels.append(f"up to {fmt_time(f['minutes'])}")
    if f.get("calories"):
        res = res[res["calories"] <= f["calories"]]
        labels.append(f"max {f['calories']} kcal")
    if f.get("protein"):
        res = res[res["protein_g"] >= f["protein"]]
        labels.append(f"at least {f['protein']} g protein")
    return res, ", ".join(labels)


def recommend_from_text(dispatcher: CollectingDispatcher, tracker: Tracker) -> Optional[List[EventType]]:
    """Consiglio diretto, senza form. None se nel messaggio non c'e' nessun filtro riconoscibile."""
    f = text_filters(tracker)
    if not f:
        return None
    res, label = apply_filters(df, f)
    if res.empty:
        dispatcher.utter_message(text=f"😕 I couldn't find recipes matching: {label}. Try relaxing something!")
        return []
    res = res.sort_values(["total_minutes", "protein_g"], ascending=[True, False])
    top = res.head(MAX_LIST)
    header = f"🍽 I found {n_recipes(len(res))} ({label})." + (f" Here are the {len(top)} quickest:" if len(res) > len(top) else "")
    send_rows(dispatcher, header, top, DETAILS_HINT)
    return [remember(top)]


# riga vuota con uno spazio: con "\n\n" Telegram spezzerebbe il testo in piu' messaggi
GAP = "\n \n"
DETAILS_HINT = "Want the details? Just say e.g. 'the first one' 😋"


def short_line(r: pd.Series) -> str:
    return (
        f"{r['name']} — {r['cuisine'] or 'n/a'}, {fmt_time(r['total_minutes'])}, "
        f"{to_int(r['calories'])} kcal, {to_int(r['protein_g'])} g protein"
    )


def full_card(r: pd.Series, with_ingredients: bool = False) -> str:
    lines = [
        f"🍽 Title: {r['name']}",
        f"🌍 Cuisine: {r['cuisine'] or 'n/a'}",
        f"🍴 Course: {r['course'] or 'n/a'}",
        f"⏱ Total time: {fmt_time(r['total_minutes'])}",
        f"👥 Servings: {to_int(r['servings'])}",
        f"🔥 Calories: {to_int(r['calories'])} kcal",
        f"💪 Protein: {to_int(r['protein_g'])} g | 🍞 Carbs: {to_int(r['carbs_g'])} g | 🧈 Fat: {to_int(r['fat_g'])} g",
        f"🥗 Diet: {', '.join(r['diet_list']) if r['diet_list'] else 'no particular label'}",
    ]
    if r["also_called"]:
        lines.append(f"🏷 Also called: {r['also_called']}")
    if with_ingredients:
        ingr = [i.strip() for i in r["ingredients"].split("|") if i.strip()]
        lines.append(" \n🛒 Ingredients:\n" + "\n".join(f"  - {i}" for i in ingr))
    if r["url"]:
        lines.append(f" \n🔗 Full recipe: {r['url']}")
    return "\n".join(lines)


def send_rows(dispatcher: CollectingDispatcher, header: str, rows: pd.DataFrame, footer: str = "") -> None:
    """Se SEND_IMAGES e' attivo invia una card per ricetta (con foto), altrimenti un unico messaggio."""
    if SEND_IMAGES:
        dispatcher.utter_message(text=header)
        for _, r in rows.iterrows():
            txt = short_line(r) + (f"\n🔗 {r['url']}" if r["url"] else "")
            if r["image"]:
                dispatcher.utter_message(text=txt, image=r["image"])
            else:
                dispatcher.utter_message(text=txt)
        if footer:
            dispatcher.utter_message(text=footer)
    else:
        body = "\n".join(f"{i}. {short_line(r)}" for i, (_, r) in enumerate(rows.iterrows(), 1))
        dispatcher.utter_message(text=f"{header}\n{body}" + (f"{GAP}{footer}" if footer else ""))


# --------------------------------------------------------------------------- #
# ACTION SEMPLICI
# --------------------------------------------------------------------------- #
class ActionListTopRecipes(Action):
    """Top 10 ricette per contenuto proteico (equivalente dei 'film migliori per rating')."""

    def name(self) -> Text:
        return "action_list_top_recipes"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        top = df.sort_values(["protein_g", "calories"], ascending=[False, True]).head(10)
        lines = [
            f"{i}. {r['name']} - Protein: {to_int(r['protein_g'])} g ({to_int(r['calories'])} kcal)"
            for i, (_, r) in enumerate(top.iterrows(), 1)
        ]
        dispatcher.utter_message(text="🍳 Here are the highest-protein recipes in my cookbook:\n" + "\n".join(lines) + GAP + DETAILS_HINT)
        return [remember(top)]


class ActionShowSomeRecipes(Action):
    """Show five randomly selected recipes from the dataset."""

    def name(self) -> Text:
        return "action_show_some_recipes"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:

        if df.empty:
            dispatcher.utter_message(
                text="Sorry, I couldn't find any recipes right now."
            )
            return []

        # "Show me some vegan recipes": honour the filters in the message
        events = recommend_from_text(dispatcher, tracker)
        if events is not None:
            return events

        # Select five random recipes from the dataset
        recipes = df.sample(n=min(5, len(df)))

        lines = []

        for i, (_, r) in enumerate(recipes.iterrows(), 1):

            recipe_text = (
                f"🍽 {i}. {r['name']}\n"
                f"🌍 Cuisine: {r['cuisine'] or 'n/a'}\n"
                f"🍴 Course: {r['course'] or 'n/a'}\n"
                f"⏱ Total time: {fmt_time(r['total_minutes'])}\n"
                f"🔥 Calories: {to_int(r['calories'])} kcal\n"
                f"💪 Protein: {to_int(r['protein_g'])} g"
            )

            if r["url"]:
                recipe_text += f"\n🔗 {r['url']}"

            lines.append(recipe_text)

        response = (
            "🍳 Here are five recipes I selected for you!" + GAP
            + GAP.join(lines)
            + GAP + "Would you like to know more about one of them? Just say e.g. 'the first one'."
        )

        dispatcher.utter_message(text=response)

        return [remember(recipes)]



class ActionAskCuisine(Action):
    """Cucina di una ricetta (equivalente di ask_director)."""

    def name(self) -> Text:
        return "action_ask_cuisine"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = recipe_query(tracker)
        if not query:
            dispatcher.utter_message(text="🤔 I didn't catch the recipe name. Could you tell me the title again?")
            return []
        matches, corrected = find_recipe(query)
        if matches.empty:
            dispatcher.utter_message(text=f"❌ I couldn't find '{query}' in my database. Try another name!")
            return [SlotSet("recipe", None)]
        if corrected:
            dispatcher.utter_message(text=f"I think you mean '{corrected}' 😊")
        if len(matches) > 1:
            lines = [
                f"{i}. {r['name']} - Cuisine: {r['cuisine'] or 'n/a'}"
                for i, (_, r) in enumerate(matches.head(MAX_LIST).iterrows(), 1)
            ]
            extra = f"\n...and {len(matches) - MAX_LIST} more. Be more specific!" if len(matches) > MAX_LIST else ""
            dispatcher.utter_message(text="🔍 Multiple recipes found matching your query:\n" + "\n".join(lines) + extra)
            return [SlotSet("recipe", None), remember(matches.head(MAX_LIST))]
        r = matches.iloc[0]
        dispatcher.utter_message(text=f"🌍 {r['name']} belongs to the {r['cuisine'] or 'unspecified'} cuisine. ✨")
        return [SlotSet("recipe", r["name"])]


class ActionRecipesByCuisine(Action):
    """Ricette di una cucina (equivalente di movies_by_director)."""

    def name(self) -> Text:
        return "action_recipes_by_cuisine"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = (
            cuisine_from_text(tracker.latest_message.get("text", ""))
            or latest_entity(tracker, "cuisine")
            or latest_entity(tracker, "form_cuisine")
        )
        if not query:
            events = recommend_from_text(dispatcher, tracker)  # es. "vegan recipes"
            if events is not None:
                return events
            dispatcher.utter_message(text="🤔 Which cuisine are you interested in? Please repeat it (e.g. Italian, Thai, Mexican).")
            return []
        status, names = resolve_cuisine(query)
        if status == "none":
            dispatcher.utter_message(text=f"❌ I couldn't find any recipe for '{query}'. Check the spelling or try another cuisine!")
            return [SlotSet("cuisine", None)]
        if status == "multiple":
            dispatcher.utter_message(
                text="🔎 I found several matching cuisines, please be more specific:\n" + "\n".join(f"• {n}" for n in names[:15])
            )
            return []
        if status == "fuzzy":
            dispatcher.utter_message(text=f"Maybe you made a typo: I'll search for {names[0]} instead. 😊")
        cuisine = names[0]
        # eventuali altri filtri nella stessa frase: "a quick italian dinner"
        res, label = apply_filters(df[df["cuisine"] == cuisine], text_filters(tracker))
        extra = f" ({label})" if label else ""
        if res.empty:
            dispatcher.utter_message(text=f"😕 I have {cuisine} recipes, but none matching: {label}. Try relaxing something!")
            return [SlotSet("cuisine", cuisine)]
        res = res.sort_values(["total_minutes", "name"])
        shown = res.head(15)
        header = f"🌍 I found {n_recipes(len(res), cuisine)}{extra}. " + (
            f"Here are the {len(shown)} quickest:" if len(res) > len(shown) else "Here they are:"
        )
        dispatcher.utter_message(text=header + "\n" + "\n".join(
            f"{i}. {r['name']} ({fmt_time(r['total_minutes'])})" for i, (_, r) in enumerate(shown.iterrows(), 1)
        ) + GAP + DETAILS_HINT)
        return [SlotSet("cuisine", cuisine), remember(shown)]




class ActionRecipesByIngredient(Action):
    """Find recipes containing one or more requested ingredients."""

    def name(self) -> Text:
        return "action_recipes_by_ingredient"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:

        # 1. Normalize the complete user message

        def normalize(value):
            value = str(value or "").lower()
            value = value.replace("&", " and ")
            value = re.sub(r"[^a-z0-9\s]", " ", value)
            return re.sub(r"\s+", " ", value).strip()

        user_text = tracker.latest_message.get("text", "") or ""
        normalized_text = normalize(user_text)

        # "Tell me about Garlic Shrimp Linguine": a full recipe title made of
        # ingredient names, not an ingredient search.
        title = recipe_from_text(user_text)
        if title and len(title.split()) > 1 and not re.search(
            r"\b(with|without|contain\w*|using|use|have|include\w*|featuring)\b",
            clean(user_text).replace(title, " ")
        ):
            return ActionAskRecipeInfo().run(dispatcher, tracker, domain)

        # "chicken without garlic": the excluded part is analysed separately
        negation = (
            r"\b(?:without|except|excluding|but not|but no|no|hate|allergic to|"
            r"(?:don t|do not) (?:have|like|want|eat))\b"
            r"(.*?)(?=\bwith\b|\bbut\b|\busing\b|\bwhat\b|$)"
        )
        excluded_text = " ".join(re.findall(negation, normalized_text))
        normalized_text = re.sub(negation, " ", normalized_text)

        # 2. Normalize singular and plural ingredient names

        def singularize(phrase):
            words = phrase.split()

            if not words:
                return ""

            word = words[-1]

            if word.endswith("ies") and len(word) > 3:
                word = word[:-3] + "y"

            elif word.endswith("oes") and len(word) > 3:
                word = word[:-2]

            elif word.endswith(("ches", "shes", "xes", "zes", "sses")):
                word = word[:-2]

            elif word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]

            words[-1] = word
            return " ".join(words)

        def pluralize(phrase):
            words = phrase.split()

            if not words:
                return phrase

            word = words[-1]

            if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
                word = word[:-1] + "ies"

            elif word in ("tomato", "potato"):
                word += "es"

            elif word.endswith(("ch", "sh", "x", "z")):
                word += "es"

            elif word.endswith("ss"):
                return phrase

            else:
                word += "s"

            words[-1] = word
            return " ".join(words)

        # Each alias points to its normalized ingredient name.

        ingredient_aliases = {}

        for item in INGREDIENTS:
            item = normalize(item)

            if not item:
                continue

            canonical = singularize(item)

            ingredient_aliases.setdefault(item, canonical)
            ingredient_aliases.setdefault(canonical, canonical)
            ingredient_aliases.setdefault(pluralize(canonical), canonical)

        # 3. Identify ingredients anywhere in the user's sentence.
        # Longer phrases have priority over shorter ones.

        def find_ingredients(text):

            text = normalize(text)
            candidates = []

            for alias, canonical in ingredient_aliases.items():

                pattern = (
                    r"(?<![a-z0-9])"
                    + re.escape(alias)
                    + r"(?![a-z0-9])"
                )

                for match in re.finditer(pattern, text):
                    candidates.append(
                        (match.start(), match.end(), canonical)
                    )

            candidates.sort(
                key=lambda item: (
                    -(item[1] - item[0]),
                    item[0]
                )
            )

            selected = []

            for start, end, canonical in candidates:

                overlaps = any(
                    start < existing_end and end > existing_start
                    for existing_start, existing_end, _ in selected
                )

                if not overlaps:
                    selected.append((start, end, canonical))

            selected.sort(key=lambda item: item[0])

            results = []

            for _, _, canonical in selected:
                if canonical not in results:
                    results.append(canonical)

            return results

        # 4. Search the dataset using all variations of an ingredient.

        def search_mask(term):

            aliases = [
                alias
                for alias, canonical in ingredient_aliases.items()
                if canonical == term
            ]

            if not aliases:
                # Not in the shared vocabulary (e.g. "duck"):
                # look for the word itself in the dataset.
                base = singularize(term)
                aliases = list({term, base, pluralize(base)})

            patterns = [
                r"(?<![a-z0-9])"
                + re.escape(alias)
                + r"(?![a-z0-9])"
                for alias in aliases
            ]

            pattern = "(?:" + "|".join(patterns) + ")"

            matching_rows = df["ingr_l"].str.contains(
                pattern, 
                regex=True,
                na=False
            )

            # Avoid treating chicken broth, stock or bouillon
            # as actual chicken meat.

            if term == "chicken":

                ingredients_without_broth_stock = df["ingr_l"].str.replace(
                    r"\bchicken\s+(?:broth|stock|bouillon|powder|consomme)\b",
                    "",
                    regex=True
                )

                has_chicken_meat = ingredients_without_broth_stock.str.contains(
                    r"\bchicken\b",
                    regex=True,
                    na=False
                )

                matching_rows &= has_chicken_meat

            return matching_rows

        # 5. First scan the entire message.

        requested = find_ingredients(normalized_text)
        excluded = find_ingredients(excluded_text)

        # Other filters in the same sentence ("chicken dinner under 30
        # minutes", "without nuts") are handled through course/diet/time.
        filters = text_filters(tracker)
        diet_words = {"nut", "nuts", "gluten", "dairy", "lactose"}

        # 6. Use Rasa entities as a fallback for spelling mistakes.

        raw_values = list(
            tracker.get_latest_entity_values("ingredient")
        )

        corrections = []

        for raw in raw_values:

            parts = re.split(
                r"\s*(?:,|\band\b|\bor\b)\s*",
                normalize(raw)
            )

            for part in parts:

                if not part:
                    continue

                exact_matches = find_ingredients(part)

                if exact_matches:
                    # Exact ingredients have already been identified
                    # by scanning the complete user message.
                    # Do not add them again from Rasa entities,
                    # because they may be shorter parts of compound ingredients.
                    continue

                if part in diet_words or match_diets(part, fuzzy=False):
                    continue

                is_excluded = re.search(
                    r"\b" + re.escape(part) + r"\b", excluded_text
                )
                target = excluded if is_excluded else requested

                if len(part) >= 3 and search_mask(part).any():
                    # Real ingredient of the dataset, missing in the vocabulary
                    if part not in target:
                        target.append(part)
                    continue

                close = difflib.get_close_matches(
                    part,
                    list(ingredient_aliases.keys()),
                    n=1,
                    cutoff=max(FUZZY_CUTOFF, 0.82)
                )

                if close:
                    corrected = ingredient_aliases[close[0]]

                    if search_mask(corrected).any():

                        if corrected not in target:
                            target.append(corrected)

                        if part != corrected:
                            corrections.append((part, corrected))

        # 7. Check whether at least one ingredient was identified.

        if not requested and not excluded:

            # e.g. "recipes without nuts" -> nut-free
            events = recommend_from_text(dispatcher, tracker)
            if events is not None:
                return events

            unknown = ", ".join(str(v) for v in raw_values)

            if unknown:
                dispatcher.utter_message(
                    text=(
                        f"❌ I couldn't find any recipe with '{unknown}'. "
                        "Please check the spelling or try another ingredient."
                    )
                )
                return [SlotSet("ingredient", None)]

            dispatcher.utter_message(
                text=(
                    "🤔 I couldn't recognize the ingredients. "
                    "Please tell me which ingredients you want to use."
                )
            )

            return [SlotSet("ingredient", None)]

        # 8. Verify that every ingredient exists in the dataset.

        missing = [
            ingredient
            for ingredient in requested
            if not search_mask(ingredient).any()
        ]

        if missing:

            dispatcher.utter_message(
                text=(
                    "❌ I couldn't find these ingredients in my database: "
                    + ", ".join(missing)
                    + ". Please check the spelling or try other ingredients."
                )
            )

            return [SlotSet("ingredient", None)]

        # 9. Inform the user about spelling corrections.

        for original, corrected in corrections:
            dispatcher.utter_message(
                text=f"😊 I interpreted '{original}' as '{corrected}'."
            )

        # 10. A recipe must contain ALL requested ingredients.

        # With "chicken or beef" one of them is enough.
        use_or = (
            re.search(r"\bor\b", normalized_text)
            and not re.search(r"\band\b", normalized_text)
        )
        mask = pd.Series(not (use_or and requested), index=df.index)

        for ingredient in requested:
            if use_or:
                mask |= search_mask(ingredient)
            else:
                mask &= search_mask(ingredient)

        for ingredient in excluded:
            # Excluding must be strict: also broth, stock, etc.
            base = singularize(ingredient)
            mask &= ~df["ingr_l"].str.contains(
                r"\b(?:" + re.escape(base) + "|" + re.escape(pluralize(base)) + r")\b",
                regex=True
            )

        results, filter_label = apply_filters(df[mask], filters)
        results = results.sort_values(
            ["total_minutes", "name"]
        )

        if results.empty:

            dispatcher.utter_message(
                text=(
                    "😕 I know those ingredients, but no recipe in my "
                    "database matches everything you asked for. "
                    "Try removing one ingredient or filter."
                )
            )

            return [
                SlotSet("ingredient", ", ".join(requested))
            ]

        # 11. Display the results.

        shown = results.head(MAX_LIST)

        ingredient_label = (" or " if use_or else " and ").join(requested)

        parts = []
        if requested:
            parts.append(f"containing {ingredient_label}")
        if excluded:
            parts.append("without " + ", ".join(excluded))
        if filter_label:
            parts.append(f"({filter_label})")

        header = (
            f"🛒 I found {n_recipes(len(results))} " + " ".join(parts) + "."
        )

        if len(results) > len(shown):
            header += f" Here are the {len(shown)} quickest:"

        dispatcher.utter_message(
            text=(
                header
                + "\n"
                + "\n".join(
                    f"{i}. {row['name']} ({fmt_time(row['total_minutes'])})"
                    for i, (_, row) in enumerate(shown.iterrows(), 1)
                )
                + GAP
                + DETAILS_HINT
            )
        )

        return [
            SlotSet("ingredient", ", ".join(requested) or None),
            remember(shown)
        ]


class ActionAskDiet(Action):
    """Diete / portata di una ricetta (equivalente di ask_genre)."""

    def name(self) -> Text:
        return "action_ask_diet"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = recipe_query(tracker)
        if not query:
            dispatcher.utter_message(text="🤔 I didn't catch the recipe name. Could you repeat your question?")
            return []
        matches, corrected = find_recipe(query)
        if matches.empty:
            dispatcher.utter_message(text=f"❌ I couldn't find '{query}' in my database. Try another name!")
            return [SlotSet("recipe", None)]
        if corrected:
            dispatcher.utter_message(text=f"I think you mean '{corrected}' 😊")
        if len(matches) == 1:
            r = matches.iloc[0]
            labels = ", ".join(r["diet_list"]) or "no particular label"
            # domanda si'/no ("is it vegan?"): si toglie il titolo, che puo' contenere la dieta
            question = clean(tracker.latest_message.get("text", "")).replace(clean(query), " ")
            answers = [
                f"✅ Yes, {r['name']} is labelled {d}." if d in r["diet_list"] else f"❌ No, {r['name']} is not labelled {d}."
                for d in match_diets(question, fuzzy=False)
            ]
            dispatcher.utter_message(
                text="\n".join(answers + [f"🥗 Diet labels of {r['name']}: {labels} | Course: {r['course'] or 'n/a'}"])
            )
            return [SlotSet("recipe", r["name"])]
        lines = [
            f"{i}. {r['name']} - Diet: {', '.join(r['diet_list']) if r['diet_list'] else 'no particular label'} | Course: {r['course'] or 'n/a'}"
            for i, (_, r) in enumerate(matches.head(MAX_LIST).iterrows(), 1)
        ]
        dispatcher.utter_message(text="🥗 Here are the dietary labels for the matching recipes:\n" + "\n".join(lines))
        return [SlotSet("recipe", None), remember(matches.head(MAX_LIST))]


class ActionAskRecipeInfo(Action):
    """Scheda completa di una ricetta (equivalente di ask_movie_info)."""

    def name(self) -> Text:
        return "action_ask_recipe_info"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = recipe_query(tracker)
        if not query:
            dispatcher.utter_message(text="🤔 Which recipe are you interested in? Please repeat the name.")
            return []
        matches, corrected = find_recipe(query)
        if matches.empty:
            dispatcher.utter_message(text=f"❌ I couldn't find '{query}' in my database. Try another name!")
            return [SlotSet("recipe", None)]
        if corrected:
            dispatcher.utter_message(text=f"I think you mean '{corrected}' 😊")
        r = matches.iloc[0]
        if len(matches) > 1:
            others = ", ".join(matches.iloc[1:4]["name"].tolist())
            dispatcher.utter_message(text=f"🔍 Several recipes match; showing the first one. Others: {others}")
        text = "📖 Here are the details:\n" + full_card(r, with_ingredients=True)
        if SEND_IMAGES and r["image"]:
            dispatcher.utter_message(text=text, image=r["image"])
        else:
            dispatcher.utter_message(text=text)
        events = [SlotSet("recipe", r["name"])]
        if len(matches) > 1:
            events.append(remember(matches.head(MAX_LIST)))
        return events


# --------------------------------------------------------------------------- #
# RESET + RESUME
# --------------------------------------------------------------------------- #
FORM_SLOTS = ["form_course", "form_diet", "form_max_time", "form_calories", "form_protein", "form_cuisine", "form_time"]


class ActionResetRecipePreferences(Action):
    def name(self) -> Text:
        return "action_reset_recipe_preferences"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        return [SlotSet(s, None) for s in FORM_SLOTS]


class _ResumeBase(Action):
    _name = ""

    def name(self) -> Text:
        return self._name

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        dispatcher.utter_message(
            text="⏳ Let's finish what we started first! I'll continue from where we left off, "
            "without losing the values you've already given me. (Type 'stop' to cancel.)"
        )
        return []


class ActionResumeFormRecipeRecommendation(_ResumeBase):
    _name = "action_resume_form_recipe_recommendation"


class ActionResumeFormNutrition(_ResumeBase):
    _name = "action_resume_form_nutrition"


class ActionResumeFormRecipeCount(_ResumeBase):
    _name = "action_resume_form_recipe_count"


# --------------------------------------------------------------------------- #
# FORM 1 - consigli per portata, dieta e tempo massimo  (movie_recommendation_form)
# --------------------------------------------------------------------------- #
class ValidateRecipeRecommendationForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_recipe_recommendation_form"

    def validate_form_course(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        if isinstance(slot_value, list):  # piu' entita' nella stessa frase
            slot_value = " ".join(map(str, slot_value))
        if slot_value is None or not str(slot_value).strip():
            dispatcher.utter_message(text="⚠️ Please choose a course (e.g. dinner, dessert, breakfast).")
            return {"form_course": None}
        if is_skip(slot_value):
            return {"form_course": "Any"}
        course = match_course(slot_value)
        if course:
            return {"form_course": course}
        dispatcher.utter_message(
            text="❌ I don't know that course. Available ones: " + ", ".join(COURSES) + ". Or type 'any'."
        )
        return {"form_course": None}

    def validate_form_diet(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        text = " ".join(map(str, slot_value)) if isinstance(slot_value, list) else str(slot_value or "")
        if is_skip(text):
            return {"form_diet": "any"}
        # nel testo completo "gluten free" resta intero anche se la NLU lo spezza
        found = match_diets(tracker.latest_message.get("text", ""), fuzzy=False) or match_diets(text)
        if found:
            return {"form_diet": ",".join(found)}
        if re.fullmatch(r"[\d\s.,]+", text.strip() or "x"):
            dispatcher.utter_message(text="⚠️ That looks like a number, but I need a dietary preference first (e.g. vegan, keto).")
        else:
            dispatcher.utter_message(
                text="❌ I didn't recognize any diet. Available: " + ", ".join(DIETS) + ". You can pick more than one or type 'any'."
            )
        return {"form_diet": None}

    def validate_form_max_time(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        if is_skip(slot_value):
            return {"form_max_time": "any"}
        minutes = parse_minutes(slot_value)
        if minutes is None:
            dispatcher.utter_message(text="❌ Please give me a number of minutes (e.g. 30), or type 'any'.")
            return {"form_max_time": None}
        return {"form_max_time": str(minutes)}


class ActionProvideRecipeRecommendation(Action):
    def name(self) -> Text:
        return "action_provide_recipe_recommendation"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        if not any(tracker.get_slot(s) for s in ("form_course", "form_diet", "form_max_time")):
            # richiesta diretta fuori dal form: "a vegan dinner under 30 minutes"
            events = recommend_from_text(dispatcher, tracker)
            if events is None:
                dispatcher.utter_message(response="utter_fallback")
                return []
            return events
        course = tracker.get_slot("form_course")
        diets = tracker.get_slot("form_diet")
        max_t = tracker.get_slot("form_max_time")
        res = df
        shown: List[EventType] = []
        if course and course != "Any":
            res = res[res["course"] == course]
        if diets and diets != "any":
            for d in diets.split(","):
                res = res[res["diet_list"].apply(lambda lst, d=d: d in lst)]
        if max_t and max_t != "any":
            res = res[res["total_minutes"] <= int(max_t)]
        if res.empty:
            dispatcher.utter_message(text="😕 I couldn't find recipes matching all your preferences. Try relaxing some of them!")
        else:
            res = res.sort_values(["total_minutes", "protein_g"], ascending=[True, False])
            top = res.head(10)
            shown = [remember(top)]
            send_rows(
                dispatcher,
                f"🍽 Here are some recipes I recommend based on your preferences ({len(res)} matches, showing the quickest {len(top)}):",
                top,
                DETAILS_HINT,
            )
        return [SlotSet(s, None) for s in FORM_SLOTS] + shown


# --------------------------------------------------------------------------- #
# FORM 2 - top 10 per calorie e proteine  (gross_votes_form)
# --------------------------------------------------------------------------- #
class ValidateNutritionForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_nutrition_form"

    def validate_form_calories(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        if is_skip(slot_value):
            return {"form_calories": "any"}
        v = parse_number(slot_value)
        if v is None:
            dispatcher.utter_message(text="❌ Please enter the maximum number of calories as a positive integer (e.g. 500), or type 'any'.")
            return {"form_calories": None}
        if v <= 0:
            dispatcher.utter_message(text="⚠️ The number of calories must be positive.")
            return {"form_calories": None}
        return {"form_calories": str(int(v))}

    def validate_form_protein(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        if is_skip(slot_value):
            return {"form_protein": "0"}
        v = parse_number(slot_value)
        if v is None or v < 0 or v > 500:
            dispatcher.utter_message(text="❌ Please pick a button or enter the minimum grams of protein (0-500).")
            return {"form_protein": None}
        return {"form_protein": str(int(v))}


class ActionProvideNutritionRecommendation(Action):
    def name(self) -> Text:
        return "action_provide_nutrition_recommendation"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        cal = tracker.get_slot("form_calories")
        prot = tracker.get_slot("form_protein")
        if not cal and not prot:  # richiesta diretta fuori dal form: "under 500 calories"
            events = recommend_from_text(dispatcher, tracker)
            if events is None:
                dispatcher.utter_message(response="utter_fallback")
                return []
            return events
        prot = int(prot or 0)
        res = df[df["protein_g"] >= prot]
        limit = ""
        if cal and cal != "any":
            res = res[res["calories"] <= int(cal)]
            limit = f"up to {cal} kcal and "
        shown: List[EventType] = []
        if res.empty:
            dispatcher.utter_message(text="😕 No recipe has at most that many calories and at least that much protein. Try different values!")
        else:
            top = res.sort_values(["protein_g", "calories"], ascending=[False, True]).head(10)
            shown = [remember(top)]
            send_rows(
                dispatcher,
                f"💪 Here are the top {len(top)} recipes with {limit}at least {prot} g of protein ({len(res)} matches):",
                top,
                DETAILS_HINT,
            )
        return [SlotSet(s, None) for s in FORM_SLOTS] + shown


# --------------------------------------------------------------------------- #
# FORM 3 - conteggio ricette per cucina + tempo massimo opzionale  (film_count_form)
# --------------------------------------------------------------------------- #
class ValidateRecipeCountForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_recipe_count_form"

    def validate_form_cuisine(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        text = str(slot_value or "").strip()
        if not text or re.search(r"\d", text):
            dispatcher.utter_message(text="⚠️ Please enter a valid cuisine name (no numbers), e.g. Italian or Thai.")
            return {"form_cuisine": None}
        known = cuisine_from_text(text)  # anche dentro una frase: "I'd like italian food"
        status, names = ("ok", [known]) if known else resolve_cuisine(text)
        if status == "ok":
            return {"form_cuisine": names[0]}
        if status == "fuzzy":
            dispatcher.utter_message(text=f"Maybe you made a typo: I'll use {names[0]}. 😊")
            return {"form_cuisine": names[0]}
        if status == "multiple":
            dispatcher.utter_message(text="🔎 Several cuisines match, please pick one:\n" + "\n".join(f"• {n}" for n in names[:15]))
            return {"form_cuisine": None}
        dispatcher.utter_message(text="❌ I don't know that cuisine. Try e.g. Italian, Mexican, Japanese, Indian...")
        return {"form_cuisine": None}

    def validate_form_time(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        if tracker.get_slot("form_cuisine") is None:
            dispatcher.utter_message(text="⚠️ Let's start with the cuisine first.")
            return {"form_time": None}
        if slot_value is None or is_skip(slot_value):  # filtro opzionale
            return {"form_time": "skip"}
        minutes = parse_minutes(slot_value)
        if minutes is None:
            dispatcher.utter_message(text="❌ Please enter a number of minutes (e.g. 30) or type 'skip'.")
            return {"form_time": None}
        return {"form_time": str(minutes)}


class ActionProvideRecipeCount(Action):
    def name(self) -> Text:
        return "action_provide_recipe_count"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        cuisine = tracker.get_slot("form_cuisine")
        t = tracker.get_slot("form_time")
        res = df[df["cuisine"] == cuisine]
        shown: List[EventType] = []
        cond = ""
        if t and t != "skip":
            res = res[res["total_minutes"] <= int(t)]
            cond = f" that take up to {t} minutes"
        if res.empty:
            dispatcher.utter_message(text=f"📊 There are 0 {cuisine} recipes{cond} in my database.")
        else:
            res = res.sort_values(["total_minutes", "name"])
            top = res.head(MAX_LIST)
            shown = [remember(top)]
            send_rows(
                dispatcher,
                f"📊 The number of {cuisine} recipes{cond} is {len(res)}."
                + (f" Here are the {len(top)} quickest:" if len(res) > len(top) else ""),
                top,
                DETAILS_HINT,
            )
        return [SlotSet(s, None) for s in FORM_SLOTS] + shown
