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
    r"^(any( \w+)?|skip( it)?|none|no|nope|anything|whatever|all|nothing|"
    r"no (preference|preferences|limit|restriction|restrictions)|doesn'?t matter|i don'?t care)$"
)

COURSE_SYNONYMS = {
    r"\b(main|main course|mains|entree|supper)\b": "Dinner",
    r"\b(appetizer|appetizers|appetiser|starters?)\b": "Starter",
    r"\b(sweet|sweets|pudding|cake|cakes)\b": "Dessert",
    r"\b(side dish|side dishes|sides)\b": "Side",
    r"\b(beverage|beverages|cocktail|smoothie)\b": "Drink",
    r"\b(snacks)\b": "Snack",
}
DIET_SYNONYMS = {
    r"\b(plant based|plant-based)\b": "vegan",
    r"\b(veggie)\b": "vegetarian",
    r"\b(lactose free|no dairy)\b": "dairy-free",
    r"\b(no gluten|celiac|coeliac)\b": "gluten-free",
    r"\b(low carbs|low-carb)\b": "low-carb",
    r"\b(protein rich|protein-rich|lots of protein)\b": "high-protein",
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
    """Fallback se la NLU non estrae l'entita': cerca un titolo noto nel testo."""
    t = clean(text)
    best = None
    for k in ALL_KEYS:
        if len(k) >= 5 and k in t and (best is None or len(k) > len(best)):
            best = k
    return best


def cuisine_from_text(text: str) -> Optional[str]:
    t = clean(text)
    best = None
    for c in CUISINES_L:
        if re.search(r"\b" + re.escape(c) + r"\b", t) and (best is None or len(c) > len(best)):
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
    esc = re.escape(q)
    part = df[df["name_l"].str.contains(esc, regex=True) | df["also_l"].str.contains(esc, regex=True)]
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
    m = re.search(r"\d+(?:[.,]\d+)?", str(text))
    return float(m.group().replace(",", ".")) if m else None


def is_skip(text: Any) -> bool:
    return bool(SKIP_RE.match(clean(text)))


def parse_minutes(text: Any) -> Optional[int]:
    t = clean(text)
    v = parse_number(t)
    if v is None or v <= 0:
        return None
    if re.search(r"\b(h|hr|hrs|hour|hours)\b", t):
        v *= 60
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


def match_diets(text: Any) -> List[str]:
    t = re.sub(r"[-_]", " ", clean(text))
    found = [d for d in DIETS if d.replace("-", " ") in t]
    for pat, d in DIET_SYNONYMS.items():
        if re.search(pat, t) and d in DIETS and d not in found:
            found.append(d)
    if not found:
        singles = [d for d in DIETS if "-" not in d]
        for tok in re.findall(r"[a-z]{4,}", t):
            close = difflib.get_close_matches(tok, singles, n=1, cutoff=0.8)
            if close and close[0] not in found:
                found.append(close[0])
    return found


def short_line(r: pd.Series) -> str:
    return (
        f"• {r['name']} — {r['cuisine'] or 'n/a'}, {fmt_time(r['total_minutes'])}, "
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
        lines.append("\n🛒 Ingredients:\n" + "\n".join(f"  - {i}" for i in ingr))
    if r["url"]:
        lines.append(f"\n🔗 Full recipe: {r['url']}")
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
        body = "\n".join(short_line(r) for _, r in rows.iterrows())
        dispatcher.utter_message(text=f"{header}\n{body}" + (f"\n\n{footer}" if footer else ""))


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
            f"🥇 {r['name']} - Protein: {to_int(r['protein_g'])} g ({to_int(r['calories'])} kcal)"
            for _, r in top.iterrows()
        ]
        dispatcher.utter_message(text="🍳 Here are the highest-protein recipes in my cookbook:\n" + "\n".join(lines))
        return []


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

        # Select five random recipes from the dataset
        recipes = df.sample(n=min(5, len(df)))

        lines = []

        for _, r in recipes.iterrows():

            recipe_text = (
                f"🍽 {r['name']}\n"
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
            "🍳 Here are five recipes I selected for you!\n\n"
            + "\n\n".join(lines)
            + "\n\nWould you like to know more about one of them?"
        )

        dispatcher.utter_message(text=response)

        return []



class ActionAskCuisine(Action):
    """Cucina di una ricetta (equivalente di ask_director)."""

    def name(self) -> Text:
        return "action_ask_cuisine"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = latest_entity(tracker, "recipe") or recipe_from_text(tracker.latest_message.get("text", ""))
        if not query:
            dispatcher.utter_message(text="🤔 I didn't catch the recipe name. Could you tell me the title again?")
            return []
        matches, corrected = find_recipe(query)
        if matches.empty:
            dispatcher.utter_message(text="❌ I couldn't find that recipe in my database. Try another name!")
            return [SlotSet("recipe", None)]
        if corrected:
            dispatcher.utter_message(text="You misspelled the recipe. Don't worry, I've got it! 😊✨")
        if len(matches) > 1:
            lines = [f"🍽 {r['name']} - Cuisine: {r['cuisine'] or 'n/a'}" for _, r in matches.head(MAX_LIST).iterrows()]
            extra = f"\n...and {len(matches) - MAX_LIST} more. Be more specific!" if len(matches) > MAX_LIST else ""
            dispatcher.utter_message(text="🔍 Multiple recipes found matching your query:\n" + "\n".join(lines) + extra)
        else:
            r = matches.iloc[0]
            dispatcher.utter_message(text=f"🌍 {r['name']} belongs to the {r['cuisine'] or 'unspecified'} cuisine. ✨")
        return [SlotSet("recipe", query)]


class ActionRecipesByCuisine(Action):
    """Ricette di una cucina (equivalente di movies_by_director)."""

    def name(self) -> Text:
        return "action_recipes_by_cuisine"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = latest_entity(tracker, "cuisine")
        if not query:
            found = cuisine_from_text(tracker.latest_message.get("text", ""))
            query = found
        if not query:
            dispatcher.utter_message(text="🤔 Which cuisine are you interested in? Please repeat it (e.g. Italian, Thai, Mexican).")
            return []
        status, names = resolve_cuisine(query)
        if status == "none":
            dispatcher.utter_message(text="❌ I couldn't find any recipe for that cuisine. Check the spelling or try another one!")
            return [SlotSet("cuisine", None)]
        if status == "multiple":
            dispatcher.utter_message(
                text="🔎 I found several matching cuisines, please be more specific:\n" + "\n".join(f"• {n}" for n in names[:15])
            )
            return []
        if status == "fuzzy":
            dispatcher.utter_message(text=f"Maybe you made a typo: I'll search for {names[0]} instead. 😊")
        cuisine = names[0]
        res = df[df["cuisine"] == cuisine].sort_values(["total_minutes", "name"])
        shown = res.head(15)
        header = f"🌍 I found {len(res)} {cuisine} recipes. " + (
            f"Here are the {len(shown)} quickest:" if len(res) > len(shown) else "Here they are:"
        )
        dispatcher.utter_message(text=header + "\n" + "\n".join(f"🍽 {r['name']} ({fmt_time(r['total_minutes'])})" for _, r in shown.iterrows()))
        return [SlotSet("cuisine", cuisine)]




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
                return pd.Series(False, index=df.index)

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

            # Avoid treating chicken broth or chicken stock
            # as actual chicken meat.

            if term == "chicken":

                ingredients_without_broth_stock = df["ingr_l"].str.replace(
                    r"\bchicken\s+(?:broth|stock)\b",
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

                close = difflib.get_close_matches(
                    part,
                    list(ingredient_aliases.keys()),
                    n=1,
                    cutoff=max(FUZZY_CUTOFF, 0.82)
                )

                if close:
                    corrected = ingredient_aliases[close[0]]

                    if search_mask(corrected).any():

                        if corrected not in requested:
                            requested.append(corrected)

                        if part != corrected:
                            corrections.append((part, corrected))

        # 7. Check whether at least one ingredient was identified.

        if not requested:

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

        mask = pd.Series(True, index=df.index)

        for ingredient in requested:
            mask &= search_mask(ingredient)

        results = df[mask].sort_values(
            ["total_minutes", "name"]
        )

        if results.empty:

            dispatcher.utter_message(
                text=(
                    "❌ I found the ingredients individually, but no recipe "
                    "in my database contains all of them together. "
                    "Try removing one ingredient."
                )
            )

            return [
                SlotSet("ingredient", ", ".join(requested))
            ]

        # 11. Display the results.

        shown = results.head(MAX_LIST)

        ingredient_label = " and ".join(requested)

        header = (
            f"🛒 I found {len(results)} recipes containing "
            f"{ingredient_label}."
        )

        if len(results) > len(shown):
            header += f" Here are the {len(shown)} quickest:"

        dispatcher.utter_message(
            text=(
                header
                + "\n"
                + "\n".join(
                    f"🍽 {row['name']} ({fmt_time(row['total_minutes'])})"
                    for _, row in shown.iterrows()
                )
            )
        )

        return [
            SlotSet("ingredient", ", ".join(requested))
        ]


class ActionAskDiet(Action):
    """Diete / portata di una ricetta (equivalente di ask_genre)."""

    def name(self) -> Text:
        return "action_ask_diet"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = latest_entity(tracker, "recipe") or recipe_from_text(tracker.latest_message.get("text", ""))
        if not query:
            dispatcher.utter_message(text="🤔 I didn't catch the recipe name. Could you repeat your question?")
            return []
        matches, corrected = find_recipe(query)
        if matches.empty:
            dispatcher.utter_message(text="❌ I couldn't find that recipe in my database.")
            return [SlotSet("recipe", None)]
        if corrected:
            dispatcher.utter_message(text="You misspelled the recipe. Don't worry, I've got it! 😊✨")
        dispatcher.utter_message(text="🥗 Here are the dietary labels for the matching recipes:")
        lines = [
            f"🍽 {r['name']} - Diet: {', '.join(r['diet_list']) if r['diet_list'] else 'no particular label'} | Course: {r['course'] or 'n/a'}"
            for _, r in matches.head(MAX_LIST).iterrows()
        ]
        dispatcher.utter_message(text="\n".join(lines))
        return [SlotSet("recipe", query)]


class ActionAskRecipeInfo(Action):
    """Scheda completa di una ricetta (equivalente di ask_movie_info)."""

    def name(self) -> Text:
        return "action_ask_recipe_info"

    def run(self, dispatcher, tracker, domain) -> List[EventType]:
        query = latest_entity(tracker, "recipe") or recipe_from_text(tracker.latest_message.get("text", ""))
        if not query:
            dispatcher.utter_message(text="🤔 Which recipe are you interested in? Please repeat the name.")
            return []
        matches, corrected = find_recipe(query)
        if matches.empty:
            dispatcher.utter_message(text="❌ I couldn't find that recipe in my database.")
            return [SlotSet("recipe", None)]
        if corrected:
            dispatcher.utter_message(text="You misspelled the recipe. Don't worry, I've got it! 😊✨")
        r = matches.iloc[0]
        if len(matches) > 1:
            others = ", ".join(matches.iloc[1:4]["name"].tolist())
            dispatcher.utter_message(text=f"🔍 Several recipes match; showing the first one. Others: {others}")
        text = "📖 Here are the details for the recipe with the best match:\n" + full_card(r, with_ingredients=True)
        if SEND_IMAGES and r["image"]:
            dispatcher.utter_message(text=text, image=r["image"])
        else:
            dispatcher.utter_message(text=text)
        return [SlotSet("recipe", query)]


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
        text = str(slot_value or "")
        if is_skip(text):
            return {"form_diet": "any"}
        found = match_diets(text)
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
        course = tracker.get_slot("form_course")
        diets = tracker.get_slot("form_diet")
        max_t = tracker.get_slot("form_max_time")
        res = df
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
            send_rows(
                dispatcher,
                f"🍽 Here are some recipes I recommend based on your preferences ({len(res)} matches, showing the quickest {len(top)}):",
                top,
                "Ask me for the details of any of them! 😋",
            )
        return [SlotSet(s, None) for s in FORM_SLOTS]


# --------------------------------------------------------------------------- #
# FORM 2 - top 10 per calorie e proteine  (gross_votes_form)
# --------------------------------------------------------------------------- #
class ValidateNutritionForm(FormValidationAction):
    def name(self) -> Text:
        return "validate_nutrition_form"

    def validate_form_calories(self, slot_value, dispatcher, tracker, domain) -> Dict[Text, Any]:
        v = parse_number(slot_value)
        if v is None:
            dispatcher.utter_message(text="❌ Please enter the maximum number of calories as a positive integer (e.g. 500).")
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
        cal = int(tracker.get_slot("form_calories"))
        prot = int(tracker.get_slot("form_protein"))
        res = df[(df["calories"] <= cal) & (df["protein_g"] >= prot)]
        if res.empty:
            dispatcher.utter_message(text="😕 No recipe has at most that many calories and at least that much protein. Try different values!")
        else:
            top = res.sort_values(["protein_g", "calories"], ascending=[False, True]).head(10)
            send_rows(
                dispatcher,
                f"💪 Here are the top {len(top)} recipes with up to {cal} kcal and at least {prot} g of protein ({len(res)} matches):",
                top,
            )
        return [SlotSet(s, None) for s in FORM_SLOTS]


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
        status, names = resolve_cuisine(text)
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
        cond = ""
        if t and t != "skip":
            res = res[res["total_minutes"] <= int(t)]
            cond = f" that take up to {t} minutes"
        if res.empty:
            dispatcher.utter_message(text=f"📊 There are 0 {cuisine} recipes{cond} in my database.")
        else:
            res = res.sort_values(["total_minutes", "name"])
            top = res.head(MAX_LIST)
            send_rows(
                dispatcher,
                f"📊 The number of {cuisine} recipes{cond} is {len(res)}."
                + (f" Here are the {len(top)} quickest:" if len(res) > len(top) else ""),
                top,
            )
        return [SlotSet(s, None) for s in FORM_SLOTS]
