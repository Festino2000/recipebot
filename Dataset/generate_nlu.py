"""Rigenera data/nlu.yml usando titoli/cucine reali del dataset.  Uso: python Dataset/generate_nlu.py"""
import os, random, re
import pandas as pd
import sys
from pathlib import Path

# Add the project root to the Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import the shared ingredient vocabulary
from ingredient_vocab import INGREDIENTS as ingredients

random.seed(7)
here = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(here, "forkue-recipe-cards.csv"), dtype=str, keep_default_na=False)

names = [n for n in df["name"].unique() if re.fullmatch(r"[A-Za-z0-9 '&\-]{4,40}", n)]
names = random.sample(names, 80)
cuisines = [c for c in df["cuisine"].value_counts().index if c]
top_cuisines = cuisines[:30]
courses = sorted(c for c in df["course"].unique() if c)
diets = sorted({d.strip() for s in df["diet"] for d in s.split("|") if d.strip()})

# ingredients = [
#     # Meat and fish
#     "chicken", "salmon", "shrimp", "prawns", "beef",
#     "ground beef", "pork", "ground pork", "lamb",
#     "turkey", "cod", "tuna",

#     # Eggs, legumes and proteins
#     "egg", "eggs", "tofu", "chickpeas", "lentils",
#     "beans", "black beans", "kidney beans", "green beans",
#     "peas",

#     # Grains and carbohydrates
#     "rice", "potato", "potatoes", "sweet potato",
#     "pasta", "linguine", "bread", "breadcrumbs",
#     "panko", "tortillas", "flour", "cornmeal",
#     "quinoa", "couscous", "barley",

#     # Vegetables
#     "tomato", "tomatoes", "onion", "onions",
#     "red onion", "shallots", "garlic", "scallions",
#     "leeks", "carrots", "celery", "cabbage",
#     "spinach", "kale", "lettuce", "mushrooms",
#     "broccoli", "cauliflower", "zucchini",
#     "eggplant", "pumpkin", "butternut squash",
#     "cucumber", "bell pepper", "bell peppers",
#     "peppers", "jalapeno", "chili", "avocado", "corn",

#     # Fruits
#     "lemon", "lime", "orange", "orange juice",
#     "apple", "apples", "banana", "bananas",
#     "pineapple", "strawberries", "blueberries",
#     "raspberries",

#     # Dairy products
#     "milk", "buttermilk", "cream", "sour cream",
#     "cream cheese", "yogurt", "butter", "cheese",
#     "cheddar", "parmesan", "mozzarella", "feta",
#     "ricotta",

#     # Oils and sauces
#     "olive oil", "vegetable oil", "coconut milk",
#     "soy sauce", "vinegar", "apple cider vinegar",
#     "mayonnaise", "mustard", "honey", "ketchup",
#     "marinara sauce", "chicken broth",
#     "vegetable broth", "beef broth",

#     # Herbs, spices and seasonings
#     "salt", "black pepper", "pepper", "cinnamon",
#     "ginger", "cumin", "coriander", "paprika",
#     "turmeric", "oregano", "thyme", "rosemary",
#     "sage", "basil", "parsley", "cilantro",
#     "dill", "mint", "bay leaves", "vanilla",
#     "chocolate", "cocoa powder",

#     # Nuts and dried fruit
#     "almonds", "walnuts", "pecans", "peanuts",
#     "cashews", "pistachios", "raisins", "dates"
# ]

def pick(k):
    return random.sample(names, k)

def style(s):  # alterna maiuscole/minuscole come farebbe un utente
    return s.lower() if random.random() < 0.35 else s

def fill(templates, values, per=4, ent=None):
    out = []
    for t in templates:
        for v in random.sample(values, min(per, len(values))):
            out.append(t.format(style(v)))
    return out

blocks = {}

blocks["start_chat"] = ["Hi!", "hi", "hello", "hey", "Hello!", "Good morning!", "Good evening!", "Hey there!",
    "Hello, is everything okay?", "Hi, are you there?", "Hi, I need some help.", "Hello, can we talk?", "Hi, I have a question.",
    "Hey, can you assist me?", "Shall we start?", "Hi bot", "Hello chef"]
blocks["end_chat"] = ["Okay, thanks for your help.", "That's all for now, thanks.", "I don't have any more questions, thank you.",
    "That's it for now, thank you so much.", "Alright, we'll catch up later.", "Thanks for your time.", "I'll leave now, have a great day!",
    "That's all for now, bye!", "Great, we can end it here.", "Goodbye!", "Bye, see you next time!", "Have a great day!",
    "See you next time!", "Talk to you soon.", "Bye, thanks for everything!", "Thanks, bye!", "Okay, see you around.",
    "Thanks, see you next time!", "See you soon!", "Okay, thank u"]
blocks["ask_capabilities"] = ["What can you do?", "What are your capabilities?", "What features does RecipeBot offer?",
    "What features does this recipe assistant provide?", "What recipe-related tasks can you help me with?", "What can I ask you about recipes?",
    "Which recipe assistant functions are available?", "Tell me about your recipe search features",
    "Can you show me the features for finding recipes?", "Give me an overview of the recipe functions",
    "Do you provide nutritional information about recipes?", "Can you help me find recipes using ingredients?",
    "What functionalities are available for recipe recommendations?", "Explain which recipe-related features are available",
    "Who are you?", "What are you?", "help", "help me", "How does this work?", "How can you help me?", "What can I ask you?"]
blocks["out_of_scope"] = ["What is the meaning of life?", "Can you tell me today's news?", "What is the capital of France?",
    "Can you help me with my math homework?", "What's the time now?", "How tall is Mount Everest?", "What's the stock price of Tesla?",
    "Can you translate this sentence for me?", "How do I fix my car?", "What are some good hotels near me?", "Who is the president of the United States?",
    "Can you control my smart home devices?", "How many planets are in the solar system?", "What's the fastest animal in the world?",
    "Can you sing me a song?", "How do I get to the nearest train station?", "Who invented the telephone?", "Can you solve this puzzle for me?",
    "What's my horoscope today?", "How do I set up my printer?", "What's the exchange rate for USD to EUR?", "How do I start a garden?",
    "What's the weather like tomorrow?", "Tell me a joke about football", "Who won the football match yesterday?", "Can you book me a flight?",
    "Recommend me a good movie", "What's the best smartphone to buy?", "How do I learn to play guitar?", "Write me a poem about the sea",
    "Can you explain black holes?", "Can you explain how an automobile engine works?", "Can you explain the causes of World War I?",
    "Could you explain the theory of relativity?", "What's the weather today?", "Tell me a joke", "How old are you?"]
blocks["stop"] = ["stop", "cancel", "I want to stop", "never mind", "exit", "abort", "let's stop here", "forget it", "cancel this",
    "I don't want to continue", "stop the form", "quit", "stop it", "please stop", "cancel the search", "I changed my mind", "start over"]

blocks["affirm"] = ["yes", "yeah", "yep", "sure", "ok", "okay", "of course", "yes please", "sounds good", "great", "perfect", "right",
    "absolutely", "alright", "yes, I would"]
blocks["deny"] = ["no", "nope", "nah", "no thanks", "not really", "no, thank you", "I don't think so", "not now", "none of them",
    "I don't like them", "any", "skip", "no preference", "doesn't matter", "I don't care", "none", "whatever", "nothing"]
blocks["ask_mood"] = ["How are you?", "how are you", "Hey, how are you?", "Hi, how's it going?", "How are you doing?", "How do you feel today?",
    "What's up?", "Are you ok?", "How is your day?", "are you doing well?"]
blocks["ask_reason"] = ["why?", "why", "Why do you ask?", "Why are you asking me this?", "Why do you need to know that?", "What do you need it for?",
    "Why do you want to know?", "What's the reason for this question?", "Why is that important?", "why should I tell you?"]

blocks["ask_top_recipes"] = ["What are the best recipes?", "Show me the top recipes", "Which recipes have the most protein?",
    "List the top 10 high-protein recipes.", "What are the most protein-rich dishes?", "Give me your top recipes",
    "What are the top 10 recipes in your database?", "Which dishes are best for protein?", "Recommend some top recipes",
    "Show me the best recipes you have", "What are the top high protein meals?", "Can you list the best recipes ever?",
    "What are the best recipes of all time?", "Show me some must-try recipes", "Which recipes are the most nutritious?",
    "Give me a list of the highest protein dishes"]

blocks["ask_cuisine"] = fill(["Which cuisine is [{}](recipe)?", "What cuisine does [{}](recipe) belong to?", "Where is [{}](recipe) from?",
    "What is the origin of [{}](recipe)?", "Tell me the cuisine of [{}](recipe).", "What type of cuisine is [{}](recipe)?",
    "Which country does [{}](recipe) come from?", "Can you tell me where [{}](recipe) originates?",
    "I'd like to know the cuisine of [{}](recipe).", "[{}](recipe): which cuisine is it?"], names) + [
    "What cuisine is it?", "Where is it from?", "Which country does it come from?", "What cuisine is the first one?",
    "Where does this dish come from?", "Where is the second one from?", "what is its origin?"]
blocks["ask_diet"] = fill(["Which diets is [{}](recipe) suitable for?", "Is [{}](recipe) vegetarian?", "What dietary labels does [{}](recipe) have?",
    "Can you tell me if [{}](recipe) is gluten-free?", "Is [{}](recipe) suitable for vegans?", "What diet does [{}](recipe) fit?",
    "Tell me the diet tags of [{}](recipe).", "Is [{}](recipe) dairy-free?", "Which course and diet is [{}](recipe)?",
    "Does [{}](recipe) fit a keto diet?"], names) + [
    "Is it vegan?", "is it vegetarian?", "Is it gluten free?", "is it dairy-free?", "Is it nut free?", "Is this recipe keto?",
    "Is the first one vegan?", "is the second one gluten free?", "Is that suitable for vegetarians?", "Can vegans eat it?",
    "Does it contain gluten?", "Does it contain nuts?", "What diets is it suitable for?", "is it low carb?", "is this dish paleo?"]
blocks["ask_recipe_info"] = fill(["Can you tell me all the information about [{}](recipe)?", "Show me the full recipe of [{}](recipe).",
    "Tell me everything about [{}](recipe).", "What are the ingredients of [{}](recipe)?", "How do I make [{}](recipe)?",
    "I want to know all the details about [{}](recipe).", "Give me the details of [{}](recipe).", "How many calories does [{}](recipe) have?",
    "What do I need to cook [{}](recipe)?", "Please give me all the information on [{}](recipe).",
    "Tell me about [{}](recipe)", "[{}](recipe) recipe"], names) + [
    "Tell me more about the first one", "the first one", "the second one", "Give me the third one", "I like the last one",
    "tell me more about number 2", "show me the fourth", "Tell me more about it", "tell me more", "What are the ingredients?",
    "How do I make it?", "How many calories does it have?", "How much protein does it have?", "How long does it take?",
    "Give me the link", "Show me the full recipe", "what do I need for it?", "I want to cook the second one", "more details please"]
blocks["ask_recipes_by_cuisine"] = fill(["What [{}](cuisine) recipes do you have?", "Show me [{}](cuisine) recipes.",
    "Which dishes belong to [{}](cuisine) cuisine?", "List the recipes from [{}](cuisine) cuisine.", "I want to cook something [{}](cuisine).",
    "What are the recipes of [{}](cuisine) food?", "Do you have any [{}](cuisine) dishes?", "Tell me the [{}](cuisine) recipes.",
    "Which recipes are [{}](cuisine)?", "[{}](cuisine) recipes, please.",
    "What about [{}](cuisine)?", "Find [{}](cuisine) recipes", "[{}](cuisine) food", "and [{}](cuisine)?",
    "A quick [{}](cuisine) dinner"], top_cuisines, per=5) + ["Do you have recipes from [Italy](cuisine)?", "Dishes from [Japan](cuisine)"]
ingredient_templates = [
    "Which recipes contain [{}](ingredient)?",
    "Show me dishes with [{}](ingredient).",
    "I have [{}](ingredient) at home, what can I cook?",
    "What can I make with [{}](ingredient)?",
    "Can you list the recipes with [{}](ingredient)?",
    "Recipes using [{}](ingredient), please.",
    "In which recipes do I find [{}](ingredient)?",
    "What dishes include [{}](ingredient)?",
    "I'd like to cook something with [{}](ingredient).",
    "Find me recipes featuring [{}](ingredient)."
]

blocks["ask_recipes"] = [
    "Show me some recipes",
    "Give me a few recipe ideas",
    "Tell me some recipes",
    "What can I cook today?",
    "I want to discover new recipes",
    "Suggest some dishes",
    "Show me more recipes",
    "show me other recipes",
    "Give me something else",
    "more recipes please",
    "surprise me",
    "I'm hungry",
    "Do you have any recipes to show me?",
    "I'm looking for something to eat",
    "Can you show me some random recipes?"
]

blocks["ask_recipes_by_ingredient"] = [
    template.format(style(ingredient))
    for ingredient in ingredients
    # 2 frasi per ingrediente: con tutte e 10 questo intent aveva 1360 esempi e "schiacciava" gli altri
    for template in random.sample(ingredient_templates, 2)
]

blocks["ask_recipes_by_ingredient"].extend([
    "Which recipes contain [chicken](ingredient) and [mushrooms](ingredient)?",
    "Find recipes with [salmon](ingredient) and [spinach](ingredient).",
    "What can I cook with [tomatoes](ingredient), [garlic](ingredient) and [onions](ingredient)?",
    "Show me dishes with [rice](ingredient) and [broccoli](ingredient).",
    "Which recipes use [potatoes](ingredient) and [cheese](ingredient)?",
    "I have [beef](ingredient) and [bell peppers](ingredient), what can I make?",
    "Can you find recipes using [chicken](ingredient), [carrots](ingredient) and [potatoes](ingredient)?",
    "Do you have any dishes with [shrimp](ingredient) and [garlic](ingredient)?",
    "[chicken](ingredient) and [rice](ingredient)", "[beef](ingredient) or [pork](ingredient)", "and with [salmon](ingredient)?",
    "what about [tofu](ingredient)?", "Something with [duck](ingredient)", "I have [eggs](ingredient) and [flour](ingredient)",
    "Recipes without [nuts](ingredient)", "recipes without [garlic](ingredient)", "[chicken](ingredient) without [cream](ingredient)",
    "Something with [pasta](ingredient) but no [cheese](ingredient)", "I don't like [mushrooms](ingredient)",
    "I'm allergic to [peanuts](ingredient)", "[chicken](ingredient) recipes", "[potato](ingredient) recipes",
    "a [chicken](ingredient) recipe under 30 minutes", "quick recipes with [shrimp](ingredient)",
    "What can I cook with [lobster](ingredient)?", "recipes with [mango](ingredient)", "dishes with [venison](ingredient)"
])
# ---- form 1: consigli ---------------------------------------------------------
blocks["provide_recipe_recommendation"] = ["Can you recommend me a recipe?", "What should I cook tonight?", "Suggest something to cook",
    "I need a recipe suggestion, please.", "Any good recipes you could recommend?", "What can I make for dinner?", "Help me choose what to eat",
    "I'm looking for a recipe, do you have any suggestions?", "Could you suggest a dish?", "Give me a recipe recommendation",
    "What recipe would you suggest?", "Can you recommend me something to eat?",
    "Recommend a [dinner](form_course) under [30](form_minutes) minutes", "Suggest a [lunch](form_course) in [20](form_minutes) minutes",
    "Can you recommend a [vegan](form_diet) [dessert](form_course)?", "Suggest a quick [vegetarian](form_diet) [lunch](form_course)",
    "Recommend me a [breakfast](form_course)", "Suggest me a [gluten-free](form_diet) recipe", "I want a [snack](form_course) suggestion",
    "Recommend something [keto](form_diet) for [dinner](form_course)", "What do you suggest for [lunch](form_course)?"]
blocks["provide_course"] = [f"[{c.lower()}](form_course)" for c in courses] + \
    [f"I'd like a [{c.lower()}](form_course) recipe" for c in courses] + [f"Something for [{c}](form_course)" for c in courses] + \
    [f"[{c}](form_course) please" for c in courses[:5]] + [f"[{c.lower()}](form_course) recipes" for c in courses] + \
    ["a quick [dinner](form_course)", "low calorie [dinner](form_course)", "any course", "any course is fine", "something sweet", "main course", "appetizer"]
blocks["provide_diet"] = [f"[{d}](form_diet)" for d in diets] + [f"I follow a [{d}](form_diet) diet" for d in diets] + \
    [f"Something [{d}](form_diet) please" for d in diets] + \
    [f"[{a}](form_diet) and [{b}](form_diet)" for a, b in [("vegan", "gluten-free"), ("keto", "dairy-free"), ("high-protein", "low-carb"),
        ("vegetarian", "nut-free"), ("paleo", "egg-free"), ("gluten-free", "nut-free")]] + \
    [f"[{d}](form_diet) recipes" for d in diets] + [f"I'm [{d}](form_diet)" for d in ("vegan", "vegetarian", "pescatarian")] + \
    ["[gluten free](form_diet) and [nut free](form_diet)", "[dairy free](form_diet)", "show me [vegan](form_diet) dishes",
     "[gluten free](form_diet) recipes", "[low carb](form_diet)", "no diet", "any diet"] + \
    ["[vegan](form_diet) [keto](form_diet)", "[vegetarian](form_diet) [high-protein](form_diet)"]
mins = [10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 90, 120]
blocks["provide_minutes"] = [f"[{m}](form_minutes)" for m in mins] + [f"[{m}](form_minutes) minutes" for m in mins] + \
    [f"Up to [{m}](form_minutes) minutes" for m in mins[:8]] + [f"No more than [{m}](form_minutes) min" for m in mins[3:9]] + \
    [f"I have [{m}](form_minutes) minutes" for m in mins[:7]] + [f"Max [{m}](form_minutes) minutes" for m in mins[2:8]] + \
    ["Less than [40](form_minutes) minutes", "Under [25](form_minutes) minutes", "Yes, up to [30](form_minutes) minutes",
    "something under [20](form_minutes) minutes", "recipes in [15](form_minutes) minutes", "half an hour", "an hour", "one hour",
    "1 hour", "2 hours", "an hour and a half", "about half an hour", "at most an hour", "no time limit", "any time", "something quick"]

# ---- form 2: calorie / proteine ----------------------------------------------
blocks["provide_nutrition_recommendation"] = ["Can you recommend recipes based on calories and protein?", "Show me high-protein low-calorie recipes",
    "I want healthy recipes with few calories", "Find me recipes by calories and protein", "Which recipes have the best macros?",
    "Recommend recipes for my fitness diet", "Suggest meals under a calorie limit", "I'm counting calories, what can I cook?",
    "Can you suggest high protein meals with limited calories?", "Show me recipes with lots of protein and few calories",
    "What are the top recipes by nutrition?", "Which recipes have the most protein for the fewest calories?",
    "I want recipes with [500](form_calories) calories", "Find recipes with up to [600](form_calories) calories",
    "Recommend recipes under [450](form_calories) calories", "Show me recipes with a maximum of [500](form_calories) calories",
    "I want high-protein recipes with less than [400](form_calories) calories", "healthy recipes", "low calorie recipes", "something light and healthy"]
cals = [200, 250, 300, 350, 400, 450, 500, 550, 600, 700, 800, 1000]
blocks["provide_calories"] = [f"[{c}](form_calories)" for c in cals] + [f"Under [{c}](form_calories) calories" for c in cals] + \
    [f"Max [{c}](form_calories) kcal" for c in cals[:8]] + [f"Up to [{c}](form_calories) calories" for c in cals[2:9]] + \
    [f"No more than [{c}](form_calories)" for c in cals[3:8]] + [f"Less than [{c}](form_calories) kcal" for c in cals[:6]]
prots = [10, 15, 20, 25, 30, 35, 40, 50, 60]
blocks["provide_protein"] = [f"[{p}](form_protein)" for p in prots] + [f"At least [{p}](form_protein) grams of protein" for p in prots] + \
    [f"[{p}](form_protein) g" for p in prots] + [f"Over [{p}](form_protein) grams" for p in prots[:6]] + \
    [f"Minimum [{p}](form_protein) g of protein" for p in prots[2:7]]

# ---- form 3: conteggio per cucina --------------------------------------------
blocks["ask_recipe_count"] = ["I would like to count the recipes of a cuisine", "How many recipes does a cuisine have?",
    "Can you count the recipes of a cuisine?", "Tell me the number of recipes by cuisine", "Count the recipes of a cuisine",
    "I want to know how many recipes a cuisine has", "Could you tell me how many recipes there are for a cuisine?",
    "What's the total number of recipes by cuisine?", "How many dishes are there for a cuisine?", "Can you provide the recipe count for a cuisine?",
    "Please count the recipes of a given cuisine", "How many recipes are in your database for a specific cuisine?"] + \
    fill(["How many [{}](form_cuisine) recipes do you have?", "How many [{}](form_cuisine) dishes are there?",
          "Count the [{}](form_cuisine) recipes", "What's the number of [{}](form_cuisine) recipes?"], top_cuisines)
blocks["provide_cuisine"] = [f"[{c}](form_cuisine)" for c in top_cuisines] + [f"I'd like [{c}](form_cuisine) food" for c in top_cuisines[:15]] + \
    [f"Let's go with [{c.lower()}](form_cuisine)" for c in top_cuisines[:10]] + [f"[{c.lower()}](form_cuisine)" for c in top_cuisines[:15]]

lines = ['version: "3.1"', "", "nlu:"]
for intent, exs in blocks.items():
    seen, uniq = set(), []
    for e in exs:
        if e not in seen:
            seen.add(e); uniq.append(e)
    lines.append(f"- intent: {intent}")
    lines.append("  examples: |")
    lines += [f"    - {e}" for e in uniq]
    lines.append("")

def lookup(name, values):
    lines.append(f"- lookup: {name}")
    lines.append("  examples: |")
    lines.extend(f"    - {v}" for v in values)
    lines.append("")

lookup("cuisine", cuisines)
lookup("form_cuisine", cuisines)
lookup("form_course", courses)
lookup("form_diet", diets)
lookup("ingredient", ingredients)

out = os.path.join(here, "..", "data", "nlu.yml")
with open(out, "w", encoding="utf-8", newline="\r\n") as f:
    f.write("\n".join(lines))
print("nlu.yml scritto:", sum(len(v) for v in blocks.values()), "esempi")
