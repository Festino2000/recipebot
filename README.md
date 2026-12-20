# RecipeBot – chatbot Rasa per ricette (dataset Forkue)

Stessa struttura del MovieBot della tesina: `actions/actions.py`, `data/{nlu,rules,stories}.yml`,
`domain.yml`, `config.yml`, `credentials.yml`, `endpoints.yml`, cartella `Dataset/`.

## Setup (nell'ambiente conda già creato secondo la guida)
    conda activate rasa
    pip install pandas==2.0.3      # unica dipendenza extra (le action leggono il CSV)

## Configurazione Telegram
In `credentials.yml` inserisci `access_token`, `verify` (username del bot) e `webhook_url`
(dominio ngrok + `/webhooks/telegram/webhook`), come nella guida.

## Avvio
    rasa train
    rasa run actions                         # terminale 1 (porta 5055)
    ngrok http 5005                          # terminale 2 (poi aggiorna webhook_url)
    rasa run --enable-api --cors "*" --debug # terminale 3
Per test senza Telegram: `rasa shell` (con le actions attive).

## Mapping rispetto alla tesina
| MovieBot | RecipeBot |
|---|---|
| ask_top_movies (rating) | ask_top_recipes (più proteine) |
| ask_director | ask_cuisine (cucina di una ricetta) |
| ask_movies_by_director | ask_recipes_by_cuisine |
| ask_movies_by_actor | ask_recipes_by_ingredient |
| ask_genre | ask_diet (diete/portata) |
| ask_movie_info | ask_recipe_info (con ingredienti e link) |
| form anno/genere/rating | recipe_recommendation_form (portata/dieta/tempo max) |
| form voti/incasso | nutrition_form (calorie max/proteine min) |
| form regista/rating | recipe_count_form (cucina/tempo max opzionale) |

Anche qui: fuzzy matching (difflib), validazioni custom, action `resume`, reset slot, rules per i form,
7 stories, intent start/end/capabilities/out_of_scope/fallback.

## Note
- `Dataset/generate_nlu.py` rigenera `data/nlu.yml` con titoli reali del dataset (`python Dataset/generate_nlu.py`).
- Immagini: `SEND_IMAGES = False` in `actions.py`. Le foto sono .webp e Telegram può rifiutarle via URL; metti `True` per provare.
