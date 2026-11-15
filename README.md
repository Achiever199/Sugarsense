# Sugarman: Early Diabetes Risk Screener

Machine-learning screening tool that estimates an adult's risk of diabetes or prediabetes from 15 questions a person can answer without a lab test, explains every prediction with SHAP, and comes with Sugarman: a 3D mascot who reacts to the result and a chat assistant for questions about diabetes and healthy living. Early detection reduces complications and healthcare cost; this project targets low-cost, population-scale screening.

## Interface

- **3D Sugarman hero**: a cel-shaded sugar-cube superhero rendered with three.js (bundled in `assets/`, no CDN required). He waves on arrival, follows the pointer, and reacts to the result: celebrating with the sugar bugs fleeing for a low-risk score, or guarding behind a shield with the bugs closing in for a score above the screening line. Falls back to a static mascot when WebGL is unavailable and honours reduced-motion settings.
- **Risk check**: gauge with the screening line, a plain-language verdict, the factors that moved the score (SHAP), and personalised next-step missions.
- **Ask Sugarman**: streaming chat about diabetes, prediabetes, food, movement, sleep and stress. It can explain the user's own result. Red-flag symptoms (for example fainting, fruity breath, very low or very high glucose readings) always return a fixed emergency message before anything else.

### Chat backend

| Mode | When | Behaviour |
|---|---|---|
| Claude | `ANTHROPIC_API_KEY` is set | Streams replies from Claude with a safety-focused system prompt and the user's latest result as context |
| Offline | no key, or the API fails before any text arrives | Answers from a built-in diabetes knowledge base |

Set the key as an environment variable or in `.streamlit/secrets.toml` (do not commit it):

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
```

The model defaults to `claude-haiku-5-5` and can be changed with the `SUGARMAN_MODEL` environment variable.

## Data

CDC Behavioral Risk Factor Surveillance System (BRFSS) 2023: 433,323 respondents, 350 variables.

- Target: diagnosed diabetes or prediabetes (`diabete4` codes 1 and 4) versus no diabetes (code 3). Pregnancy-only, "don't know" and refused responses are excluded, leaving 429,086 respondents (16.4% positive).
- Features (15): age group, sex, BMI, high blood pressure, high cholesterol, smoking history, stroke, heart disease, physical activity, heavy drinking, general health, physically and mentally unwell days, difficulty walking, arthritis.
- Leakage control: every diabetes-derived variable (diagnosis age, insulin use, A1C and foot or eye exams, diabetes education, diabetes type) is excluded, as are survey identifiers and weights.
- Split: stratified 80/20 (343,268 train / 85,818 test). The test set was used once, after all model and threshold selection.

## Results

| Model | Tuning CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| XGBoost (selected) | 0.814 | 0.812 |
| HistGradientBoosting | 0.813 | 0.812 |
| Logistic Regression | 0.808 | 0.805 |

Held-out test performance of the selected model:

| Metric | Value |
|---|---|
| ROC-AUC | 0.812 (95% bootstrap CI 0.809 - 0.816) |
| PR-AUC | 0.451 (no-skill baseline 0.164) |
| Brier score | 0.111 |
| Screening threshold 0.13: sensitivity / specificity / precision | 84.2% / 62.5% / 30.6% |
| Default threshold 0.50: sensitivity / specificity | 18.5% / 97.5% |
| Highest-risk 10% of scores | 52.0% positive (3.2x base rate), captures 31.7% of all cases |
| Highest-risk 20% of scores | 43.1% positive (2.6x base rate), captures 52.5% of all cases |

The screening threshold was chosen on out-of-fold training predictions by maximizing F2, which weights recall above precision because a missed case is costlier than a false alarm in screening. Accuracy is not used as a headline metric: always predicting "no diabetes" already scores 83.6% on this data.

## Method

- Median imputation with missing-value indicators for logistic regression; native missing-value handling for the tree models.
- Three model families tuned with randomized search (3-fold stratified CV, ROC-AUC) on a 50,000-row stratified subsample, then refit on the full training set.
- Probability calibration check, bootstrap confidence interval, and SHAP explanations (global summary and per-person).
- Top drivers by mean |SHAP|: general health, age, high blood pressure, BMI, high cholesterol.

## Project structure

```
app.py                  Streamlit app (hero, risk check, chat, about)
ui.py                   HTML/CSS fragments: gauge, factor bars, missions, 3D hero builder
sugarman.py             Chat engine: Claude streaming, offline knowledge base, emergency guard
train.py                Training and evaluation pipeline
assets/                 sugarman_scene.js, sugarman3d.html, style.css, three.min.js (three.js r128, MIT)
.streamlit/config.toml  Theme
models/ reports/        Trained model, metrics and figures
```

## Run

Place `BRFSS2023.csv` (CDC BRFSS 2023 annual data, CSV) in `data/`.

```bash
pip install -r requirements.txt
python train.py          # trains, evaluates, saves models/ and reports/ (about 2 minutes)
streamlit run app.py     # Sugarman app
```

## Limitations

Self-reported, cross-sectional survey data: the model estimates the likelihood that a person with a given profile reports diabetes or prediabetes, not future onset. Survey weights are not applied, so results describe the survey sample rather than national prevalence. It is a screening aid, not a diagnostic device, and requires external and clinical validation before any real-world use. The chat assistant provides educational information only.
