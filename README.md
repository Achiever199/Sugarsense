<div align="center">

# 🦸 Sugarsense

**Early diabetes risk screening in about a minute, with every score explained. No lab test needed.**

[![Live demo](https://img.shields.io/badge/Live_demo-Open_app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://sugarrsseennssee.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-006ACC)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-8A2BE2)
![ROC-AUC](https://img.shields.io/badge/Test_ROC--AUC-0.812-2EA44F)

![Sugarsense welcome screen](docs/welcome.png)

</div>

> The demo runs on free hosting. If you see a sleep screen, click **Yes, get this app back up!** and give it a moment.

> ⚠️ Sugarsense is an educational screening aid, not a diagnostic device.

## Highlights

- **15 everyday questions** give an estimate of diabetes or prediabetes risk.
- **Explainable:** SHAP shows which answers pushed each score up or down.
- **Built on 429,086 survey responses** from CDC BRFSS 2023.
- **Evaluated on held-out data:** ROC-AUC 0.812, 84.2% sensitivity and 62.5% specificity at the screening threshold, plus checks across years and subgroups.
- **Sugarman**, an animated 3D mascot and chat assistant with an offline fallback and emergency warnings.

**Contents:** [Screenshots](#screenshots) · [How it works](#how-it-works) · [Interface](#interface) · [Data](#data) · [Results](#results) · [Method](#method) · [Validation](#validation) · [Run](#run) · [Limitations](#limitations)

## Screenshots

**Home**

![Home screen with the Sugarman mascot](docs/home.png)

**Risk check**

![Risk check form](docs/form.png)

**Example result**

![Risk gauge and the factors behind the score](docs/result.png)

## How it works

```mermaid
flowchart LR
    A[15 answers] --> B[XGBoost model]
    B --> C[Risk estimate]
    B --> D[SHAP factors]
    C --> E[Verdict and next steps]
    D --> E
    E --> F[Ask Sugarman chat]
```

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

## Validation

### Out-of-time (BRFSS 2022 and 2023)

BRFSS asks the blood pressure and cholesterol questions only in odd-numbered years, so the 2022 file has neither. Models were retrained on the 13 features present in both years and tested across years, in both directions.

| Train | Test | ROC-AUC (95% CI) |
|---|---|---|
| 2022 | 2022 held-out | 0.803 (0.799 - 0.806) |
| 2022 | 2023 held-out (forward in time) | 0.796 (0.792 - 0.800) |
| 2023 | 2023 held-out | 0.796 (0.792 - 0.800) |
| 2023 | 2022 held-out | 0.803 (0.798 - 0.806) |

A model trained on 2022 performs on 2023 exactly as well as a model trained on 2023 itself, so there is no measurable drift between years. The deployed 15-feature model scores 0.812; blood pressure and cholesterol add about 0.016 AUC over the 13-feature version. Both years come from the same survey instrument, so this is not independent external validation.

### Subgroup audit (deployed model, 2023 held-out test set)

![Subgroup performance](reports/fairness.png)

| Dimension | ROC-AUC | Sensitivity at screening line | Calibration (mean predicted vs observed risk) |
|---|---|---|---|
| Sex | 0.81 / 0.81 | 83% / 85% | matches |
| Age band | 0.71 (75+) to 0.81 (35-44) | 17% (18-34), 54% (35-44), 78% (45-54), 88-91% (55+) | matches |
| Race / ethnicity | 0.80 to 0.85 | 63% (Asian) to 87% (Black, other) | under-predicts for Asian (9.1% vs 14.3%), Black (19.9% vs 24.2%), American Indian / Alaska Native (18.6% vs 25.7%) and Hispanic (13.8% vs 17.0%) respondents; over-predicts for White respondents (16.8% vs 15.3%) |
| Household income | 0.78 to 0.82 | 92% (< $15k) to 71% ($200k+) | matches |

Findings:

- Discrimination (AUC) is consistent across sex, race/ethnicity and income. It is lowest in the oldest age bands, where the age range within the band is narrow.
- A single screening threshold behaves very differently by age: it flags most adults over 55 (specificity 33-51%) and few adults under 35 (sensitivity 17%), because diabetes is rare in young adults and their predicted risk seldom reaches the line.
- Race and ethnicity are not model inputs. Risk is under-estimated for several groups, consistent with research showing type 2 diabetes develops at lower BMI in Asian and other populations. Group sizes are small for Asian (2,353) and American Indian / Alaska Native (1,340) respondents, so these estimates are uncertain.

## Project structure

```
app.py                  Streamlit app (hero, risk check, chat, about)
ui.py                   HTML/CSS fragments: gauge, factor bars, missions, 3D hero builder
sugarman.py             Chat engine: Claude streaming, offline knowledge base, emergency guard
train.py                Training and evaluation pipeline
validate.py             Out-of-time validation (2022/2023) and subgroup fairness audit
assets/                 sugarman_scene.js, sugarman3d.html, style.css, three.min.js (three.js r128, MIT)
.streamlit/config.toml  Theme
models/ reports/        Trained model, metrics and figures
docs/                   README screenshots
.github/                Keep-alive workflow and wake-up script
```

## Run

The trained model is included, so you can start the app without downloading any data:

```bash
git clone https://github.com/Achiever199/Sugarsense.git
cd Sugarsense
pip install -r requirements.txt
streamlit run app.py
```

To retrain, place `BRFSS2023.csv` (CDC BRFSS 2023 annual data, CSV) in `data/`.

```bash
python train.py          # trains, evaluates, saves models/ and reports/ (about 2 minutes)
python validate.py       # temporal validation and fairness audit (needs data/LLCP2022.XPT)
```

## Keeping the demo awake

A GitHub Actions workflow ([keep-alive.yml](.github/workflows/keep-alive.yml)) opens the app in a headless browser every 4 hours and wakes it if it is asleep. This is best-effort: scheduled runs can be delayed and free hosting does not guarantee uptime.

## Limitations

Self-reported, cross-sectional survey data: the model estimates the likelihood that a person with a given profile reports diabetes or prediabetes, not future onset. Survey weights are not applied, so results describe the survey sample rather than national prevalence. Risk is under-estimated for some racial and ethnic groups and one threshold suits older adults better than younger ones (see Validation). It is a screening aid, not a diagnostic device, and requires external and clinical validation before any real-world use. The chat assistant provides educational information only.
