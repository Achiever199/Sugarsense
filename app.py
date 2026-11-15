import json
import os
from pathlib import Path

import joblib
import pandas as pd
import shap
import streamlit as st

import ui
from sugarman import GREETING, STARTERS, stream_reply

st.set_page_config(page_title="Sugarsense | Diabetes Risk Check", page_icon="🦸", layout="wide")
st.markdown(ui.css(), unsafe_allow_html=True)

BASE_RATE = 0.164  # share of diabetes / prediabetes in the training survey sample
YES_NO = {"No": 0, "Yes": 1}
ROOT = Path(__file__).parent


@st.cache_resource
def load():
    return joblib.load(ROOT / "models" / "diabetes_model.joblib")


def api_key():
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        return None


def show_hero(mood, prob):
    page = ui.hero_html(mood, ui.hero_messages(mood, prob))
    if hasattr(st, "iframe"):
        st.iframe(page, height=520)
    else:  # older Streamlit
        import streamlit.components.v1 as components
        components.html(page, height=520)


art = load()
pipe, threshold, features = art["pipeline"], art["threshold"], art["features"]
ss = st.session_state
ss.setdefault("result", None)
ss.setdefault("chat", [{"role": "assistant", "content": GREETING}])
ss.setdefault("entered", False)

if not ss.entered:   # 3D loading screen -> welcome page -> Enter
    with st.container(key="gate"):
        st.markdown(ui.gate_html(), unsafe_allow_html=True)
        if st.button("Enter Sugarsense  \u2192", key="enter"):
            ss.entered = True
            st.rerun()
    st.stop()

hero = st.container()
tab_check, tab_chat, tab_about = st.tabs(["🛡️ Check my risk", "💬 Ask Sugarman", "ℹ️ About"])

# ----------------------------------------------------------------------------- check my risk
with tab_check:
    with st.form("inputs"):
        st.markdown("**About you**")
        c1, c2, c3 = st.columns(3)
        age_label = c1.selectbox("Age group", ui.AGE_GROUPS, index=5)
        sex = c2.selectbox("Sex", ["Female", "Male"])
        gen = c3.selectbox("General health", ui.GEN_HEALTH, index=2)
        c1, c2 = st.columns(2)
        height = c1.number_input("Height (cm)", 120, 230, 168)
        weight = c2.number_input("Weight (kg)", 30, 250, 72)

        st.markdown("**Health history**")
        c1, c2, c3 = st.columns(3)
        high_bp = c1.selectbox("High blood pressure", YES_NO)
        high_chol = c2.selectbox("High cholesterol", YES_NO)
        arthritis = c3.selectbox("Arthritis", YES_NO)
        heart = c1.selectbox("Heart disease / heart attack", YES_NO)
        stroke = c2.selectbox("Stroke", YES_NO)
        walking = c3.selectbox("Difficulty walking or climbing stairs", YES_NO)

        st.markdown("**Lifestyle**")
        c1, c2, c3 = st.columns(3)
        active = c1.selectbox("Physical activity in past 30 days", YES_NO, index=1)
        smoked = c2.selectbox("Smoked 100+ cigarettes in lifetime", YES_NO)
        drinker = c3.selectbox("Heavy drinking", YES_NO,
                               help="Adult men: more than 14 drinks/week. Adult women: more than 7 drinks/week.")
        c1, c2 = st.columns(2)
        phys_days = c1.slider("Days physical health was not good (past 30)", 0, 30, 0)
        ment_days = c2.slider("Days mental health was not good (past 30)", 0, 30, 0)
        go = st.form_submit_button("Ask Sugarman to check me", use_container_width=True)

    if go:
        bmi = weight / (height / 100) ** 2
        row = {
            "age_group": ui.AGE_GROUPS.index(age_label) + 1, "female": int(sex == "Female"), "bmi": bmi,
            "high_bp": YES_NO[high_bp], "high_chol": YES_NO[high_chol], "smoked_100": YES_NO[smoked],
            "stroke": YES_NO[stroke], "heart_disease": YES_NO[heart], "phys_activity": YES_NO[active],
            "heavy_drinker": YES_NO[drinker], "gen_health": ui.GEN_HEALTH.index(gen) + 1,
            "phys_unwell_days": phys_days, "ment_unwell_days": ment_days,
            "diff_walking": YES_NO[walking], "arthritis": YES_NO[arthritis],
        }
        df = pd.DataFrame([row])[features]
        prob = float(pipe.predict_proba(df)[0, 1])
        f = lambda d: pipe.predict_proba(pd.DataFrame(d, columns=features))[:, 1]
        explainer = shap.Explainer(f, shap.maskers.Independent(art["background"]), algorithm="permutation")
        sv = explainer(df, max_evals=2 * len(features) + 1)
        flagged = prob >= threshold
        ss.result = {"prob": prob, "flagged": flagged, "bmi": bmi, "base_rate": BASE_RATE,
                     "threshold": threshold, "factors": ui.build_factors(sv.values[0], features, row),
                     "missions": ui.build_missions(row, flagged)}

    r = ss.result
    if r:
        st.markdown(
            '<div class="panel"><div class="result-grid"><div>'
            + ui.gauge_html(r["prob"], r["threshold"]) + "</div>"
            + ui.verdict_html(r["prob"], r["flagged"], r["base_rate"], r["bmi"], r["threshold"])
            + "</div></div>", unsafe_allow_html=True)
        st.markdown(ui.factors_html(r["factors"]), unsafe_allow_html=True)
        st.markdown(ui.missions_html(r["missions"]), unsafe_allow_html=True)
        st.caption("Want any of this explained? Open the Ask Sugarman tab and chat about your result.")

# ----------------------------------------------------------------------------- chat
with tab_chat:
    key = api_key()
    st.markdown('<div class="chat-head"><div class="badge">🦸</div><div><h3>Ask Sugarman</h3><p>'
                + ("Powered by Claude. Educational support, not medical advice."
                   if key else "Offline mode: answers come from Sugarman's built-in diabetes guide. Not medical advice.")
                + "</p></div></div>", unsafe_allow_html=True)

    for m in ss.chat:
        with st.chat_message(m["role"], avatar="🦸" if m["role"] == "assistant" else None):
            st.markdown(m["content"])

    pending = None
    if len(ss.chat) <= 1:
        cols = st.columns(len(STARTERS))
        for i, (col, q) in enumerate(zip(cols, STARTERS)):
            if col.button(q, key=f"starter_{i}", use_container_width=True):
                pending = q
    elif st.button("Start a new chat", key="clear_chat"):
        ss.chat = [{"role": "assistant", "content": GREETING}]
        st.rerun()

    question = st.chat_input("Ask about diabetes, food, sleep, or your result") or pending
    if question:
        ss.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        ctx = None
        if ss.result:
            ctx = {k: ss.result[k] for k in ("prob", "flagged", "base_rate", "bmi", "factors")}
        with st.chat_message("assistant", avatar="🦸"):
            reply = st.write_stream(stream_reply(ss.chat, ctx, api_key=key))
        ss.chat.append({"role": "assistant", "content": reply})

# ----------------------------------------------------------------------------- about
with tab_about:
    metrics = {}
    mp = ROOT / "reports" / "metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text()).get("test", {})
    chips = ""
    if metrics:
        sc = metrics["at_screening_threshold"]
        chips = ('<div class="chips"><span>ROC-AUC {:.2f}</span><span>Catches {:.0%} of cases</span>'
                 '<span>Clears {:.0%} of others</span><span>Top 10% of scores: {:.1f}x lift</span></div>').format(
            metrics["roc_auc"], sc["recall_sensitivity"], sc["specificity"],
            metrics["lift"]["top_10pct"]["lift_vs_base_rate"])
    st.markdown(
        '<div class="panel"><h4>How Sugarman works</h4>'
        "<p>A gradient-boosted model was trained on about 429,000 adults from the CDC's 2023 Behavioral Risk Factor "
        "Surveillance System. It sees 15 answers a person can give without a lab test and estimates the chance that "
        "someone with that profile reports diabetes or prediabetes.</p>" + chips +
        "<p>Every score is explained with SHAP, which shows how much each answer pushed the estimate up or down. "
        "The screening line is set to catch most cases, so some people above it will test normal. That is the trade-off "
        "that makes it useful for screening.</p>"
        "<p><strong>Limits:</strong> the data is self-reported US survey data, so Sugarman estimates likelihood, not future "
        "onset, and is not a diagnosis. Only a blood test (HbA1c or fasting glucose) confirms diabetes.</p></div>",
        unsafe_allow_html=True)

# ----------------------------------------------------------------------------- hero (rendered last so it knows the result)
with hero:
    left, right = st.columns([1, 1.05], vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="hero-copy"><div class="scribble">pull up a chair, friend</div><h1>Let\'s check in on your <span class="hl">sugar health</span></h1>'
            "<p>Welcome to Sugarsense. Answer 15 easy questions and Sugarman, your sugar-cube sidekick, will tell you "
            "where you stand, what is driving it, and what small thing to do next. Plain words, no pressure.</p>"
            '<div class="facts"><span>No lab test needed</span><span>About a minute</span>'
            "<span>Every score explained</span></div></div>", unsafe_allow_html=True)
    with right:
        r = ss.result
        show_hero("idle" if not r else ("alert" if r["flagged"] else "safe"), r["prob"] if r else None)

st.markdown('<p class="disclaimer">Sugarman is a screening aid built on survey data. It is not a medical device or a '
            "diagnosis. Talk to a healthcare professional about your health.</p>", unsafe_allow_html=True)
