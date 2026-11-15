"""Presentation helpers for the Sugarman app (HTML/CSS fragments and the 3D hero page)."""
import html
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

ASSETS = Path(__file__).parent / "assets"

AGE_GROUPS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
              "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
GEN_HEALTH = ["Excellent", "Very good", "Good", "Fair", "Poor"]

LABELS = {
    "age_group": "Age group", "female": "Sex", "bmi": "BMI", "high_bp": "High blood pressure",
    "high_chol": "High cholesterol", "smoked_100": "Smoking history", "stroke": "Stroke history",
    "heart_disease": "Heart disease", "phys_activity": "Physical activity", "heavy_drinker": "Heavy drinking",
    "gen_health": "General health", "phys_unwell_days": "Physically unwell days",
    "ment_unwell_days": "Mentally unwell days", "diff_walking": "Difficulty walking", "arthritis": "Arthritis",
}

SKY = {"idle": ("#cfe6ff", "#9fc9f5"), "safe": ("#c9f3e4", "#8fdcc0"), "alert": ("#ffe0c2", "#ffbf8a")}


@lru_cache(maxsize=None)
def _asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def css() -> str:
    return f"<style>{_asset('style.css')}{_asset('sense.css')}</style>"


def hero_html(mood: str, messages: List[str]) -> str:
    mood = mood if mood in SKY else "idle"
    sky, dot = SKY[mood]
    page = (_asset("sugarman3d.html")
            .replace("__SKY__", sky).replace("__DOT__", dot).replace("__MOOD__", mood)
            .replace("__MESSAGES__", json.dumps(messages).replace("</", "<\\/")))
    # inline libraries last so their contents can never be touched by the replacements above
    return page.replace("/*__THREE__*/", _asset("three.min.js")).replace("/*__SCENE__*/", _asset("sugarman_scene.js"))


def hero_messages(mood: str, prob: float = None) -> List[str]:
    if mood == "safe":
        return [f"Low risk at {prob:.0%}! The sugar bugs are running away.",
                "Keep moving, sleep well and book a routine check-up to stay ahead.",
                "Hero tip: a 10-minute walk after meals is sugar-bug repellent."]
    if mood == "alert":
        return [f"Heads up: {prob:.0%} is above the screening line.",
                "Don't panic. Catching it early is the superpower. Ask for an HbA1c or fasting glucose test.",
                "Small habits shrink these bugs. Check my missions below."]
    return ["Hi, I'm Sugarman! Tell me about yourself and I'll check your diabetes risk.",
            "Sugar bugs hate a brisk walk after dinner.",
            "Got questions? Open the Ask Sugarman tab and chat with me."]


# ----------------------------------------------------------------------------- results
def gauge_html(prob: float, threshold: float) -> str:
    color = "#19c39a" if prob < threshold else ("#ff9a3c" if prob < 0.5 else "#ff4d5e")
    deg = max(0.0, min(prob, 1.0)) * 180
    tick = threshold * 180
    return (f'<div class="gauge" role="img" aria-label="Estimated risk {prob:.0%}; screening line at {threshold:.0%}">'
            f'<div class="g-arc" style="--p:{deg:.1f}deg;--c:{color}"></div><div class="g-hole"></div>'
            f'<div class="g-tick" style="--a:{tick:.1f}deg"></div>'
            f'<div class="g-num">{prob:.0%}</div></div>'
            f'<div class="g-cap">estimated risk &middot; screening line at {threshold:.0%}</div>')


def verdict_html(prob: float, flagged: bool, base_rate: float, bmi: float, threshold: float) -> str:
    if flagged:
        title = "Above the screening line"
        text = ("Your answers look like those of many people who report diabetes or prediabetes. "
                "That is a reason to get a simple blood test (HbA1c or fasting glucose), not a diagnosis.")
    else:
        title = "Below the screening line"
        text = ("Your answers look more like people without diabetes. Keep your habits strong and stay on top of "
                "routine check-ups.")
    return (f'<div class="verdict {"v-alert" if flagged else "v-safe"}"><h3>{title}</h3><p>{text}</p>'
            f'<div class="chips"><span>Survey average {base_rate:.0%}</span><span>Your BMI {bmi:.1f}</span></div></div>')


def value_text(feat: str, v) -> str:
    yn = lambda x: "Yes" if int(x) == 1 else "No"
    if feat == "age_group":
        return AGE_GROUPS[int(v) - 1]
    if feat == "gen_health":
        return GEN_HEALTH[int(v) - 1]
    if feat == "female":
        return "Female" if int(v) == 1 else "Male"
    if feat == "bmi":
        return f"{v:.1f}"
    if feat in ("phys_unwell_days", "ment_unwell_days"):
        return f"{int(v)} of 30"
    return yn(v)


def build_factors(shap_values, features: List[str], row: Dict) -> List[Dict]:
    out = [{"feat": f, "label": LABELS[f], "value": value_text(f, row[f]), "pts": float(v) * 100}
           for f, v in zip(features, shap_values)]
    return sorted(out, key=lambda d: -abs(d["pts"]))


def factors_html(factors: List[Dict], n: int = 6) -> str:
    top = factors[:n]
    peak = max(abs(f["pts"]) for f in top) or 1.0
    rows = []
    for f in top:
        up = f["pts"] >= 0
        width = max(abs(f["pts"]) / peak * 100, 3)
        rows.append(
            f'<div class="frow"><div class="fl">{html.escape(f["label"])}<em>{html.escape(f["value"])}</em></div>'
            f'<div class="fbar"><i class="{"up" if up else "down"}" style="width:{width:.0f}%"></i></div>'
            f'<div class="fv {"up" if up else "down"}">{"+" if up else "-"}{abs(f["pts"]):.1f}</div></div>')
    return ('<div class="panel"><h4>What moved your score</h4>'
            '<p class="sub">Red raises your estimated risk, green lowers it. Numbers are percentage points.</p>'
            + "".join(rows) + "</div>")


def build_missions(row: Dict, flagged: bool) -> List[Dict]:
    m = []
    if flagged:
        m.append(("🩸", "Book a blood test", "Ask your doctor for an HbA1c or fasting glucose test. It is quick and shows where you really stand."))
    if row["bmi"] >= 23:
        m.append(("⚖️", "Trim 5-7% of body weight", "Even a modest loss lowers type 2 risk. For South Asian adults, risk can begin around BMI 23."))
    if row["phys_activity"] == 0:
        m.append(("🚶", "Start with 10-minute walks", "Build toward 150 minutes of brisk activity a week. A walk after dinner counts."))
    if row["high_bp"] == 1 or row["high_chol"] == 1:
        m.append(("💓", "Check blood pressure and cholesterol", "They travel with blood sugar. Ask for all three to be checked at the same visit."))
    if row["smoked_100"] == 1:
        m.append(("🚭", "If you still smoke, plan to quit", "Quitting lowers both diabetes and heart risk. Your doctor can help you build a plan."))
    if row["heavy_drinker"] == 1:
        m.append(("🥤", "Cut back on alcohol", "Heavy drinking adds calories and pushes blood pressure up."))
    if row["ment_unwell_days"] >= 14 or row["phys_unwell_days"] >= 14:
        m.append(("😴", "Protect your sleep and calm", "Aim for 7-9 hours. Poor sleep and long stress nudge blood sugar up. Talk to someone if you feel low."))
    m.append(("🥗", "Build a smarter plate", "Half vegetables, a quarter protein, a quarter whole grains. Keep sugary drinks occasional."))
    m.append(("🧪", "Repeat a check-up yearly", "Risk changes with age and habits. A yearly check keeps the sugar bugs honest."))
    return [dict(icon=i, title=t, text=x) for i, t, x in m[:4]]


def missions_html(missions: List[Dict]) -> str:
    cards = "".join(f'<div class="mission"><div class="m-ico">{m["icon"]}</div><div><h5>{html.escape(m["title"])}</h5>'
                    f'<p>{html.escape(m["text"])}</p></div></div>' for m in missions)
    return f'<div class="panel"><h4>Sugarman\'s missions for you</h4><div class="missions">{cards}</div></div>'


# ----------------------------------------------------------------------------- loading + welcome gate
def _cube(size: int, slow: bool = False, bugs: bool = False) -> str:
    faces = "<i>&#9685;&#8255;&#9685;</i><i>S</i><i></i><i></i><i></i><i></i>"
    orbit = '<div class="bugs"><b></b><b></b><b></b></div>' if bugs else ""
    return (f'<div class="scene" style="--s:{size}px;position:relative">{orbit}'
            f'<div class="cube{" slow" if slow else ""}">{faces}</div></div>')


def gate_html() -> str:
    loader = ('<div class="loader" aria-hidden="true">' + _cube(110, bugs=True)
              + '<div class="bar"><b></b></div><div class="lmsg"><span>Dusting off the sugar cubes...</span>'
              '<span>Waking up Sugarman...</span><span>Shooing the sugar bugs away...</span></div></div>')
    welcome = ('<div class="welcome">' + _cube(130, slow=True, bugs=True)
               + '<div class="scribble">hey you, nice to meet you!</div>'
               '<h1>Welcome to <span>Sugarsense</span></h1>'
               '<p>A friendly, no-judgment check-in on your diabetes risk. Fifteen easy questions, about a minute, '
               'and no lab test. Sugarman will walk you through it.</p>'
               '<small>Built on 429,000 real survey answers &middot; a screening aid, not a doctor</small></div>')
    return loader + welcome
