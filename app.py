import json
import base64
import time
import os
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
import hashlib

try:
    from PIL import Image
    _icon = Image.open("maizeguard_icon.png")
except Exception:
    _icon = "🌽"

st.set_page_config(page_title="MaizeGuard", page_icon=_icon, layout="wide")

GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
THRESHOLD = 0.70
LEARN_MORE_URL = "https://github.com/salamatsaheed-ux/Ilorin-maize-rainfall-project#readme"
APP_NAME = "MaizeGuard"

COLS = ["PRECTOTCORR", "RH2M", "T2M_MAX", "T2M_MIN", "T2M_RANGE", "sin_doy", "cos_doy"]
INPUTS = ["PRECTOTCORR", "RH2M", "T2M_MAX", "T2M_MIN"]
LAT, LON = 8.5, 4.55

EXAMPLE = {
    "date": pd.Timestamp("2026-03-19").date(),
    "data": {
        "PRECTOTCORR": [0, 0, 0, 0, 0, 0.3, 0, 0, 0, 0, 0, 0, 0.1, 0],
        "RH2M": [48, 45, 50, 47, 46, 52, 44, 43, 45, 44, 42, 43, 46, 41],
        "T2M_MAX": [35, 35.5, 36, 35.8, 36.2, 35, 36.5, 36.8, 37, 36.6, 37.2, 37, 36.8, 37.3],
        "T2M_MIN": [23, 23.5, 24, 23.8, 24.2, 23.6, 24.5, 24.4, 24.8, 24.6, 25, 24.7, 24.5, 25],
    },
}

# ---------- translations ----------
# Lines marked NEW were written by the assistant: a native speaker must check them.
LANGS = ["English", "Yorùbá"]

TEXT = {
    "tagline": {
        "English": "Rainfall-based planting and dry-spell guidance for maize farmers in Ilorin.",
        "Yorùbá": "Ìmọ̀ràn nípa òjò àti ọ̀dá fún àwọn àgbẹ̀ àgbàdo ní Ìlọrin.",
    },
    "tab_warning": {
        "English": "Dry-spell warning",
        "Yorùbá": "Ìkìlọ̀ ọ̀dá",
    },
    "tab_ask": {
        "English": "Ask MaizeGuard",
        "Yorùbá": "Béèrè lọ́wọ́ MaizeGuard",
    },
    "date_label": {
        "English": "Date to check",
        "Yorùbá": "Ọjọ́ tí ẹ fẹ́ ṣàyẹ̀wò",
    },
    "load_btn": {
        "English": "Load weather",
        "Yorùbá": "Gbé ojú ọjọ́ wọlé",
    },
    "example_btn": {  # NEW
        "English": "Try an example",
        "Yorùbá": "Wo àpẹẹrẹ",
    },
    "loaded": {
        "English": "Weather loaded.",
        "Yorùbá": "A ti gbé ojú ọjọ́ wọlé.",
    },
    "not_ready": {
        "English": "Weather for this date is not ready yet. Please pick an earlier date.",
        "Yorùbá": "Ojú ọjọ́ ọjọ́ yìí kò tíì wà. Ẹ jọ̀wọ́, ẹ yan ọjọ́ tó ṣáájú.",
    },
    "load_failed": {
        "English": "Could not load the weather. Please check your internet and try again.",
        "Yorùbá": "A kò lè gbé ojú ọjọ́ wọlé. Ẹ jọ̀wọ́, ẹ ṣàyẹ̀wò íńtánẹ́ẹ̀tì yín, kí ẹ tún gbìyànjú.",
    },
    "update_hint": {  # NEW
        "English": "You picked a new date. Press Load weather to use it.",
        "Yorùbá": "Ẹ ti yan ọjọ́ tuntun. Ẹ tẹ Gbé ojú ọjọ́ wọlé láti lò ó.",
    },
    "weather_upto": {  # NEW
        "English": "Weather up to {d}",
        "Yorùbá": "Ojú ọjọ́ títí di {d}",
    },
    "predict": {
        "English": "Predict",
        "Yorùbá": "Ṣàyẹ̀wò",
    },
    "risk_label": {
        "English": "Dry-spell risk",
        "Yorùbá": "Ewu ọ̀dá",
    },
    "warn_title": {
        "English": "Warning: a dry spell is likely",
        "Yorùbá": "Ìkìlọ̀: ó ṣeé ṣe kí ọ̀dá dé",
    },
    "warn_body": {
        "English": "A dry spell may start within the next 7 days. Consider delaying planting by a few days, or plan to protect young plants (mulch, water if available).",
        "Yorùbá": "Ọ̀dá lè bẹ̀rẹ̀ láàrín ọjọ́ méje tó ń bọ̀. Ẹ lè dúró díẹ̀ kí ẹ tó gbìn, tàbí kí ẹ dáàbò bo àwọn ọ̀gbìn tuntun (ẹ fi koríko gbígbẹ bo ilẹ̀, kí ẹ sì bomi rin wọ́n tí ẹ bá lè).",
    },
    "strong": {
        "English": "Strong signal.",
        "Yorùbá": "Àmì náà lágbára gan-an.",
    },
    "ok_title": {
        "English": "No warning",
        "Yorùbá": "Kò sí ìkìlọ̀",
    },
    "ok_body": {
        "English": "A dry spell is not expected in the next 7 days. Keep checking, because conditions can change quickly.",
        "Yorùbá": "A ò retí ọ̀dá láàrín ọjọ́ méje tó ń bọ̀. Ẹ máa ṣàyẹ̀wò lẹ́ẹ̀kan sí i, nítorí ojú ọjọ́ lè yí padà kíákíá.",
    },
    "off_season": {
        "English": "This date is outside the rainy season (March to October), when the warning works. Dry weather is normal at this time of year, so no warning is given. You can ask MaizeGuard when the rains usually start.",
        "Yorùbá": "Ọjọ́ yìí kò sí nínú àsìkò òjò (Oṣù Kẹta sí Oṣù Kẹwàá) tí ìkìlọ̀ ti ń ṣiṣẹ́. Ó jẹ́ àdáyébá kí ojú ọjọ́ gbẹ ní àkókò yìí, nítorí náà a kò fi ìkìlọ̀ kankan hàn. Ẹ lè béèrè lọ́wọ́ MaizeGuard ìgbà tí òjò máa ń bẹ̀rẹ̀.",
    },
    "check_again": {  # NEW
        "English": "Check again in a few days, because the weather changes.",
        "Yorùbá": "Ẹ tún ṣàyẹ̀wò lẹ́yìn ọjọ́ díẹ̀, nítorí ojú ọjọ́ máa ń yí padà.",
    },
    "listen": {
        "English": "Listen",
        "Yorùbá": "Gbọ́",
    },
}

# ---------- sidebar ----------
with st.sidebar:
    lang = st.selectbox("Language / Èdè", LANGS)
    st.caption("📍 Ilorin, Kwara State")
    st.divider()
    page = st.radio("Menu", ["🏠 Home", "ℹ️ About"], label_visibility="collapsed")


def t(key):
    return TEXT[key][lang]


# ---------- model ----------
class RainLSTM(nn.Module):
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.out(h[-1]).squeeze(-1)


@st.cache_resource
def load_model():
    model = RainLSTM(len(COLS))
    model.load_state_dict(torch.load("Ilorin_rain_lstm.pt", map_location="cpu"))
    model.eval()
    return model


@st.cache_data
def load_stats():
    return pd.read_csv("scaling_stats.csv", index_col=0)


@st.cache_data
def load_onset():
    return pd.read_csv("onset_history.csv", index_col=0)["onset_doy"].dropna()


@st.cache_data
def load_kb():
    try:
        with open("knowledge_base.md", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def doy_to_text(d):
    return (pd.Timestamp("2001-01-01") + pd.Timedelta(days=int(round(d)) - 1)).strftime("%d %b")


def get_score(days, last_day):
    model = load_model()
    stats = load_stats()

    x = days[INPUTS].copy()
    doy = pd.date_range(end=last_day, periods=14).day_of_year.values

    x["T2M_RANGE"] = x["T2M_MAX"] - x["T2M_MIN"]
    x["PRECTOTCORR"] = np.log1p(x["PRECTOTCORR"])
    x["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    x["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    x = x[COLS]

    x = (x - stats["mean"]) / stats["std"]
    xt = torch.tensor(x.values.astype("float32")).unsqueeze(0)

    with torch.no_grad():
        return torch.sigmoid(model(xt)).item()


def fetch_weather(last_day):
    end = pd.Timestamp(last_day)
    start = end - pd.Timedelta(days=13)
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "PRECTOTCORR,RH2M,T2M_MAX,T2M_MIN",
        "community": "AG",
        "longitude": LON,
        "latitude": LAT,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]
    live = pd.DataFrame(data).replace(-999, np.nan)
    return live[INPUTS].reset_index(drop=True)


# ---------- read-aloud ----------
LANG_CODES = {"English": "en-GB", "Yorùbá": "yo-NG"}


def listen_button(text, lang_label, button_label):
    code = LANG_CODES[lang_label]
    html = f"""
    <button id="b" style="background:#2E7D32;color:white;border:none;padding:10px 18px;
    border-radius:8px;font-size:16px;cursor:pointer;">🔊 {button_label}</button>
    <span id="m" style="margin-left:10px;font-family:sans-serif;color:#555;"></span>
    <script>
    const text = {json.dumps(text)};
    const code = {json.dumps(code)};
    const base = code.split('-')[0];
    const msg = document.getElementById('m');

    function pickVoice() {{
      const vs = window.speechSynthesis.getVoices();
      return vs.find(v => v.lang === code) || vs.find(v => v.lang.startsWith(base));
    }}

    document.getElementById('b').onclick = () => {{
      if (!('speechSynthesis' in window)) {{
        msg.textContent = 'This browser cannot read aloud.';
        return;
      }}
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      const v = pickVoice();
      if (v) {{
        u.voice = v;
        u.lang = v.lang;
        msg.textContent = '';
      }} else if (base === 'yo') {{
        msg.textContent = 'No Yoruba voice found on this device.';
        return;
      }} else {{
        u.lang = code;
      }}
      window.speechSynthesis.speak(u);
    }};
    </script>
    """
    components.html(html, height=60)


# ---------- assistant ----------
def ask_assistant(history, question, lang_label):
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        return "The assistant is not set up yet (missing API key)."

    r = st.session_state.get("last_result")
    if r:
        level = (
            "HIGH (a dry spell may start in the next 7 days)"
            if r["warn"]
            else "LOW (no dry spell expected in the next 7 days)"
        )
        result_text = (
            f"The farmer's latest check, for {r['last_day']}: dry-spell risk is {level}. "
            f"Rain in the 14 days up to then: {r['rain_total']:.0f} mm. "
            f"Dry days in a row at that time: {r['dry_run']}."
        )
    else:
        result_text = "The farmer has not run a check yet."

    onset = load_onset()
    calendar_text = (
        "Only share this if the farmer asks when the rains start: "
        f"in Ilorin, from 1981 to 2025, the rains usually started around {doy_to_text(onset.median())}. "
        f"The earliest start was {doy_to_text(onset.min())} and the latest was {doy_to_text(onset.max())}. "
        f"In half of the years the rains started between {doy_to_text(onset.quantile(0.25))} "
        f"and {doy_to_text(onset.quantile(0.75))}."
    )

    system = (
        "You are the MaizeGuard Assistant, a friendly helper for maize farmers in Ilorin, Nigeria. "
        f"Reply in {lang_label} (if Yoruba, use simple Yoruba). "
        "Talk like a helpful neighbour who knows farming: 2 to 4 short sentences, plain words, "
        "no headings, and no bullet lists unless the farmer asks for a list. "
        "Answer only what was asked. Do not repeat numbers the farmer did not ask about. "
        "Do not use technical words such as model, score, cut-off, threshold or probability; "
        "say 'high risk' or 'low risk' instead. "
        "Do not talk about how reliable MaizeGuard is, false alarms or limitations unless the farmer asks; "
        "if asked, answer honestly using the knowledge base. "
        "Do not tell the farmer to see an extension officer unless the question is outside what you know, "
        "and then say so in one short sentence. "
        "Use the knowledge base and the latest check below. If the answer is not there and you are not sure, "
        "say you are not sure. Never invent forecasts, numbers or dates. "
        "Never say a dry spell will definitely happen. "
        "Do not give pesticide, fertiliser dose, loan, medical or legal advice.\n\n"
        f"=== KNOWLEDGE BASE ===\n{load_kb()}\n\n"
        f"=== LATEST CHECK ===\n{result_text}\n\n"
        f"=== RAINFALL HISTORY ===\n{calendar_text}"
    )

    contents = [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["text"])],
        )
        for m in history
    ]
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))

    friendly = {
        "English": "The assistant is busy right now. Please try again in a minute.",
        "Yorùbá": "Olùrànlọ́wọ́ náà ń ṣiṣẹ́ lọ́wọ́ báyìí. Ẹ jọ̀wọ́, ẹ gbìyànjú lẹ́ẹ̀kan sí i láìpẹ́.",
    }

    client = genai.Client(api_key=api_key)
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(system_instruction=system),
                )
                return resp.text or "Sorry, I could not answer that."
            except Exception as e:
                print("Assistant error:", model_name, e)
                if ("503" in str(e) or "UNAVAILABLE" in str(e)) and attempt == 0:
                    time.sleep(2)
                    continue
                break
    return friendly.get(lang_label, friendly["English"])

def render_about():
    st.subheader("About " + APP_NAME)
    st.write(
        f"{APP_NAME} helps farmers in Ilorin understand and plan for dry-spell risks. "
        "It connects to NASA POWER for weather information and forecast data. "
        "For its dry-spell prediction, the model analyses observed weather from the "
        "previous 14 days, including daily rainfall, total rainfall, the number of "
        "rainy days, average temperature and consecutive dry days. It then estimates "
        "whether a dry spell may begin within the next 7 days. A dry spell is defined "
        "as 8 or more consecutive days with less than 1 mm of rainfall per day. "
        "We are starting with maize and plan to support more crops in the future."
    )

    st.markdown("**How to use it**")
    st.write("1. Pick a date and press Load weather.  2. Press Predict to see your warning.  3. Open Ask to ask a question.")
    st.markdown("**How well does it work?**")
    st.write(
        "MaizeGuard was developed using 45 years of rainfall records for Ilorin, "
        "from 1981 to 2025, and tested on 13 years it had not seen during training. "
        "In testing, it detected about 6 out of every 10 dry spells. "
        "Of every 10 warnings it gave, about 3 were followed by a qualifying dry spell. "
        "This means some warnings may not be followed by a dry spell, and some dry spells "
        "may go undetected. MaizeGuard is a decision-support tool, not a guaranteed "
        "weather forecast or a substitute for local agricultural advice."
    )
    st.markdown("**Where the information comes from**")
    st.markdown(
        "- Weather data: [NASA POWER](https://power.larc.nasa.gov)\n"
        "- Dry spells in 2026: [FAO GIEWS Nigeria Country Brief, 16 Sept 2026](https://www.fao.org/giews/countrybrief/country/NGA/pdf/NGA.pdf)\n"
        "- Planting dates: [Mkuhlani et al., PLOS ONE, 2024](https://doi.org/10.1371/journal.pone.0300427)"
    )
    st.markdown("**Your privacy**")
    st.write(
    "You do not need to provide your name or phone number to use this prototype. "
    "We may introduce optional user information in future versions to improve "
    "the service, with appropriate notice and consent."
)

def play_button(data, button_label, mime="audio/mpeg"):
    b64 = base64.b64encode(data).decode()
    html = f"""
    <button id="b" style="background:#2E7D32;color:white;border:none;padding:10px 18px;
    border-radius:8px;font-size:16px;cursor:pointer;">🔊 {button_label}</button>
    <audio id="a" src="data:{mime};base64,{b64}"></audio>
    <script>
    const a = document.getElementById('a');
    document.getElementById('b').onclick = () => {{ a.currentTime = 0; a.play(); }};
    </script>
    """
    components.html(html, height=60)


def audio_button(path, button_label):
    ext = path.rsplit(".", 1)[-1].lower()
    mime = {"mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4"}.get(ext, "audio/mpeg")
    with open(path, "rb") as f:
        play_button(f.read(), button_label, mime)


MAX_VOICE_PER_SESSION = 8


@st.cache_data(show_spinner=False)
def _yoruba_voice_clip(text):
    key = st.secrets["YARNGPT_API_KEY"]
    voice = st.secrets["YARNGPT_VOICE_YO"]
    if len(text) > 450:
        cut = text[:450]
        end = max(cut.rfind("."), cut.rfind("?"), cut.rfind("!"))
        text = cut[: end + 1] if end > 0 else cut
    base = "https://api.yarngpt.ai"
    h = {"Authorization": f"Bearer {key}"}
    r = requests.post(f"{base}/api/v1/tts/prepare", headers=h,
                      json={"text": text, "voice": voice, "output_format": "mp3"}, timeout=60)
    if not r.ok:
        raise RuntimeError(f"prepare failed {r.status_code}")
    a = requests.get(base + r.json()["stream_url"], timeout=120)
    if a.status_code != 200 or len(a.content) < 2000:
        raise RuntimeError(f"audio failed {a.status_code}")
    return a.content


def speak_yoruba(text):
    try:
        return _yoruba_voice_clip(text)
    except Exception as e:
        print("Voice error:", e)
        return None


def transcribe_audio(data):
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None
    client = genai.Client(api_key=api_key)
    prompt = (
        "Transcribe this audio exactly as spoken. The speaker may use English or Yoruba. "
        "Return only the transcript text, nothing else."
    )
    for model_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, types.Part.from_bytes(data=data, mime_type="audio/wav")],
            )
            text = (resp.text or "").strip()
            if text:
                return text
        except Exception as e:
            print("Transcribe error:", model_name, e)
    return None


def show_message(m):
    with st.chat_message(m["role"]):
        st.write(m["text"])
        if m["role"] == "assistant":
            if m.get("audio"):
                play_button(m["audio"], TEXT["listen"]["Yorùbá"])
            elif m.get("lang", "English") != "Yorùbá":
                listen_button(m["text"], "English", TEXT["listen"]["English"])

# ---------- state ----------
def set_example():
    st.session_state["days"] = pd.DataFrame(EXAMPLE["data"])
    st.session_state["last_day"] = EXAMPLE["date"]
    st.session_state["weather_date"] = EXAMPLE["date"]


if "days" not in st.session_state:
    st.session_state["days"] = pd.DataFrame(EXAMPLE["data"])
    st.session_state["last_day"] = EXAMPLE["date"]
    st.session_state["weather_date"] = EXAMPLE["date"]

# ---------- style ----------
@st.cache_data
def logo_b64():
    try:
        with open("maizeguard_logo.jpg", "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        return ""


st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #FFFBEF 0%, #F3F8E6 100%); }
.block-container { padding-top: 2rem; }

[data-testid="stSidebar"] { background: #EAF3D6; border-right: 5px solid #EFA405; }

.hero {
    background: linear-gradient(135deg, #12530A 0%, #5E8A12 60%, #EFA405 100%);
    border-bottom: 6px solid #EFA405;
    border-radius: 18px; padding: 16px 12px 20px 12px; margin-bottom: 20px; text-align: center;
    box-shadow: 0 6px 18px rgba(18, 83, 10, 0.25);
}
.hero img { width: 100%; max-width: 300px; height: auto; display: block; margin: 0 auto;
    background: #FFFFFF; border-radius: 14px; padding: 10px; box-sizing: border-box; }
.hero h1 { margin: 0; font-size: 2rem; color: #FFFFFF; }
.hero p { margin: 10px 0 0 0; font-size: 1.05rem; color: #FFFFFF; font-weight: 500; }

.stApp h3 { color: #12530A; border-left: 8px solid #EFA405; padding-left: 12px; }

[data-testid="stMetric"] {
    background: #FFFFFF; border: 2px solid #86AB14; border-radius: 14px;
    padding: 14px 16px; box-shadow: 0 3px 10px rgba(18, 83, 10, 0.12);
}
[data-testid="stMetricValue"] { color: #12530A; font-weight: 700; }
[data-testid="stMetricLabel"] { color: #4B5A1E; }

.stButton > button, [data-testid="stBaseButton-secondary"] {
    border-radius: 12px; border: 2px solid #12530A; background: #FFFFFF; color: #12530A; font-weight: 600;
}
.stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {
    background: #EFA405; border-color: #EFA405; color: #2B1F00;
}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background: #12530A; color: #FFFFFF; border: 2px solid #12530A;
}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
    background: #EFA405; border-color: #EFA405; color: #2B1F00;
}

[data-testid="stRadio"] label {
    background: #FFFFFF; border: 2px solid #86AB14; border-radius: 12px;
    padding: 8px 12px; margin-bottom: 8px;
}
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stChatMessage"] { background: #FFFFFF; border: 1px solid #D9E6B8; border-radius: 14px; }

.card { padding: 20px 24px; border-radius: 16px; margin-top: 10px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.10); }
.card h2 { margin: 0 0 6px 0; }
.card-warn { background: #FFEBEE; border-left: 10px solid #C62828; color: #5D1010; }
.card-ok { background: #E8F5E9; border-left: 10px solid #2E7D32; color: #123D16; }
.howto { display: flex; gap: 12px; margin-bottom: 18px; flex-wrap: wrap; }
.howto div { flex: 1; min-width: 200px; background: #FFFFFF; border: 2px solid #86AB14; border-radius: 14px; padding: 12px 14px; }
.howto .n { display: inline-block; background: #EFA405; color: #2B1F00; font-weight: 700; border-radius: 50%; width: 28px; height: 28px; text-align: center; line-height: 28px; margin-right: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

_logo = logo_b64()
hero_inner = (
    f'<img src="data:image/jpeg;base64,{_logo}" alt="MaizeGuard">'
    if _logo
    else "<h1>🌽 MaizeGuard</h1>"
)

st.markdown(
    f"""
    <div class="hero">
      {hero_inner}
      <p>{t("tagline")}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page.endswith("About"):
    render_about()
    st.stop()

st.markdown(
    """<div class="howto">
    <div><span class="n">1</span> Pick a date, press <b>Load weather</b></div>
    <div><span class="n">2</span> Press <b>Predict</b> to see your warning</div>
    <div><span class="n">3</span> Use <b>Ask</b> to ask a question</div>
    </div>""",
    unsafe_allow_html=True,
)

# ---------- 1. weather information ----------
st.subheader("1. Weather information")
st.caption(t("date_label"))

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    picked = st.date_input(
        t("date_label"),
        key="last_day",
        max_value=(pd.Timestamp.today() - pd.Timedelta(days=3)).date(),
        label_visibility="collapsed",
    )
with c2:
    load_clicked = st.button(t("load_btn"), use_container_width=True)
with c3:
    st.button(t("example_btn"), on_click=set_example, use_container_width=True)

if load_clicked:
    try:
        with st.spinner("..."):
            live = fetch_weather(picked)
        if len(live) != 14 or live.isna().any().any():
            st.error(t("not_ready"))
        else:
            st.session_state["days"] = live
            st.session_state["weather_date"] = picked
            st.success(t("loaded"))
    except Exception as e:
        print("Weather error:", e)
        st.error(t("load_failed"))

days = st.session_state["days"]
wdate = st.session_state["weather_date"]

if picked != wdate:
    st.caption(t("update_hint"))

# ---------- 2. weather summary ----------
rain = days["PRECTOTCORR"].values
dates = pd.date_range(end=wdate, periods=14)

dry_run = 0
for r in reversed(rain):
    if r < 1.0:
        dry_run += 1
    else:
        break

st.subheader("2. Weather summary")
st.caption(t("weather_upto").format(d=wdate.strftime("%d %b %Y")))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rain in 14 days", f"{np.nansum(rain):.0f} mm")
m2.metric("Rainy days", f"{int((rain >= 1.0).sum())} of 14")
m3.metric("Dry days in a row now", dry_run)
m4.metric("Average max temperature", f"{days['T2M_MAX'].mean():.1f} °C")

# ---------- 3. guidance ----------
st.subheader("3. Your guidance")
nav_col, main_col = st.columns([1, 3])

with nav_col:
    choice = st.radio(
        "Guidance",
        ["warn", "ask"],
        format_func=lambda k: ("🌦️ " + t("tab_warning")) if k == "warn" else ("💬 " + t("tab_ask")),
        label_visibility="collapsed",
    )

def play_button(data, button_label, mime="audio/mpeg"):
    b64 = base64.b64encode(data).decode()
    html = f"""
    <button id="b" style="background:#2E7D32;color:white;border:none;padding:10px 18px;
    border-radius:8px;font-size:16px;cursor:pointer;">🔊 {button_label}</button>
    <audio id="a" src="data:{mime};base64,{b64}"></audio>
    <script>
    const a = document.getElementById('a');
    document.getElementById('b').onclick = () => {{ a.currentTime = 0; a.play(); }};
    </script>
    """
    components.html(html, height=60)


def audio_button(path, button_label):
    ext = path.rsplit(".", 1)[-1].lower()
    mime = {"mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4"}.get(ext, "audio/mpeg")
    with open(path, "rb") as f:
        play_button(f.read(), button_label, mime)


MAX_VOICE_PER_SESSION = 8


@st.cache_data(show_spinner=False)
def _yoruba_voice_clip(text):
    key = st.secrets["YARNGPT_API_KEY"]
    voice = st.secrets["YARNGPT_VOICE_YO"]
    if len(text) > 450:
        cut = text[:450]
        end = max(cut.rfind("."), cut.rfind("?"), cut.rfind("!"))
        text = cut[: end + 1] if end > 0 else cut
    base = "https://api.yarngpt.ai"
    h = {"Authorization": f"Bearer {key}"}
    r = requests.post(f"{base}/api/v1/tts/prepare", headers=h,
                      json={"text": text, "voice": voice, "output_format": "mp3"}, timeout=60)
    if not r.ok:
        raise RuntimeError(f"prepare failed {r.status_code}")
    a = requests.get(base + r.json()["stream_url"], timeout=120)
    if a.status_code != 200 or len(a.content) < 2000:
        raise RuntimeError(f"audio failed {a.status_code}")
    return a.content


def speak_yoruba(text):
    try:
        return _yoruba_voice_clip(text)
    except Exception as e:
        print("Voice error:", e)
        return None


def transcribe_audio(data):
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None
    client = genai.Client(api_key=api_key)
    prompt = (
        "Transcribe this audio exactly as spoken. The speaker may use English or Yoruba. "
        "Return only the transcript text, nothing else."
    )
    for model_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[prompt, types.Part.from_bytes(data=data, mime_type="audio/wav")],
            )
            text = (resp.text or "").strip()
            if text:
                return text
        except Exception as e:
            print("Transcribe error:", model_name, e)
    return None


def show_message(m):
    with st.chat_message(m["role"]):
        st.write(m["text"])
        if m["role"] == "assistant":
            if m.get("audio"):
                play_button(m["audio"], TEXT["listen"]["Yorùbá"])
            elif m.get("lang", "English") != "Yorùbá":
                listen_button(m["text"], "English", TEXT["listen"]["English"])
with main_col:
    if choice == "warn":
        if st.button(t("predict"), type="primary"):
            if days.isna().any().any():
                st.error(t("load_failed"))
            elif wdate.month < 3 or wdate.month > 10:
                st.session_state["last_result"] = None
                st.info("🌤️ " + t("off_season"))
            else:
                score = get_score(days, wdate)
                warn = score >= THRESHOLD

                st.session_state["last_result"] = {
                    "score": score,
                    "threshold": THRESHOLD,
                    "warn": warn,
                    "last_day": str(wdate),
                    "rain_total": float(np.nansum(rain)),
                    "dry_run": dry_run,
                }

                st.progress(float(min(max(score, 0.0), 1.0)))
                st.metric(t("risk_label"), f"{score:.2f}")

                if warn:
                    strong = (" " + t("strong")) if score >= 0.85 else ""
                    st.markdown(
                        f"""<div class="card card-warn"><h2>⚠️ {t("warn_title")}</h2>
                        <p>{t("warn_body")}{strong}</p></div>""",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""<div class="card card-ok"><h2>✅ {t("ok_title")}</h2>
                        <p>{t("ok_body")}</p></div>""",
                        unsafe_allow_html=True,
                    )

                speech = (
                    t("warn_title") + ". " + t("warn_body")
                    + ((" " + t("strong")) if score >= 0.85 else "")
                    if warn
                    else t("ok_title") + ". " + t("ok_body")
                )

                kind = "warn" if warn else "ok"
                clip = None
                if lang == "Yorùbá":
                    clip = next(
                        (f"audio/yoruba_{kind}.{e}" for e in ("mp3", "wav", "m4a")
                         if os.path.exists(f"audio/yoruba_{kind}.{e}")),
                        None,
                    )
                if clip:
                    audio_button(clip, t("listen"))
                elif lang == "Yorùbá":
                    st.caption("🔇 Read-aloud is not available in Yorùbá yet.")
                else:
                    listen_button(speech, lang, t("listen"))

                signal_date = None
                for i in range(len(rain) - 2):
                    if np.nansum(rain[i:i + 3]) >= 20:
                        signal_date = dates[i + 2]
                if signal_date is not None:
                    st.info(
                        f"🌱 Good rain: 20 mm or more fell over 3 days ending "
                        f"{signal_date.strftime('%d %b %Y')}."
                    )

                st.caption(t("check_again"))

    else:
        st.write("**Assistant**")
        st.caption('Ask in your own words, for example: "When do the rains usually start?" Please do not type personal details.')

        if "chat" not in st.session_state:
            st.session_state["chat"] = []

        chat_box = st.container(height=420, border=True)
        question = st.chat_input("Type your question...")

        mic = None
        if hasattr(st, "audio_input"):
            with st.expander("🎤 Ask by voice"):
                mic = st.audio_input("Record your question")
        if mic is not None:
            data = mic.getvalue()
            h = hashlib.md5(data).hexdigest()
            if h != st.session_state.get("mic_hash"):
                st.session_state["mic_hash"] = h
                with st.spinner("Listening..."):
                    heard = transcribe_audio(data)
                if heard:
                    question = heard
                else:
                    st.warning("I could not hear that clearly. Please try again.")

        with chat_box:
            for m in st.session_state["chat"]:
                show_message(m)
            if question:
                with st.chat_message("user"):
                    st.write(question)
                with st.spinner("Thinking..."):
                    answer = ask_assistant(st.session_state["chat"], question, lang)
                msg = {"role": "assistant", "text": answer, "lang": lang, "audio": None}
                used = st.session_state.get("voice_count", 0)
                if lang == "Yorùbá" and used < MAX_VOICE_PER_SESSION:
                    msg["audio"] = speak_yoruba(answer)
                    if msg["audio"]:
                        st.session_state["voice_count"] = used + 1
                st.session_state["chat"].append({"role": "user", "text": question})
                st.session_state["chat"].append(msg)
                show_message(msg)