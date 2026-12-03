import os, sys, json, requests

BASE = "https://api.yarngpt.ai"
KEY = os.environ.get("YARNGPT_API_KEY")
if not KEY:
    sys.exit("Set YARNGPT_API_KEY first (see the steps).")
H = {"Authorization": f"Bearer {KEY}"}

# Step A: run "python make_audio.py voices" to see the voice list
if len(sys.argv) > 1 and sys.argv[1] == "voices":
    r = requests.get(f"{BASE}/api/v1/voices", headers=H, timeout=30)
    print(r.status_code)
    print(json.dumps(r.json(), indent=2, ensure_ascii=False))
    sys.exit()

# Step B: fill these in from the voice list
VOICES = {"yoruba": "osagie", "pidgin": "osagie"}

TEXTS = {
    "yoruba_warn": "Ìkìlọ̀: ó ṣeé ṣe kí ọ̀dá dé. Ọ̀dá lè bẹ̀rẹ̀ láàrín ọjọ́ méje tó ń bọ̀. Ẹ lè dúró díẹ̀ kí ẹ tó gbìn, tàbí kí ẹ dáàbò bo àwọn ọ̀gbìn tuntun. Ẹ fi koríko gbígbẹ bo ilẹ̀, kí ẹ sì bomi rin wọ́n tí ẹ bá lè.",
    "yoruba_ok": "Kò sí ìkìlọ̀. A ò retí ọ̀dá láàrín ọjọ́ méje tó ń bọ̀. Ẹ máa ṣàyẹ̀wò lẹ́ẹ̀kan sí i, nítorí ojú ọjọ́ lè yí padà kíákíá.",
    "pidgin_warn": "Warning: dry spell fit come. Dry spell fit start inside the next 7 days. Better to wait small before you plant, or protect small plants. Cover the ground with dry grass, and water dem if you fit do am.",
    "pidgin_ok": "No warning. We no expect dry spell for the next 7 days. Keep checking, because weather fit change quick quick.",
}

os.makedirs("audio", exist_ok=True)
only = sys.argv[1:]  # optional: run just some clips, e.g. yoruba_ok

for name, text in TEXTS.items():
    if only and name not in only:
        continue
    out = f"audio/{name}.mp3"
    if os.path.exists(out):
        print("skip (already exists):", out)
        continue
    lang = name.split("_")[0]
    body = {"text": text, "voice": VOICES[lang], "output_format": "mp3"}
    r = requests.post(f"{BASE}/api/v1/tts/prepare", headers=H, json=body, timeout=60)
    if not r.ok:
        print("FAILED to start", name, r.status_code, r.text[:300])
        continue
    a = requests.get(BASE + r.json()["stream_url"], timeout=180)  # follows redirects
    if a.status_code != 200 or len(a.content) < 2000:
        print("FAILED to get audio", name, a.status_code, len(a.content), "bytes")
        continue
    with open(out, "wb") as f:
        f.write(a.content)
    print("saved", out, len(a.content), "bytes")