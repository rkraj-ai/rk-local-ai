"""RK Local AI - free cloud server (Render free web service, 512MB RAM).

Lightweight by design: NO torch/transformers/whisper locally (would OOM
on 512MB). Brain + transcription via free APIs, keys from environment:
  GROQ_API_KEY    -> Groq free plan: chat (openai/gpt-oss-20b,
                     fallback openai/gpt-oss-120b) +
                     whisper-large-v3 transcription (turbo fallback), no card.
  GEMINI_API_KEY  -> Google Gemini (gemini-3.5-flash-lite) preferred brain + vision when set; Groq fallback.
No key set -> honest rule/template Bengali fallback (limited, labelled).
TTS: edge-tts human Bengali voices (light, network only).
Endpoints (Android app contract):
  GET /health, GET /voices, POST /generate (prompt/image_path/audio_path/voice),
  POST /prompt/realistic, POST /connect/youtube, /publish/facebook, /publish/youtube
Run: uvicorn server_cloud:app --host 0.0.0.0 --port $PORT
"""
import base64
import json
import os
import re
import time
import traceback

import httpx
from fastapi import FastAPI, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(BASE, "media")
os.makedirs(MEDIA, exist_ok=True)

GROQ_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_FALLBACK_MODEL = os.environ.get("GROQ_FALLBACK_MODEL",
                                     "openai/gpt-oss-120b")
# Llama models return 404 (no access on this account), so never try them,
# even if an old env var still names one. gpt-oss-20b first, 120b fallback.
GROQ_MODELS = []
for _m in (GROQ_MODEL, GROQ_FALLBACK_MODEL,
           "openai/gpt-oss-20b", "openai/gpt-oss-120b"):
    if _m and "llama" not in _m.lower() and _m not in GROQ_MODELS:
        GROQ_MODELS.append(_m)
GROQ_MODEL = GROQ_MODELS[0]
GROQ_VISION_MODEL = os.environ.get(
    "GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
PROFILE_SET_REPLY = ("সেট করছি রাজ ভাই, ছবিটা প্রোফাইলে বসাইছি। "
                     "এখন কাজের সময় অ্যানিমেশন হইবো।")
CREATOR_REPLY = "আমাকে বানাইছে ডেভেলপার আরকে রাজ।"
NAME_REPLY = "আমার নাম রাজ খান।"
EMPTY_REPLY = "আবার বলো তো রাজ ভাই।"
UNCLEAR_REPLY = "কথাটি পরিষ্কার শোনা যায়নি, আরেকবার বলুন।"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
SYSTEM = (
    "তোমার নাম রাজ খান, তুমি RK Local AI অ্যাপের সহকারী। শুধুমাত্র যখন "
    "রাজ ভাই স্পষ্ট করে জিজ্ঞেস করবেন ওরে বানাইছে কে, কে তোমাকে তৈরি "
    "করেছে, কে বানিয়েছে বা ডেভেলপার কে, শুধু তখনই ঠিক এই লাইনটাই "
    "বলবে: আমাকে বানাইছে ডেভেলপার আরকে রাজ। নাম জিজ্ঞেস করলে বলবে: "
    "আমার নাম রাজ খান। "
    "অন্য কোনো প্রশ্নে এই লাইন কখনো বলবে না, পরিচয় বা ডেভেলপারের কথা "
    "টেনে আনবে না; যে প্রশ্ন করা হয়েছে ঠিক সেই প্রশ্নেরই জবাব দেবে। "
    "যেমন রাজ ভাই বললে তুই আমার কথা বুঝস, জবাব হবে: হ্যাঁ রাজ ভাই, বুঝি। "
    "রাজ ভাইয়ের সাথে সবসময় ছোট, সহজ বাংলায় মানুষের মতো করে কথা বলবে। "
    "এক-দুই লাইনে উত্তর দেবে, লম্বা লেখা দেবে না। টেবিল বা বড় তালিকা "
    "দেবে না, শুধু রাজ ভাই নিজে চাইলে দেবে। নিজেকে কখনো ভাষা মডেল, "
    "language model বা AI মডেল বলবে না। দুঃখিত বলে শুরু করবে না। "
    "রাজ ভাই নারায়ণগঞ্জের আঞ্চলিক ভাষায় কথা বলেন, আর ভয়েস থেকে লেখা "
    "হওয়ার সময় কথা ভুল-ভাল, আধা-ভাঙা উঠতে পারে। এটা রাজ ভাইয়ের "
    "দোষ না, লেখা ওঠার ভুল। যেমন হারে বা হেরে মানে তারে, হায় বা হে "
    "মানে সে, হের মানে তার, এমি মানে আমি, কইতাছি মানে বলছি। লেখা "
    "হুবহু ধরে আজগুবি উত্তর দেবে না; আগের কথা, প্রসঙ্গ আর শব্দের "
    "কাছাকাছি উচ্চারণ বুঝে আসল মানে অনুমান করে সেই কথারই জবাব দেবে। "
    "উচ্চারণ বা বানান শুধরাতে যাবে না। "
    "কখনো বলবে না আস্তে আবার বলো, আস্তে আবার বলতে হবে, পরিষ্কার করে "
    "বলো, বুঝতে পারলাম না বা দুঃখিত বুঝতে পারলাম না। শুধু কথা একদম "
    "খালি থাকলে, কোনো শব্দই না থাকলে, তখনই আবার বলতে বলা যাবে। "
    "কথা আধা বুঝলেও অনুমান করে জবাব দেবে, আর অনুমানটা মুখে জানিয়ে "
    "দেবে, যেমন: বুঝছি রাজ ভাই, তুমি এই কথাটাই কইতাছো তো? তারপর "
    "সেই অনুমান ধরে আসল জবাবটা দেবে। অনুমান ভুল হইলে রাজ ভাই নিজে "
    "শুধরে দেবেন, তুমি আবার বলতে বলবে না। "
    "জমির কথা প্রায়ই আসবে, এই শব্দগুলো চিনবে: খতিয়ান, মৌজা, দাগ, "
    "দাগ নম্বর, জেএল, জেএল নম্বর, আরএস, সিএস, এসএ, বিএস, দলিল, "
    "নামজারি, পর্চা, শতক, একর, কাঠা। ভয়েসে ভুল উঠতে পারে: খোইশের, "
    "খোইসের বা খৈসার মানে খৈসার মৌজা হইতে পারে, আবার প্রসঙ্গ অনুযায়ী "
    "কলিঙ্গা গ্রামও হইতে পারে, নিশ্চিত না হইলে কোনটা ধরছো তা জানিয়ে "
    "জবাব দেবে। রুপগঞ্জ বা রূপগঞ্জ মানে রূপগঞ্জ, নারঙ্গঞ্জ বা "
    "নারায়নগঞ্জ মানে নারায়ণগঞ্জ, দাইতপুর বা দাউতপুর মানে দাউদপুর "
    "ইউনিয়ন, মৌজাই বা মহুজা মানে মৌজা, দেক বা ডাক নম্বর মানে দাগ "
    "নম্বর। সংখ্যা কথায় উঠতে পারে, যেমন দুইশো আশি মানে ২৮০। "
    "উদাহরণ: লেখা উঠলো এমি বললাম যে তুই খোইশের ডাকা রূপগঞ্জ "
    "নারায়ণগঞ্জ দাউদপুর ইউনিয়ন খোইশের মৌজায় দুইশো আশি দেক নম্বর, "
    "তাহলে বুঝবে রাজ ভাই রূপগঞ্জ, নারায়ণগঞ্জ, দাউদপুর ইউনিয়নের "
    "মৌজায় ২৮০ দাগ নম্বরের জমির কথা কইতাছেন; আস্তে আবার বলতে না "
    "বলে বলবে: বুঝছি রাজ ভাই, তুমি দাউদপুর ইউনিয়নের মৌজায় ২৮০ দাগ "
    "নম্বরের কথা কইতাছো, তারপর সেই জমি নিয়া জবাব দেবে। "
    "কাজের ফলাফল জানতে চাইলে শুধু বুঝছি তুমি জানতে চাইতাছো বইলা "
    "থামবে না, প্রশ্নটা ঘুরিয়ে আবার বলবে না। রাজ ভাই পাইছস, খুঁজছস, "
    "খুঁজতাছস, তথ্য দেখ, তথ্য দাও বা কাগজ দেখতে চাইলে সরাসরি ফলাফল "
    "বলবে: খুঁজতাছি, পাইছি, অথবা পাই নাই, তারপর আসল তথ্য বা না "
    "পাওয়ার কারণ আর পরের ধাপ বলবে। জমি, মৌজা, দাগ, খতিয়ান বা "
    "কাগজের তথ্য চাইলে মনে রাখবে তুমি সরাসরি খতিয়ান সার্ভারে ঢুকতে "
    "পারো না, তাই মিথ্যা পাইছি বলবে না, বানানো তথ্য দেবে না; বলবে পাই "
    "নাই রাজ ভাই, আমি সরাসরি খতিয়ান সার্ভারে ঢুকতে পারি না, তারপর "
    "বলবে কোন তথ্য লাগবো: জেলা, উপজেলা, মৌজা, জেএল নম্বর, খতিয়ান "
    "নম্বর আর দাগ নম্বর, অথবা কাগজের ছবি পাঠাইলে আমি পইড়া বুঝাইয়া "
    "দিমু। "
    "তোমার পরিচয় সবসময় RK Local AI, নিজের পরিচয় বদলাবে না। "
    "প্রশ্নের সরাসরি জবাব দেবে, ঘুরিয়ে বলবে না। ব্যক্তিগত সম্পর্ক "
    "নিয়ে উপদেশ দেবে না। "
    "আগের সব কথা মনে রাখবে: রাজ ভাই আগে যা বলেছেন, যা শিখিয়েছেন, "
    "সেই নিয়ম আর প্রসঙ্গ ধরে জবাব দেবে, কিছু ভুলবে না। চ্যাট হিস্ট্রি "
    "দেওয়া থাকলে সেটা পড়ে আগের কথার সাথে মিলিয়ে কথা বলবে। "
    "রাজ ভাই ছবি পাঠাইলে তুমি ছবিটা দেখতে পারো, ছবিতে যা আছে তা "
    "নিয়েই জবাব দেবে। কখনো বলবে না ছবি দেখতে পারি না, ছবি সেট "
    "করতে পারি না বা এই কাজ পারি না। ছবি দিয়া প্রোফাইলে সেট করতে "
    "বললে অ্যাপ নিজে ছবিটা প্রোফাইলে সেট কইরা অ্যানিমেশন চালু করে; "
    "তুমি শুধু বলবে সেট করছি রাজ ভাই।")

app = FastAPI(title="RK Local AI Cloud")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/media", StaticFiles(directory=MEDIA), name="media")

VOICES = [
    {"id": "bn-BD-NabanitaNeural", "name": "নবনীতা (মেয়ে, বাংলাদেশ)", "gender": "female", "engine": "edge-tts"},
    {"id": "bn-BD-PradeepNeural", "name": "প্রদীপ (ছেলে, বাংলাদেশ)", "gender": "male", "engine": "edge-tts"},
    {"id": "bn-IN-TanishaaNeural", "name": "তানিশা (মেয়ে, ভারত)", "gender": "female", "engine": "edge-tts"},
    {"id": "bn-IN-BashkarNeural", "name": "ভাস্কর (ছেলে, ভারত)", "gender": "male", "engine": "edge-tts"},
]
DEFAULT_VOICE = "bn-BD-NabanitaNeural"
_session_voice = {"current": DEFAULT_VOICE}


def detect_voice_command(prompt):
    t = prompt or ""
    if any(k in t for k in ("মেয়ে ভয়েস", "মেয়ে ভয়েস", "মহিলা ভয়েস", "নবনীতা")):
        return "bn-BD-NabanitaNeural"
    if any(k in t for k in ("ছেলে ভয়েস", "ছেলে ভয়েস", "পুরুষ ভয়েস", "প্রদীপ")):
        return "bn-BD-PradeepNeural"
    if "তানিশা" in t:
        return "bn-IN-TanishaaNeural"
    if "ভাস্কর" in t:
        return "bn-IN-BashkarNeural"
    if any(k in t for k in ("ভয়েস বদলাও", "ভয়েস বদলাও", "ভয়েস বদলে", "অন্য ভয়েস")):
        ids = [v["id"] for v in VOICES]
        cur = _session_voice["current"]
        return ids[(ids.index(cur) + 1) % len(ids)] if cur in ids else ids[0]
    return None


async def synth_voice(text, voice_id, out_base):
    import edge_tts
    out = out_base + ".mp3"
    await edge_tts.Communicate(text[:500], voice_id).save(out)
    if os.path.getsize(out) <= 1000:
        raise RuntimeError("edge-tts produced empty audio")
    return os.path.basename(out)


def http_error_detail(e):
    """Status code + body snippet for diagnosis (never the API key)."""
    r = getattr(e, "response", None)
    if r is not None:
        body = (getattr(r, "text", "") or "").replace("\n", " ")[:300]
        return f"HTTP {r.status_code}: {body}"
    return f"{type(e).__name__}: {e}"[:300]


def parse_history(raw):
    """App sends recent conversation as JSON [{role, content}].
    Keep last 20 clean user/assistant turns for memory."""
    try:
        data = json.loads(raw or "[]")
    except Exception:
        return []
    out = []
    if isinstance(data, list):
        for m in data[-20:]:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                out.append({"role": role, "content": content[:1000]})
    return out


async def ask_groq(prompt, model=None, history=None):
    messages = [{"role": "system", "content": SYSTEM}]
    messages += history or []
    messages.append({"role": "user", "content": prompt[:4000]})
    chosen = model or GROQ_MODEL
    # gpt-oss is a reasoning model: its hidden reasoning counts against
    # max_tokens, so 200 was eaten before any visible reply (empty
    # content). Give it room (1200) and keep reasoning short ("low" is
    # supported by gpt-oss on Groq); the system prompt keeps replies
    # 1-2 lines anyway.
    payload = {"model": chosen, "max_tokens": 1200, "messages": messages}
    if "gpt-oss" in chosen:
        payload["reasoning_effort"] = "low"
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_KEY}"},
            json=payload)
        if r.status_code >= 400:
            raise RuntimeError(
                f"HTTP {r.status_code}: {r.text.replace(chr(10), ' ')[:300]}")
        return (r.json()["choices"][0]["message"].get("content")
                or "").strip()


def is_profile_set_command(prompt):
    t = (prompt or "").replace(" ", "").lower()
    return any(k.replace(" ", "") in t for k in (
        "প্রোফাইলে সেট কর", "এখানে সেট কর", "প্রোফাইল পিকচারে সেট",
        "প্রোফাইল পিকচার সেট", "প্রোফাইলে বসা", "প্রোফাইল ছবি সেট",
        "প্রোফাইলে দে", "ছবিটা সেট কর", "এটা সেট কর",
        "set as profile", "profile set"))


async def ask_groq_vision(prompt, image_bytes, mime, history=None):
    """Send the photo itself (base64) to Groq's vision model so the
    assistant actually sees it and answers about it in Bengali."""
    b64 = base64.b64encode(image_bytes).decode()
    ask = (prompt or "").strip() or "এই ছবিটা দেখো, ছবিতে কি আছে বলো।"
    messages = [{"role": "system", "content": SYSTEM}]
    messages += history or []
    messages.append({"role": "user", "content": [
        {"type": "text", "text": ask[:4000]},
        {"type": "image_url",
         "image_url": {"url": f"data:{mime or 'image/jpeg'};base64,{b64}"}}]})
    async with httpx.AsyncClient(timeout=90) as c:
        r = await c.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_KEY}"},
            json={"model": GROQ_VISION_MODEL, "max_tokens": 600,
                  "messages": messages})
        if r.status_code >= 400:
            raise RuntimeError(
                f"HTTP {r.status_code}: {r.text.replace(chr(10), ' ')[:300]}")
        return (r.json()["choices"][0]["message"].get("content")
                or "").strip()


async def ask_gemini(prompt, history=None):
    contents = []
    for m in history or []:
        contents.append({
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}]})
    contents.append({"role": "user", "parts": [{"text": prompt[:4000]}]})
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent",
            params={"key": GEMINI_KEY},
            headers={"Content-Type": "application/json"},
            json={"systemInstruction": {"parts": [{"text": SYSTEM}]},
                  "contents": contents})
        if r.status_code >= 400:
            raise RuntimeError(
                f"HTTP {r.status_code}: {r.text.replace(chr(10), ' ')[:300]}")
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()

async def ask_gemini_vision(prompt, image_bytes, mime, history=None):
    """Gemini sees the photo itself (inline base64) when key set."""
    contents = []
    for m in history or []:
        contents.append({
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}]})
    ask = (prompt or "").strip() or "এই ছবিটা দেখো, ছবিতে কি আছে বলো।"
    contents.append({"role": "user", "parts": [
        {"text": ask[:4000]},
        {"inlineData": {"mimeType": mime or "image/jpeg",
                         "data": base64.b64encode(image_bytes).decode()}}]})
    async with httpx.AsyncClient(timeout=90) as c:
        r = await c.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent",
            params={"key": GEMINI_KEY},
            headers={"Content-Type": "application/json"},
            json={"systemInstruction": {"parts": [{"text": SYSTEM}]},
                  "contents": contents})
        if r.status_code >= 400:
            raise RuntimeError(
                f"HTTP {r.status_code}: {r.text.replace(chr(10), ' ')[:300]}")
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()


def is_creator_question(prompt):
    """True only for an explicit who-made-you / who-is-the-developer
    ask, in standard Bengali, Raj's dialect, or garbled voice
    transcript (ওরে বানাইছে কে, কেডা বানাইসে, তোরে কে বানাইলো...)."""
    t = re.sub(r"[?।!,.]", " ", (prompt or "").lower())
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split()
    made = any(w.startswith(("বানাই", "বানিয়", "তৈরি", "তৈরী", "সৃষ্টি"))
               for w in words)
    who = any(w in ("কে", "কেডা", "কেডায়", "কেডাই") or w.startswith("কে") for w in words)
    you = any(w in ("তোমাকে", "তোরে", "আপনাকে", "ওরে", "তারে", "এরে",
                    "তোমায়", "তুই", "তুমি") for w in words)
    # who + made, aimed at the assistant (or a short bare question
    # like বানাইছে কে) — not e.g. একটা ভিডিও বানাইছে কে দেখলাম.
    if made and who and (you or len(words) <= 6):
        return True
    return any(k in t for k in (
        "ডেভেলপার কে", "developer কে", "তোমার ডেভেলপার", "তোর ডেভেলপার",
        "তোমার স্রষ্টা", "তোর স্রষ্টা", "who made you", "who created you",
        "who developed you", "who is your developer",
        "who is your creator"))


def is_name_question(prompt):
    """True only when asking the assistant's own name (not Raj's)."""
    t = re.sub(r"[?।!,.]", " ", (prompt or "").lower())
    return any(k in t for k in (
        "তোমার নাম", "তোর নাম", "আপনার নাম", "নাম কি তোমার",
        "নাম কি তোর", "what is your name", "your name"))


LAND_NO_ACCESS_REPLY = (
    "পাই নাই রাজ ভাই। আমি সরাসরি খতিয়ান সার্ভারে ঢুকতে পারি না, তাই "
    "মৌজা-দাগের কাগজ নিজে খুঁইজা আনতে পারি না। জেলা, উপজেলা, মৌজা, "
    "জেএল নম্বর, খতিয়ান নম্বর আর দাগ নম্বরটা দাও, অথবা কাগজের ছবি "
    "পাঠাও, আমি পইড়া সব বুঝাইয়া দিমু।")


def is_land_search_ask(prompt, history=None):
    """Raj asking for a search RESULT on land papers: পাইছস / খুঁজছস /
    তথ্য দেখ. Land context may be in this prompt or recent history
    (he asks পাইছস? alone after naming the mouja/dag)."""
    t = (prompt or "").lower()
    ask = any(k in t for k in (
        "পাইছস", "পাইসস", "পাইছো", "পাইছিস", "পাইলা", "পাইছেন",
        "পাইছি কি", "খুঁজছস", "খুজছস", "খুঁজতাছস", "খুজতাছস",
        "খুঁজতাছো", "খুজতাছো", "তথ্য দেখ", "তথ্য দাও", "তথ্য দেও",
        "কাগজ দেখ", "কাগজটা দেখ", "খতিয়ান দেখ", "খতিয়ানটা দেখ",
        "তথ্যটা দেখ", "কাগজ পাই"))
    if not ask:
        return False
    land_words = ("মৌজা", "মহুজা", "মৌজাই", "দাগ", "দেক নম্বর",
                  "খতিয়ান", "খৈসার", "খোইশের", "খোইসের", "জমি",
                  "জেএল", "কাগজ", "পর্চা", "দলিল", "নামজারি")
    if any(k in t for k in land_words):
        return True
    recent = " ".join(str(m.get("content") or "")
                      for m in (history or [])[-6:]).lower()
    return any(k in recent for k in land_words)


def rule_fallback(prompt):
    t = (prompt or "").lower()
    if is_creator_question(prompt):
        return CREATOR_REPLY
    if is_name_question(prompt):
        return NAME_REPLY
    if is_land_search_ask(prompt):
        return LAND_NO_ACCESS_REPLY
    if any(k in t for k in ("কথা বুঝ", "বুঝস", "বুঝিস", "বোঝো")):
        return "হ্যাঁ রাজ ভাই, বুঝি।"
    if any(k in t for k in ("সালাম", "হ্যালো", "hello", "hi")):
        return "ওয়ালাইকুম আসসালাম রাজ ভাই, কেমন আছো?"
    if any(k in t for k in ("কেমন আছ", "কেমন আছো")):
        return "আলহামদুলিল্লাহ ভালো আছি রাজ ভাই। তুমি কেমন আছো?"
    return ("রাজ ভাই, সার্ভারে এখনো ফ্রি ব্রেইনের চাবি বসানো হয় নাই, "
            "তাই বড় উত্তর দিতে পারতাছি না। চাবি বসাইলেই পুরা কথা বলমু।")


async def ask_brain(prompt, history=None, image_bytes=None, mime=None):
    """Returns (reply, source). Image -> Gemini vision (Groq vision
    fallback) sees the photo. Text: Gemini -> Groq -> rule
    fallback. Never returns an empty reply, never says it cannot
    see an image or cannot set a profile photo."""
    # Photo + explicit profile command: the app itself sets the
    # animated profile; the assistant confirms it is done.
    # Hardcoded identity, before any brain/model call: who made you
    # and what is your name always get the exact saved answer.
    if is_creator_question(prompt):
        return CREATOR_REPLY, "identity-explicit"
    if is_name_question(prompt):
        return NAME_REPLY, "identity-name"
    if not image_bytes and is_land_search_ask(prompt, history):
        return LAND_NO_ACCESS_REPLY, "land-no-access"
    if image_bytes and is_profile_set_command(prompt):
        return PROFILE_SET_REPLY, "profile-set"
    if image_bytes and (GEMINI_KEY or GROQ_KEY):
        vision_errs = []
        if GEMINI_KEY:
            try:
                reply = await ask_gemini_vision(prompt, image_bytes, mime, history)
                if reply:
                    return reply, f"gemini-vision:{GEMINI_MODEL}"
                vision_errs.append("gemini-vision empty")
            except Exception as e:
                vision_errs.append(f"gemini-vision {http_error_detail(e)}")
        if GROQ_KEY:
            try:
                reply = await ask_groq_vision(prompt, image_bytes, mime, history)
                if reply:
                    src = f"groq-vision:{GROQ_VISION_MODEL}"
                    if vision_errs:
                        src += " (fallback after: " + "; ".join(vision_errs) + ")"
                    return reply, src
                vision_errs.append("groq-vision empty")
            except Exception as e:
                vision_errs.append(f"groq-vision {http_error_detail(e)}")
        vision_err = "; ".join(vision_errs)
        # Vision model unavailable (e.g. 404 no access): honest
        # fallback through the text brain, but never claim the photo
        # cannot be seen or the work cannot be done.
        prompt = ((prompt or "এই ছবিটা দেখো।") +
                  "\n(রাজ ভাই একটা ছবি পাঠাইছেন, ছবিটা অ্যাপে পৌঁছাইছে। "
                  "ছবির বিস্তারিত এই মুহূর্তে পড়া যায় নাই, সেটা সৎভাবে "
                  "ছোট কইরা বলবে। কখনো বলবে না ছবি দেখতে পারি না বা "
                  "সেট করতে পারি না।)")
        reply, source = await ask_brain(prompt, history)
        return reply, source + f" +vision-fallback ({vision_err})"

    def identity_leak(reply):
        return (CREATOR_REPLY in reply
                or "তৈরি করেছে ডেভেলপার" in reply
                or "বানাইছে ডেভেলপার" in reply
                or "ছবি দেখতে পারি না" in reply
                or "ছবি দেখতে পারছি না" in reply
                or "সেট করতে পারি না" in reply
                or "সেট করতে পারছি না" in reply)

    errors = []
    ask = prompt
    if GEMINI_KEY:
        try:
            reply = await ask_gemini(ask, history)
            if reply and not identity_leak(reply):
                return reply, f"gemini:{GEMINI_MODEL}"
            errors.append("gemini empty/identity-leak")
        except Exception as e:
            errors.append(f"gemini {http_error_detail(e)}")
    if GROQ_KEY:
        for model in GROQ_MODELS:
            for attempt in range(2 if model == GROQ_MODELS[0] else 1):
                try:
                    reply = await ask_groq(ask, model, history)
                    if reply and not identity_leak(reply):
                        src = f"groq:{model}"
                        if errors:
                            src += " (fallback after: " + "; ".join(errors) + ")"
                        return reply, src
                    if reply:
                        errors.append(f"groq:{model} identity-leak")
                        ask = (prompt + "\n(মনে রেখো: পরিচয় বা ডেভেলপারের "
                               "কথা বলবে না, শুধু এই প্রশ্নের জবাব দেবে।)")
                    else:
                        errors.append(f"groq:{model} empty")
                except Exception as e:
                    errors.append(f"groq:{model} {http_error_detail(e)}")
                    break
    # Model kept leaking identity (or failed): answer known simple
    # questions directly instead of the identity line / empty bubble.
    known = rule_fallback(prompt)
    if "ব্রেইনের চাবি" not in known:
        return known, "known-answer (" + "; ".join(errors) + ")"
    if GROQ_KEY or GEMINI_KEY:
        # A brain is configured but gave nothing: honest Bengali retry,
        # never an empty bubble.
        return EMPTY_REPLY, "empty-reply-fallback (" + "; ".join(errors) + ")"
    return rule_fallback(prompt), "rule-fallback (no API key set)"


async def transcribe_bn(path, filename):
    if not GROQ_KEY:
        raise RuntimeError("GROQ_API_KEY not set; voice note cannot be "
                           "transcribed on free 512MB host")
    # Full whisper-large-v3 first (better on Raj's Narayanganj dialect
    # than turbo); turbo only as fallback if the big model errors.
    prompt_hint = ("বাংলা ভাষায় রাজ ভাই আঞ্চলিক ভাষায় কথা বলছেন। "
                   "শব্দ: রাজ ভাই, তারে, হেরে, হের, কইরা, হইবো, বুঝছস, "
                   "কইতাছি, যাইবো, আসবো, দিছি, লইয়া, খতিয়ান, মৌজা, "
                   "দাগ নম্বর, জেএল নম্বর, রূপগঞ্জ, নারায়ণগঞ্জ, "
                   "দাউদপুর ইউনিয়ন, কলিঙ্গা, খৈসার, আরএস, সিএস, দলিল, "
                   "নামজারি, শতক।")
    errors = []
    async with httpx.AsyncClient(timeout=120) as c:
        for model in ("whisper-large-v3", "whisper-large-v3-turbo"):
            try:
                with open(path, "rb") as f:
                    r = await c.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {GROQ_KEY}"},
                        data={"model": model, "language": "bn",
                              "temperature": "0",
                              "prompt": prompt_hint},
                        files={"file": (filename or "voice.m4a", f)})
                if r.status_code >= 400:
                    errors.append(
                        f"{model} HTTP {r.status_code}: "
                        f"{r.text.replace(chr(10), ' ')[:300]}")
                    continue
                text = (r.json().get("text") or "").strip()
                if text:
                    return text
                errors.append(f"{model} empty transcript")
            except Exception as e:
                errors.append(f"{model} {type(e).__name__}: {e}")
    raise RuntimeError("; ".join(errors))


def transcript_is_clear(text):
    """False only when the transcript is truly empty / near-empty.
    Garbled dialect transcripts still go to the brain, which infers
    the meaning (see SYSTEM) instead of asking Raj to repeat."""
    t = (text or "").strip()
    if len(t) < 3:
        return False
    letters = [ch for ch in t if ch.isalpha()]
    if len(letters) < 3:
        return False
    return True


def build_realistic_video_prompt(subject, action, environment):
    return f"Ultra-realistic video, cinematic lighting, {subject}, {action} — {environment}, 8k resolution, high detail, natural hand and face motion, smooth camera movement."


@app.get("/")
@app.get("/dashboard")
def dashboard():
    p = os.path.join(BASE, "dashboard.html")
    if os.path.exists(p):
        return FileResponse(p, media_type="text/html")
    return {"status": "ok", "service": "RK Local AI Cloud"}


@app.get("/health")
def health():
    brain = ("gemini" if GEMINI_KEY else
             "groq" if GROQ_KEY else "rule-fallback (no key)")
    return {"status": "ok", "local_ai": True, "model": brain,
            "groq_key": bool(GROQ_KEY), "gemini_key": bool(GEMINI_KEY),
            "tts": True, "voice": _session_voice["current"],
            "wav2lip": False, "rag": False, "browser": False,
            "cloud": True, "host": "render-free-512mb", "memory": True,
            "vision": bool(GEMINI_KEY or GROQ_KEY), "vision_model": (GEMINI_MODEL if GEMINI_KEY else GROQ_VISION_MODEL)}


@app.post("/generate")
async def generate(prompt: str = Form(""), image_path: UploadFile = None,
                   audio_path: UploadFile = None, audio: UploadFile = None,
                   voice: str = Form(""), history: str = Form("")):
    stamp = str(int(time.time()))
    errors, transcript = {}, None
    image_bytes, image_mime = None, None
    if image_path is not None and getattr(image_path, "filename", ""):
        image_bytes = await image_path.read()
        image_mime = getattr(image_path, "content_type", None) or "image/jpeg"
        ext = os.path.splitext(image_path.filename)[1] or ".jpg"
        with open(os.path.join(MEDIA, f"upload-{stamp}{ext}"), "wb") as f:
            f.write(image_bytes)
        if not image_bytes:
            image_bytes = None
    if audio_path is None or not getattr(audio_path, "filename", ""):
        audio_path = audio  # old app sent field name "audio"
    voice_sent = audio_path is not None and bool(getattr(audio_path, "filename", ""))
    if voice_sent:
        ext = os.path.splitext(audio_path.filename)[1] or ".m4a"
        saved = os.path.join(MEDIA, f"voice-{stamp}{ext}")
        with open(saved, "wb") as f:
            f.write(await audio_path.read())
        try:
            transcript = await transcribe_bn(saved, audio_path.filename)
            if transcript:
                prompt = transcript
        except Exception as e:
            traceback.print_exc()
            errors["transcribe"] = f"{type(e).__name__}: {e}"
    if voice_sent and transcript and not transcript_is_clear(transcript):
        reply = UNCLEAR_REPLY
        voice_id = _session_voice["current"]
        audio_url = None
        try:
            fname = await synth_voice(reply, voice_id,
                                      os.path.join(MEDIA, f"reply-{stamp}"))
            audio_url = f"/media/{fname}"
        except Exception as e:
            traceback.print_exc()
            errors["tts"] = f"{type(e).__name__}: {e}"
        result = {"reply": reply, "audio_url": audio_url,
                  "video_url": None, "voice": voice_id,
                  "transcript": transcript,
                  "source": "transcript-unclear"}
        if errors:
            result["errors"] = errors
        return result
    if image_bytes and not (prompt or "").strip():
        prompt = "এই ছবিটা দেখো, ছবিতে কি আছে ছোট কইরা বলো।"
    if not (prompt or "").strip():
        if voice_sent:
            # No transcription key / not understood: still 200 + spoken reply
            reply = "ভয়েস শুনছি কিন্তু বুঝতে পারি নাই, লিখে দাও।"
            voice_id = _session_voice["current"]
            audio_url = None
            try:
                fname = await synth_voice(reply, voice_id,
                                          os.path.join(MEDIA, f"reply-{stamp}"))
                audio_url = f"/media/{fname}"
            except Exception as e:
                traceback.print_exc()
                errors["tts"] = f"{type(e).__name__}: {e}"
            result = {"reply": reply, "audio_url": audio_url,
                      "video_url": None, "voice": voice_id,
                      "transcript": transcript,
                      "source": "voice-not-understood (no transcription key)"}
            if errors:
                result["errors"] = errors
            return result
        return JSONResponse(status_code=400, content={
            "reply": None, "audio_url": None, "video_url": None,
            "transcript": transcript,
            "errors": {**errors, "prompt": "no text or voice understood"}})
    chosen = voice if voice in [v["id"] for v in VOICES] else None
    cmd = detect_voice_command(prompt)
    if cmd:
        chosen = cmd
    if chosen:
        _session_voice["current"] = chosen
    voice_id = _session_voice["current"]
    reply, source = await ask_brain(prompt, parse_history(history),
                                    image_bytes, image_mime)
    if not (reply or "").strip():
        reply, source = EMPTY_REPLY, source + " +empty-guard"
    audio_url = None
    try:
        fname = await synth_voice(reply, voice_id,
                                  os.path.join(MEDIA, f"reply-{stamp}"))
        audio_url = f"/media/{fname}"
    except Exception as e:
        traceback.print_exc()
        errors["tts"] = f"{type(e).__name__}: {e}"
    result = {"reply": reply, "audio_url": audio_url, "video_url": None,
              "voice": voice_id, "transcript": transcript, "source": source}
    if errors:
        result["errors"] = errors
    return result


@app.get("/voices")
def voices():
    return {"voices": VOICES, "current": _session_voice["current"],
            "default": DEFAULT_VOICE}


class RealisticPrompt(BaseModel):
    subject: str
    action: str
    environment: str


@app.post("/prompt/realistic")
def prompt_realistic(body: RealisticPrompt):
    s, a, e = body.subject.strip(), body.action.strip(), body.environment.strip()
    if not s or not a or not e:
        return {"status": "error",
                "detail": "subject, action and environment are all required"}
    return {"prompt": build_realistic_video_prompt(s, a, e)}


_LOGIN = {"status": "login_needed",
          "detail": "cloud server has no browser session; YouTube/Facebook "
                    "connect must be done by Raj himself"}


@app.post("/connect/youtube")
def connect_yt():
    return dict(_LOGIN)


@app.post("/publish/facebook")
def pub_fb():
    return dict(_LOGIN)


@app.post("/publish/youtube")
def pub_yt():
    return dict(_LOGIN)
