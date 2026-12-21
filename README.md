# RK Local AI — free cloud server (Render)

HF Docker Spaces are paid now. Best truly-free host checked 2026-12-20:
Render free web service — 512MB RAM, 0.1 CPU, 750 instance-hours/month,
sleeps after 15 min idle, wakes in about 1 minute.
Server is lightweight (no torch): brain + voice-note transcription via
free APIs, human Bengali voices via edge-tts.

## Brain keys (free, no card)
- GROQ_API_KEY — console.groq.com, Free plan, no payment method.
  Chat openai/gpt-oss-20b + whisper-large-v3-turbo.
  Limits from 2026-12-14: about 10 req/min, 100 req/day per model.
- GEMINI_API_KEY — aistudio.google.com/apikey, free tier, no card.
  Fallback brain. Free-tier prompts may improve Google products.
- No key: honest rule/template Bengali fallback only, labelled in source.

## Deploy steps for Raj (one time)
1. github.com sign in, create repo rk-local-ai, upload this cloud/ files.
2. render.com sign up with GitHub (free).
3. New > Blueprint (render.yaml) or Web Service, Docker, Free instance.
4. Environment: add GROQ_API_KEY (and GEMINI_API_KEY if made).
5. Deploy. URL like https://rk-local-ai.onrender.com
6. Test /health, put base URL in Android app Server URL.

First reply after 15 min idle slow (wake about 1 minute) — free limit.
Talking video not in cloud; reply + human voice only.
