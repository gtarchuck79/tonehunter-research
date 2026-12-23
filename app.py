
import os
import json
import re

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ddgs import DDGS
from google import genai
from google.genai import types

app = FastAPI(title="ToneHunter AI", version="0.5")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
BACKUP_MODEL = os.getenv("GEMINI_BACKUP_MODEL", "")


@app.get("/")
def home():
    return {
        "app": "ToneHunter AI",
        "status": "live",
        "version": "0.5"
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "ToneHunter AI",
        "version": "0.5",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "primary_model": MODEL,
        "backup_model_configured": bool(BACKUP_MODEL)
    }


def search_web(artist, album, song):

    searches = [
        f'{artist} "{album}" guitar gear recording equipment',
        f'{artist} "{album}" guitar amp pedals pickups interview',
        f'{artist} "{album}" recording studio engineer guitar tone',
        f'{artist} "{album}" guitar cabinet microphone',
        f'{artist} {song} guitar tone equipment',

        f'Neural DSP best plugin for {artist} {album} guitar tone',
        f'Neural DSP amp models channels plugin documentation',
        f'Neural DSP plugin effects signal chain controls manual',
        f'Neural DSP Archetype amp models cabinet microphones',

        f'site:tone3000.com {artist} {album} guitar NAM',
        f'site:tone3000.com {artist} guitar amp profile',
        f'guitar cabinet IR matching {artist} {album}',
    ]

    results = []
    seen = set()

    with DDGS() as ddgs:
        for query in searches:
            try:
                for item in ddgs.text(query, max_results=4):
                    url = item.get("href", "")

                    if url and url not in seen:
                        seen.add(url)

                        results.append({
                            "title": item.get("title", ""),
                            "url": url,
                            "snippet": item.get("body", ""),
                            "search_query": query
                        })

            except Exception:
                continue

    return results


def analyze_with_gemini(artist, album, song, results):

    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise ValueError(
            "Gemini is not configured. Check GEMINI_API_KEY in Render."
        )

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=120000,
            retry_options=types.HttpRetryOptions(
                attempts=4,
                initial_delay=2.0,
                max_delay=20.0,
                exp_base=2.0,
                jitter=1.0,
                http_status_codes=[408, 429, 500, 502, 503, 504]
            )
        )
    )

    source_text = "\n\n".join(
        f"SOURCE {i+1}\n"
        f"TITLE: {r['title']}\n"
        f"URL: {r['url']}\n"
        f"SNIPPET: {r['snippet'][:700]}"
        for i, r in enumerate(results[:25])
    )

    prompt = f"""
You are ToneHunter AI, an expert guitar tone researcher,
recording engineer and virtual guitar rig designer.

TARGET
Artist: {artist}
Album: {album or 'Not specified'}
Song: {song or 'Not specified'}

Research original recorded guitar tones and develop
practical modern recreations.

NEURAL DSP RESEARCH

1. Identify Neural DSP plugins suitable for this tone.
2. Rank the best plugin matches.
3. Identify exact amp model and channel when supported.
4. Identify actual controls and effects in that plugin.
5. Build a complete internal Neural DSP signal chain.
6. Give practical starting settings for gate, compressor,
   overdrive, gain, EQ, presence, depth, cabinet and effects.
7. Never invent controls, models or features.
8. Label unverified settings as suggested starting points.
9. Compare alternative Neural DSP plugins when useful.

SIGNAL CHAIN DATA

Create structured signal chain stages for a visual diagram.
Include stage number, name, equipment, settings, status
(Historical or Suggested), and evidence classification.

Separate historical physical gear from modern virtual chains.

REPORT

Return exactly eight numbered headings:

1. TONE OVERVIEW
Describe gain, attack, sustain, EQ, ambience and playing style.

2. HISTORICAL GEAR
Separate guitars and pickups, amplifiers, cabinets and
speakers, pedals and effects, recording and microphones.

3. EVIDENCE & CONFIDENCE
Separate strong support, reported claims, inferences
and unknowns.

4. RECOMMENDED SIGNAL CHAIN
Give historical equipment where supported and a modern
recreation with practical starting settings.

5. AMP SIM & NAM MATCHES
Include Neural DSP plugin, amp model, channel, internal
effects chain, settings, alternatives and confidence.
Include actual supported NAM profile URLs.

6. CABINET IR MATCHES
Identify actual cabinet IR pages when supported.
Never invent download links.

7. REAPER SETUP
Give an ordered recording chain with practical settings.

8. FINAL TONE RECIPE
Give a concise, usable recreation recipe.

EVIDENCE RULES

Use VERIFIED, REPORTED, INFERRED or UNKNOWN.
Never invent gear, interviews, quotes, sources, controls,
amp models, profile pages or URLs.
Search snippets are leads, not definitive proof.
Distinguish historical equipment from modern substitutes.
Keep paragraphs short and use individual bullet points.

RESEARCH SOURCES

{source_text}

STRUCTURED OUTPUT

Return valid JSON only, with these keys:

{{
  "analysis": "Complete eight-section Markdown report",
  "neural_dsp": {{
    "recommended_plugin": "Plugin name",
    "amp_model": "Exact amp model",
    "channel": "Exact channel",
    "confidence": "VERIFIED, REPORTED, INFERRED or UNKNOWN",
    "alternatives": [],
    "internal_chain": [
      {{
        "stage": 1,
        "name": "Stage name",
        "model": "Actual model",
        "settings": "Starting settings",
        "evidence": "Evidence classification"
      }}
    ],
    "limitations": []
  }},
  "signal_chain": [
    {{
      "stage": 1,
      "name": "Stage name",
      "gear": "Equipment name",
      "settings": "Starting settings",
      "status": "Historical or Suggested",
      "evidence": "Evidence classification"
    }}
  ]
}}

Return JSON only. No Markdown fences.
"""

    models_to_try = [MODEL]

    if BACKUP_MODEL and BACKUP_MODEL != MODEL:
        models_to_try.append(BACKUP_MODEL)

    errors = []

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json"
                }
            )

            raw = response.text or ""

            raw = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                raw.strip()
            )

            data = json.loads(raw)

            if not isinstance(data, dict):
                raise ValueError(
                    "Gemini returned an invalid research format."
                )

            analysis = data.get("analysis", "")

            if not isinstance(analysis, str) or not analysis:
                raise ValueError("Research report was missing.")

            neural_dsp = data.get("neural_dsp", {})
            signal_chain = data.get("signal_chain", [])

            if not isinstance(neural_dsp, dict):
                neural_dsp = {}

            if not isinstance(signal_chain, list):
                signal_chain = []

            return {
                "analysis": analysis,
                "neural_dsp": neural_dsp,
                "signal_chain": signal_chain,
                "model_used": model_name
            }

        except Exception as error:
            errors.append(
                f"{model_name}: {str(error)[:250]}"
            )

    raise RuntimeError(
        "All configured Gemini models failed. "
        + " | ".join(errors)
    )


@app.get("/api/research")
def research(
    artist: str = Query(..., min_length=1),
    album: str = Query("", max_length=150),
    song: str = Query("", max_length=150)
):

    artist = artist.strip()
    album = album.strip()
    song = song.strip()

    results = search_web(artist, album, song)

    try:
        report = analyze_with_gemini(
            artist,
            album,
            song,
            results
        )

        return {
            "ok": True,
            "app": "ToneHunter AI",
            "version": "0.5",
            "subject": f"{artist} {album} {song}".strip(),
            "result_count": len(results),
            "analysis": report["analysis"],
            "neural_dsp": report["neural_dsp"],
            "signal_chain": report["signal_chain"],
            "model_used": report["model_used"],
            "evidence_note": (
                "Search results are research leads. "
                "Verify claims in the linked sources."
            ),
            "results": results,
            "warnings": []
        }

    except Exception as error:

        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "app": "ToneHunter AI",
                "version": "0.5",
                "subject": f"{artist} {album} {song}".strip(),
                "result_count": len(results),
                "analysis": (
                    "AI research is temporarily unavailable. "
                    "Please try again shortly. "
                    f"Details: {str(error)[:500]}"
                ),
                "neural_dsp": {},
                "signal_chain": [],
                "results": results,
                "warnings": ["AI analysis failed."]
            }
        )


@app.post("/api/research")
def research_post(data: dict):

    artist = str(data.get("artist", "")).strip()

    if not artist:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "analysis": "Please provide an artist name.",
                "warnings": ["Artist is required."]
            }
        )

    return research(
        artist=artist,
        album=str(data.get("album", "")),
        song=str(data.get("song", ""))
    )
