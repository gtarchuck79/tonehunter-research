
import os
import json
import re

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from ddgs import DDGS
from google import genai

app = FastAPI(title="ToneHunter AI", version="0.4")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = "gemini-3.8-flash"


@app.get("/")
def home():
    return {
        "app": "ToneHunter AI",
        "status": "live",
        "version": "0.4"
    }


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "ToneHunter AI",
        "version": "0.4",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY"))
    }


def search_web(artist, album, song):

    searches = [
        f'{artist} "{album}" guitar gear recording equipment',
        f'{artist} "{album}" guitar amp pedals pickups interview',
        f'{artist} "{album}" recording studio engineer guitar tone',
        f'{artist} "{album}" guitar cabinet microphone',
        f'{artist} {song} guitar tone equipment',

        # Neural DSP research
        f'Neural DSP best plugin for {artist} {album} guitar tone',
        f'Neural DSP amp models channels plugin documentation',
        f'Neural DSP plugin effects signal chain controls manual',
        f'Neural DSP Archetype amp models cabinet microphones',
        f'Neural DSP plugin presets guitar tone {artist}',

        # NAM and cabinet research
        f'site:tone3000.com {artist} {album} guitar NAM',
        f'site:tone3000.com {artist} guitar amp profile',
        f'guitar cabinet IR matching {artist} {album}',
    ]

    results = []
    seen = set()

    with DDGS() as ddgs:
        for query in searches:
            try:
                for item in ddgs.text(query, max_results=5):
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

    client = genai.Client(api_key=key)

    source_text = "\n\n".join(
        f"SOURCE {i+1}\n"
        f"TITLE: {r['title']}\n"
        f"URL: {r['url']}\n"
        f"SNIPPET: {r['snippet']}"
        for i, r in enumerate(results[:45])
    )

    prompt = f"""
You are ToneHunter AI, an expert guitar tone researcher,
recording engineer and virtual guitar rig designer.

TARGET
Artist: {artist}
Album: {album or 'Not specified'}
Song: {song or 'Not specified'}

Your job is to research the original recorded guitar tone
and develop practical modern recreations.

IMPORTANT:
Research Neural DSP products as a major part of this task.

NEURAL DSP RESEARCH

1. Identify the Neural DSP plugins that could recreate
   the target guitar tone.

2. Rank the best plugin matches.

3. Identify the exact amp model and channel within
   the recommended plugin.

4. Identify the actual controls and effects available
   in that plugin.

5. Build a complete internal Neural DSP signal chain.

6. Include practical starting settings for:
   - Input gate
   - Compressor
   - Overdrive or boost
   - Amp gain
   - Bass
   - Midrange
   - Treble
   - Presence
   - Depth or resonance, if available
   - Cabinet
   - Speaker
   - Microphone
   - Microphone position
   - Post-processing effects

7. Never invent controls or amp models.
   Only recommend features supported by the actual plugin.

8. If the exact plugin configuration cannot be verified,
   clearly label it as a suggested starting point.

9. Compare alternative Neural DSP plugins when useful.

SIGNAL CHAIN GRAPHIC DATA

Create a structured signal chain that can be displayed
as a visual diagram on the ToneHunter website.

Include:
- Stage number
- Equipment or plugin name
- Specific model
- Settings
- Historical or suggested status
- Evidence classification

Separate physical gear chains from virtual plugin chains
when they differ.

RESEARCH REPORT

Return exactly eight numbered headings:

1. TONE OVERVIEW
Describe gain, attack, sustain, EQ, ambience and playing style.

2. HISTORICAL GEAR
Separate:
Guitars & pickups
Amplifiers
Cabinets & speakers
Pedals & effects
Recording & microphones

3. EVIDENCE & CONFIDENCE
Separate:
Strong support
Reported claims
Inferences
Unknowns

4. RECOMMENDED SIGNAL CHAIN
Give the original historical chain where supported
and a modern recreation with practical settings.

5. AMP SIM & NAM MATCHES
Include a dedicated Neural DSP subsection:
Best plugin match
Exact amp model and channel
Internal effects chain
Suggested settings
Alternative plugins
Limitations and confidence

Then include NAM profile matches and actual supported URLs.

6. CABINET IR MATCHES
Identify actual matching cabinet IR pages when supported.
Never invent download links.

7. REAPER SETUP
Give an ordered recording chain with practical settings.

8. FINAL TONE RECIPE
Give a concise, usable recreation recipe.

EVIDENCE RULES

Use these labels:
VERIFIED
REPORTED
INFERRED
UNKNOWN

Never invent equipment, interviews, quotes, sources,
product features, amp models, profile pages or URLs.

Search snippets are research leads, not definitive proof.

Distinguish original historical equipment from modern
substitutes.

Keep the report mobile-friendly.
Use short paragraphs and individual bullet points.
Avoid giant blocks of text.

RESEARCH SOURCES

{source_text}

STRUCTURED OUTPUT

After the report, return a JSON object with these keys:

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

Return valid JSON only.
Do not surround the JSON with Markdown fences.
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )

    raw = response.text or ""

    raw = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw.strip()
    )

    data = json.loads(raw)

    if not isinstance(data, dict):
        raise ValueError("Gemini returned an invalid research format.")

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
        "signal_chain": signal_chain
    }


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
            "version": "0.4",
            "subject": f"{artist} {album} {song}".strip(),
            "result_count": len(results),
            "analysis": report["analysis"],
            "neural_dsp": report["neural_dsp"],
            "signal_chain": report["signal_chain"],
            "evidence_note": (
                "Search results are research leads. "
                "Verify claims in the linked sources."
            ),
            "results": results,
            "warnings": []
        }

    except Exception as error:

        return {
            "ok": False,
            "app": "ToneHunter AI",
            "version": "0.4",
            "subject": f"{artist} {album} {song}".strip(),
            "result_count": len(results),
            "analysis": (
                "AI research could not be completed. "
                f"Error: {str(error)[:300]}"
            ),
            "neural_dsp": {},
            "signal_chain": [],
            "results": results,
            "warnings": ["AI analysis failed."]
        }


@app.post("/api/research")
def research_post(data: dict):

    artist = str(data.get("artist", "")).strip()

    if not artist:
        return {
            "ok": False,
            "analysis": "Please provide an artist name.",
            "warnings": ["Artist is required."]
        }

    return research(
        artist=artist,
        album=str(data.get("album", "")),
        song=str(data.get("song", ""))
    )
