
import os
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from ddgs import DDGS
from google import genai

app = FastAPI(title="ToneHunter AI", version="0.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = "gemini-3.8-flash"


@app.get("/")
def home():
    return {"app": "ToneHunter AI", "status": "live"}


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "ToneHunter AI",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY"))
    }


def search_web(artist, album, song):
    subject = f"{artist} {album} {song}".strip()
    searches = [
        f'{artist} "{album}" guitar gear recording equipment',
        f'{artist} "{album}" guitar amp pedals pickups interview',
        f'{artist} "{album}" recording studio engineer guitar tone',
        f'{artist} "{album}" guitar cabinet microphone',
        f'{artist} {song} guitar tone equipment',
        f'site:tone3000.com {artist} {album} guitar NAM',
        f'site:tone3000.com {artist} guitar amp profile',
        f'guitar cabinet IR matching {artist} {album}'
    ]

    results = []
    seen = set()

    with DDGS() as ddgs:
        for query in searches:
            try:
                found = ddgs.text(query, max_results=5)
                for item in found:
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

    return subject, results


def analyze_with_gemini(artist, album, song, results):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return "Gemini is not configured. Check the GEMINI_API_KEY setting in Render."

    client = genai.Client(api_key=key)

    source_text = "\n\n".join([
        f"TITLE: {r['title']}\nURL: {r['url']}\n"
        f"SNIPPET: {r['snippet']}"
        for r in results[:30]
    ])

    prompt = f"""
You are ToneHunter AI, a specialist guitar tone researcher.

RESEARCH TARGET:
Artist: {artist}
Album: {album}
Song: {song or "Not specified"}

Use the research snippets below to build a practical guitar tone report.

IMPORTANT RULES:
- Never invent gear, interviews, quotes, or sources.
- Separate directly supported facts from uncertain claims.
- Label claims as VERIFIED, REPORTED, INFERRED, or UNKNOWN.
- A search result snippet is not proof by itself.
- Include source URLs beside relevant claims.
- If exact equipment is unknown, say so.
- Offer realistic alternatives when exact gear cannot be established.
- Do not pretend a Tone3000 NAM profile or IR exists unless a result supports it.
- Make the recommendations useful to a guitarist recreating the sound.

PROVIDE THESE SECTIONS:

1. TONE OVERVIEW
Describe the guitar sound and its important characteristics.

2. HISTORICAL GEAR FINDINGS
Guitars, pickups, amps, cabinets, speakers, pedals, microphones and recording techniques.
Give each finding an evidence label and source URL.

3. CONFIDENCE AND UNKNOWNS
Explain what is supported, what is uncertain, and what remains unknown.

4. RECOMMENDED SIGNAL CHAIN
Build a practical chain in signal order:
Guitar -> pedals -> amp -> cabinet/IR -> effects.
Explain settings and why each item is included.
Clearly distinguish historical equipment from suggested substitutes.

5. NAM AND CABINET IR SEARCH
Suggest specific search terms and matching characteristics for Neural Amp Modeler profiles and cabinet IRs.
Prioritize Tone3000.
Do not invent download links or claim a match was verified if it was not.

6. REAPER IMPLEMENTATION
Give practical steps for recreating the suggested tone in Reaper.

7. FINAL RECOMMENDATION
Give the best practical setup using available evidence.

RESEARCH RESULTS:
{source_text}
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )
    return response.text or "Gemini returned an empty analysis."


@app.get("/api/research")
def research(
    artist: str = Query(..., min_length=1),
    album: str = Query("", max_length=150),
    song: str = Query("", max_length=150)
):
    subject, results = search_web(artist, album, song)

    try:
        analysis = analyze_with_gemini(
            artist, album, song, results
        )
    except Exception as error:
        analysis = (
            "AI analysis could not be completed. "
            "Check the Gemini API key and Render logs. "
            f"Error: {str(error)[:300]}"
        )

    return {
        "ok": True,
        "app": "ToneHunter AI",
        "version": "0.2",
        "subject": subject,
        "result_count": len(results),
        "analysis": analysis,
        "evidence_note": (
            "Search results are research leads. "
            "Gear claims must be evaluated by evidence."
        ),
        "results": results,
        "warnings": []
    }


@app.post("/api/research")
def research_post(data: dict):
    return research(
        artist=data.get("artist", ""),
        album=data.get("album", ""),
        song=data.get("song", "")
    )
