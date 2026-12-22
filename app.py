import os
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from ddgs import DDGS
from google import genai

app = FastAPI(title="ToneHunter AI", version="0.3")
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
    return {"ok": True, "app": "ToneHunter AI", "gemini_configured": bool(os.getenv("GEMINI_API_KEY"))}


def search_web(artist, album, song):
    searches = [
        f'{artist} "{album}" guitar gear recording equipment',
        f'{artist} "{album}" guitar amp pedals pickups interview',
        f'{artist} "{album}" recording studio engineer guitar tone',
        f'{artist} "{album}" guitar cabinet microphone',
        f'{artist} {song} guitar tone equipment',
        f'site:tone3000.com {artist} {album} guitar NAM',
        f'site:tone3000.com {artist} guitar amp profile',
        f'guitar cabinet IR matching {artist} {album}',
    ]
    results, seen = [], set()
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
                            "search_query": query,
                        })
            except Exception:
                continue
    return results


def analyze_with_gemini(artist, album, song, results):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return "Gemini is not configured. Check GEMINI_API_KEY in Render."
    client = genai.Client(api_key=key)
    source_text = "\n\n".join(
        f"SOURCE {i+1}\nTITLE: {r['title']}\nURL: {r['url']}\nSNIPPET: {r['snippet']}"
        for i, r in enumerate(results[:30])
    )
    prompt = f"""
You are ToneHunter AI, a careful guitar-tone research analyst.

TARGET
Artist: {artist}
Album: {album or 'Not specified'}
Song: {song or 'Not specified'}

Create a polished, easy-to-scan report. The report will be displayed in separate mobile tabs.
Do NOT write a wall of text. Follow the exact formatting rules below.

FORMATTING RULES (IMPORTANT)
- Use exactly these eight numbered section headings, each on its own line, in this exact order.
- Leave a blank line between every paragraph, item, and heading.
- Keep paragraphs to 2 sentences maximum.
- Prefer short bullet points over prose.
- For gear, create one compact item per piece of equipment using this format:
  **Item name**
  - Role: ...
  - Evidence: VERIFIED / REPORTED / INFERRED / UNKNOWN
  - Why it matters: one short sentence.
  - Source: full URL (only if a source supports it)
- Never combine multiple pieces of gear into one paragraph.
- If a category has no reliable evidence, say so in one short bullet. Do not fill space with guesses.
- Keep the whole report concise and practical. No giant paragraphs.

1. TONE OVERVIEW
Give 3-5 short bullets describing the sound: gain, attack, sustain, EQ character, ambience, playing approach.

2. HISTORICAL GEAR
Separate subheadings for Guitars & pickups, Amplifiers, Cabinets & speakers, Pedals & effects, Recording & microphones. Use one compact item per claim in the format above. Clearly label uncertainty.

3. EVIDENCE & CONFIDENCE
Use short bullets grouped into Strong support, Reported claims, Inferences, and Unknowns. Explain that search snippets alone are not definitive proof.

4. RECOMMENDED SIGNAL CHAIN
Show a numbered signal path with one line per stage. For each stage give a practical starting setting and mark whether it is historical or a suggested substitute.

5. NAM PROFILE MATCHES
List actual NAM profile pages only when a source URL supports them. Each match gets its own item: Profile, amp/model, match reason, confidence, source URL. If none are verified, provide search phrases instead and say no verified match was found. Never invent links.

6. CABINET IR MATCHES
List actual IR pages only when supported by a source URL. Include speaker, cabinet, mic, and mix details only when supported. Otherwise provide a short search target, not a fake result.

7. REAPER SETUP
Give a simple ordered plugin/track chain and concise starting settings. Distinguish generic suggestions from historically documented studio gear.

8. FINAL TONE RECIPE
Give a concise practical recipe: guitar/pickup, gain source, EQ priorities, cabinet/IR target, effects, and one adjustment to make by ear.

EVIDENCE RULES
- Never invent gear, interviews, quotes, sources, profile pages, or download links.
- Label every historical claim VERIFIED, REPORTED, INFERRED, or UNKNOWN.
- A search snippet is a lead, not proof. Be conservative.
- Distinguish historically documented equipment from modern substitutes.
- If information is unavailable, state that plainly.
- Cite source URLs directly beside the supported claim.

RESEARCH RESULTS
{source_text}
"""
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text or "Gemini returned an empty analysis."


@app.get("/api/research")
def research(
    artist: str = Query(..., min_length=1),
    album: str = Query("", max_length=150),
    song: str = Query("", max_length=150),
):
    results = search_web(artist, album, song)
    try:
        analysis = analyze_with_gemini(artist, album, song, results)
    except Exception as error:
        analysis = f"AI analysis could not be completed. Error: {str(error)[:300]}"
    return {
        "ok": True,
        "app": "ToneHunter AI",
        "version": "0.3",
        "subject": f"{artist} {album} {song}".strip(),
        "result_count": len(results),
        "analysis": analysis,
        "evidence_note": "Search results are research leads. Verify claims in the linked sources.",
        "results": results,
        "warnings": [],
    }


@app.post("/api/research")
def research_post(data: dict):
    return research(
        artist=data.get("artist", ""),
        album=data.get("album", ""),
        song=data.get("song", ""),
    )
