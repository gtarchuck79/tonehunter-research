import os
from typing import Optional
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ddgs import DDGS

app = FastAPI(title="ToneHunter AI Research API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

class ResearchRequest(BaseModel):
    artist: Optional[str] = ""
    album: Optional[str] = ""
    song: Optional[str] = ""

@app.get("/")
def home():
    return {"ok": True, "app": "ToneHunter AI", "version": "0.1.0",
            "endpoints": ["/api/health", "/api/research?artist=...&album=..."],
            "note": "Search results are leads, not verified equipment claims."}

@app.get("/api/health")
def health():
    return {"ok": True, "app": "ToneHunter AI", "version": "0.1.0"}

def research(artist: str, album: str, song: str):
    subject = " ".join(x for x in [artist, album, song] if x).strip()
    if not subject:
        return {"ok": False, "error": "Enter an artist, album, or song."}
    queries = [
        f'"{subject}" guitar gear amp pedals interview',
        f'"{subject}" guitar recording equipment studio',
        f'"{subject}" guitar tone rig settings',
        f'site:tone3000.com {subject} NAM guitar capture',
        f'{subject} guitar cabinet impulse response IR'
    ]
    results, errors, seen = [], [], set()
    try:
        with DDGS() as ddgs:
            for q in queries:
                try:
                    for item in ddgs.text(q, max_results=8):
                        url = item.get("href") or item.get("url") or ""
                        if not url or url in seen:
                            continue
                        seen.add(url)
                        results.append({"title": item.get("title") or "", "url": url,
                                        "snippet": item.get("body") or "", "search_query": q})
                except Exception as exc:
                    errors.append(str(exc)[:300])
    except Exception as exc:
        errors.append(str(exc)[:300])
    return {"ok": bool(results), "app": "ToneHunter AI", "version": "0.1.0",
            "subject": subject, "result_count": len(results),
            "evidence_note": "These are search leads. Confirm gear claims against linked sources; snippets are not proof.",
            "results": results, "warnings": errors[:5]}

@app.get("/api/research")
def research_get(artist: str = Query(default=""), album: str = Query(default=""),
                 song: str = Query(default="")):
    return research(artist.strip(), album.strip(), song.strip())

@app.post("/api/research")
def research_post(payload: ResearchRequest):
    return research((payload.artist or "").strip(), (payload.album or "").strip(),
                    (payload.song or "").strip())
