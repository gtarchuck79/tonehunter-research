# ToneHunter AI Research Backend

## Render configuration
- Runtime: Python 3
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Root directory: leave blank

## Test after deployment
- `/api/health`
- `/api/research?artist=Billy%20Corgan&album=Siamese%20Dream`

Search results are research leads, not verified gear claims. Public search access may be rate-limited or blocked. This prototype does not require a paid search API key.

## Endpoints
- GET `/api/health`
- GET `/api/research?artist=...&album=...&song=...`
- POST `/api/research` with JSON body
