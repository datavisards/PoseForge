# Frontend (React + Three.js)

This frontend provides the interactive cricket analysis UI:

- upload workflow and person selection
- frame-by-frame replay
- 3D model and skeleton visualization
- built-in + custom batting metrics
- skeleton edit mode with undo/redo
- optional AI-assisted editing/suggestions via Groq

## Tech stack

- React (Create React App)
- React Router
- Three.js (`three`, `GLTFLoader`)
- LangChain + Groq client libraries

## Location of source code

- Main app routing: `src/App.js`
- Main analysis experience: `src/Analysis.js`
- App bootstrap: `src/index.js`

## Prerequisites

- Node.js 18+
- npm 9+
- Python 3.9+ (AI backend, `server.py`, uses LiteLLM)
- Backend API running and reachable

## Setup

From repository root:

```bash
cd frontend
npm install
pip install -r requirements.txt
```

Create `.env` in the `frontend/` directory:

```env
# Required: backend base URL
#1. Running on local server
REACT_APP_API_BASE=http://localhost:7680
#or
#2. Running on Colab/Jupyter Notebook
REACT_APP_NGROK_CHANNEL=https://your-ngrok-url.ngrok-free.app
```

The AI key and model are not in `.env`: after you pick an example the app asks for `API_KEY` and `MODEL` (a LiteLLM model string such as `groq/openai/gpt-oss-120b` or `openai/gpt-4o-mini`). To change them later, click **API settings** next to Video Details.

## Run

From `frontend/`:

```bash
npm start
```

Frontend runs at `http://localhost:3000`.

## Build

From `frontend/`:

```bash
npm run build
```

Production files are generated under `build/`.

## API endpoints expected by frontend

The UI expects the backend to expose:

- `POST /upload`
- `GET /people`
- `GET /person/{pid}`
- `GET /person/{pid}/joints`
- `GET /models/{pid}/{filename}`
- `GET /frames/{filename}`

## Troubleshooting

- If suggestions or chat say "API not configured", set the key and model under **API settings**.
- If CORS errors appear, enable CORS in FastAPI backend.
- If models/frames fail to load, verify backend paths and that processing completed successfully after upload.
