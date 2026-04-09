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
- Backend API running and reachable

## Setup

From repository root:

```bash
npm install
```

Create `.env` in the repository root:

```env
# Required: backend base URL
#1. Running on local server
REACT_APP_API_BASE=http://localhost:7680
#or
#2. Running on Colab/Jupyter Notebook
# REACT_APP_NGROK_CHANNEL=https://your-ngrok-url.ngrok-free.app
# REACT_APP_GROQ_API_KEY=your_groq_api_key
```

## Run

```bash
npm start
```

Frontend runs at `http://localhost:3000`.

## Build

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

- If you see a missing API error in Analysis, verify `.env` and restart `npm start`.
- If CORS errors appear, enable CORS in FastAPI backend.
- If models/frames fail to load, verify backend paths and that processing completed successfully after upload.
