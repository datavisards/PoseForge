# Cricomentary

Cricomentary is a cricket batting analysis workspace with:

- a React + Three.js frontend for frame review, 3D skeleton/mesh visualization, and metric feedback
- a FastAPI-based processing backend (SAM-3D workflow) for video upload, person tracking, frame extraction, and model/joint serving

The frontend expects a backend API that exposes people, frames, meshes, and joints data in real time after upload.

## Repository docs

- Frontend setup and architecture: [frontend/README.md](frontend/README.md)
- Backend setup and API details: [backend/README.md](backend/README.md)

## Quick start

### 1) Frontend

```bash
npm install
```

Create a root `.env` file:

```env
REACT_APP_API_BASE=http://localhost:7680
# Optional alternative key used in Analysis.js:
# REACT_APP_NGROK_CHANNEL=https://your-ngrok-url.ngrok-free.app

# Optional for AI suggestions/chat in Analysis:
# GEMINI_API_KEY=your_server_side_gemini_key
```

Run:

```bash
npm start
```

App URL: `http://localhost:3000`

### 2) Backend

The current backend workflow is notebook-first and stored in `sam3d_fastapi (1).py` (Colab-exported script).

See [backend/README.md](backend/README.md) for:

- Colab/GPU setup
- local FastAPI serving options
- API contract expected by the frontend

## Frontend-to-backend API contract

The frontend calls these endpoints:

- `POST /upload` - upload a video and trigger processing
- `GET /people` - list tracked people IDs (e.g., `person_000`)
- `GET /person/{pid}` - list model frame files for one person
- `GET /person/{pid}/joints` - per-frame joints timeline
- `GET /models/{pid}/{filename}` - serve `.glb` for a specific frame
- `GET /frames/{filename}` - serve source frame images

## Current structure

```text
.
├── src/                    # React frontend source
├── public/                 # Static assets
├── build/                  # Production build output
├── sam3d_fastapi (1).py    # Colab-exported backend workflow script
├── frontend/README.md      # Frontend documentation
├── backend/README.md       # Backend documentation
└── README.md               # This file
```

## Notes

- `src/Analysis.js` is the primary UI route and contains the most complete viewer/editor workflow.
- Legacy files (`src/Landing.js`, `src/Gallery.js`, `src/Viewer.js`) are still present but are not currently routed by `src/App.js`.
