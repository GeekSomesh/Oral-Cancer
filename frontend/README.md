# OralTriage Frontend — Clinical Research Imaging Workbench

Frontend-only React + Vite + TypeScript application for the oral cavity photograph research-triage prototype.

> **Status:** Demo / Mock Mode only. No live FastAPI backend or PyTorch inference is connected in this phase.

## Prerequisites

- **Node.js** 20+ (verified on Node.js v22.17.0 / npm 10.9.2)

## Install & Run

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Test & Build

```powershell
# Run unit & component tests (Vitest + React Testing Library)
npm run test

# Type-check and build production bundle
npm run build
```

## Developer Simulation Controls

During development (`npm run dev`, or with `?dev=1` in preview), click **Dev fixtures (Ctrl+Shift+D)** in the footer (or press `Ctrl+Shift+D`) to inspect or run any of the 6 mock triage scenarios derived from `src/triage.py` and `models/triage_config.json`:
1. `red_high_score`
2. `amber_poor_quality`
3. `amber_not_oral`
4. `amber_uncertain`
5. `amber_unreadable`
6. `green_low_score`

## Future FastAPI Integration

`src/services/triageService.ts` defines the `TriageService` interface, and `src/services/apiTriageService.ts` implements `FastApiTriageService` targeting:
- `GET /health`
- `POST /v1/oral-triage` (`multipart/form-data` with the unmodified original `File` under field `photo`)

Vite dev proxy in `vite.config.ts` already forwards `/v1` and `/health` to `http://127.0.0.1:8000`.
