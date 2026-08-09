# ReturnIQ

ReturnIQ is an API-first return decision intelligence platform that helps merchants verify, analyze, and manage product returns.

## Repository Structure

- `backend/` — FastAPI backend with database models, evidence upload support, returns workflow, analytics, and reporting.
- `frontend/` — Vite + React TypeScript merchant dashboard and customer portal UI.
- `ai-engine/` — Standalone image matching engine using CLIP embeddings for visual product verification.

## Key Features

- Merchant return and evidence review workflows
- AI-driven evidence matching and risk scoring
- Analytics dashboards and report generation
- Configurable merchant settings and review history

## Getting Started

### Backend

1. Create a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\\.venv\\Scripts\\Activate.ps1
   ```
2. Install backend dependencies:
   ```powershell
   pip install -r backend/requirements.txt
   ```
3. Start the API:
   ```powershell
   uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
   ```
4. Open the API documentation at `http://localhost:8000/docs`.

### Frontend

1. Install Node dependencies:
   ```powershell
   cd frontend
   npm install
   ```
2. Start the dev server:
   ```powershell
   npm run dev
   ```
3. Access the application at `http://localhost:5173`.

### AI Engine

The `ai-engine` package provides a visual matching engine for return evidence verification.

1. Navigate to `ai-engine`.
2. Create and activate a Python virtual environment.
3. Install Python dependencies.
4. Run the CLI matcher with an image path.

## Notes

- `backend/returniq.db` is used for local development and should be handled carefully.
- `backend/uploads/` stores evidence assets that are mounted by the backend at `/uploads`.
- `backend/.gitignore` ignores local Python caches and database files.
