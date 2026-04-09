"""
FastAPI backend for the Model Adaptation Dashboard.

Endpoints
---------
GET  /                   - serve the dashboard HTML
GET  /api/status         - current system status (models available, dataset info)
GET  /api/results        - all experiment results from the tracker log
GET  /api/predictions/{label} - predictions for a model label
GET  /api/analysis       - error analysis report (base vs best available model)
GET  /api/dataset/stats  - dataset statistics
POST /api/run/{mode}     - trigger a pipeline run (eval / sft / distill / compare)
GET  /api/run/{job_id}   - poll job status

Run:
    python app/server.py
or:
    uvicorn app.server:app --reload --port 8000
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

# Load .env before anything else so ANTHROPIC_API_KEY is available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request

from configs.config_loader import load_config

app = FastAPI(title="Model Adaptation Dashboard", version="1.0")

# Static + templates
STATIC_DIR = Path(__file__).parent / "static"
TEMPLATE_DIR = Path(__file__).parent / "templates"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# In-memory job store
_jobs: Dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Optional[list | dict]:
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _cfg():
    return load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/status")
async def status():
    cfg = _cfg()
    exp_dir = PROJECT_ROOT / cfg.experiment.results_dir
    data_dir = PROJECT_ROOT / "data"

    dataset_exists = (data_dir / "raw" / "dataset.json").exists()
    train_exists = (data_dir / "processed" / "train.json").exists()
    val_exists = (data_dir / "processed" / "val.json").exists()
    distilled_exists = (data_dir / "distilled" / "distilled_dataset.json").exists()

    models_available = []
    for label in ["base", "sft", "distilled"]:
        if label == "base":
            models_available.append("base")
        else:
            pred_file = exp_dir / f"{label}_predictions.json"
            if pred_file.exists():
                models_available.append(label)

    dataset_info = {}
    if dataset_exists:
        ds = _load_json(data_dir / "raw" / "dataset.json")
        if ds:
            cats = Counter(e.get("sub_category", e.get("task_type", "?")) for e in ds)
            dataset_info = {
                "total": len(ds),
                "categories": dict(cats),
                "train_size": len(_load_json(data_dir / "processed" / "train.json") or []),
                "val_size": len(_load_json(data_dir / "processed" / "val.json") or []),
            }

    return {
        "student_model": cfg.model.name,
        "teacher_model": cfg.teacher.model_id,
        "dataset_ready": dataset_exists and train_exists and val_exists,
        "distilled_data_ready": distilled_exists,
        "models_evaluated": models_available,
        "dataset_info": dataset_info,
    }


@app.get("/api/results")
async def results():
    cfg = _cfg()
    log_path = PROJECT_ROOT / cfg.experiment.log_file
    runs = _load_json(log_path) or []

    # Attach comparison data if available
    comparison_path = PROJECT_ROOT / cfg.experiment.results_dir / "comparison.json"
    comparison = _load_json(comparison_path)

    return {
        "runs": runs,
        "comparison": comparison,
    }


@app.get("/api/predictions/{label}")
async def predictions(label: str):
    cfg = _cfg()
    exp_dir = PROJECT_ROOT / cfg.experiment.results_dir
    path = exp_dir / f"{label}_predictions.json"
    if not path.exists():
        raise HTTPException(404, f"No predictions found for model '{label}'")
    data = _load_json(path)
    return {"label": label, "predictions": data}


@app.get("/api/analysis")
async def analysis():
    cfg = _cfg()
    exp_dir = PROJECT_ROOT / cfg.experiment.results_dir
    base_path = exp_dir / "base_predictions.json"

    if not base_path.exists():
        raise HTTPException(404, "Base model predictions not found. Run --mode eval first.")

    # Pick best available model: distilled > sft
    model_label = None
    for candidate in ["distilled", "sft"]:
        if (exp_dir / f"{candidate}_predictions.json").exists():
            model_label = candidate
            break

    if not model_label:
        raise HTTPException(404, "No trained model predictions found. Run training first.")

    model_path = exp_dir / f"{model_label}_predictions.json"

    try:
        from evals.error_analyzer import ErrorAnalyzer
        analyzer = ErrorAnalyzer(str(base_path), str(model_path), model_label)
        report = analyzer.run()
        return report
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/dataset/stats")
async def dataset_stats():
    data_dir = PROJECT_ROOT / "data"
    ds = _load_json(data_dir / "raw" / "dataset.json")
    if not ds:
        raise HTTPException(404, "Dataset not found. Run scripts/generate_extraction_dataset.py first.")

    cats = Counter(e.get("sub_category", "?") for e in ds)
    diffs = Counter(e.get("difficulty", "?") for e in ds)
    return {
        "total": len(ds),
        "by_category": dict(cats),
        "by_difficulty": dict(diffs),
        "sample": ds[:3],
    }


@app.get("/api/run/{job_id}/status")
async def job_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    return _jobs[job_id]


@app.post("/api/run/{mode}")
async def run_pipeline(mode: str, method: str = "sft", skip_teacher: bool = True):
    """
    Trigger a pipeline run in a background thread.
    Returns a job_id for polling.
    """
    valid_modes = {"eval", "sft", "distill", "compare", "full"}
    if mode not in valid_modes:
        raise HTTPException(400, f"Invalid mode. Choose from: {valid_modes}")

    job_id = str(uuid.uuid4())[:8]
    _jobs[job_id] = {"status": "queued", "mode": mode, "log": [], "started_at": time.time()}

    def _run():
        _jobs[job_id]["status"] = "running"
        try:
            cmd = [sys.executable, str(PROJECT_ROOT / "main.py"), "--mode"]

            if mode == "sft":
                cmd += ["train", "--method", "sft"]
            elif mode == "distill":
                cmd += ["train", "--method", "distill"]
                if skip_teacher:
                    cmd.append("--skip-teacher")
            elif mode == "eval":
                cmd += ["eval"]
            elif mode == "compare":
                cmd += ["compare"]
            else:
                cmd += [mode]

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(PROJECT_ROOT),
            )
            for line in proc.stdout:
                _jobs[job_id]["log"].append(line.rstrip())
            proc.wait()
            _jobs[job_id]["status"] = "done" if proc.returncode == 0 else "failed"
            _jobs[job_id]["return_code"] = proc.returncode
        except Exception as e:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(e)
        _jobs[job_id]["finished_at"] = time.time()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    _jobs[job_id]["thread_id"] = t.ident

    return {"job_id": job_id, "status": "queued", "mode": mode}


@app.get("/api/jobs")
async def list_jobs():
    return [
        {k: v for k, v in job.items() if k not in ("log",)}
        for job in _jobs.values()
    ]


@app.get("/api/jobs/{job_id}/log")
async def job_log(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    return {"log": _jobs[job_id].get("log", [])}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=False)
