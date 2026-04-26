"""
Radiology relevant-priors prediction API.
POST /predict — accepts challenge JSON, returns predictions.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from classifier import predict_relevant

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Radiology Relevant Priors API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/predict")
def predict_get() -> dict:
    """Health-check shim — evaluator browser check hits GET before POST."""
    return {"status": "ok", "method": "POST required for predictions"}


@app.post("/predict")
async def predict(request: Request) -> JSONResponse:
    body: dict[str, Any] = await request.json()
    t0 = time.perf_counter()

    cases      = body.get("cases", [])
    challenge  = body.get("challenge_id", "unknown")
    total_prior = sum(len(c.get("prior_studies", [])) for c in cases)
    log.info("challenge=%s cases=%d priors=%d", challenge, len(cases), total_prior)

    predictions: list[dict] = []
    for case in cases:
        case_id   = case["case_id"]
        curr      = case["current_study"]
        cdesc     = curr["study_description"]
        cdate     = curr.get("study_date", "")

        prior_studies_raw = case.get("prior_studies", [])
        prior_inputs = [
            {
                "description":  p["study_description"],
                "study_date":   p.get("study_date", ""),
                "current_date": cdate,
            }
            for p in prior_studies_raw
        ]

        results = predict_relevant(cdesc, prior_inputs)

        for p, is_relevant in zip(prior_studies_raw, results):
            predictions.append(
                {
                    "case_id":               case_id,
                    "study_id":              p["study_id"],
                    "predicted_is_relevant": bool(is_relevant),
                }
            )

    elapsed = time.perf_counter() - t0
    log.info("responded predictions=%d elapsed=%.3fs", len(predictions), elapsed)
    return JSONResponse(content={"predictions": predictions})
