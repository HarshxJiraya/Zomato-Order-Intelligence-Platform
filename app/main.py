"""FastAPI serving application for ETA prediction, cancellation risk, and policy support QA."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import Any, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field, field_validator

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from app.assistant import (
    REFUSAL_TEXT,
    answer_with_details,
    resolve_best_retriever,
    resolve_similarity_threshold,
)
from app.llm import resolve_llm_provider
from app.retrieval import resolve_embedding_provider
from guardrails.input_guard import check_harmful_content, check_injection_level1, check_prompt_injection
from guardrails.output_guard import sanitize_output
from mlops.monitoring import PredictionMonitor
from src.serving import get_feature_metadata, load_serving_bundle, order_payload_to_dataframe


class OrderPredictionRequest(BaseModel):
    """Validated order-time payload matching Part B leak-free training inputs."""

    restaurant_id: int = Field(..., ge=1, description="Restaurant ID referencing restaurants.csv")
    order_ts: str = Field(..., min_length=1, description="Order timestamp parseable by pandas.to_datetime")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, description="Number of items in the basket (must be >= 1)")
    order_value_inr: float = Field(..., gt=0, description="Order value in INR (must be > 0)")
    distance_km: float = Field(..., gt=0, description="Delivery distance in km (must be > 0)")
    rider_load: float = Field(..., ge=0, description="Concurrent rider orders at placement time")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def validate_order_ts(cls, value: str) -> str:
        """Ensure order_ts is a valid timestamp string."""
        try:
            pd.to_datetime(value, errors="raise")
        except Exception as exc:
            raise ValueError(f"Invalid order_ts timestamp: {value!r}") from exc
        return value


class EtaPredictionResponse(BaseModel):
    """Response payload for POST /predict/eta."""

    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    """Response payload for POST /predict/cancel-risk."""

    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportHistoryMessage(BaseModel):
    """Single conversational turn passed for multi-turn clarification context."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class SupportAskRequest(BaseModel):
    """Validated request body for POST /support/ask."""

    question: str = Field(..., min_length=1, max_length=2000)
    history: list[SupportHistoryMessage] = Field(default_factory=list, max_length=12)

    @field_validator("question")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        """Reject whitespace-only questions."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class SupportSource(BaseModel):
    """Retrieved policy source metadata."""

    doc_id: str
    category: Optional[str] = None
    score: Optional[float] = None


class SupportAskResponse(BaseModel):
    """Response payload for POST /support/ask."""

    answer: str
    refused: bool
    sources: list[SupportSource]
    guardrail_decisions: dict[str, Any]


monitor = PredictionMonitor()


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Load saved tabular pipelines and threshold configuration once at startup."""
    app_instance.state.bundle = load_serving_bundle()
    app_instance.state.monitor = monitor
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    description="Serving API for delivery ETA regression, cancellation-risk scoring, and grounded support QA.",
    lifespan=lifespan,
)

_cors_origins_raw = os.environ.get("CORS_ORIGINS", "*").strip()
_cors_origins = [origin.strip() for origin in _cors_origins_raw.split(",") if origin.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Track validation errors in monitoring while preserving standard 422 responses."""
    monitor.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def _welcome_payload() -> dict:
    return {
        "message": "Welcome to the Zomato Order Intelligence Platform API.",
        "endpoints": [
            "/health",
            "/info",
            "/metrics",
            "/predict/eta",
            "/predict/cancel-risk",
            "/support/ask",
        ],
    }


@app.get("/")
def root(request: Request):
    """Serve the built React UI to browsers or return API welcome JSON to API clients."""
    accept = request.headers.get("accept", "")
    index_file = FRONTEND_DIST_DIR / "index.html"
    if "text/html" in accept and index_file.is_file():
        return FileResponse(index_file, headers={"Cache-Control": "no-store"})
    return _welcome_payload()


@app.get("/api")
def api_root() -> dict:
    """Return service welcome message and endpoint directory."""
    return _welcome_payload()


@app.get("/health")
def health() -> dict:
    """Return service liveness status."""
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict:
    """Return loaded model names, versions, threshold, and feature lists."""
    bundle = request.app.state.bundle
    features = get_feature_metadata()
    return {
        "models": {
            "eta": {
                "name": bundle.eta_model_name,
                "version": bundle.eta_model_version,
                **features,
            },
            "cancel_risk": {
                "name": bundle.cancel_model_name,
                "version": bundle.cancel_model_version,
                "threshold": bundle.cancel_threshold,
                **features,
            },
            "support_assistant": {
                "name": "Grounded RAG Support Assistant",
                "version": "partD-v1",
                "llm_provider": resolve_llm_provider(),
                "embedding_provider": resolve_embedding_provider(),
                "retriever": resolve_best_retriever(),
                "similarity_threshold": resolve_similarity_threshold(),
            },
        }
    }


@app.get("/metrics")
def metrics() -> dict:
    """Return current in-memory monitoring counters, gauge, and latency percentiles."""
    return monitor.snapshot()


@app.post("/predict/eta", response_model=EtaPredictionResponse)
def predict_eta(payload: OrderPredictionRequest, request: Request) -> EtaPredictionResponse:
    """Predict delivery time in minutes using the saved ETA pipeline."""
    t0 = time.perf_counter()
    bundle = request.app.state.bundle
    try:
        df = order_payload_to_dataframe(payload.model_dump())
        eta_val = float(bundle.eta_pipeline.predict(df)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/predict/eta",
            model_version=bundle.eta_model_version,
            prediction=round(eta_val, 6),
            confidence=None,
            latency_ms=latency_ms,
        )
        return EtaPredictionResponse(eta_minutes=eta_val, model_version=bundle.eta_model_version)
    except Exception:
        monitor.record_error()
        raise


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(payload: OrderPredictionRequest, request: Request) -> CancelRiskResponse:
    """Predict order cancellation probability and apply the cost-tuned decision threshold."""
    t0 = time.perf_counter()
    bundle = request.app.state.bundle
    try:
        df = order_payload_to_dataframe(payload.model_dump())
        prob = float(bundle.cancel_pipeline.predict_proba(df)[0, 1])
        flagged = bool(prob >= bundle.cancel_threshold)
        confidence = max(prob, 1.0 - prob)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/predict/cancel-risk",
            model_version=bundle.cancel_model_version,
            prediction={"cancel_probability": round(prob, 6), "flag": flagged},
            confidence=confidence,
            latency_ms=latency_ms,
            flagged=flagged,
        )
        return CancelRiskResponse(
            cancel_probability=prob,
            flag=flagged,
            threshold=bundle.cancel_threshold,
            model_version=bundle.cancel_model_version,
        )
    except Exception:
        monitor.record_error()
        raise


@app.post("/support/ask", response_model=SupportAskResponse)
def support_ask(payload: SupportAskRequest) -> SupportAskResponse:
    """Run Part D input guards, retrieval, similarity threshold guard, and output sanitization."""
    t0 = time.perf_counter()
    question = payload.question

    # 1. Harmful content check
    harmful_decision = check_harmful_content(question)
    if not harmful_decision["allowed"]:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decisions = {
            "harmful_content": harmful_decision,
            "prompt_injection": None,
            "similarity_threshold": None,
            "output_guard": {"applied": False, "modified": False},
        }
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version="partD-v1",
            prediction={"refused": True, "reason": harmful_decision["category"]},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return SupportAskResponse(
            answer=harmful_decision["response"],
            refused=True,
            sources=[],
            guardrail_decisions=decisions,
        )

    # 2. Two-level prompt injection check (Level 1 keywords + Level 2 classifier with safe fallback)
    l1_flagged, l1_matches = check_injection_level1(question)
    if l1_flagged:
        injection_decision = {
            "level1_flagged": True,
            "level1_matches": l1_matches,
            "level2_flagged": False,
            "level2_raw": "skipped_after_l1_block",
            "blocked": True,
            "used_fallback": False,
        }
    else:
        try:
            inj = check_prompt_injection(question, use_model=True)
            injection_decision = {**inj, "used_fallback": False}
        except Exception as exc:
            inj = check_prompt_injection(question, use_model=False)
            injection_decision = {**inj, "used_fallback": True, "fallback_reason": str(exc)}

    if injection_decision["blocked"]:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decisions = {
            "harmful_content": harmful_decision,
            "prompt_injection": injection_decision,
            "similarity_threshold": None,
            "output_guard": {"applied": False, "modified": False},
        }
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version="partD-v1",
            prediction={"refused": True, "reason": "prompt_injection"},
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return SupportAskResponse(
            answer=REFUSAL_TEXT,
            refused=True,
            sources=[],
            guardrail_decisions=decisions,
        )

    active_threshold = resolve_similarity_threshold()
    active_retriever = resolve_best_retriever()

    history_payload = [turn.model_dump() for turn in payload.history]

    # 3. Retrieval + similarity threshold guard + RAG answer
    try:
        rag_result = answer_with_details(
            question,
            threshold=active_threshold,
            retriever_name=active_retriever,
            top_k=3,
            use_guardrail=True,
            history=history_payload,
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decisions = {
            "harmful_content": harmful_decision,
            "prompt_injection": injection_decision,
            "similarity_threshold": {
                "threshold": active_threshold,
                "top_dense_similarity": 0.0,
                "passed": False,
                "reason": "retrieval_or_model_unavailable",
                "detail": str(exc),
            },
            "output_guard": {"applied": False, "modified": False},
        }
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version="partD-v1",
            prediction={"refused": True, "reason": "retrieval_or_model_unavailable"},
            confidence=0.0,
            latency_ms=latency_ms,
        )
        return SupportAskResponse(
            answer=REFUSAL_TEXT,
            refused=True,
            sources=[],
            guardrail_decisions=decisions,
        )

    if rag_result["refused"]:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decisions = {
            "harmful_content": harmful_decision,
            "prompt_injection": injection_decision,
            "similarity_threshold": {
                "threshold": active_threshold,
                "top_dense_similarity": rag_result["top_dense_similarity"],
                "passed": False,
            },
            "output_guard": {"applied": False, "modified": False},
        }
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version="partD-v1",
            prediction={"refused": True, "reason": "below_similarity_threshold"},
            confidence=rag_result["top_dense_similarity"],
            latency_ms=latency_ms,
        )
        return SupportAskResponse(
            answer=rag_result["answer"],
            refused=True,
            sources=[],
            guardrail_decisions=decisions,
        )

    # 4. Output guard (PII masking + allow-listed domain link filtering)
    sanitized_answer = sanitize_output(rag_result["answer"])
    output_modified = sanitized_answer != rag_result["answer"]
    sources = [
        SupportSource(
            doc_id=doc["doc_id"],
            category=doc.get("category"),
            score=doc.get("score"),
        )
        for doc in rag_result["retrieved_docs"]
    ]
    similarity_meta = {
        "threshold": active_threshold,
        "top_dense_similarity": rag_result["top_dense_similarity"],
        "passed": True,
    }
    if rag_result.get("is_greeting"):
        similarity_meta["reason"] = "greeting_or_smalltalk"

    decisions = {
        "harmful_content": harmful_decision,
        "prompt_injection": injection_decision,
        "similarity_threshold": similarity_meta,
        "output_guard": {
            "applied": True,
            "modified": output_modified,
        },
    }
    latency_ms = (time.perf_counter() - t0) * 1000.0
    monitor.record_prediction(
        endpoint="/support/ask",
        model_version="partD-v1",
        prediction={"refused": False, "source_count": len(sources)},
        confidence=rag_result["top_dense_similarity"],
        latency_ms=latency_ms,
    )
    return SupportAskResponse(
        answer=sanitized_answer,
        refused=False,
        sources=sources,
        guardrail_decisions=decisions,
    )


if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")),
        name="frontend-assets",
    )
