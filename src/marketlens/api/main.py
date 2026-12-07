"""FastAPI application entry point; implement in serving phase."""
"""FastAPI application for MarketLens recommendation serving."""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from marketlens.recommendation.inference import RecommendationService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load recommendation artifacts once during application startup."""
    app.state.recommendation_service = RecommendationService()
    yield
    app.state.recommendation_service = None


app = FastAPI(
    title="MarketLens Recommendation API",
    description="Sequential and content-aware product recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)


class RecommendationRequest(BaseModel):
    """Input contract for generating product recommendations."""

    history: list[str] = Field(min_length=1)
    prediction_time: datetime
    top_k: int = Field(default=10, ge=1, le=20)


class RecommendationResponse(BaseModel):
    """Output contract for product recommendations."""

    recommendations: list[dict[str, Any]]
    count: int


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Check API and recommendation-service readiness."""
    service = getattr(request.app.state, "recommendation_service", None)

    return {
        "status": "ok" if service is not None else "not_ready",
        "model_loaded": service is not None,
    }


@app.post(
    "/recommendations",
    response_model=RecommendationResponse,
)
async def get_recommendations(
    payload: RecommendationRequest,
    request: Request,
) -> RecommendationResponse:
    """Generate recommendations using the shared inference service."""
    service = getattr(request.app.state, "recommendation_service", None)

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation service is not ready.",
        )

    try:
        recommendations = service.recommend(
            history_product_ids=payload.history,
            prediction_time=payload.prediction_time,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RecommendationResponse(
        recommendations=recommendations,
        count=len(recommendations),
    )