from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import FieldLimits

# =====================================================================
# 1. Domain Structured Output Contracts
# =====================================================================


class FinanceAnalysisOutput(BaseModel):
    """Structured output schema for the 'finance' profile (market news and earnings reports)."""

    ticker: str = Field(
        description="Company stock ticker in uppercase Latin letters (e.g., SBER, GAZP, AAPL). Use 'UNKNOWN' if absent."
    )
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Expected impact on stock price: positive, negative, or neutral."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence score between 0.0 and 1.0.")
    key_drivers: list[str] = Field(
        default_factory=list, description="Key market drivers (dividends, revenue, sanctions, etc.)."
    )
    summary: str = Field(
        max_length=FieldLimits.FINANCE_SUMMARY_MAX_LEN,
        description="Concise 1–2 sentence analytical summary.",
    )

    model_config = ConfigDict(extra="forbid")


class LegalAuditOutput(BaseModel):
    """Structured output schema for the 'legal' profile (contracts and policy audits)."""

    document_type: str = Field(description="Document type (supply agreement, NDA, terms of service, claim, etc.).")
    risk_level: Literal["low", "medium", "high", "critical"] = Field(
        description="Overall legal risk severity: low, medium, high, or critical."
    )
    detected_risks: list[str] = Field(
        default_factory=list, description="Specific risky clauses (penalties, unilateral termination, jurisdiction)."
    )
    recommendations: str = Field(
        max_length=FieldLimits.LEGAL_RECOMMENDATIONS_MAX_LEN,
        description="Actionable legal recommendations to mitigate risks.",
    )

    model_config = ConfigDict(extra="forbid")


class SupportTicketOutput(BaseModel):
    """Structured output schema for the 'support' profile (customer tickets and incident triage)."""

    category: Literal["bug", "billing", "feature_request", "access", "other"] = Field(
        description="Support ticket category."
    )
    urgency: Literal["low", "normal", "high", "blocker"] = Field(description="Incident urgency level.")
    user_emotion: Literal["calm", "frustrated", "angry"] = Field(description="Detected customer emotional tone.")
    action_plan: str = Field(
        max_length=FieldLimits.SUPPORT_ACTION_PLAN_MAX_LEN,
        description="Next concrete technical step for the support engineer.",
    )

    model_config = ConfigDict(extra="forbid")


class UniversalExtractionOutput(BaseModel):
    """Structured output schema for the 'universal' profile (general fact and entity extraction)."""

    topic: str = Field(description="Main topic of the text (2–5 words).")
    entities: list[str] = Field(
        default_factory=list, description="Mentioned people, organizations, products, dates, or monetary figures."
    )
    key_facts: list[str] = Field(default_factory=list, description="Core takeaways or facts extracted from the text.")
    summary: str = Field(
        max_length=FieldLimits.UNIVERSAL_SUMMARY_MAX_LEN,
        description="Concise summary preserving the language of the input text.",
    )

    model_config = ConfigDict(extra="forbid")


# =====================================================================
# 2. Analysis & Telemetry API Contracts
# =====================================================================


class ProfileInfoItem(BaseModel):
    """Metadata describing a registered analysis profile and its expected output fields."""

    name: str
    title: str
    description: str
    output_fields: list[str]


class UniversalAnalyzeRequest(BaseModel):
    """Incoming request for structured text analysis using a registered profile or custom JSON Schema."""

    text: str = Field(
        min_length=FieldLimits.ANALYZE_TEXT_MIN_LEN,
        max_length=FieldLimits.ANALYZE_TEXT_MAX_LEN,
        description="Source text to analyze.",
    )
    profile: str = Field(
        default="universal",
        description="Registered profile name (e.g., 'universal', 'finance', 'legal', 'support').",
    )
    custom_json_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional user-defined JSON Schema for dynamic on-the-fly structured output.",
    )
    save_to_db: bool = Field(default=True, description="Whether to persist the execution result and metrics to the DB.")


class ExecutionTelemetryMeta(BaseModel):
    """Performance and token usage metadata (Observability)."""

    model_used: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class UniversalAnalyzeResponse(BaseModel):
    """API response returned after executing an AI analysis task."""

    id: int | None = None
    profile: str
    result: dict[str, Any]
    telemetry: ExecutionTelemetryMeta
    created_at: datetime | None = None


class ExecutionLogItem(BaseModel):
    """Database execution log item returned by telemetry endpoints."""

    id: int
    profile_name: str
    input_text: str
    structured_output: dict[str, Any]
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class FinOpsStatsResponse(BaseModel):
    """Aggregated AI usage and cost telemetry statistics (FinOps)."""

    total_requests: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    avg_latency_ms: float


class ProfileSLAMetricsResponse(BaseModel):
    """Per-profile SLA latency percentiles (p50/p95) and FinOps token spend."""

    profile_name: str
    model_used: str
    total_requests: int
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    total_prompt_tokens: int
    total_completion_tokens: int
    estimated_cost_usd: float


# =====================================================================
# 3. Hybrid RAG Knowledge Base API Contracts
# =====================================================================


class RAGQueryRequest(BaseModel):
    """User query against the Hybrid RAG knowledge base."""

    question: str = Field(
        min_length=FieldLimits.RAG_QUESTION_MIN_LEN,
        max_length=FieldLimits.RAG_QUESTION_MAX_LEN,
        description="Question to answer using indexed documents.",
    )
    source_filename: str | None = Field(
        default=None, description="Optional filename filter to restrict retrieval to a single document."
    )
    top_k: int = Field(default=4, ge=1, le=15, description="Number of top-ranked chunks to pass into the LLM context.")


class RAGSourceCitation(BaseModel):
    """Reference to a specific document chunk used to ground the generated answer."""

    chunk_id: int
    source_filename: str
    chunk_index: int
    hybrid_score: float
    excerpt: str


class RAGQueryResponse(BaseModel):
    """Grounded RAG response with source citations and execution telemetry."""

    answer: str
    citations: list[RAGSourceCitation]
    telemetry: ExecutionTelemetryMeta
