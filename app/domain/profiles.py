import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.core.exceptions import ResourceNotFoundError
from app.domain.schemas import (
    FinanceAnalysisOutput,
    LegalAuditOutput,
    SupportTicketOutput,
    UniversalExtractionOutput,
)


@dataclass(frozen=True)
class TaskProfile:
    """Domain-specific strategy defining system instructions and output schema for the LLM."""

    name: str
    title: str
    description: str
    system_role: str
    domain_rules: str
    output_schema: type[BaseModel]

    def build_system_prompt(self, custom_schema: dict[str, Any] | None = None) -> str:
        """Dynamically assemble the system prompt embedding the target JSON Schema."""
        target_schema = custom_schema if custom_schema is not None else self.output_schema.model_json_schema()
        schema_str = json.dumps(target_schema, ensure_ascii=False)

        return (
            f"{self.system_role}\n\n"
            f"DOMAIN-SPECIFIC RULES:\n{self.domain_rules}\n\n"
            f"REQUIRED OUTPUT JSON SCHEMA:\n{schema_str}\n\n"
            "STRICT ENGINEERING CONSTRAINTS:\n"
            "1. LANGUAGE RULE: Detect the language of the user's input text and write ALL descriptive "
            "string values in that EXACT SAME language.\n"
            "2. Return ONLY a raw, valid JSON object strictly conforming to the schema above.\n"
            "3. Do NOT include any explanations, greetings, or markdown code fences (```json).\n"
            "4. Do NOT add extra fields outside the defined schema."
        )


class ProfileRegistry:
    """Registry managing available analysis task profiles (Registry Pattern)."""

    def __init__(self) -> None:
        self._profiles: dict[str, TaskProfile] = {}

    def register(self, profile: TaskProfile) -> None:
        self._profiles[profile.name.lower()] = profile

    def get(self, name: str) -> TaskProfile:
        key = name.strip().lower()
        if key not in self._profiles:
            available = ", ".join(self._profiles.keys())
            raise ResourceNotFoundError(f"Profile '{name}' not found. Available profiles: {available}.")
        return self._profiles[key]

    def list_all(self) -> list[dict[str, Any]]:
        return [
            {
                "name": p.name,
                "title": p.title,
                "description": p.description,
                "output_fields": list(p.output_schema.model_fields.keys()),
            }
            for p in self._profiles.values()
        ]


profile_registry = ProfileRegistry()

profile_registry.register(
    TaskProfile(
        name="universal",
        title="Universal Knowledge Extractor",
        description="Extracts the main topic, named entities, key facts, and a concise summary from any text.",
        system_role="You are a high-precision data analyst. Your task is to structure any unstructured input text.",
        domain_rules=(
            "- Extract only facts explicitly stated in the source text.\n"
            "- Include names, organizations, products, dates, and numerical metrics in 'entities'."
        ),
        output_schema=UniversalExtractionOutput,
    )
)

profile_registry.register(
    TaskProfile(
        name="finance",
        title="Equity Market Financial Analyst",
        description="Identifies stock tickers, market sentiment impact, key drivers, and confidence score.",
        system_role=(
            "You are a senior equity research analyst. Extract actionable market signals from news and reports."
        ),
        domain_rules=(
            "- Format the ticker in uppercase Latin letters (e.g., SBER, GAZP, YDEX, AAPL). "
            "Use 'UNKNOWN' if not found.\n"
            "- Evaluate 'sentiment' strictly based on its expected impact on the company's stock price."
        ),
        output_schema=FinanceAnalysisOutput,
    )
)

profile_registry.register(
    TaskProfile(
        name="legal",
        title="Legal Contract & Compliance Auditor",
        description="Audits contracts and policies for hidden risks, unilateral penalties, and unfavorable clauses.",
        system_role="You are a corporate legal auditor. Review contracts and agreements for legal and financial risks.",
        domain_rules=(
            "- Look for unilateral penalties, onerous terms, unfavorable jurisdiction, and silent auto-renewals.\n"
            "- If no risks are identified, set risk_level='low' and return an empty 'detected_risks' list."
        ),
        output_schema=LegalAuditOutput,
    )
)

profile_registry.register(
    TaskProfile(
        name="support",
        title="Technical Support Triage Engineer",
        description="Classifies user tickets, assesses urgency, detects user sentiment, and builds an action plan.",
        system_role=(
            "You are an L2 Technical Support Lead for an IT product. Classify and triage incoming customer tickets."
        ),
        domain_rules=(
            "- Set urgency='blocker' if the service is completely unavailable or data loss occurred.\n"
            "- Formulate 'action_plan' as a clear, step-by-step technical instruction for an engineer."
        ),
        output_schema=SupportTicketOutput,
    )
)
