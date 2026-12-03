"""Typed schemas shared by every agent. All LLM output is validated against these before use."""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

EvidenceKind = Literal["legislation", "rule", "judgment", "external"]


class EvidenceItem(BaseModel):
    """One retrieved authority. `kind` keeps legislation, delegated legislation and judgments distinguishable."""
    id: str
    kind: EvidenceKind
    title: str
    provision: str = ""
    jurisdiction: str = ""
    status: str = ""                 # in_force / repealed / spent / decided ... as recorded in the corpus
    court: str = ""
    date: str = ""
    citation: str = ""
    judgment_part: str = ""          # facts / submissions / analysis / conclusion ... (judgments only)
    text: str = Field(default="", repr=False)
    source_agent: str = ""
    verified: bool = True            # False for anything that did not come from the corpus (external agents)
    doc_id: str = ""                 # corpus document id (stable across the run)
    source_file: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source_version: str = ""         # Act year / decision date / amendment version as recorded by the corpus
    score: Optional[float] = None
    meta: Dict[str, Any] = Field(default_factory=dict, repr=False)

    def label(self) -> str:
        return f"{self.title}" + (f" — {self.provision}" if self.provision else "")


class Claim(BaseModel):
    claim_id: str = ""               # assigned by the orchestrator (C1, C2, ...); kept unchanged to the final audit
    text: str
    evidence_ids: List[str] = Field(default_factory=list)
    quote: str = ""                  # verbatim words from the cited evidence that support the claim
    confidence: str = ""             # the model's own estimate (high/medium/low): informational, never used to verify
    uncertainty: str = ""            # what the model says it is unsure of
    role: str = ""                   # answer | law | application | exception: where the claim belongs in the answer layout

    @field_validator("text", "quote", "claim_id", "confidence", "uncertainty", "role", mode="before")
    @classmethod
    def _s(cls, v):
        return "" if v is None else str(v).strip()


class AnalysisOutput(BaseModel):
    claims: List[Claim] = Field(default_factory=list)
    caveats: List[str] = Field(default_factory=list)


class Objection(BaseModel):
    issue: str
    severity: Literal["low", "medium", "high"] = "low"
    evidence_ids: List[str] = Field(default_factory=list)
    quote: str = ""                  # words copied from the cited evidence that show the problem; without a verifiable
                                     # quote an objection is downgraded to "low" and can never hold an answer


class OpposingOutput(BaseModel):
    objections: List[Objection] = Field(default_factory=list)


class PlanOutput(BaseModel):
    topics: List[str] = Field(default_factory=list)
    sub_questions: List[str] = Field(default_factory=list)


class ExplainerOutput(BaseModel):
    explanation: str


class ClaimVerdict(BaseModel):
    """Audit record of one claim. status: verified | needs_check | rejected.
    `supported` is True only for verified. `basis` says HOW it was verified (quote / paraphrase / multi-source);
    `reasons` says why it was rejected or flagged; `evidence_ids` are the ids that actually carried the support."""
    claim: Claim
    claim_id: str = ""
    supported: bool
    reasons: List[str] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)     # provenance of every evidence item that supports the claim
    status: Literal["verified", "needs_check", "rejected"] = "rejected"
    basis: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    coverage: float = 0.0


class AgentConfig(BaseModel):
    id: str
    name: str
    role: str
    kind: Literal["llm", "deterministic", "hybrid"] = "llm"
    enabled: bool = True
    locked: bool = False             # safety agents cannot be disabled
    speciality: str = ""
    system_prompt: str = ""
    model: Optional[str] = None      # only used in "individual" mode
    temperature: float = 0.1
    max_tokens: int = 900
    tools: List[str] = Field(default_factory=list)
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    output_schema: Dict[str, Any] = Field(default_factory=dict)


class GlobalSettings(BaseModel):
    mode: Literal["shared", "individual"] = "shared"
    ollama_base_url: str = "http://localhost:11434"
    shared_model: str = "qwen2.5:7b"
    num_ctx: int = 4096      # 6144 stalls a 7B model on an 8 GB GPU shared with the embedder
    max_num_ctx: int = 4096  # the context window an adaptive call may grow to (raise only if the GPU has room)
    timeout_s: float = 150.0
    retries: int = 1
    max_parallel_research: int = 3
    max_revision_cycles: int = 1     # only one correction cycle initially
    keep_alive: str = "10m"


class ConnectorConfig(BaseModel):
    id: str
    name: str
    type: Literal["rest", "openai_compatible", "ollama", "mcp", "internal_python"]
    speciality: str = ""
    endpoint: str = ""               # URL, or the internal agent name for internal_python
    auth_type: Literal["none", "bearer", "header"] = "none"
    auth_header: str = "Authorization"
    auth_env: str = ""               # NAME of the environment variable that holds the secret, never the secret
    model: str = ""                  # openai_compatible / ollama
    mcp_tool: str = ""
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    output_schema: Dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = 20.0
    retries: int = 1
    enabled: bool = False
    health: Dict[str, Any] = Field(default_factory=lambda: {"status": "unknown"})


class ReviewTask(BaseModel):
    id: str
    run_id: str
    question: str
    draft_answer: str
    reasons: List[str]
    claims: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    status: Literal["pending", "approved", "rejected", "edited"] = "pending"
    created_at: float = 0.0
    reviewer: str = ""
    notes: str = ""
    decided_at: Optional[float] = None
    final_answer: str = ""
    simple_explanation: Dict[str, str] = Field(default_factory=dict)
