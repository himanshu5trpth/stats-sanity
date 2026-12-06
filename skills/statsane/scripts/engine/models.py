"""Core data models, status taxonomy, and editorial voice for Stats Sanity (`statsane`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PROJECT_NAME = "Stats Sanity"
ALIAS = "statsane"
VERSION = "0.1.0"

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_WARNING = "WARNING"
STATUS_UNKNOWN = "UNKNOWN"
STATUS_NOT_RUN = "NOT_RUN"

VALID_STATUSES = {
    STATUS_PASS,
    STATUS_FAIL,
    STATUS_WARNING,
    STATUS_UNKNOWN,
    STATUS_NOT_RUN,
}

STATUS_PRIORITY = {
    STATUS_FAIL: 4,
    STATUS_WARNING: 3,
    STATUS_UNKNOWN: 2,
    STATUS_NOT_RUN: 1,
    STATUS_PASS: 0,
}


def pydantic_available() -> bool:
    """Return True if optional Pydantic is installed."""
    try:
        import pydantic  # noqa: F401
        return True
    except ImportError:
        return False


def scipy_available() -> bool:
    """Return True if optional SciPy is installed."""
    try:
        import scipy.stats  # noqa: F401
        return True
    except ImportError:
        return False


def yaml_available() -> bool:
    """Return True if optional PyYAML is installed."""
    try:
        import yaml  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class AuditFinding:
    rule_id: str
    category: str
    status: str
    severity: str
    location: str
    title: str
    message: str
    reported: Any = None
    expected: Any = None
    difference: Any = None
    fix: str = ""
    quip: str = ""
    decision_flip: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GrimResult:
    label: str
    mean_str: str
    n: int | None
    items: int = 1
    decimals: int = 2
    rounding: str = "half-even"
    grim_status: str = STATUS_NOT_RUN
    grim_valid: bool | None = None
    nearest_valid_mean: str | None = None
    sd_str: str | None = None
    grimmer_status: str = STATUS_NOT_RUN
    grimmer_valid: bool | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PValueCheck:
    label: str
    test_type: str
    statistic: float | None
    df1: float | None
    df2: float | None
    n: int | None
    tails: str
    reported_p: float | None
    reported_op: str
    recomputed_p: float | None
    alpha: float
    status: str
    decision_flip: bool = False
    reported_sig: bool | None = None
    recomputed_sig: bool | None = None
    backend: str = "pure-python"
    scipy_max_diff: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SampleRecalcResult:
    group: str
    n: int
    mean: float
    sd: float
    se: float
    median: float
    q25: float
    q75: float
    iqr: float
    ci95_low: float
    ci95_high: float
    discrepancies: list[dict[str, Any]] = field(default_factory=list)
    candidate_row: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateFix:
    location: str
    field: str
    reported: Any
    candidate_value: Any
    reason: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RowAudit:
    row_index: int
    row_label: str
    status: str
    checks: list[dict[str, Any]] = field(default_factory=list)
    raw_values: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    target: str
    version: str = VERSION
    alpha: float = 0.05
    tol: float = 1e-4
    rounding: str = "half-even"
    tails: str = "two"
    status: str = STATUS_PASS
    sanity_score: int = 100
    verdict: str = "Clean Bill of Math"
    verdict_quip: str = "Your arithmetic survives a hostile Reviewer 2."
    summary_counts: dict[str, int] = field(
        default_factory=lambda: {
            "pass": 0,
            "fail": 0,
            "warning": 0,
            "unknown": 0,
            "not_run": 0,
        }
    )
    findings: list[AuditFinding] = field(default_factory=list)
    row_audits: list[RowAudit] = field(default_factory=list)
    grim_checks: list[GrimResult] = field(default_factory=list)
    pvalue_checks: list[PValueCheck] = field(default_factory=list)
    sample_recalcs: list[SampleRecalcResult] = field(default_factory=list)
    candidate_fixes: list[CandidateFix] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if pydantic_available():
            try:
                from pydantic import BaseModel, ConfigDict

                class _ReportEnvelope(BaseModel):
                    model_config = ConfigDict(extra="allow")
                    target: str
                    version: str
                    status: str
                    sanity_score: int

                _ReportEnvelope(
                    target=self.target,
                    version=self.version,
                    status=self.status,
                    sanity_score=self.sanity_score,
                )
                payload["metadata"] = {
                    **payload.get("metadata", {}),
                    "pydantic_validated": True,
                }
            except Exception:
                pass
        return payload


def score_and_verdict(
    counts: dict[str, int],
    findings: list[AuditFinding],
) -> tuple[int, str, str, str]:
    """Compute Sanity Score (0-100), overall status, verdict title, and razor-sharp quip."""
    fails = counts.get("fail", 0)
    warns = counts.get("warning", 0)
    unknowns = counts.get("unknown", 0)
    flips = sum(1 for f in findings if f.decision_flip)

    penalty = fails * 18 + flips * 15 + warns * 5 + unknowns * 3
    score = max(0, min(100, 100 - penalty))

    if fails > 0:
        overall = STATUS_FAIL
    elif warns > 0:
        overall = STATUS_WARNING
    elif unknowns > 0 and counts.get("pass", 0) == 0:
        overall = STATUS_UNKNOWN
    else:
        overall = STATUS_PASS

    if flips > 0:
        return (
            score,
            overall,
            "Decision-Flip Hazard",
            "A p-value hopped across your alpha threshold. Reviewer 2 already uncapped the red pen.",
        )
    if fails >= 3:
        return (
            score,
            overall,
            "Arithmetic Crime Scene",
            "Percentages disagree with counts, intervals are upside down, or integers are hallucinating decimals.",
        )
    if fails > 0:
        return (
            score,
            overall,
            "Needs Red Ink",
            "Fix these math mismatches before submitting, unless you enjoy errata notices.",
        )
    if warns > 0:
        return (
            score,
            overall,
            "Rounding Edge",
            "The math mostly holds, though a few cells sit on a rounding knife-edge.",
        )
    if unknowns > 0:
        return (
            score,
            overall,
            "Incomplete Degrees of Freedom",
            "No broken math caught, but missing df or sample sizes left some claims unaudited.",
        )
    return (
        score,
        overall,
        "Clean Bill of Math",
        "Every checked sum, percentage, CI, GRIM cell, and p-value adds up. Ship with dignity.",
    )
