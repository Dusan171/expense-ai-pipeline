"""Runs all stages for all claims. A problem with one claim never stops the others."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .extraction import Extractor, printed_total
from .gemini import DailyQuotaExceeded, ModelError
from .loaders import Policy, load_document
from .models import Category, Claim, Decision, Document, Extraction, Result
from .rules import decide, find_duplicates, money

logger = logging.getLogger(__name__)


@dataclass
class RunReport:
    results: list[Result]
    failures: dict[str, str] = field(default_factory=dict)  # claim id -> problem


def run(
    claims: list[Claim], documents_dir: Path, extractor: Extractor, policy: Policy
) -> RunReport:
    documents: dict[str, Document] = {}
    extractions: dict[str, Extraction] = {}
    failures: dict[str, str] = {}
    quota_problem = ""

    for position, claim in enumerate(claims, start=1):
        logger.info("[%d/%d] claim %s, %s", position, len(claims), claim.id, claim.document)
        try:
            documents[claim.id] = load_document(documents_dir / claim.document)
        except Exception as error:  # pypdf raises many different types on damaged files
            failures[claim.id] = f"the document could not be read: {_describe(error)}"
            logger.error("Claim %s: %s", claim.id, failures[claim.id])
            continue
        if quota_problem:
            failures[claim.id] = quota_problem
            continue
        try:
            extractions[claim.id] = extractor.extract(claim, documents[claim.id])
        except DailyQuotaExceeded:
            quota_problem = "the AI service's daily request quota was used up"
            failures[claim.id] = quota_problem
            logger.error("Daily quota used up, the remaining claims go to manual review")
        except ModelError as error:
            failures[claim.id] = f"the AI analysis failed: {error}"
            logger.error("Claim %s: %s", claim.id, failures[claim.id])

    # Duplicates can only be found once all documents are known.
    duplicates = find_duplicates(claims, documents, extractions)
    results = []
    for claim in claims:
        if claim.id in extractions:
            result = decide(claim, extractions[claim.id], duplicates.get(claim.id, []), policy)
        else:
            result = _fallback(claim, documents.get(claim.id), failures[claim.id])
        results.append(result)
    return RunReport(results=results, failures=failures)


def _fallback(claim: Claim, document: Document | None, problem: str) -> Result:
    """A claim that could not be analysed goes to a person instead of being guessed."""
    printed = printed_total(document.text) if document else None
    amount = printed[0] if printed and printed[1] == "EUR" else claim.amount_eur
    reason = " ".join(problem.split()).rstrip(".")
    return Result(
        id=claim.id,
        category=Category.OTHER,
        amount_eur=money(amount),
        decision=Decision.MANUAL_REVIEW,
        reasoning=(
            f"Not processed automatically: {reason}. "
            "Reviewer: check the category, the amount and the policy by hand."
        ),
    )


def _describe(error: Exception) -> str:
    if isinstance(error, FileNotFoundError):
        return "file not found"
    return str(error) or type(error).__name__
