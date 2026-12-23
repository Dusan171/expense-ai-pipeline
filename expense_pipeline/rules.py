"""Policy stage: plain code that turns extracted facts into a decision.

Every rule adds findings. A finding is REJECTED, MANUAL_REVIEW or a note that a check passed
(APPROVED). `decide` combines them in a fixed order:

1. duplicates and credit notes go to manual review, because the policy says so explicitly
2. otherwise any broken rule means REJECTED
3. otherwise any open question means MANUAL_REVIEW
4. otherwise APPROVED
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .loaders import Policy
from .models import Category, Claim, Decision, Document, Extraction, LineItem, Result

CENT = Decimal("0.01")
PURCHASES = {Category.EQUIPMENT, Category.SOFTWARE, Category.SERVICES}


@dataclass(frozen=True)
class Finding:
    decision: Decision
    text: str
    check: str = ""  # what the reviewer should do, for MANUAL_REVIEW
    forced: bool = False  # the policy sends this to manual review no matter what else is wrong


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def eur(value: Decimal) -> str:
    return f"{money(value)} EUR"


def is_euro(facts: Extraction) -> bool:
    return facts.currency.strip().upper() in {"EUR", "€"}


def main_category(items: list[LineItem]) -> Category:
    """Category with the largest total. Absolute value, so that refunds work too."""
    totals: dict[Category, Decimal] = defaultdict(Decimal)
    for item in items:
        totals[item.category] += item.amount
    return max(totals, key=lambda category: abs(totals[category]))


def find_duplicates(
    claims: list[Claim],
    documents: dict[str, Document],
    extractions: dict[str, Extraction],
) -> dict[str, list[str]]:
    """Map claim id to the ids of other claims that use the same document.

    Documents are the same if the file name, the file content, or the combination of document
    number, date and total is the same. The last one catches a receipt that was saved twice.
    """
    groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for claim in claims:
        groups[("name", claim.document)].append(claim.id)
        if document := documents.get(claim.id):
            groups[("content", document.sha256)].append(claim.id)
        extraction = extractions.get(claim.id)
        if extraction and extraction.document_number and extraction.document_date:
            number = re.sub(r"\W", "", extraction.document_number).lower()
            key = ("number", number, extraction.document_date, str(money(extraction.total)))
            groups[key].append(claim.id)

    order = {claim.id: position for position, claim in enumerate(claims)}
    others: dict[str, set[str]] = defaultdict(set)
    for ids in groups.values():
        for claim_id in ids:
            others[claim_id].update(set(ids) - {claim_id})
    return {key: sorted(ids, key=order.__getitem__) for key, ids in others.items() if ids}


def evaluate(
    claim: Claim, facts: Extraction, duplicates: list[str], policy: Policy
) -> list[Finding]:
    findings = [*_document_checks(claim, facts, duplicates), *_forbidden_items(facts)]
    if not is_euro(facts):
        return findings  # the limits are in EUR, so they cannot be checked
    findings += [
        *_meal(facts, policy),
        *_transport(facts, policy),
        *_accommodation(facts, policy),
        *_purchases(facts, policy),
        *_purpose(facts, policy),
    ]
    if main_category(facts.line_items) is Category.OTHER and not any(
        finding.decision is not Decision.APPROVED for finding in findings
    ):
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                "the policy has no rule for this type of expense",
                "decide whether the company covers it",
            )
        )
    return findings


def _document_checks(claim: Claim, facts: Extraction, duplicates: list[str]) -> list[Finding]:
    findings = []
    if duplicates:
        plural = "claims" if len(duplicates) > 1 else "claim"
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                f"the same document is also attached to {plural} {', '.join(duplicates)}",
                "compare these claims and make sure the document is paid at most once",
                forced=True,
            )
        )
    if facts.is_credit_note or facts.total < 0:
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                f"this is a credit note for {eur(facts.total)}",
                "find the original purchase and confirm that the refund is deducted from what "
                "the employee was paid",
                forced=True,
            )
        )
    if not is_euro(facts):
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                f"the document total is {money(facts.total)} {facts.currency}, not EUR",
                "convert the total to EUR and compare it with the claimed amount",
                forced=True,
            )
        )
    elif money(claim.amount_eur) != money(facts.total):
        findings.append(
            Finding(
                Decision.REJECTED,
                f"the claimed amount of {eur(claim.amount_eur)} does not match the document "
                f"total of {eur(facts.total)}",
            )
        )
    else:
        findings.append(Finding(Decision.APPROVED, "the claimed amount matches the document"))
    return findings


def _forbidden_items(facts: Extraction) -> list[Finding]:
    findings = []
    alcohol = [item.description for item in facts.line_items if item.is_alcohol]
    if alcohol:
        findings.append(
            Finding(
                Decision.REJECTED,
                f"the document contains alcohol, which is not reimbursed ({', '.join(alcohol)})",
            )
        )
    personal = [
        item.description for item in facts.line_items if item.is_personal and not item.is_alcohol
    ]
    if personal:
        findings.append(
            Finding(
                Decision.REJECTED,
                "the document contains personal items, which are not reimbursed "
                f"({', '.join(personal)})",
            )
        )
    return findings


def _meal(facts: Extraction, policy: Policy) -> list[Finding]:
    total = sum(
        (item.amount for item in facts.line_items if item.category is Category.MEAL), Decimal(0)
    )
    if total <= 0:
        return []
    client = (facts.client_name or "").strip()
    if facts.with_client and client:
        if total > policy.client_meal_limit:
            return [
                Finding(
                    Decision.REJECTED,
                    f"the meal with client {client} cost {eur(total)}, over the client meal "
                    f"limit of {eur(policy.client_meal_limit)}",
                )
            ]
        return [
            Finding(
                Decision.APPROVED,
                f"the meal with client {client} cost {eur(total)}, within the client meal limit "
                f"of {eur(policy.client_meal_limit)}",
            )
        ]
    if total <= policy.meal_limit:
        return [
            Finding(
                Decision.APPROVED,
                f"the meal cost {eur(total)}, within the limit of {eur(policy.meal_limit)}",
            )
        ]
    if facts.with_client and total <= policy.client_meal_limit:
        return [
            Finding(
                Decision.MANUAL_REVIEW,
                f"the client meal cost {eur(total)}, but the client's name is not stated",
                "ask the employee for the client's name",
            )
        ]
    return [
        Finding(
            Decision.REJECTED,
            f"the meal cost {eur(total)}, over the limit of {eur(policy.meal_limit)} for a meal "
            "without a named client",
        )
    ]


def _transport(facts: Extraction, policy: Policy) -> list[Finding]:
    items = [item for item in facts.line_items if item.category is Category.TRANSPORT]
    findings = []
    if any(item.transport_type == "public" for item in items):
        findings.append(Finding(Decision.APPROVED, "public transport is always approved"))
    if any(item.transport_type == "taxi" for item in items):
        if _is_night_taxi(facts, policy):
            findings.append(
                Finding(
                    Decision.MANUAL_REVIEW,
                    f"the taxi ride took place at {facts.document_time}, which is unusual for a "
                    "business trip across town",
                    "ask the employee who the ride was for and what business reason it had",
                )
            )
        elif facts.purpose == "business":
            findings.append(Finding(Decision.APPROVED, "the taxi ride was for business"))
    return findings


def _is_night_taxi(facts: Extraction, policy: Policy) -> bool:
    match = re.match(r"(\d{1,2}):\d{2}", facts.document_time or "")
    if not match or not any(item.transport_type == "taxi" for item in facts.line_items):
        return False
    hour = int(match.group(1))
    return hour >= policy.taxi_night_from or hour < policy.taxi_night_to


def _accommodation(facts: Extraction, policy: Policy) -> list[Finding]:
    stays = [
        item
        for item in facts.line_items
        if item.category is Category.ACCOMMODATION and item.amount > 0
    ]
    if not stays:
        return []
    if any(item.nights is None for item in stays):
        return [
            Finding(
                Decision.MANUAL_REVIEW,
                "the document does not show how many nights the accommodation covers",
                f"confirm the number of nights and that the price is at most "
                f"{eur(policy.per_night_limit)} per night",
            )
        ]
    highest = max(item.amount / item.nights for item in stays if item.nights)
    if highest > policy.per_night_limit:
        return [
            Finding(
                Decision.REJECTED,
                f"the accommodation cost {eur(highest)} per night, over the limit of "
                f"{eur(policy.per_night_limit)}",
            )
        ]
    return [
        Finding(
            Decision.APPROVED,
            f"the accommodation cost {eur(highest)} per night, within the limit of "
            f"{eur(policy.per_night_limit)}",
        )
    ]


def _purchases(facts: Extraction, policy: Policy) -> list[Finding]:
    items = [item for item in facts.line_items if item.category in PURCHASES]
    total = sum((item.amount for item in items), Decimal(0))
    if total <= 0:
        return []
    names = [c.value for c in Category if c in {item.category for item in items}]
    label = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    if total > policy.purchase_limit:
        return [
            Finding(
                Decision.MANUAL_REVIEW,
                f"{label} for {eur(total)} is over the automatic approval limit of "
                f"{eur(policy.purchase_limit)}",
                "confirm that the purchase was needed and approved by the budget owner",
            )
        ]
    return [
        Finding(
            Decision.APPROVED,
            f"{label} for {eur(total)} is within the limit of {eur(policy.purchase_limit)}",
        )
    ]


def _purpose(facts: Extraction, policy: Policy) -> list[Finding]:
    only_public_transport = all(
        item.category is Category.TRANSPORT and item.transport_type == "public"
        for item in facts.line_items
    )
    if only_public_transport:
        return []  # always approved, so no purpose is needed

    findings = []
    explanation = facts.purpose_explanation.strip().rstrip(".")
    if facts.purpose == "personal":
        # Personal items were already reported by name.
        if not any(item.is_personal for item in facts.line_items):
            findings.append(
                Finding(Decision.REJECTED, f"the expense looks personal ({explanation})")
            )
    elif facts.purpose == "unclear":
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                f"the business purpose is not clear ({explanation})",
                "ask the employee what exactly was bought and for what business purpose",
            )
        )
    elif facts.purpose == "doubtful" and not _is_night_taxi(facts, policy):
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                f"the stated business purpose is doubtful ({explanation})",
                "ask the employee to explain the business reason",
            )
        )
    if not facts.description_matches:
        reason = (facts.mismatch_explanation or "it shows a different purchase").strip().rstrip(".")
        findings.append(
            Finding(
                Decision.MANUAL_REVIEW,
                f"the document does not fit the claim description ({reason})",
                "ask the employee for the correct document or description",
            )
        )
    return findings


def decide(claim: Claim, facts: Extraction, duplicates: list[str], policy: Policy) -> Result:
    findings = evaluate(claim, facts, duplicates, policy)
    forced = [f for f in findings if f.forced]
    rejected = [f for f in findings if f.decision is Decision.REJECTED]
    review = [f for f in findings if f.decision is Decision.MANUAL_REVIEW]

    if forced:
        decision = Decision.MANUAL_REVIEW
        # Broken rules are listed too, so that the reviewer has the full picture.
        reasoning = _review_text(forced + rejected)
    elif rejected:
        decision = Decision.REJECTED
        reasoning = f"{_sentence(rejected)}."
    elif review:
        decision = Decision.MANUAL_REVIEW
        reasoning = _review_text(review)
    else:
        decision = Decision.APPROVED
        summary = facts.summary.strip().rstrip(".")
        reasoning = f"{summary}. {_sentence(findings[1:] + findings[:1])}."

    return Result(
        id=claim.id,
        category=main_category(facts.line_items),
        amount_eur=money(facts.total if is_euro(facts) else claim.amount_eur),
        decision=decision,
        reasoning=" ".join(reasoning.split()),
    )


def _sentence(findings: list[Finding]) -> str:
    text = "; ".join(finding.text for finding in findings)
    return text[:1].upper() + text[1:]


def _review_text(findings: list[Finding]) -> str:
    # One action per finding, without repeats and in a stable order.
    checks = list(dict.fromkeys(finding.check for finding in findings if finding.check))
    return f"{_sentence(findings)}. Reviewer: {'; '.join(checks)}."
