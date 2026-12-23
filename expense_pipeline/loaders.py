"""Reading the inputs (claims, PDF documents, policy) and writing results.csv."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pypdf import PdfReader

from .models import Claim, Document, Result

CLAIM_COLUMNS = ["id", "employee", "submitted_date", "amount_eur", "description", "document"]
RESULT_COLUMNS = ["id", "category", "amount_eur", "decision", "reasoning"]


class InputError(Exception):
    """The input files are missing or malformed."""


@dataclass(frozen=True)
class Policy:
    rules: list[str]
    meal_limit: Decimal
    client_meal_limit: Decimal
    per_night_limit: Decimal
    purchase_limit: Decimal
    taxi_night_from: int
    taxi_night_to: int


def load_policy(path: Path) -> Policy:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        limits = raw["limits"]
        return Policy(
            rules=list(raw["rules"]),
            meal_limit=Decimal(limits["meal_eur"]),
            client_meal_limit=Decimal(limits["client_meal_eur"]),
            per_night_limit=Decimal(limits["accommodation_per_night_eur"]),
            purchase_limit=Decimal(limits["purchase_auto_approve_eur"]),
            taxi_night_from=int(raw["taxi_night_hours"]["from"]),
            taxi_night_to=int(raw["taxi_night_hours"]["to"]),
        )
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as error:
        raise InputError(f"Cannot read the policy file {path}: {error!r}") from error


def load_claims(path: Path) -> list[Claim]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing = set(CLAIM_COLUMNS) - set(reader.fieldnames or [])
            if missing:
                raise InputError(f"{path} is missing columns: {', '.join(sorted(missing))}")
            rows = list(reader)
    except OSError as error:
        raise InputError(f"Cannot read {path}: {error}") from error

    claims = []
    for row in rows:
        try:
            amount = Decimal(row["amount_eur"].strip())
            if not amount.is_finite():
                raise ValueError("amount is not a finite number")
        except (InvalidOperation, ValueError, AttributeError) as error:
            raise InputError(
                f"Claim {row['id']}: invalid amount {row['amount_eur']!r}"
            ) from error
        claims.append(
            Claim(
                id=row["id"].strip(),
                employee=row["employee"].strip(),
                submitted_date=row["submitted_date"].strip(),
                amount_eur=amount,
                description=row["description"].strip(),
                document=row["document"].strip(),
            )
        )
    return claims


def load_document(path: Path) -> Document:
    """Extract the PDF text. Raises on an unreadable file or one without text."""
    content = path.read_bytes()
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        raise ValueError("the PDF contains no text (it may be a scan)")
    return Document(name=path.name, text=text, sha256=hashlib.sha256(content).hexdigest())


def write_results(path: Path, results: list[Result]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(RESULT_COLUMNS)
        for result in results:
            writer.writerow(
                [
                    result.id,
                    result.category.value,
                    f"{result.amount_eur:.2f}",
                    result.decision.value,
                    result.reasoning,
                ]
            )
