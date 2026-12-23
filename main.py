"""Command line entry point: python main.py"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from expense_pipeline.extraction import Extractor
from expense_pipeline.gemini import ConfigurationError, GeminiClient, RateLimiter
from expense_pipeline.loaders import InputError, load_claims, load_policy, write_results
from expense_pipeline.pipeline import run

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "gemini-flash-lite-latest"
DEFAULT_RPM = "12"


def positive_number(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        number = 0
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive number")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process expense claims with AI.")
    parser.add_argument("--claims", type=Path, default=ROOT / "data" / "claims.csv")
    parser.add_argument("--documents", type=Path, default=ROOT / "data" / "documents")
    parser.add_argument("--policy", type=Path, default=ROOT / "policy.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results.csv")
    parser.add_argument("--model", default=os.getenv("GEMINI_MODEL") or DEFAULT_MODEL)
    parser.add_argument(
        "--rpm",
        type=positive_number,
        default=os.getenv("GEMINI_RPM") or DEFAULT_RPM,
        help="maximum number of requests per minute (default: %(default)s)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="ignore saved AI answers and call the model again"
    )
    return parser.parse_args()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv(ROOT / ".env")
    args = parse_args()

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set. Copy .env.example to .env and add it.", file=sys.stderr)
        return 2

    try:
        policy = load_policy(args.policy)
        claims = load_claims(args.claims)
        client = GeminiClient(api_key, args.model, RateLimiter(args.rpm))
        cache_dir = None if args.no_cache else ROOT / ".cache"
        report = run(claims, args.documents, Extractor(client, policy, cache_dir), policy)
        write_results(args.output, report.results)
    except InputError as error:
        print(error, file=sys.stderr)
        return 2
    except ConfigurationError as error:
        print(f"The Gemini API refused the request. Check the key and model. {error}",
              file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Cannot write the results (is the file open in Excel?): {error}", file=sys.stderr)
        return 2

    counts = Counter(result.decision.value for result in report.results)
    print(f"\nSaved {len(report.results)} results to {args.output}")
    for decision, count in sorted(counts.items()):
        print(f"  {decision}: {count}")
    if report.failures:
        print(f"{len(report.failures)} claims were not analysed: {', '.join(report.failures)}.")
        print("Run the command again to retry only those. Finished claims come from the cache.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
