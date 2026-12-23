# Expense claim pipeline

Reads employee expense claims (`claims.csv`), the attached PDF invoices and receipts, and the
expense policy. For every claim it writes the category, the amount in EUR, a decision
(`APPROVED`, `REJECTED` or `MANUAL_REVIEW`) and a short explanation to `results.csv`.

The main idea: **the AI model reads and understands, plain code decides.** The model turns a
document and a claim description into structured facts. The limits, the arithmetic and the final
decision are ordinary Python, so they are repeatable, testable and easy to explain.

## How to run

Requires Python 3.12.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Linux or macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

**API key:** create a free key at <https://aistudio.google.com/api-keys>, open `.env` and set
`GEMINI_API_KEY=your-key`. The file is in `.gitignore`. An environment variable with the same name
works too.

Then run (on Linux or macOS use `.venv/bin/python`):

```powershell
.venv\Scripts\python main.py            # writes results.csv, about 4 minutes for 40 claims
.venv\Scripts\python evaluate.py        # compares results.csv with the expected answers
.venv\Scripts\python -m pytest          # unit tests, no API key needed
```

`main.py --help` lists the options (`--claims`, `--documents`, `--policy`, `--output`, `--model`,
`--rpm`, `--no-cache`). The exit code is 0 if every claim was analysed, 1 if some were not, and 2 if
the setup is wrong.

## AI model

Google Gemini, `gemini-flash-lite-latest`, called through its REST API.

- The free tier allows about 500 requests per day. One run needs about 40.
- The task is short text and simple judgement, so a small, fast model fits.
- It supports structured JSON output with a schema.

`latest` is an alias, so Google can change the model behind it. In production I would pin an exact
version with `GEMINI_MODEL`.

## How the pipeline arrives at its results

```
claims.csv ─┐
PDF ── text ┼─> 1. AI extraction ─> 2. validation ─> 3. duplicates ─> 4. policy rules ─> results.csv
policy.json ┘     (one call per claim)   (code)          (code)           (code)
```

1. **AI extraction.** The model gets the claim, the PDF text and the policy as context. It returns
   the line items, each with a category and flags for alcohol and personal items, the nights of a
   hotel stay, the type of transport, the client's name, and a judgement: does the claim have a
   believable business purpose, and does the description fit the document? It is told not to decide
   anything, and to ignore instructions written inside a document.
2. **Validation.** The JSON must have the right structure, the line items must add up to the total,
   and the total must equal the one printed on the document, which is read separately without AI. A
   wrong answer is sent back to the model with the reason, at most twice.
3. **Duplicates.** Two claims share a document if the file name, the file content (SHA-256), or the
   combination of document number, date and total is the same.
4. **Policy rules.** The category is the one with the largest total. Each part of a mixed document is
   checked against its own limit, so a hotel bill with a dinner is checked as a stay and a meal.
   The findings are combined in this order:
   1. duplicate or credit note: `MANUAL_REVIEW`, because the policy says so
   2. any broken rule: `REJECTED`
   3. any open question: `MANUAL_REVIEW`
   4. otherwise: `APPROVED`

The explanation is built from the same findings that produced the decision, so the two cannot
contradict each other.

### Where the policy leaves room for interpretation

| Situation | Decision | Why |
|---|---|---|
| Over the meal or accommodation limit | `REJECTED` | The policy says "at most" and mentions manual review only for other cases |
| Claimed amount differs from the document | `REJECTED` | The policy says it must match. `amount_eur` is the amount on the document |
| Vague claim ("misc", "Item 1") | `MANUAL_REVIEW` | Information is missing, which does not prove that a rule was broken. A person can ask |
| Taxi for "business" between 22:00 and 05:00 | `MANUAL_REVIEW` | Possible, but unusual enough to ask. The hours are in `policy.json` |
| Duplicate document | `MANUAL_REVIEW` for every copy | The pipeline cannot know which claim is the right one |
| Alcohol or a personal item on a mixed receipt | `REJECTED` | The amount must match the document, so a part cannot be paid. The items are named |
| Several purchases on one document | One 200 EUR limit for their sum | Otherwise a large purchase could be split into lines |
| Public transport without a stated purpose | `APPROVED` | The policy says "always" |

### Rate limits and errors

- Requests are spaced to at most 12 per minute (`GEMINI_RPM`), below the free limit of about 15.
  Retries count too.
- HTTP 429 and 5xx, timeouts and connection errors are retried up to 6 attempts, with increasing
  delays. If the server says how long to wait, that is respected.
- If a claim still fails, a PDF is unreadable or the daily quota is used up, the claim gets
  `MANUAL_REVIEW` with the reason, and the run continues.
- Valid answers are saved in `.cache/`. A repeated run calls the model only for claims that failed or
  whose input, prompt or model changed.
- A wrong API key or model name stops the run at once with a clear message.

## Project structure

| Path | Content |
|---|---|
| `main.py` | Command line |
| `policy.json` | Policy text for the model and limits for the code |
| `expense_pipeline/loaders.py` | Reading CSV, PDF and policy, writing results |
| `expense_pipeline/gemini.py` | API client, rate limiter, retries |
| `expense_pipeline/extraction.py` | Prompt, schema, validation, cache |
| `expense_pipeline/rules.py` | Duplicates, policy rules, decision, explanation |
| `expense_pipeline/pipeline.py` | Connects the stages |
| `golden.csv`, `evaluate.py` | Expected answers and the comparison |

## What I would improve with more time

- **Scanned receipts.** Only PDFs with text are read now, scans go to manual review. Gemini can read
  the PDF directly, so this is a natural next step.
- **Other currencies.** They go to manual review. I would convert them with the official rate for the
  document date.
- **Duplicates across runs.** Only claims in the same file are compared. A database of processed
  documents would also catch last month's receipt.
- **A second opinion for uncertain claims.** Ask a stronger model only when the purpose is unclear or
  doubtful.
- **Feedback from reviewers.** Store their final decisions and use them as new test cases.

## Protecting the pipeline from regressions

A small version of this is in the repository. `golden.csv` holds the expected category, amount and
decision for all 40 claims, worked out from the documents and the policy. The pipeline never reads
it. `evaluate.py` lists every difference and returns an error code, so it can be used in CI.

The full process would be:

1. **Every commit:** unit tests for the rules, with values on both sides of each limit. They are free
   and need no model.
2. **Every change of prompt or model:** run the golden set with the new version and compare it with
   the old one, claim by claim. An overall percentage can hide one fixed case and one broken case.
3. **Treat errors differently.** A wrong `APPROVED` costs money, an unnecessary `MANUAL_REVIEW` costs
   a few minutes. The change is blocked by any new wrong `APPROVED`, and by a clear rise in manual
   reviews.
4. **Repeat the run a few times,** because model answers can vary. A claim that changes between runs
   points to an unclear prompt.
5. **Keep a separate test set** that is not used while writing the prompt, and add every real mistake
   to the golden set.
6. **In production:** pin the model version, save the prompt and model version with each result, and
   watch the share of each decision and how often reviewers disagree.
