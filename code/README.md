# Campaign Budget & Creative Optimization Agent

Modular AI-powered campaign optimization agent and evaluator for **HackerRank Orchestrate · December 2026**.

## Architecture

- `code/config.py`: Dataset paths, provider detection from environment variables, model tier routing (`fast` / `strong` / `vision`), and token cost rates.
- `code/data/`: Read-only SQLite access (`database.py`), CSV/brief/media-path loader (`repository.py`), strict `as_of` cutoff & snapshot resolution (`cutoff_engine.py`), and pooled primary/secondary/projection math (`metrics.py`).
- `code/multimodal/`: SHA-256 content-hashed cache (`media_cache.py`) and PIL/ffmpeg/multimodal creative inspector (`media_inspector.py`) supporting single images, cropped renders, newline-separated image carousels, and timestamped video keyframes.
- `code/agent/`:
  - `reasoning.py`: Multi-provider LLM client (`gemini`, `openai`, `openrouter`, `anthropic`), thread-safe real token/cost tracker (`UsageTracker`), and bounded 8-tool retrieval runtime (`CaseToolbelt`).
  - `constraint_extractor.py`: LLM structured extraction of per-variant values, reservation rules, crop restrictions, and test pricing/timing parameters + deterministic settlement date calculation.
  - `allocation_optimizer.py`: Constrained MILP / mutually exclusive reservation solver enforcing eligibility, scope caps, ad caps, capacity limits, and secondary metric thresholds.
  - `verifier.py`: Independent validation of schema, budget reconciliation, cutoff safety, citation grounding, and constraint compliance.
  - `planner.py`: End-to-end bounded agent loop with verifier-driven self-repair.
- `code/evaluation/main.py`: Independent evaluator auditing Evidence, Reasoning, and Decision across every case to generate `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

1. Install Python dependencies (`Python 3.10+`) and ensure `ffmpeg` / `ffprobe` are on `PATH`:
   ```bash
   pip install -r code/requirements.txt
   ```
2. Set an API key in your environment (see `code/.env.example`):
   ```bash
   # PowerShell example:
   $env:GEMINI_API_KEY="your-api-key"
   ```

## Run & Evaluate

Run automated unit and sample-regression tests:
```bash
pytest code/tests -v
```

Run against the 37 worked samples first:
```bash
python code/main.py --split sample --workers 4
python code/evaluation/main.py --split sample
```

Generate the full 500-case `output.csv` at the repository root and evaluate:
```bash
python code/main.py
python code/evaluation/main.py --split scored
```

## Comparisons, Evaluation, and Reproducibility

- **A/B Comparisons:** `planner.py` pools multi-delivery arms using raw spend, outcomes, and secondary numerators/denominators (never averaging percentages). The LLM assesses whether an experiment isolated one variable, compared full ads, was confounded, or contains pending arms, and proposes single-variable follow-up tests with budget and deadline feasibility computed deterministically.
- **Evaluator:** `code/evaluation/main.py` independently re-queries the SQLite databases as of `request.as_of`, recomputes pooled metrics, checks tool traces and citation integrity, verifies budget/eligibility/cap constraints, writes one `PASS`/`FAIL` verdict per `case_id` to `evaluation/evaluation.md`, and summarizes logged model telemetry into `evaluation/usage_report.md`.
- **Reproducibility & Cost:** Calls run at `temperature=0.0` with deterministic optimization (`scipy.optimize.milp`) and SHA-256 media caching (`code/multimodal/creative_cache.json`). Minor wording variance can still occur across provider model updates; routine extraction uses the `fast` tier while complex economic/creative/repair steps route to the `strong` tier.

