"""CLI entry point to run the campaign optimization agent and write output CSV + traces."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.planner import CampaignAgentPlanner  # noqa: E402
from agent.reasoning import LLMClient, UsageTracker  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_OUTPUT_PATH,
    EVALUATION_DIR,
    OUTPUT_COLUMNS,
    get_model_config,
)
from data.repository import DatasetRepository, MarketingRequest  # noqa: E402
from multimodal.media_cache import MediaCache  # noqa: E402
from multimodal.media_inspector import MediaInspector  # noqa: E402


def write_output_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write UTF-8 LF CSV matching the exact 8-column output contract."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in OUTPUT_COLUMNS})


def run_pipeline(
    *,
    split: str = "scored",
    output_path: Path | None = None,
    limit: int | None = None,
    workers: int = 4,
    case_ids: list[str] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute the live LLM agent pipeline on 'sample' or 'scored' requests."""
    model_cfg = get_model_config()
    if model_cfg is None:
        raise RuntimeError(
            "No LLM API credentials configured in environment variables.\n"
            "Set one of GEMINI_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY, "
            "OPENROUTER_API_KEY, or ANTHROPIC_API_KEY (or create code/.env from code/.env.example) "
            "before running code/main.py."
        )

    repo = DatasetRepository()
    requests: list[MarketingRequest] = repo.load_requests(split=split)
    if case_ids:
        target_set = set(case_ids)
        requests = [r for r in requests if r.case_id in target_set]
    if limit is not None:
        requests = requests[:limit]

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_traces = EVALUATION_DIR / f"traces_{split}.checkpoint.jsonl"
    checkpoint_usage = EVALUATION_DIR / f"usage_{split}.checkpoint.json"

    tracker = UsageTracker()
    results_by_case: dict[str, dict[str, Any]] = {}
    if resume and checkpoint_traces.exists():
        for line in checkpoint_traces.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                results_by_case[obj["row"]["case_id"]] = obj
        if checkpoint_usage.exists():
            from agent.reasoning import ModelCallRecord
            u_data = json.loads(checkpoint_usage.read_text(encoding="utf-8"))
            for c in u_data.get("calls", []):
                tracker.calls.append(ModelCallRecord(**c))
            tracker.retry_events.extend(u_data.get("retries", []))
    elif not resume and checkpoint_traces.exists():
        checkpoint_traces.unlink()

    llm_client = LLMClient(model_cfg, tracker=tracker)
    cache = MediaCache()
    inspector = MediaInspector(llm_client=llm_client, cache=cache)
    planner = CampaignAgentPlanner(repo=repo, llm_client=llm_client, media_inspector=inspector)

    pending = [r for r in requests if r.case_id not in results_by_case]
    total = len(requests)
    done_cnt = len(results_by_case)

    def _save_checkpoint(res_obj: dict[str, Any]) -> None:
        with checkpoint_traces.open("a", encoding="utf-8", newline="\n") as cf:
            cf.write(json.dumps(res_obj, ensure_ascii=False) + "\n")
        checkpoint_usage.write_text(
            json.dumps({"calls": tracker.to_json(), "retries": tracker.retry_events}, ensure_ascii=False),
            encoding="utf-8",
        )

    if workers <= 1:
        for req in pending:
            done_cnt += 1
            print(f"[{done_cnt}/{total}] solving {req.case_id} ({req.campaign_id})...", file=sys.stderr, flush=True)
            res_obj = planner.solve_case(req)
            results_by_case[req.case_id] = res_obj
            _save_checkpoint(res_obj)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(planner.solve_case, req): req.case_id for req in pending}
            for fut in as_completed(futs):
                cid = futs[fut]
                res_obj = fut.result()
                results_by_case[cid] = res_obj
                _save_checkpoint(res_obj)
                done_cnt += 1
                print(f"[{done_cnt}/{total}] finished {cid}", file=sys.stderr, flush=True)

    ordered_results = [results_by_case[r.case_id] for r in requests]
    ordered_rows = [res["row"] for res in ordered_results]

    out_csv = output_path or (
        DEFAULT_OUTPUT_PATH if split == "scored" else EVALUATION_DIR / f"{split}_output.generated.csv"
    )
    write_output_csv(ordered_rows, out_csv)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    traces_path = EVALUATION_DIR / f"traces_{split}.jsonl"
    with traces_path.open("w", encoding="utf-8", newline="\n") as tf:
        for res in ordered_results:
            tf.write(json.dumps(res, ensure_ascii=False) + "\n")

    usage_summary = tracker.summarize(num_requests=len(requests))
    usage_json_path = EVALUATION_DIR / f"usage_{split}.json"
    usage_payload = {
        "split": split,
        "summary": usage_summary,
        "calls": tracker.to_json(),
        "retries": tracker.retry_events,
    }
    usage_json_path.write_text(
        json.dumps(usage_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "split": split,
        "num_cases": len(ordered_rows),
        "output_csv": str(out_csv),
        "traces_path": str(traces_path),
        "usage_json_path": str(usage_json_path),
        "usage_summary": usage_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run HackerRank Orchestrate December 2026 campaign optimization agent."
    )
    parser.add_argument(
        "--split",
        choices=["scored", "sample"],
        default="scored",
        help="Dataset split to run (default: scored).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (defaults to repo-root output.csv for scored split).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of requests to process.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker count (default: 4).",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Run only specific case_id(s) (repeatable).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint files in code/evaluation/ if present.",
    )
    args = parser.parse_args(argv)

    try:
        summary = run_pipeline(
            split=args.split,
            output_path=args.output,
            limit=args.limit,
            workers=args.workers,
            case_ids=args.case_ids,
            resume=args.resume,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

