"""Repository layer loading CSV requests, markdown briefs, and SQLite records."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from config import CAMPAIGN_BRIEFS_DIR, CSV_FILES, DATASET_DIR, SQLITE_FILES
from data.database import ReadOnlyDatabaseManager


def split_media_paths(raw_media_path: str | None) -> list[str]:
    """Split newline-separated media_path values (carousel ads) into normalized paths."""
    if not raw_media_path:
        return []
    return [line.strip() for line in raw_media_path.splitlines() if line.strip()]


@dataclass(frozen=True)
class MarketingRequest:
    """Normalized request row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "MarketingRequest":
        def _opt_float(val: str | None) -> Optional[float]:
            s = (val or "").strip()
            return float(s) if s != "" else None

        return cls(
            case_id=row["case_id"].strip(),
            campaign_id=row["campaign_id"].strip(),
            question=row["question"].strip(),
            as_of=row["as_of"].strip(),
            decision_deadline=row["decision_deadline"].strip(),
            budget_usd=float(row["budget_usd"]),
            objective=row["objective"].strip(),
            success_event=row["success_event"].strip(),
            outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
            incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
            secondary_metric=row["secondary_metric"].strip(),
            secondary_operator=row["secondary_operator"].strip(),
            secondary_limit_pct=float(row["secondary_limit_pct"]),
        )


@dataclass(frozen=True)
class CampaignBrief:
    """Parsed campaign brief markdown file indexed by campaign_id."""

    campaign_id: str
    filename: str
    title: str
    about: str
    primary_metric: str
    qualifying_outcome: str
    total_budget_text: str
    testing_allowance_text: str
    decision_deadline_text: str
    raw_markdown: str


class DatasetRepository:
    """Unified read-only interface over CSVs, markdown briefs, and all 8 SQLite DBs."""

    def __init__(
        self,
        db_paths: dict[str, Path] | None = None,
        briefs_dir: Path | None = None,
        csv_files: dict[str, Path] | None = None,
        dataset_dir: Path | None = None,
    ) -> None:
        self.db = ReadOnlyDatabaseManager(db_paths or dict(SQLITE_FILES))
        self.briefs_dir = briefs_dir or CAMPAIGN_BRIEFS_DIR
        self.csv_files = csv_files or dict(CSV_FILES)
        self.dataset_dir = dataset_dir or DATASET_DIR
        self._briefs_by_id: dict[str, CampaignBrief] | None = None

    def load_requests(self, split: str = "scored") -> list[MarketingRequest]:
        """Load 'scored' (500) or 'sample' (37) marketing requests."""
        key = "scored" if split == "scored" else "sample"
        path = self.csv_files[key]
        with path.open("r", encoding="utf-8", newline="") as f:
            return [MarketingRequest.from_row(row) for row in csv.DictReader(f)]

    def load_sample_outputs(self) -> dict[str, dict[str, Any]]:
        """Load sample_output.csv keyed by case_id for regression/evaluation checks."""
        path = self.csv_files["sample_output"]
        with path.open("r", encoding="utf-8", newline="") as f:
            return {row["case_id"]: dict(row) for row in csv.DictReader(f)}

    def _load_all_briefs(self) -> dict[str, CampaignBrief]:
        if self._briefs_by_id is not None:
            return self._briefs_by_id
        briefs: dict[str, CampaignBrief] = {}
        for path in sorted(self.briefs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            cid_match = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
            if not cid_match:
                continue
            campaign_id = cid_match.group(1).strip()
            title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
            about_match = re.search(
                r"## What the campaign is about\s+(.+?)(?=\n## |\Z)", text, flags=re.DOTALL
            )
            pm_match = re.search(r"\*\*Primary metric\*\*\s+(.+)", text)
            qo_match = re.search(r"\*\*Qualifying outcome\*\*\s+(.+)", text)
            tb_match = re.search(r"\*\*Total budget\*\*\s+(.+)", text)
            ta_match = re.search(r"\*\*Testing allowance\*\*\s+(.+)", text)
            dd_match = re.search(r"\*\*Decision deadline\*\*\s+(.+)", text)
            briefs[campaign_id] = CampaignBrief(
                campaign_id=campaign_id,
                filename=path.name,
                title=title_match.group(1).strip() if title_match else path.stem,
                about=about_match.group(1).strip() if about_match else "",
                primary_metric=pm_match.group(1).strip() if pm_match else "",
                qualifying_outcome=qo_match.group(1).strip() if qo_match else "",
                total_budget_text=tb_match.group(1).strip() if tb_match else "",
                testing_allowance_text=ta_match.group(1).strip() if ta_match else "",
                decision_deadline_text=dd_match.group(1).strip() if dd_match else "",
                raw_markdown=text.strip(),
            )
        self._briefs_by_id = briefs
        return briefs

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        """Return the parsed campaign brief for campaign_id."""
        briefs = self._load_all_briefs()
        if campaign_id not in briefs:
            raise KeyError(f"No campaign brief found for '{campaign_id}'")
        return briefs[campaign_id]

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Return all client scopes belonging to case_id."""
        return self.db.query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_peer_scopes_for_campaign(self, campaign_id: str) -> list[dict[str, Any]]:
        """Return peer scopes (case_id IS NULL) linked to peer ads in campaign_id."""
        peer_ads = self.get_ads_for_campaign(campaign_id, ad_source="peer")
        if not peer_ads:
            return []
        ad_ids = [a["ad_id"] for a in peer_ads]
        placeholders = ",".join("?" for _ in ad_ids)
        delivs = self.db.query(
            "delivery_report",
            f"SELECT DISTINCT scope_id FROM delivery_report WHERE ad_id IN ({placeholders})",
            tuple(ad_ids),
        )
        scope_ids = [d["scope_id"] for d in delivs]
        if not scope_ids:
            return []
        s_placeholders = ",".join("?" for _ in scope_ids)
        return self.db.query(
            "case_scopes",
            f"SELECT * FROM case_scopes WHERE case_id IS NULL AND scope_id IN ({s_placeholders}) ORDER BY scope_id",
            tuple(scope_ids),
        )

    def get_ads_for_campaign(
        self, campaign_id: str, ad_source: str | None = None
    ) -> list[dict[str, Any]]:
        """Return ads for campaign_id, with media_paths list pre-split."""
        if ad_source is None:
            rows = self.db.query(
                "ads",
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            )
        else:
            rows = self.db.query(
                "ads",
                "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = ? ORDER BY ad_id",
                (campaign_id, ad_source),
            )
        for row in rows:
            row["media_paths"] = split_media_paths(row.get("media_path"))
        return rows

    def get_ad_by_id(self, ad_id: str) -> Optional[dict[str, Any]]:
        """Return a single ad record with media_paths pre-split."""
        rows = self.db.query("ads", "SELECT * FROM ads WHERE ad_id = ?", (ad_id,))
        if not rows:
            return None
        row = rows[0]
        row["media_paths"] = split_media_paths(row.get("media_path"))
        return row

    def get_deliveries_for_scopes(self, scope_ids: list[str]) -> list[dict[str, Any]]:
        """Return all delivery_report rows for the given scope_ids."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self.db.query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) ORDER BY delivery_id",
            tuple(scope_ids),
        )

    def get_raw_outcome_reports(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        """Return raw outcome_reports rows for delivery_ids (unfiltered by as_of)."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self.db.query(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) ORDER BY reported_on, report_id",
            tuple(delivery_ids),
        )

    def get_raw_secondary_reports(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        """Return raw secondary_reports rows for delivery_ids (unfiltered by as_of)."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self.db.query(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) ORDER BY reported_on, report_id",
            tuple(delivery_ids),
        )

    def get_raw_ad_limits(self, scope_ids: list[str]) -> list[dict[str, Any]]:
        """Return raw ad_limits rows for scope_ids (unfiltered by as_of)."""
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self.db.query(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) ORDER BY reported_on, effective_on, limit_id",
            tuple(scope_ids),
        )

    def get_raw_ab_tests(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        """Return raw ab_tests rows touching delivery_ids, including sibling deliveries in the same comparison."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_rows = self.db.query(
            "ab_tests",
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({placeholders})",
            tuple(delivery_ids),
        )
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_placeholders = ",".join("?" for _ in comp_ids)
        return self.db.query(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({c_placeholders}) ORDER BY comparison_id, arm_id, delivery_id",
            tuple(comp_ids),
        )

    def get_raw_video_segment_metrics(self, delivery_ids: list[str]) -> list[dict[str, Any]]:
        """Return raw video_segment_metrics rows for delivery_ids."""
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        return self.db.query(
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id, segment_start_ms",
            tuple(delivery_ids),
        )

