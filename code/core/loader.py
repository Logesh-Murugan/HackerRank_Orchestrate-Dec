"""Read-only loader for all SQLite tables, CSV requests, and campaign briefs."""

from __future__ import annotations

import collections
import csv
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Row = dict[str, Any]

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")


def _read_table(dataset_dir: Path, name: str) -> list[Row]:
    db_path = dataset_dir / f"{name}.sqlite"
    uri = f"file:{db_path.as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
    finally:
        con.close()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class Dataset:
    root: Path
    scopes: list[Row]
    ads: list[Row]
    ad_limits: list[Row]
    deliveries: list[Row]
    outcome_reports: list[Row]
    secondary_reports: list[Row]
    ab_tests: list[Row]
    video_segments: list[Row]
    briefs: dict[str, str] = field(default_factory=dict)

    # Secondary indexes for fast per-case lookups
    scopes_by_case: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    scope_by_id: dict[str, Row] = field(default_factory=dict, repr=False)
    ad_by_id: dict[str, Row] = field(default_factory=dict, repr=False)
    ads_by_campaign: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    limits_by_scope_ad: dict[tuple[str, str], list[Row]] = field(default_factory=dict, repr=False)
    limits_by_scope: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    deliveries_by_scope: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    delivery_by_id: dict[str, Row] = field(default_factory=dict, repr=False)
    outcomes_by_delivery_event: dict[tuple[str, str], list[Row]] = field(default_factory=dict, repr=False)
    outcomes_by_delivery: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    secondary_by_delivery_metric: dict[tuple[str, str], list[Row]] = field(default_factory=dict, repr=False)
    secondary_by_delivery: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    ab_tests_by_delivery: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    ab_tests_by_comparison: dict[str, list[Row]] = field(default_factory=dict, repr=False)
    segments_by_delivery: dict[str, list[Row]] = field(default_factory=dict, repr=False)

    def build_indexes(self) -> None:
        self.scopes_by_case = collections.defaultdict(list)
        self.scope_by_id = {}
        for s in self.scopes:
            self.scope_by_id[s["scope_id"]] = s
            if s.get("case_id") is not None:
                self.scopes_by_case[s["case_id"]].append(s)

        self.ad_by_id = {}
        self.ads_by_campaign = collections.defaultdict(list)
        for a in self.ads:
            self.ad_by_id[a["ad_id"]] = a
            self.ads_by_campaign[a["campaign_id"]].append(a)

        self.limits_by_scope_ad = collections.defaultdict(list)
        self.limits_by_scope = collections.defaultdict(list)
        for lim in self.ad_limits:
            self.limits_by_scope_ad[(lim["scope_id"], lim["ad_id"])].append(lim)
            self.limits_by_scope[lim["scope_id"]].append(lim)

        self.deliveries_by_scope = collections.defaultdict(list)
        self.delivery_by_id = {}
        for d in self.deliveries:
            self.delivery_by_id[d["delivery_id"]] = d
            self.deliveries_by_scope[d["scope_id"]].append(d)

        self.outcomes_by_delivery_event = collections.defaultdict(list)
        self.outcomes_by_delivery = collections.defaultdict(list)
        for o in self.outcome_reports:
            self.outcomes_by_delivery_event[(o["delivery_id"], o["event"])].append(o)
            self.outcomes_by_delivery[o["delivery_id"]].append(o)

        self.secondary_by_delivery_metric = collections.defaultdict(list)
        self.secondary_by_delivery = collections.defaultdict(list)
        for sr in self.secondary_reports:
            self.secondary_by_delivery_metric[(sr["delivery_id"], sr["metric"])].append(sr)
            self.secondary_by_delivery[sr["delivery_id"]].append(sr)

        self.ab_tests_by_delivery = collections.defaultdict(list)
        self.ab_tests_by_comparison = collections.defaultdict(list)
        for ab in self.ab_tests:
            self.ab_tests_by_delivery[ab["delivery_id"]].append(ab)
            self.ab_tests_by_comparison[ab["comparison_id"]].append(ab)

        self.segments_by_delivery = collections.defaultdict(list)
        for seg in self.video_segments:
            self.segments_by_delivery[seg["delivery_id"]].append(seg)


def _load_briefs(dataset_dir: Path) -> dict[str, str]:
    briefs: dict[str, str] = {}
    brief_dir = dataset_dir / "campaign_briefs"
    if not brief_dir.exists():
        return briefs
    for path in sorted(brief_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        m = _CAMPAIGN_ID_RE.search(text)
        if m:
            briefs[m.group(1)] = text
    return briefs


def load_dataset(dataset_dir: str | Path = "dataset") -> Dataset:
    root = Path(dataset_dir)
    ds = Dataset(
        root=root,
        scopes=_read_table(root, "case_scopes"),
        ads=_read_table(root, "ads"),
        ad_limits=_read_table(root, "ad_limits"),
        deliveries=_read_table(root, "delivery_report"),
        outcome_reports=_read_table(root, "outcome_reports"),
        secondary_reports=_read_table(root, "secondary_reports"),
        ab_tests=_read_table(root, "ab_tests"),
        video_segments=_read_table(root, "video_segment_metrics"),
        briefs=_load_briefs(root),
    )
    ds.build_indexes()
    return ds
