"""Core deterministic dataset loading, retrieval, metrics, and allocation."""

from .loader import Dataset, load_dataset
from .retrieval import (
    get_ab_tests_for_deliveries,
    get_brief_text,
    get_candidate_ads,
    get_case_context,
    get_current_limit,
    get_deliveries_for_scope,
    get_eligible_scopes,
    get_latest_outcome,
    get_latest_secondary,
    get_video_segments_for_deliveries,
    get_visible_limits,
)
from .metrics import (
    AdScopeMetrics,
    check_secondary_limit,
    compute_ad_scope_metrics,
    compute_case_metrics,
    to_decision_metrics_json,
)
from .allocator import AllocationPlan, allocate_case, to_allocations_json

__all__ = [
    "Dataset",
    "load_dataset",
    "get_ab_tests_for_deliveries",
    "get_brief_text",
    "get_candidate_ads",
    "get_case_context",
    "get_current_limit",
    "get_deliveries_for_scope",
    "get_eligible_scopes",
    "get_latest_outcome",
    "get_latest_secondary",
    "get_video_segments_for_deliveries",
    "get_visible_limits",
    "AdScopeMetrics",
    "check_secondary_limit",
    "compute_ad_scope_metrics",
    "compute_case_metrics",
    "to_decision_metrics_json",
    "AllocationPlan",
    "allocate_case",
    "to_allocations_json",
]
