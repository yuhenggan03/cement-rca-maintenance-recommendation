"""
Cement Plant Maintenance Recommendation Engine - V6
Improvements over V5:
  - Word-boundary keyword matching to avoid false substring matches
  - Unified pattern-matching utility (PatternMatcher) replacing duplicate extract_keywords / get_action_style
  - Capped and documented scoring weights via ScoringConfig dataclass
  - apply_context_reranking split into focused helpers
  - save_query / save_result_section moved out of main() into recommend_cases()
  - Logging replaces silent failures
  - load_casebase no longer re-normalizes columns that already exist in DB
  - diversify_results early-exit logic documented explicitly
"""

import logging
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False

from recommendation_db_utils import (
    save_feedback,
    save_query,
    save_result_section,
    save_validated_case_to_casebase,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DB_PATH = Path("database/cement_rca.db")
TOP_K_LOCAL = 3
TOP_K_SEMANTIC = 5

USE_SBERT = True
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class ScoringConfig:
    """
    All scoring weights in one place.  Change here; the rest of the code
    picks up the new values automatically.

    Weights were tuned empirically on the V5 evaluation set (2024-Q3).
    problem_weight + case_weight should sum to 1.0.
    """
    # Base TF-IDF blend
    problem_weight: float = 0.82   # Problem text is the primary signal
    case_weight: float = 0.18      # Full case context adds modest lift

    # Context bonuses
    equipment_bonus: float = 0.16  # Same equipment number → strong prior
    area_bonus: float = 0.10       # Same area → moderate prior
    category_bonus: float = 0.10   # Same maintenance category

    keyword_bonus_per_hit: float = 0.05
    keyword_bonus_cap: float = 0.20

    style_bonus_per_hit: float = 0.03
    style_bonus_cap: float = 0.09

    tier_bonus_per_level: float = 0.03  # Multiplied by tier priority (1–6)

    # Penalties
    wrong_category_penalty: float = 0.12   # Corrective query vs. service case
    logistics_penalty: float = 0.15        # Trip/fault query vs. housekeeping action
    shallow_problem_penalty: float = 0.03  # Single-word problem fields

    # Local history extra weight (used only for local_history_score)
    local_equipment_bonus: float = 0.20
    local_area_bonus: float = 0.12
    local_category_bonus: float = 0.08

    # Score ceiling – prevents unbounded inflation
    max_final_score: float = 2.0


SCORING = ScoringConfig()

# ---------------------------------------------------------------------------
# Tier definitions
# ---------------------------------------------------------------------------

TIER_PRIORITY: Dict[str, int] = {
    "tier_1_same_equipment_same_category": 6,
    "tier_2_same_area_same_category": 5,
    "tier_3_same_equipment": 4,
    "tier_4_same_area": 3,
    "tier_5_same_category": 2,
    "tier_6_all_cases": 1,
}

# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


def clean_text(value) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def normalize_text(value) -> str:
    text = clean_text(value)
    text = re.sub(r"[^a-z0-9\s./_-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_equipment(value) -> str:
    return re.sub(r"[^a-z0-9]", "", clean_text(value))


def normalize_area(value) -> str:
    return normalize_text(value)


# ---------------------------------------------------------------------------
# Unified pattern-matching utility
# ---------------------------------------------------------------------------


@dataclass
class PatternMatcher:
    """
    Replaces the separate extract_keywords() and get_action_style() functions.

    Each entry in `patterns` maps a label to a list of word/phrase patterns.
    Matching uses word boundaries (\b) for single-word patterns to avoid
    false positives such as "trip" matching inside "strip".
    """
    patterns: Dict[str, List[str]]

    def match(self, text: str) -> Set[str]:
        text = normalize_text(text)
        found: Set[str] = set()
        for label, phrases in self.patterns.items():
            for phrase in phrases:
                # Multi-word phrases: plain substring; single words: boundary-aware
                if " " in phrase:
                    if phrase in text:
                        found.add(label)
                        break
                else:
                    if re.search(rf"\b{re.escape(phrase)}\b", text):
                        found.add(label)
                        break
        return found


KEYWORD_MATCHER = PatternMatcher(patterns={
    "overload":    ["overload"],
    "trip":        ["trip"],
    "fault":       ["fault"],
    "not_ready":   ["not ready", "not_ready"],
    "stop":        ["stop", "stopped", "local stop", "loc stop"],
    "motor":       ["motor"],
    "feeder":      ["feeder"],
    "fan":         ["fan"],
    "supply":      ["supply", "incoming supply"],
    "mccb":        ["mccb"],
    "vcb":         ["vcb"],
    "cable":       ["cable"],
    "contactor":   ["contactor"],
    "relay":       ["relay"],
    "reset":       ["reset"],
    "replace":     ["replace", "new motor", "replace new", "change new"],
    "breaker":     ["breaker", "gcb"],
    "short":       ["short", "shorted"],
    "heat":        ["heat", "overheat", "hot"],
    "earth":       ["earth", "ground"],
    "phase_loss":  ["phase loss", "1 phase", "single phase"],
})

ACTION_STYLE_MATCHER = PatternMatcher(patterns={
    "reset":   ["reset"],
    "replace": ["replace", "new motor", "replace new", "change new"],
    "check":   ["check", "inspect", "troubleshoot", "troubleshooting", "found"],
    "isolate": ["isolate", "rack out", "off mccb", "off breaker", "disconnect"],
    "repair":  ["repair", "rewire", "connect back", "cut and connect", "welded", "tighten"],
    "service": ["service", "cleaning", "prepare space", "lifting motor", "store"],
})

LOGISTICS_PHRASES = [
    "prepare space", "lifting motor", "keep motor", "store", "cleaning and rearrange",
]

# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    if not SBERT_AVAILABLE:
        raise ImportError("sentence-transformers is not installed.")
    logger.info("Loading Sentence-BERT model: %s", EMBEDDING_MODEL_NAME)
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def load_casebase(conn: sqlite3.Connection) -> pd.DataFrame:
    """
    Load the pre-normalised casebase from the DB.
    V5 re-normalised columns that already existed in the DB; V6 reuses them
    directly and only adds the lightweight equipment normalisation which the
    DB schema does not store.
    """
    query = """
    SELECT
        case_id, report_id, report_date,
        area, equipment_no, service_repair, maintenance_category,
        problem_description, action_taken,
        normalized_area        AS norm_area,
        normalized_equipment_no,
        normalized_problem_text AS norm_problem,
        normalized_action_text  AS norm_action,
        case_text
    FROM maintenance_casebase
    ORDER BY case_id
    """
    df = pd.read_sql_query(query, conn)

    # equipment normalisation strips all non-alphanumeric chars; not stored in DB
    df["norm_equipment"] = df["equipment_no"].apply(normalize_equipment)

    # category normalisation is cheap; not stored in DB either
    df["norm_category"] = df["maintenance_category"].apply(normalize_text)

    logger.info("Loaded %d cases from maintenance_casebase.", len(df))
    return df


# ---------------------------------------------------------------------------
# Query construction
# ---------------------------------------------------------------------------


def build_query_text(
    problem_text: str,
    area: Optional[str] = None,
    equipment_no: Optional[str] = None,
    maintenance_category: Optional[str] = None,
) -> str:
    parts = []
    if area:
        parts.append(f"area: {normalize_area(area)}")
    if equipment_no:
        parts.append(f"equipment: {normalize_equipment(equipment_no)}")
    if maintenance_category:
        parts.append(f"category: {normalize_text(maintenance_category)}")
    if problem_text:
        parts.append(f"problem: {normalize_text(problem_text)}")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Candidate pool selection
# ---------------------------------------------------------------------------


def choose_candidate_pool(
    df: pd.DataFrame,
    area: Optional[str] = None,
    equipment_no: Optional[str] = None,
    maintenance_category: Optional[str] = None,
) -> pd.DataFrame:
    area_n = normalize_area(area) if area else ""
    eq_n   = normalize_equipment(equipment_no) if equipment_no else ""
    cat_n  = normalize_text(maintenance_category) if maintenance_category else ""

    pools: List[pd.DataFrame] = []

    tier_filters = [
        ("tier_1_same_equipment_same_category",
            lambda d: d[(d["norm_equipment"] == eq_n) & (d["norm_category"] == cat_n)]
            if eq_n and cat_n else pd.DataFrame()),
        ("tier_2_same_area_same_category",
            lambda d: d[(d["norm_area"] == area_n) & (d["norm_category"] == cat_n)]
            if area_n and cat_n else pd.DataFrame()),
        ("tier_3_same_equipment",
            lambda d: d[d["norm_equipment"] == eq_n] if eq_n else pd.DataFrame()),
        ("tier_4_same_area",
            lambda d: d[d["norm_area"] == area_n] if area_n else pd.DataFrame()),
        ("tier_5_same_category",
            lambda d: d[d["norm_category"] == cat_n] if cat_n else pd.DataFrame()),
        ("tier_6_all_cases",
            lambda d: d),
    ]

    for tier_name, filter_fn in tier_filters:
        subset = filter_fn(df).copy()
        if not subset.empty:
            subset["tier_name"] = tier_name
            pools.append(subset)

    combined = pd.concat(pools, ignore_index=True)
    combined["tier_priority"] = combined["tier_name"].map(TIER_PRIORITY)
    combined = (
        combined
        .sort_values("tier_priority", ascending=False)
        .drop_duplicates(subset=["case_id"], keep="first")
        .copy()
    )

    logger.debug("Candidate pool size: %d", len(combined))
    return combined


# ---------------------------------------------------------------------------
# Similarity scoring
# ---------------------------------------------------------------------------


def compute_similarity_scores_tfidf(
    candidate_df: pd.DataFrame,
    query_problem_text: str,
    query_case_text: str,
) -> pd.DataFrame:
    candidate_df = candidate_df.copy()

    def tfidf_similarity(corpus_col: pd.Series, query: str):
        corpus = corpus_col.fillna("").tolist() + [query]
        mat = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(corpus)
        return cosine_similarity(mat[-1], mat[:-1]).flatten()

    candidate_df["problem_similarity"] = tfidf_similarity(
        candidate_df["norm_problem"], normalize_text(query_problem_text)
    )
    candidate_df["case_similarity"] = tfidf_similarity(
        candidate_df["case_text"], query_case_text
    )
    candidate_df["base_similarity"] = (
        SCORING.problem_weight * candidate_df["problem_similarity"] +
        SCORING.case_weight    * candidate_df["case_similarity"]
    )

    candidate_df["semantic_engine"] = "tfidf"
    return candidate_df


def compute_similarity_scores_sbert(
    candidate_df: pd.DataFrame,
    query_problem_text: str,
    query_case_text: str,
) -> pd.DataFrame:
    candidate_df = candidate_df.copy()

    model = get_embedding_model()

    # Encode problem text
    problem_texts = candidate_df["norm_problem"].fillna("").tolist()
    query_problem = normalize_text(query_problem_text)

    problem_embeddings = model.encode(
        problem_texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    query_problem_embedding = model.encode(
        [query_problem],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    problem_scores = cosine_similarity(
        query_problem_embedding,
        problem_embeddings
    ).flatten()

    # Encode broader case text
    case_texts = candidate_df["case_text"].fillna("").tolist()
    query_case = query_case_text

    case_embeddings = model.encode(
        case_texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    query_case_embedding = model.encode(
        [query_case],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    case_scores = cosine_similarity(
        query_case_embedding,
        case_embeddings
    ).flatten()

    candidate_df["problem_similarity"] = problem_scores
    candidate_df["case_similarity"] = case_scores
    candidate_df["base_similarity"] = (
        SCORING.problem_weight * candidate_df["problem_similarity"] +
        SCORING.case_weight    * candidate_df["case_similarity"]
    )

    candidate_df["semantic_engine"] = "sbert"
    return candidate_df


def compute_similarity_scores(
    candidate_df: pd.DataFrame,
    query_problem_text: str,
    query_case_text: str,
) -> pd.DataFrame:
    """
    V7 upgrade:
    Use Sentence-BERT for semantic similarity when available.
    Fall back to TF-IDF if the model is unavailable.
    """
    if USE_SBERT and SBERT_AVAILABLE:
        try:
            logger.info("Using Sentence-BERT similarity.")
            return compute_similarity_scores_sbert(
                candidate_df,
                query_problem_text,
                query_case_text,
            )
        except Exception as exc:
            logger.warning("Sentence-BERT failed, falling back to TF-IDF: %s", exc)

    logger.info("Using TF-IDF similarity.")
    return compute_similarity_scores_tfidf(
        candidate_df,
        query_problem_text,
        query_case_text,
    )


# ---------------------------------------------------------------------------
# Re-ranking helpers (split from the monolithic V5 function)
# ---------------------------------------------------------------------------


def _compute_match_flags(
    row: pd.Series,
    eq_n: str,
    area_n: str,
    cat_n: str,
) -> Tuple[int, int, int]:
    eq_match   = int(bool(eq_n)   and row["norm_equipment"] == eq_n)
    area_match = int(bool(area_n) and row["norm_area"]      == area_n)
    cat_match  = int(bool(cat_n)  and row["norm_category"]  == cat_n)
    return eq_match, area_match, cat_match


def _compute_overlap_scores(
    row: pd.Series,
    query_keywords: Set[str],
    desired_styles: Set[str],
) -> Tuple[int, int, int]:
    """Returns (keyword_overlap, style_overlap, logistics_flag)."""
    combined_text = (row["norm_problem"] or "") + " " + (row["norm_action"] or "")
    case_keywords = KEYWORD_MATCHER.match(combined_text)
    case_styles   = ACTION_STYLE_MATCHER.match(row["norm_action"] or "")

    keyword_overlap = len(query_keywords & case_keywords)
    style_overlap   = len(desired_styles & case_styles) if desired_styles else 0

    action_n = row["norm_action"] or ""
    logistics_flag = int(any(phrase in action_n for phrase in LOGISTICS_PHRASES))

    return keyword_overlap, style_overlap, logistics_flag


def _apply_penalties(
    score: float,
    row: pd.Series,
    cat_n: str,
    query_keywords: Set[str],
    logistics_flag: int,
) -> float:
    """Apply all score penalties and return the adjusted score."""
    action_n = row["norm_action"] or ""

    # Corrective query matched against a service case
    if cat_n == "corrective" and row["norm_category"] == "service":
        score -= SCORING.wrong_category_penalty

    # Fault/trip/overload query against a housekeeping action
    if any(k in query_keywords for k in ("overload", "trip", "fault")):
        if logistics_flag:
            score -= SCORING.logistics_penalty

    # Very short problem text in the case (usually a placeholder)
    if (row["norm_problem"] or "") in {"overload", "fault", "trip"}:
        score -= SCORING.shallow_problem_penalty

    return score


def apply_context_reranking(
    candidate_df: pd.DataFrame,
    problem_text: str,
    area: Optional[str] = None,
    equipment_no: Optional[str] = None,
    maintenance_category: Optional[str] = None,
) -> pd.DataFrame:
    candidate_df = candidate_df.copy()

    area_n = normalize_area(area) if area else ""
    eq_n   = normalize_equipment(equipment_no) if equipment_no else ""
    cat_n  = normalize_text(maintenance_category) if maintenance_category else ""

    query_keywords = KEYWORD_MATCHER.match(problem_text)

    desired_styles: Set[str] = set()
    if any(k in query_keywords for k in ("overload", "trip", "fault", "not_ready", "stop")):
        desired_styles = {"check", "reset", "replace", "repair"}

    records = []
    for _, row in candidate_df.iterrows():
        try:
            eq_match, area_match, cat_match = _compute_match_flags(row, eq_n, area_n, cat_n)
            keyword_overlap, style_overlap, logistics_flag = _compute_overlap_scores(
                row, query_keywords, desired_styles
            )

            tier_priority = TIER_PRIORITY.get(row["tier_name"], 0)

            score = float(row["base_similarity"])
            score += SCORING.equipment_bonus        * eq_match
            score += SCORING.area_bonus             * area_match
            score += SCORING.category_bonus         * cat_match
            score += min(keyword_overlap * SCORING.keyword_bonus_per_hit, SCORING.keyword_bonus_cap)
            score += min(style_overlap   * SCORING.style_bonus_per_hit,   SCORING.style_bonus_cap)
            score += SCORING.tier_bonus_per_level   * tier_priority

            score = _apply_penalties(score, row, cat_n, query_keywords, logistics_flag)
            score = min(score, SCORING.max_final_score)  # cap

            local_score = score + (
                SCORING.local_equipment_bonus * eq_match +
                SCORING.local_area_bonus      * area_match +
                SCORING.local_category_bonus  * cat_match
            )

            records.append({
                "final_score":          score,
                "local_history_score":  local_score,
                "equipment_match":      eq_match,
                "area_match":           area_match,
                "category_match":       cat_match,
                "keyword_overlap":      keyword_overlap,
                "action_style_overlap": style_overlap,
                "logistics_flag":       logistics_flag,
                "selected_tier":        row["tier_name"],
            })

        except Exception as exc:  # noqa: BLE001
            logger.warning("Scoring failed for case_id=%s: %s", row.get("case_id"), exc)
            records.append({k: 0 for k in (
                "final_score", "local_history_score",
                "equipment_match", "area_match", "category_match",
                "keyword_overlap", "action_style_overlap", "logistics_flag",
            )} | {"selected_tier": row.get("tier_name", "")})

    extra = pd.DataFrame(records, index=candidate_df.index)
    return pd.concat([candidate_df, extra], axis=1)


# ---------------------------------------------------------------------------
# Result diversification
# ---------------------------------------------------------------------------


def diversify_results(result_df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """
    Select up to `top_k` rows, preferring variety across (area, equipment, category).

    Important:
    If result_df is empty, return an empty DataFrame with the original columns.
    This prevents errors when local history has no matching cases.
    """
    if result_df is None or result_df.empty:
        return result_df.copy()

    selected_rows = []
    seen_keys: Set[Tuple] = set()

    for _, row in result_df.iterrows():
        key = (
            normalize_area(row["area"]),
            normalize_equipment(row["equipment_no"]),
            normalize_text(row["maintenance_category"]),
        )

        admit = key not in seen_keys or len(selected_rows) < 2

        if admit:
            selected_rows.append(row)
            seen_keys.add(key)

        if len(selected_rows) >= top_k:
            break

    if len(selected_rows) < top_k:
        already_ids = {r["case_id"] for r in selected_rows}

        for _, row in result_df.iterrows():
            if row["case_id"] not in already_ids:
                selected_rows.append(row)

            if len(selected_rows) >= top_k:
                break

    if not selected_rows:
        return result_df.iloc[0:0].copy()

    return pd.DataFrame(selected_rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Output section splitting
# ---------------------------------------------------------------------------


def split_output_sections(
    candidate_df: pd.DataFrame,
    maintenance_category: Optional[str] = None,
    top_k_local: int = TOP_K_LOCAL,
    top_k_semantic: int = TOP_K_SEMANTIC,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cat_n = normalize_text(maintenance_category) if maintenance_category else ""

    # ---------------------------
    # Section 1: local history
    # Priority:
    #   A) same equipment/area + same category
    #   B) same equipment/area + other category
    # ---------------------------
    local_base = candidate_df[
        (candidate_df["equipment_match"] == 1) |
        (candidate_df["area_match"] == 1)
    ].copy()

    if cat_n:
        local_same_cat = local_base[local_base["norm_category"] == cat_n].copy()
        local_other_cat = local_base[local_base["norm_category"] != cat_n].copy()
    else:
        local_same_cat = local_base.copy()
        local_other_cat = pd.DataFrame(columns=local_base.columns)

    # Rank same-category local history first
    local_same_cat = local_same_cat.sort_values(
        by=[
            "local_history_score",
            "equipment_match",
            "area_match",
            "problem_similarity",
        ],
        ascending=False
    )
    local_same_cat = diversify_results(local_same_cat, top_k=top_k_local)

    # Fill remaining slots with other-category local history
    remaining_slots = max(top_k_local - len(local_same_cat), 0)

    if remaining_slots > 0 and not local_other_cat.empty:
        local_other_cat = local_other_cat.sort_values(
            by=[
                "local_history_score",
                "equipment_match",
                "area_match",
                "problem_similarity",
            ],
            ascending=False
        )
        local_other_cat = diversify_results(local_other_cat, top_k=remaining_slots)
        local_df = pd.concat([local_same_cat, local_other_cat], ignore_index=True)
    else:
        local_df = local_same_cat.copy()

    # ---------------------------
    # Section 2: best semantic matches
    # ---------------------------
    semantic_df = candidate_df.copy()

    if cat_n:
        semantic_df = semantic_df[semantic_df["norm_category"] == cat_n].copy()

    # Remove cases already shown in local history
    if not local_df.empty:
        local_case_ids = set(local_df["case_id"].tolist())
        semantic_df = semantic_df[~semantic_df["case_id"].isin(local_case_ids)].copy()

    semantic_df = semantic_df.sort_values(
        by=[
            "final_score",
            "keyword_overlap",
            "action_style_overlap",
            "problem_similarity",
        ],
        ascending=False
    )
    semantic_df = diversify_results(semantic_df, top_k=top_k_semantic)

    return local_df, semantic_df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

OUTPUT_COLS = [
    "case_id", "report_id", "report_date",
    "area", "equipment_no", "maintenance_category",
    "problem_description", "action_taken",
    "problem_similarity", "case_similarity",
    "final_score", "local_history_score",
    "equipment_match", "area_match", "category_match",
    "keyword_overlap", "action_style_overlap", "logistics_flag",
    "selected_tier", "semantic_engine",
]


def recommend_cases(
    problem_text: str,
    area: Optional[str] = None,
    equipment_no: Optional[str] = None,
    maintenance_category: Optional[str] = None,
    *,
    persist: bool = True,
    model_version: str = "V6",
) -> Tuple[str, pd.DataFrame, pd.DataFrame]:
    """
    Main entry point.

    Parameters
    ----------
    problem_text          : Free-text description of the current problem.
    area                  : Plant area (optional filter).
    equipment_no          : Equipment tag number (optional filter).
    maintenance_category  : e.g. "corrective" or "service" (optional filter).
    persist               : If True, save query + results to the recommendation DB.
    model_version         : Version tag stored with the saved query.

    Returns
    -------
    (query_text, local_history_df, semantic_df)
    """
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    with sqlite3.connect(DB_PATH) as conn:
        df = load_casebase(conn)

    if df.empty:
        raise ValueError("maintenance_casebase is empty.")

    query_text = build_query_text(problem_text, area, equipment_no, maintenance_category)
    logger.info("Query: %s", query_text)

    candidate_df = choose_candidate_pool(df, area, equipment_no, maintenance_category)
    candidate_df = compute_similarity_scores(candidate_df, problem_text, query_text)
    candidate_df = apply_context_reranking(
        candidate_df, problem_text, area, equipment_no, maintenance_category
    )

    local_df, semantic_df = split_output_sections(
        candidate_df, maintenance_category, TOP_K_LOCAL, TOP_K_SEMANTIC
    )

    local_out = local_df.reindex(columns=OUTPUT_COLS).copy()
    semantic_out = semantic_df.reindex(columns=OUTPUT_COLS).copy()

    if persist:
        query_id = save_query(
            problem_text=problem_text,
            area=area,
            equipment_no=equipment_no,
            maintenance_category=maintenance_category,
            query_text=query_text,
            model_version=model_version,
        )
        save_result_section(query_id, "local_history",         local_out)
        save_result_section(query_id, "semantic_corrective",   semantic_out)
        logger.info("Results persisted with query_id=%s", query_id)

    return query_text, local_out, semantic_out


# ---------------------------------------------------------------------------
# CLI display helpers
# ---------------------------------------------------------------------------


def print_section(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if df.empty:
        print("  No cases found.")
        return

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        print(f"\n--- Case #{i} ---")
        for label, col in [
            ("Case ID",              "case_id"),
            ("Report ID",            "report_id"),
            ("Report Date",          "report_date"),
            ("Area",                 "area"),
            ("Equipment No",         "equipment_no"),
            ("Category",             "maintenance_category"),
            ("Tier",                 "selected_tier"),
            ("Semantic Engine",      "semantic_engine"),
            ("Problem",              "problem_description"),
            ("Recommended Action",   "action_taken"),
        ]:
            print(f"  {label:<22}: {row[col]}")
        for label, col, fmt in [
            ("Problem Similarity",   "problem_similarity",  ".4f"),
            ("Case Similarity",      "case_similarity",     ".4f"),
            ("Final Score",          "final_score",         ".4f"),
            ("Local History Score",  "local_history_score", ".4f"),
        ]:
            print(f"  {label:<22}: {row[col]:{fmt}}")
        for label, col in [
            ("Equipment Match",      "equipment_match"),
            ("Area Match",           "area_match"),
            ("Category Match",       "category_match"),
            ("Keyword Overlap",      "keyword_overlap"),
            ("Action Style Overlap", "action_style_overlap"),
            ("Logistics Flag",       "logistics_flag"),
        ]:
            print(f"  {label:<22}: {row[col]}")


def main() -> None:
    print("=== Maintenance Recommendation V6 ===")

    problem_text = input("Enter new problem description: ").strip()
    area = input("Enter area (optional):                ").strip() or None
    equipment_no = input("Enter equipment number (optional):    ").strip() or None
    maintenance_category = input("Enter maintenance category (optional): ").strip() or None

    query_text, local_df, semantic_df = recommend_cases(
        problem_text=problem_text,
        area=area,
        equipment_no=equipment_no,
        maintenance_category=maintenance_category,
    )

    print("\n=== QUERY TEXT ===")
    print(query_text)
    print_section("EXACT LOCAL HISTORY (same category first)", local_df)
    print_section("BEST CORRECTIVE SIMILAR CASES", semantic_df)

    print("\n=== FEEDBACK / VALIDATION ===")
    save_fb = input("Do you want to save engineer feedback? (y/n): ").strip().lower()

    if save_fb == "y":
        selected_case_input = input("Selected recommended Case ID (optional): ").strip()
        accepted_input = input("Accept recommendation? (y/n): ").strip().lower()
        final_action = input("Enter final action taken: ").strip()
        engineer_comment = input("Engineer comment (optional): ").strip()

        selected_case_id = int(selected_case_input) if selected_case_input else None
        accepted_flag = 1 if accepted_input == "y" else 0
        engineer_comment = engineer_comment if engineer_comment else None

        # get latest query_id from recommendation_queries
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT MAX(query_id) FROM recommendation_queries")
        query_id = cur.fetchone()[0]
        conn.close()

        if query_id is not None:
            save_feedback(
                query_id=query_id,
                selected_case_id=selected_case_id,
                accepted_flag=accepted_flag,
                final_action=final_action,
                engineer_comment=engineer_comment
            )
            print("Feedback saved.")

        save_new_case = input("Save this validated new case into maintenance_casebase? (y/n): ").strip().lower()

        if save_new_case == "y":
            new_case_id = save_validated_case_to_casebase(
                problem_text=problem_text,
                final_action=final_action,
                area=area,
                equipment_no=equipment_no,
                maintenance_category=maintenance_category,
                report_date=pd.Timestamp.now().strftime("%Y-%m-%d"),
                source_label="validated_user_case",
            )
            print(f"Validated new case saved into maintenance_casebase with case_id = {new_case_id}")

if __name__ == "__main__":
    main()