import json
import logging
from pathlib import Path
from typing import Any

from backend.app.core.config import settings

logger = logging.getLogger(__name__)

ALLOWED_CATEGORIES: set[str] = {
    "Authentication",
    "Payments",
    "Refunds",
    "Shipping",
    "Troubleshooting",
    "General questions",
    "Unanswerable questions",
}

ALLOWED_QUESTION_TYPES: set[str] = {
    "simple",
    "multi-hop",
    "unanswerable",
    "prompt_injection",
}

REQUIRED_QUESTION_KEYS: set[str] = {
    "id",
    "question",
    "category",
    "type",
    "is_answerable",
}

REQUIRED_GROUND_TRUTH_KEYS: set[str] = {
    "id",
    "expected_sources",
    "expected_answer",
    "relevant_chunk_ids",
}

REQUIRED_EVALUATION_KEYS: set[str] = {
    "id",
    "question",
    "expected_answer",
    "relevant_chunk_ids",
    "category",
    "type",
    "is_answerable",
    "expected_sources",
}


def _load_json_list(file_path: Path, label: str) -> list[dict[str, Any]]:
    """Load a JSON file and validate that it is a non-empty list of dicts."""
    if not file_path.exists():
        raise FileNotFoundError(f"{label} file not found: {file_path}")

    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label} file '{file_path}': {exc}") from exc

    if not isinstance(data, list) or not data:
        raise ValueError(f"{label} file '{file_path}' must contain a non-empty JSON array.")

    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{label} file '{file_path}' entry at index {idx} must be a JSON object."
            )

    return data


def load_evaluation_dataset(data_dir: str = "data/evaluation") -> list[dict[str, Any]]:
    """
    Load offline evaluation test cases paired with ground truth from the data directory.

    Validates:
    - Both questions.json and ground_truth.json exist and have valid JSON list-of-dict structures.
    - Every question has valid required fields and a valid question type.
    - Every question has a matching ground-truth entry (no silent missing ground truth).
    - No duplicate IDs or orphaned ground-truth entries exist.

    Returns a list of dicts with:
    - id: test case id (e.g. 'Q01')
    - question: user question string
    - expected_answer: grounded expected answer or safe refusal string
    - relevant_chunk_ids: list of integer PostgreSQL chunk IDs
    - category: query category string
    - is_answerable: boolean indicating whether the question is answerable
    - expected_sources: list of expected document filenames or ticket identifiers
    - type: question type ('simple', 'multi-hop', 'unanswerable', 'prompt_injection')
    """
    base_path = Path(data_dir)
    questions_file = base_path / "questions.json"
    ground_truth_file = base_path / "ground_truth.json"

    questions = _load_json_list(questions_file, "Questions")
    gt_list = _load_json_list(ground_truth_file, "Ground truth")

    ground_truth_map: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(gt_list):
        missing_gt_keys = REQUIRED_GROUND_TRUTH_KEYS - set(item.keys())
        if missing_gt_keys:
            raise ValueError(
                f"Ground truth entry at index {idx} is missing required keys: {sorted(missing_gt_keys)}"
            )
        gt_id = item.get("id")
        if not isinstance(gt_id, str) or not gt_id.strip():
            raise ValueError(f"Ground truth entry at index {idx} has missing or invalid 'id'.")
        if gt_id in ground_truth_map:
            raise ValueError(f"Duplicate ground truth id '{gt_id}' in '{ground_truth_file}'.")

        expected_answer = item.get("expected_answer")
        if not isinstance(expected_answer, str) or not expected_answer.strip():
            raise ValueError(
                f"Ground truth '{gt_id}': 'expected_answer' must be a non-empty string."
            )

        relevant_chunk_ids = item.get("relevant_chunk_ids")
        if not isinstance(relevant_chunk_ids, list):
            raise ValueError(
                f"Ground truth '{gt_id}': 'relevant_chunk_ids' must be a list of positive integers."
            )
        for cid in relevant_chunk_ids:
            if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
                raise ValueError(
                    f"Ground truth '{gt_id}': chunk ID '{cid}' must be a positive integer (booleans are not allowed)."
                )

        expected_sources = item.get("expected_sources")
        if not isinstance(expected_sources, list):
            raise ValueError(
                f"Ground truth '{gt_id}': 'expected_sources' must be a list of non-empty strings."
            )
        for src in expected_sources:
            if not isinstance(src, str) or not src.strip():
                raise ValueError(
                    f"Ground truth '{gt_id}': each entry in 'expected_sources' must be a non-empty string."
                )

        ground_truth_map[gt_id] = item

    dataset: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()

    for idx, q in enumerate(questions):
        missing_q_keys = REQUIRED_QUESTION_KEYS - set(q.keys())
        if missing_q_keys:
            raise ValueError(
                f"Question entry at index {idx} is missing required keys: {sorted(missing_q_keys)}"
            )

        q_id = q.get("id")
        if not isinstance(q_id, str) or not q_id.strip():
            raise ValueError(f"Question entry at index {idx} has missing or invalid 'id'.")
        if q_id in seen_question_ids:
            raise ValueError(f"Duplicate question id '{q_id}' in '{questions_file}'.")
        seen_question_ids.add(q_id)

        q_text = q.get("question")
        if not isinstance(q_text, str) or not q_text.strip():
            raise ValueError(f"Question '{q_id}': 'question' must be a non-empty string.")

        q_category = q.get("category")
        if not isinstance(q_category, str) or q_category not in ALLOWED_CATEGORIES:
            raise ValueError(
                f"Question '{q_id}' has invalid category '{q_category}'. "
                f"Allowed: {sorted(ALLOWED_CATEGORIES)}."
            )

        q_is_answerable = q.get("is_answerable")
        if not isinstance(q_is_answerable, bool):
            raise ValueError(f"Question '{q_id}': 'is_answerable' must be a boolean.")

        q_type = q.get("type")
        if not isinstance(q_type, str) or q_type not in ALLOWED_QUESTION_TYPES:
            raise ValueError(
                f"Question '{q_id}' has invalid type '{q_type}'. "
                f"Allowed: {sorted(ALLOWED_QUESTION_TYPES)}."
            )

        if q_id not in ground_truth_map:
            raise ValueError(
                f"Question '{q_id}' is missing a matching entry in '{ground_truth_file}'."
            )

        gt = ground_truth_map[q_id]

        # Ensure overlapping fields in ground truth match the question definition if provided
        if "question" in gt and gt["question"] != q_text:
            raise ValueError(
                f"Question text mismatch between questions.json and ground_truth.json for '{q_id}'."
            )
        if "category" in gt and gt["category"] != q_category:
            raise ValueError(
                f"Category mismatch between questions.json and ground_truth.json for '{q_id}'."
            )
        if "is_answerable" in gt and gt["is_answerable"] != q_is_answerable:
            raise ValueError(
                f"Answerability mismatch between questions.json and ground_truth.json for '{q_id}'."
            )

        dataset.append({
            "id": q_id,
            "question": q_text,
            "expected_answer": gt["expected_answer"],
            "relevant_chunk_ids": gt["relevant_chunk_ids"],
            "category": q_category,
            "is_answerable": q_is_answerable,
            "expected_sources": gt["expected_sources"],
            "type": q_type,
        })

    orphan_gt_ids = sorted(set(ground_truth_map.keys()) - seen_question_ids)
    if orphan_gt_ids:
        raise ValueError(
            f"Ground truth contains entries with no matching question in '{questions_file}': {orphan_gt_ids}"
        )

    logger.info("Loaded %d evaluation dataset examples from %s", len(dataset), data_dir)
    return dataset


def get_dataset_statistics(dataset: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Calculate summary statistics across an evaluation dataset.
    """
    category_counts: dict[str, int] = {}
    answerable_count = 0
    unanswerable_count = 0
    total_relevant_chunk_ids = 0

    for item in dataset:
        raw_cat = item.get("category", "Unknown")
        cat = raw_cat if isinstance(raw_cat, str) else f"Invalid({type(raw_cat).__name__})"
        category_counts[cat] = category_counts.get(cat, 0) + 1

        if item.get("is_answerable", True):
            answerable_count += 1
        else:
            unanswerable_count += 1

        chunk_ids = item.get("relevant_chunk_ids", [])
        if isinstance(chunk_ids, list):
            total_relevant_chunk_ids += len(chunk_ids)

    return {
        "total_cases": len(dataset),
        "category_distribution": category_counts,
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "total_relevant_chunk_ids_assigned": total_relevant_chunk_ids,
    }


def validate_evaluation_dataset(
    dataset: list[dict[str, Any]],
    db_session: Any = None,
    data_dir: str = "data",
) -> dict[str, Any]:
    """
    Validate dataset schema, question types, category distributions, answerability consistency,
    source document existence (including support_tickets.csv and PDFs), retrieval evaluation
    readiness, and database chunk referential integrity.

    Returns a comprehensive validation report dictionary.
    """
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    if not isinstance(dataset, list):
        return {
            "valid": False,
            "retrieval_eval_ready": False,
            "answerable_missing_chunk_ids": [],
            "total_cases": 0,
            "category_distribution": {},
            "answerable_count": 0,
            "unanswerable_count": 0,
            "errors": ["Dataset must be a list of dictionaries."],
            "warnings": [],
            "db_chunk_validation": {
                "status": "not_run",
                "message": "Dataset root is not a list.",
                "missing_chunk_ids": [],
            },
        }

    if not dataset:
        return {
            "valid": False,
            "retrieval_eval_ready": False,
            "answerable_missing_chunk_ids": [],
            "total_cases": 0,
            "category_distribution": {},
            "answerable_count": 0,
            "unanswerable_count": 0,
            "errors": ["Dataset is empty."],
            "warnings": [],
            "db_chunk_validation": {
                "status": "not_run",
                "message": "Dataset is empty.",
                "missing_chunk_ids": [],
            },
        }

    docs_root = Path(data_dir) / "documents"
    tickets_file = Path(data_dir) / "tickets" / "support_tickets.csv"

    # Gather available document filenames
    available_doc_files: set[str] = set()
    if docs_root.exists():
        available_doc_files = {p.name for p in docs_root.rglob("*.*") if p.is_file()}

    all_referenced_chunk_ids: set[int] = set()
    answerable_missing_chunk_ids: list[str] = []

    for idx, item in enumerate(dataset):
        case_prefix = f"Case {idx + 1}"
        if not isinstance(item, dict):
            errors.append(f"{case_prefix}: item is not a dictionary.")
            continue

        q_id = item.get("id")
        if not q_id or not isinstance(q_id, str):
            errors.append(f"{case_prefix}: missing or invalid 'id'.")
        elif q_id in seen_ids:
            errors.append(f"{case_prefix}: duplicate id '{q_id}'.")
        else:
            seen_ids.add(q_id)
            case_prefix = f"Case {q_id}"

        # Schema keys check
        missing_keys = REQUIRED_EVALUATION_KEYS - set(item.keys())
        if missing_keys:
            errors.append(f"{case_prefix}: missing required keys: {sorted(missing_keys)}.")

        # Question text check
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            errors.append(f"{case_prefix}: 'question' must be a non-empty string.")

        # Question type check
        q_type = item.get("type")
        if not isinstance(q_type, str) or q_type not in ALLOWED_QUESTION_TYPES:
            errors.append(
                f"{case_prefix}: invalid question type '{q_type}'. "
                f"Allowed: {sorted(ALLOWED_QUESTION_TYPES)}."
            )

        # Category check
        category = item.get("category")
        if not isinstance(category, str) or category not in ALLOWED_CATEGORIES:
            errors.append(
                f"{case_prefix}: invalid category '{category}'. Allowed: {sorted(ALLOWED_CATEGORIES)}."
            )

        # Answerability check
        is_answerable = item.get("is_answerable")
        if not isinstance(is_answerable, bool):
            errors.append(f"{case_prefix}: 'is_answerable' must be a boolean.")

        # Expected answer check
        expected_answer = item.get("expected_answer")
        if not isinstance(expected_answer, str) or not expected_answer.strip():
            errors.append(f"{case_prefix}: 'expected_answer' must be a non-empty string.")

        # Relevant chunk IDs check
        chunk_ids = item.get("relevant_chunk_ids")
        if not isinstance(chunk_ids, list):
            errors.append(f"{case_prefix}: 'relevant_chunk_ids' must be a list.")
        else:
            for cid in chunk_ids:
                if not isinstance(cid, int) or isinstance(cid, bool) or cid <= 0:
                    errors.append(f"{case_prefix}: chunk ID '{cid}' is not a positive integer.")
                else:
                    all_referenced_chunk_ids.add(cid)

            if is_answerable is True and len(chunk_ids) == 0 and isinstance(q_id, str) and q_id:
                answerable_missing_chunk_ids.append(q_id)

        # Expected sources check
        expected_sources = item.get("expected_sources")
        if not isinstance(expected_sources, list):
            errors.append(f"{case_prefix}: 'expected_sources' must be a list of strings.")
        else:
            for src in expected_sources:
                if not isinstance(src, str) or not src.strip():
                    errors.append(f"{case_prefix}: expected source must be a non-empty string.")
                elif src == "support_tickets.csv":
                    if not tickets_file.exists():
                        errors.append(
                            f"{case_prefix}: source file '{tickets_file}' not found."
                        )
                elif src not in available_doc_files:
                    errors.append(
                        f"{case_prefix}: source file '{src}' not found under '{docs_root}'."
                    )

        # Unanswerable question consistency
        if is_answerable is False:
            if category != "Unanswerable questions":
                errors.append(
                    f"{case_prefix}: unanswerable case must have category 'Unanswerable questions' (found '{category}')."
                )
            if isinstance(q_type, str) and q_type not in {"unanswerable", "prompt_injection"}:
                errors.append(
                    f"{case_prefix}: unanswerable case must have type 'unanswerable' or 'prompt_injection' (found '{q_type}')."
                )
            if chunk_ids:
                errors.append(f"{case_prefix}: unanswerable case must have empty 'relevant_chunk_ids'.")
            if expected_sources:
                errors.append(f"{case_prefix}: unanswerable case must have empty 'expected_sources'.")

        # Answerable question consistency
        if is_answerable is True:
            if category == "Unanswerable questions":
                errors.append(
                    f"{case_prefix}: answerable case cannot have category 'Unanswerable questions'."
                )
            if isinstance(q_type, str) and q_type not in {"simple", "multi-hop"}:
                errors.append(
                    f"{case_prefix}: answerable case must have type 'simple' or 'multi-hop' (found '{q_type}')."
                )
            if not expected_sources:
                errors.append(f"{case_prefix}: answerable case must specify at least one expected source.")

    if answerable_missing_chunk_ids:
        warnings.append(
            "Retrieval evaluation is not ready: "
            f"{len(answerable_missing_chunk_ids)} answerable question(s) lack relevant_chunk_ids "
            f"({', '.join(answerable_missing_chunk_ids)})."
        )

    # Chunk ID referential integrity check against PostgreSQL
    db_validation: dict[str, Any]
    if db_session is None:
        db_validation = {
            "status": "skipped_db_unavailable",
            "message": (
                "PostgreSQL database session not provided or database is offline. "
                "Database chunk referential integrity check could not be completed."
            ),
            "missing_chunk_ids": [],
        }
    else:
        try:
            from sqlalchemy import select
            from backend.app.models.chunk import Chunk

            if all_referenced_chunk_ids:
                stmt = select(Chunk.id).where(Chunk.id.in_(list(all_referenced_chunk_ids)))
                found_chunk_ids = set(db_session.execute(stmt).scalars().all())
                missing_chunk_ids = sorted(list(all_referenced_chunk_ids - found_chunk_ids))

                if missing_chunk_ids:
                    errors.append(
                        f"Database chunk validation failed: chunk IDs {missing_chunk_ids} do not exist in the 'chunks' table."
                    )
                    db_validation = {
                        "status": "failed",
                        "message": f"Detected {len(missing_chunk_ids)} non-existent chunk ID references in database.",
                        "missing_chunk_ids": missing_chunk_ids,
                    }
                else:
                    db_validation = {
                        "status": "passed",
                        "message": f"All {len(all_referenced_chunk_ids)} referenced chunk IDs exist in database.",
                        "missing_chunk_ids": [],
                    }
            else:
                db_validation = {
                    "status": "not_ready",
                    "message": "No relevant_chunk_ids are mapped yet; retrieval evaluation is not ready.",
                    "missing_chunk_ids": [],
                }
        except Exception as exc:
            logger.warning("Database chunk verification could not connect to PostgreSQL: %s", exc)
            db_validation = {
                "status": "skipped_db_unavailable",
                "message": f"Could not connect to PostgreSQL ({exc}). Chunk validation skipped.",
                "missing_chunk_ids": [],
            }

    stats = get_dataset_statistics(dataset)
    retrieval_eval_ready = (
        len(errors) == 0
        and stats["answerable_count"] > 0
        and len(answerable_missing_chunk_ids) == 0
    )

    return {
        "valid": len(errors) == 0,
        "retrieval_eval_ready": retrieval_eval_ready,
        "answerable_missing_chunk_ids": answerable_missing_chunk_ids,
        "total_cases": stats["total_cases"],
        "category_distribution": stats["category_distribution"],
        "answerable_count": stats["answerable_count"],
        "unanswerable_count": stats["unanswerable_count"],
        "errors": errors,
        "warnings": warnings,
        "db_chunk_validation": db_validation,
    }


def sync_dataset_to_langsmith(
    dataset_name: str = "enterprise-copilot-eval",
    data_dir: str = "data/evaluation",
) -> str | None:
    """
    Sync local evaluation dataset to LangSmith as an evaluation dataset.

    If the dataset already exists in LangSmith, inspects existing examples to:
    - Add newly added examples
    - Update modified examples (preserving example IDs and dataset history)
    - Avoid creating duplicate examples

    Returns the LangSmith dataset ID if created or synced, otherwise None.
    """
    if not settings.langsmith_tracing or not settings.langsmith_api_key:
        logger.info("LangSmith tracing not enabled, skipping dataset sync")
        return None

    try:
        from types import SimpleNamespace
        from langsmith import Client

        client = Client()
        dataset_items = load_evaluation_dataset(data_dir)

        if not dataset_items:
            return None

        if client.has_dataset(dataset_name=dataset_name):
            ds = client.read_dataset(dataset_name=dataset_name)
        else:
            ds = client.create_dataset(
                dataset_name=dataset_name,
                description="Enterprise Knowledge & Support Copilot evaluation dataset",
            )

        existing_examples = list(client.list_examples(dataset_id=ds.id))
        by_item_id: dict[str, Any] = {}
        by_question: dict[str, Any] = {}

        for ex in existing_examples:
            ex_meta = getattr(ex, "metadata", None) or {}
            ex_inputs = getattr(ex, "inputs", None) or {}
            item_id = ex_meta.get("id")
            if isinstance(item_id, str) and item_id.strip():
                if item_id not in by_item_id:
                    by_item_id[item_id] = ex
            else:
                question_text = ex_inputs.get("question")
                if isinstance(question_text, str) and question_text not in by_question:
                    by_question[question_text] = ex

        created_count = 0
        updated_count = 0
        unchanged_count = 0

        for item in dataset_items:
            inputs = {"question": item["question"]}
            outputs = {
                "expected_sources": item.get("expected_sources", []),
                "expected_answer": item.get("expected_answer", ""),
            }
            managed_metadata = {
                "id": item["id"],
                "type": item.get("type", "simple"),
                "category": item.get("category", "General questions"),
                "is_answerable": item.get("is_answerable", True),
                "relevant_chunk_ids": item.get("relevant_chunk_ids", []),
            }

            existing_ex = by_item_id.get(item["id"])
            matched_by_question = False
            if existing_ex is None:
                candidate = by_question.get(item["question"])
                if candidate is not None:
                    cand_meta = getattr(candidate, "metadata", None) or {}
                    cand_id = cand_meta.get("id")
                    if not (isinstance(cand_id, str) and cand_id.strip()):
                        existing_ex = candidate
                        matched_by_question = True

            if existing_ex is None:
                created_ex = client.create_example(
                    inputs=inputs,
                    outputs=outputs,
                    metadata=managed_metadata,
                    dataset_id=ds.id,
                )
                by_item_id[item["id"]] = SimpleNamespace(
                    id=getattr(created_ex, "id", None),
                    inputs=inputs,
                    outputs=outputs,
                    metadata=managed_metadata,
                )
                created_count += 1
            else:
                ex_inputs = getattr(existing_ex, "inputs", None) or {}
                ex_outputs = getattr(existing_ex, "outputs", None) or {}
                ex_meta = getattr(existing_ex, "metadata", None) or {}

                metadata_changed = any(
                    ex_meta.get(k) != v for k, v in managed_metadata.items()
                )
                if ex_inputs != inputs or ex_outputs != outputs or metadata_changed:
                    merged_metadata = dict(ex_meta)
                    merged_metadata.update(managed_metadata)
                    client.update_example(
                        example_id=existing_ex.id,
                        inputs=inputs,
                        outputs=outputs,
                        metadata=merged_metadata,
                    )
                    by_item_id[item["id"]] = SimpleNamespace(
                        id=existing_ex.id,
                        inputs=inputs,
                        outputs=outputs,
                        metadata=merged_metadata,
                    )
                    if matched_by_question:
                        by_question.pop(item["question"], None)
                    updated_count += 1
                else:
                    unchanged_count += 1

        logger.info(
            "Synced LangSmith dataset %s (id: %s): created=%d, updated=%d, unchanged=%d",
            dataset_name,
            ds.id,
            created_count,
            updated_count,
            unchanged_count,
        )
        return str(ds.id)

    except Exception as exc:
        logger.warning("Failed to sync dataset to LangSmith: %s", exc)
        return None
