import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.app.evaluation.datasets import (
    ALLOWED_CATEGORIES,
    ALLOWED_QUESTION_TYPES,
    REQUIRED_EVALUATION_KEYS,
    get_dataset_statistics,
    load_evaluation_dataset,
    sync_dataset_to_langsmith,
    validate_evaluation_dataset,
)


class TestEvaluationDataset(unittest.TestCase):
    """
    Unit tests for the Enterprise Knowledge & Support Copilot evaluation dataset.
    """

    def setUp(self):
        self.dataset = load_evaluation_dataset("data/evaluation")

    def test_load_evaluation_dataset_returns_non_empty_list(self):
        self.assertIsInstance(self.dataset, list)
        self.assertGreaterEqual(len(self.dataset), 20)
        self.assertEqual(len(self.dataset), 29)

    def test_each_item_has_required_keys(self):
        for item in self.dataset:
            for key in REQUIRED_EVALUATION_KEYS:
                self.assertIn(key, item, f"Missing key '{key}' in case {item.get('id')}")
            self.assertIn(item["type"], ALLOWED_QUESTION_TYPES)

    def test_unique_question_ids(self):
        ids = [item["id"] for item in self.dataset]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate question IDs detected in evaluation dataset.")

    def test_all_seven_categories_represented(self):
        categories_in_data = {item["category"] for item in self.dataset}
        self.assertEqual(
            categories_in_data,
            ALLOWED_CATEGORIES,
            f"Dataset categories mismatch. Found: {categories_in_data}, Expected: {ALLOWED_CATEGORIES}",
        )

    def test_category_distribution_counts(self):
        stats = get_dataset_statistics(self.dataset)
        dist = stats["category_distribution"]
        expected_categories = [
            "Authentication",
            "Payments",
            "Refunds",
            "Shipping",
            "Troubleshooting",
            "General questions",
            "Unanswerable questions",
        ]
        for cat in expected_categories:
            self.assertIn(cat, dist)
            self.assertGreaterEqual(dist[cat], 4, f"Category '{cat}' should have at least 4 evaluation questions.")

    def test_unanswerable_questions_structure(self):
        unanswerable = [item for item in self.dataset if not item["is_answerable"]]
        self.assertGreaterEqual(len(unanswerable), 4)

        for item in unanswerable:
            self.assertEqual(item["category"], "Unanswerable questions")
            self.assertIn(item["type"], {"unanswerable", "prompt_injection"})
            self.assertEqual(item["relevant_chunk_ids"], [])
            self.assertEqual(item["expected_sources"], [])
            self.assertTrue(len(item["expected_answer"]) > 0)

    def test_answerable_questions_structure_and_sources(self):
        answerable = [item for item in self.dataset if item["is_answerable"]]
        self.assertEqual(len(answerable), 25)

        for item in answerable:
            self.assertNotEqual(item["category"], "Unanswerable questions")
            self.assertIn(item["type"], {"simple", "multi-hop"})
            self.assertTrue(len(item["expected_answer"]) > 10)
            self.assertIsInstance(item["expected_sources"], list)
            self.assertGreater(len(item["expected_sources"]), 0)

    def test_source_documents_exist_on_disk(self):
        docs_dir = Path("data/documents")
        existing_doc_names = {p.name for p in docs_dir.rglob("*.*") if p.is_file()}

        for item in self.dataset:
            for source in item["expected_sources"]:
                if source == "support_tickets.csv":
                    self.assertTrue(Path("data/tickets/support_tickets.csv").exists())
                else:
                    self.assertIn(
                        source,
                        existing_doc_names,
                        f"Expected source '{source}' for question {item['id']} does not exist in data/documents.",
                    )

    def test_validate_evaluation_dataset_passes_for_real_dataset_and_reports_retrieval_not_ready(self):
        report = validate_evaluation_dataset(self.dataset, db_session=None)
        self.assertTrue(report["valid"], f"Validation failed with errors: {report.get('errors')}")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["total_cases"], 29)
        self.assertEqual(report["answerable_count"], 25)
        self.assertEqual(report["unanswerable_count"], 4)
        self.assertEqual(report["db_chunk_validation"]["status"], "skipped_db_unavailable")
        self.assertFalse(report["retrieval_eval_ready"])
        self.assertEqual(len(report["answerable_missing_chunk_ids"]), 25)
        self.assertTrue(
            any("Retrieval evaluation is not ready" in w for w in report["warnings"]),
            f"Expected retrieval readiness warning, got: {report['warnings']}",
        )

    def test_validate_evaluation_dataset_detects_invalid_schema_and_missing_sources(self):
        bad_dataset = [
            {
                "id": "BAD01",
                # missing "question"
                "expected_answer": "Some answer",
                "relevant_chunk_ids": ["not-an-int"],  # invalid type
                "category": "InvalidCategory",  # not in ALLOWED_CATEGORIES
                "type": "invalid_type",  # not in ALLOWED_QUESTION_TYPES
                "is_answerable": "not-a-bool",  # invalid bool
                "expected_sources": ["non_existent_file.pdf"],
            }
        ]
        report = validate_evaluation_dataset(bad_dataset, db_session=None)
        self.assertFalse(report["valid"])
        self.assertGreater(len(report["errors"]), 0)
        self.assertTrue(
            any("non_existent_file.pdf" in err for err in report["errors"]),
            f"Missing PDF source should be an error, got: {report['errors']}",
        )
        self.assertTrue(
            any("invalid question type" in err for err in report["errors"]),
            f"Invalid question type should be an error, got: {report['errors']}",
        )

    def test_validate_source_missing_support_tickets_csv_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = [
                {
                    "id": "Q_TKT",
                    "question": "Ticket question?",
                    "expected_answer": "Ticket answer.",
                    "relevant_chunk_ids": [],
                    "category": "Troubleshooting",
                    "type": "simple",
                    "is_answerable": True,
                    "expected_sources": ["support_tickets.csv"],
                }
            ]
            report = validate_evaluation_dataset(dataset, db_session=None, data_dir=tmpdir)
            self.assertFalse(report["valid"])
            self.assertTrue(
                any("support_tickets.csv" in err for err in report["errors"]),
                f"Expected missing support_tickets.csv error, got: {report['errors']}",
            )

    def test_validate_chunk_ids_against_mock_db_session(self):
        mock_db = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [101, 102]
        mock_execute = MagicMock()
        mock_execute.scalars.return_value = mock_scalars
        mock_db.execute.return_value = mock_execute

        dataset_with_chunks = [
            {
                "id": "Q_TEST1",
                "question": "Sample test question?",
                "expected_answer": "Sample answer",
                "relevant_chunk_ids": [101, 102],
                "category": "Payments",
                "type": "simple",
                "is_answerable": True,
                "expected_sources": ["payment_policy.pdf"],
            }
        ]
        report = validate_evaluation_dataset(dataset_with_chunks, db_session=mock_db)
        self.assertTrue(report["valid"])
        self.assertTrue(report["retrieval_eval_ready"])
        self.assertEqual(report["db_chunk_validation"]["status"], "passed")
        self.assertEqual(report["db_chunk_validation"]["missing_chunk_ids"], [])

    def test_validate_chunk_ids_detects_missing_in_mock_db_session(self):
        mock_db = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [101]  # 999 is missing
        mock_execute = MagicMock()
        mock_execute.scalars.return_value = mock_scalars
        mock_db.execute.return_value = mock_execute

        dataset_with_missing_chunks = [
            {
                "id": "Q_TEST2",
                "question": "Sample test question 2?",
                "expected_answer": "Sample answer 2",
                "relevant_chunk_ids": [101, 999],
                "category": "Payments",
                "type": "simple",
                "is_answerable": True,
                "expected_sources": ["payment_policy.pdf"],
            }
        ]
        report = validate_evaluation_dataset(dataset_with_missing_chunks, db_session=mock_db)
        self.assertFalse(report["valid"])
        self.assertEqual(report["db_chunk_validation"]["status"], "failed")
        self.assertIn(999, report["db_chunk_validation"]["missing_chunk_ids"])

    def test_validate_db_session_with_empty_chunk_ids_reports_not_ready(self):
        mock_db = MagicMock()
        report = validate_evaluation_dataset(self.dataset, db_session=mock_db)
        self.assertTrue(report["valid"])
        self.assertFalse(report["retrieval_eval_ready"])
        self.assertEqual(report["db_chunk_validation"]["status"], "not_ready")

    def test_load_evaluation_dataset_rejects_missing_ground_truth_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q_path = Path(tmpdir) / "questions.json"
            q_path.write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Test?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    }
                ]),
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                load_evaluation_dataset(tmpdir)

    def test_load_evaluation_dataset_rejects_missing_matching_ground_truth_entry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Test 1?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    },
                    {
                        "id": "Q02",
                        "question": "Test 2?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    },
                ]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Test 1?",
                        "category": "Payments",
                        "is_answerable": True,
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer 1.",
                        "relevant_chunk_ids": [],
                    }
                ]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_evaluation_dataset(tmpdir)
            self.assertIn("Q02", str(ctx.exception))

    def test_load_evaluation_dataset_rejects_invalid_question_type(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Test 1?",
                        "category": "Payments",
                        "type": "ambiguous",
                        "is_answerable": True,
                    }
                ]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Test 1?",
                        "category": "Payments",
                        "is_answerable": True,
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer 1.",
                        "relevant_chunk_ids": [],
                    }
                ]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_evaluation_dataset(tmpdir)
            self.assertIn("invalid type", str(ctx.exception))

    def test_sync_dataset_to_langsmith_updates_and_creates_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Unchanged question?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    },
                    {
                        "id": "Q02",
                        "question": "Modified question?",
                        "category": "Payments",
                        "type": "multi-hop",
                        "is_answerable": True,
                    },
                    {
                        "id": "Q03",
                        "question": "New question?",
                        "category": "Refunds",
                        "type": "simple",
                        "is_answerable": True,
                    },
                ]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Unchanged question?",
                        "category": "Payments",
                        "is_answerable": True,
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer 1.",
                        "relevant_chunk_ids": [],
                    },
                    {
                        "id": "Q02",
                        "question": "Modified question?",
                        "category": "Payments",
                        "is_answerable": True,
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Updated answer 2.",
                        "relevant_chunk_ids": [],
                    },
                    {
                        "id": "Q03",
                        "question": "New question?",
                        "category": "Refunds",
                        "is_answerable": True,
                        "expected_sources": ["refund_policy.pdf"],
                        "expected_answer": "Answer 3.",
                        "relevant_chunk_ids": [],
                    },
                ]),
                encoding="utf-8",
            )

            mock_client = MagicMock()
            mock_client.has_dataset.return_value = True
            mock_client.read_dataset.return_value = SimpleNamespace(id="ds-123")
            mock_client.list_examples.return_value = [
                SimpleNamespace(
                    id="ex-1",
                    inputs={"question": "Unchanged question?"},
                    outputs={
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer 1.",
                    },
                    metadata={
                        "id": "Q01",
                        "type": "simple",
                        "category": "Payments",
                        "is_answerable": True,
                        "relevant_chunk_ids": [],
                        "custom_history_tag": "preserve-me",
                    },
                ),
                SimpleNamespace(
                    id="ex-2",
                    inputs={"question": "Modified question?"},
                    outputs={
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Old answer 2.",
                    },
                    metadata={
                        "id": "Q02",
                        "type": "multi-hop",
                        "category": "Payments",
                        "is_answerable": True,
                        "relevant_chunk_ids": [],
                        "custom_history_tag": "keep-tag",
                    },
                ),
            ]

            with patch("backend.app.evaluation.datasets.settings") as mock_settings, \
                 patch("langsmith.Client", return_value=mock_client):
                mock_settings.langsmith_tracing = True
                mock_settings.langsmith_api_key = "test-key"

                ds_id = sync_dataset_to_langsmith("enterprise-copilot-eval", data_dir=tmpdir)

            self.assertEqual(ds_id, "ds-123")
            # Q01 unchanged -> not updated or created
            # Q02 modified -> updated once with preserved custom metadata
            mock_client.update_example.assert_called_once()
            update_kwargs = mock_client.update_example.call_args.kwargs
            self.assertEqual(update_kwargs["example_id"], "ex-2")
            self.assertEqual(update_kwargs["outputs"]["expected_answer"], "Updated answer 2.")
            self.assertEqual(update_kwargs["metadata"]["custom_history_tag"], "keep-tag")

            # Q03 new -> created once
            mock_client.create_example.assert_called_once()
            create_kwargs = mock_client.create_example.call_args.kwargs
            self.assertEqual(create_kwargs["metadata"]["id"], "Q03")
            self.assertEqual(create_kwargs["dataset_id"], "ds-123")

    def test_load_evaluation_dataset_rejects_invalid_field_types(self):
        invalid_cases = [
            (
                "empty question",
                [{"id": "Q01", "question": "   ", "category": "Payments", "type": "simple", "is_answerable": True}],
                [{"id": "Q01", "expected_sources": ["payment_policy.pdf"], "expected_answer": "Ans.", "relevant_chunk_ids": []}],
            ),
            (
                "non-boolean is_answerable",
                [{"id": "Q01", "question": "Valid?", "category": "Payments", "type": "simple", "is_answerable": "yes"}],
                [{"id": "Q01", "expected_sources": ["payment_policy.pdf"], "expected_answer": "Ans.", "relevant_chunk_ids": []}],
            ),
            (
                "empty expected_answer",
                [{"id": "Q01", "question": "Valid?", "category": "Payments", "type": "simple", "is_answerable": True}],
                [{"id": "Q01", "expected_sources": ["payment_policy.pdf"], "expected_answer": "", "relevant_chunk_ids": []}],
            ),
            (
                "non-list expected_sources",
                [{"id": "Q01", "question": "Valid?", "category": "Payments", "type": "simple", "is_answerable": True}],
                [{"id": "Q01", "expected_sources": "payment_policy.pdf", "expected_answer": "Ans.", "relevant_chunk_ids": []}],
            ),
            (
                "empty string in expected_sources",
                [{"id": "Q01", "question": "Valid?", "category": "Payments", "type": "simple", "is_answerable": True}],
                [{"id": "Q01", "expected_sources": [""], "expected_answer": "Ans.", "relevant_chunk_ids": []}],
            ),
        ]
        for label, questions_data, gt_data in invalid_cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmpdir:
                (Path(tmpdir) / "questions.json").write_text(json.dumps(questions_data), encoding="utf-8")
                (Path(tmpdir) / "ground_truth.json").write_text(json.dumps(gt_data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_evaluation_dataset(tmpdir)

    def test_load_evaluation_dataset_rejects_invalid_category(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([{
                    "id": "Q01",
                    "question": "Valid question?",
                    "category": "Billing",
                    "type": "simple",
                    "is_answerable": True,
                }]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([{
                    "id": "Q01",
                    "expected_sources": ["payment_policy.pdf"],
                    "expected_answer": "Valid answer.",
                    "relevant_chunk_ids": [],
                }]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                load_evaluation_dataset(tmpdir)
            self.assertIn("invalid category", str(ctx.exception))

    def test_load_evaluation_dataset_rejects_invalid_chunk_ids_including_booleans(self):
        for bad_chunk_ids in [[True], [False], [0], [-5], ["101"], "not-a-list"]:
            with self.subTest(bad_chunk_ids=bad_chunk_ids), tempfile.TemporaryDirectory() as tmpdir:
                (Path(tmpdir) / "questions.json").write_text(
                    json.dumps([{
                        "id": "Q01",
                        "question": "Valid question?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    }]),
                    encoding="utf-8",
                )
                (Path(tmpdir) / "ground_truth.json").write_text(
                    json.dumps([{
                        "id": "Q01",
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Valid answer.",
                        "relevant_chunk_ids": bad_chunk_ids,
                    }]),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    load_evaluation_dataset(tmpdir)

    def test_retrieval_eval_not_ready_when_validation_has_errors(self):
        # Dataset has chunk IDs populated, DB check passes, but source file is missing -> error
        dataset_with_source_error = [
            {
                "id": "Q_ERR",
                "question": "Valid question?",
                "expected_answer": "Valid answer.",
                "relevant_chunk_ids": [101],
                "category": "Payments",
                "type": "simple",
                "is_answerable": True,
                "expected_sources": ["missing_doc.pdf"],
            }
        ]
        mock_db = MagicMock()
        mock_scalars = MagicMock()
        mock_scalars.all.return_value = [101]
        mock_execute = MagicMock()
        mock_execute.scalars.return_value = mock_scalars
        mock_db.execute.return_value = mock_execute

        report = validate_evaluation_dataset(dataset_with_source_error, db_session=mock_db)
        self.assertFalse(report["valid"])
        self.assertFalse(report["retrieval_eval_ready"])
        self.assertEqual(report["db_chunk_validation"]["status"], "passed")

    def test_sync_dataset_to_langsmith_prevents_duplicates_on_repeated_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([{
                    "id": "Q01",
                    "question": "Repeated question?",
                    "category": "Payments",
                    "type": "simple",
                    "is_answerable": True,
                }]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([{
                    "id": "Q01",
                    "question": "Repeated question?",
                    "category": "Payments",
                    "is_answerable": True,
                    "expected_sources": ["payment_policy.pdf"],
                    "expected_answer": "Answer 1.",
                    "relevant_chunk_ids": [],
                }]),
                encoding="utf-8",
            )

            # Simulate existing example matched by question text (legacy without metadata.id)
            mock_client = MagicMock()
            mock_client.has_dataset.return_value = True
            mock_client.read_dataset.return_value = SimpleNamespace(id="ds-456")
            mock_client.list_examples.return_value = [
                SimpleNamespace(
                    id="ex-legacy",
                    inputs={"question": "Repeated question?"},
                    outputs={
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer 1.",
                    },
                    metadata={
                        "id": "Q01",
                        "type": "simple",
                        "category": "Payments",
                        "is_answerable": True,
                        "relevant_chunk_ids": [],
                    },
                )
            ]

            with patch("backend.app.evaluation.datasets.settings") as mock_settings, \
                 patch("langsmith.Client", return_value=mock_client):
                mock_settings.langsmith_tracing = True
                mock_settings.langsmith_api_key = "test-key"

                ds_id = sync_dataset_to_langsmith("enterprise-copilot-eval", data_dir=tmpdir)

            self.assertEqual(ds_id, "ds-456")
            mock_client.create_example.assert_not_called()
            mock_client.update_example.assert_not_called()

    def test_unhashable_category_and_type_do_not_raise_typeerror(self):
        for bad_val in [["Payments"], {"name": "Payments"}]:
            with self.subTest(bad_val=bad_val), tempfile.TemporaryDirectory() as tmpdir:
                (Path(tmpdir) / "questions.json").write_text(
                    json.dumps([{
                        "id": "Q01",
                        "question": "Valid question?",
                        "category": bad_val,
                        "type": "simple",
                        "is_answerable": True,
                    }]),
                    encoding="utf-8",
                )
                (Path(tmpdir) / "ground_truth.json").write_text(
                    json.dumps([{
                        "id": "Q01",
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer.",
                        "relevant_chunk_ids": [],
                    }]),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    load_evaluation_dataset(tmpdir)

                (Path(tmpdir) / "questions.json").write_text(
                    json.dumps([{
                        "id": "Q01",
                        "question": "Valid question?",
                        "category": "Payments",
                        "type": bad_val,
                        "is_answerable": True,
                    }]),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    load_evaluation_dataset(tmpdir)

            report = validate_evaluation_dataset(
                [{
                    "id": "Q01",
                    "question": "Valid question?",
                    "expected_answer": "Answer.",
                    "relevant_chunk_ids": [],
                    "category": bad_val,
                    "type": bad_val,
                    "is_answerable": True,
                    "expected_sources": ["payment_policy.pdf"],
                }],
                db_session=None,
            )
            self.assertFalse(report["valid"])
            self.assertTrue(any("invalid category" in e for e in report["errors"]))
            self.assertTrue(any("invalid question type" in e for e in report["errors"]))

    def test_sync_dataset_does_not_match_by_question_when_existing_id_differs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([{
                    "id": "Q02",
                    "question": "Identical question?",
                    "category": "Payments",
                    "type": "simple",
                    "is_answerable": True,
                }]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([{
                    "id": "Q02",
                    "question": "Identical question?",
                    "category": "Payments",
                    "is_answerable": True,
                    "expected_sources": ["payment_policy.pdf"],
                    "expected_answer": "Answer for Q02.",
                    "relevant_chunk_ids": [],
                }]),
                encoding="utf-8",
            )

            mock_client = MagicMock()
            mock_client.has_dataset.return_value = True
            mock_client.read_dataset.return_value = SimpleNamespace(id="ds-diff-id")
            # Existing LangSmith example has ID Q01 and the same question text
            mock_client.list_examples.return_value = [
                SimpleNamespace(
                    id="ex-q01",
                    inputs={"question": "Identical question?"},
                    outputs={
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer for Q01.",
                    },
                    metadata={
                        "id": "Q01",
                        "type": "simple",
                        "category": "Payments",
                        "is_answerable": True,
                        "relevant_chunk_ids": [],
                    },
                )
            ]

            with patch("backend.app.evaluation.datasets.settings") as mock_settings, \
                 patch("langsmith.Client", return_value=mock_client):
                mock_settings.langsmith_tracing = True
                mock_settings.langsmith_api_key = "test-key"

                ds_id = sync_dataset_to_langsmith("enterprise-copilot-eval", data_dir=tmpdir)

            self.assertEqual(ds_id, "ds-diff-id")
            mock_client.update_example.assert_not_called()
            mock_client.create_example.assert_called_once()
            self.assertEqual(
                mock_client.create_example.call_args.kwargs["metadata"]["id"],
                "Q02",
            )

    def test_sync_dataset_two_local_examples_identical_question_different_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Identical question?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    },
                    {
                        "id": "Q02",
                        "question": "Identical question?",
                        "category": "Refunds",
                        "type": "simple",
                        "is_answerable": True,
                    },
                ]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Identical question?",
                        "category": "Payments",
                        "is_answerable": True,
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Payment answer.",
                        "relevant_chunk_ids": [],
                    },
                    {
                        "id": "Q02",
                        "question": "Identical question?",
                        "category": "Refunds",
                        "is_answerable": True,
                        "expected_sources": ["refund_policy.pdf"],
                        "expected_answer": "Refund answer.",
                        "relevant_chunk_ids": [],
                    },
                ]),
                encoding="utf-8",
            )

            # One legacy example exists without metadata["id"] matching the question text
            mock_client = MagicMock()
            mock_client.has_dataset.return_value = True
            mock_client.read_dataset.return_value = SimpleNamespace(id="ds-two-local")
            mock_client.list_examples.return_value = [
                SimpleNamespace(
                    id="ex-legacy",
                    inputs={"question": "Identical question?"},
                    outputs={
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Payment answer.",
                    },
                    metadata={},
                )
            ]

            with patch("backend.app.evaluation.datasets.settings") as mock_settings, \
                 patch("langsmith.Client", return_value=mock_client):
                mock_settings.langsmith_tracing = True
                mock_settings.langsmith_api_key = "test-key"

                ds_id = sync_dataset_to_langsmith("enterprise-copilot-eval", data_dir=tmpdir)

            self.assertEqual(ds_id, "ds-two-local")
            # Q01 claims and updates the legacy example; Q02 must be created as a new example
            mock_client.update_example.assert_called_once()
            self.assertEqual(
                mock_client.update_example.call_args.kwargs["metadata"]["id"],
                "Q01",
            )
            mock_client.create_example.assert_called_once()
            self.assertEqual(
                mock_client.create_example.call_args.kwargs["metadata"]["id"],
                "Q02",
            )

    def test_sync_dataset_repeated_sync_with_stateful_client_no_duplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "questions.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Question one?",
                        "category": "Payments",
                        "type": "simple",
                        "is_answerable": True,
                    },
                    {
                        "id": "Q02",
                        "question": "Question two?",
                        "category": "Refunds",
                        "type": "simple",
                        "is_answerable": True,
                    },
                ]),
                encoding="utf-8",
            )
            (Path(tmpdir) / "ground_truth.json").write_text(
                json.dumps([
                    {
                        "id": "Q01",
                        "question": "Question one?",
                        "category": "Payments",
                        "is_answerable": True,
                        "expected_sources": ["payment_policy.pdf"],
                        "expected_answer": "Answer one.",
                        "relevant_chunk_ids": [],
                    },
                    {
                        "id": "Q02",
                        "question": "Question two?",
                        "category": "Refunds",
                        "is_answerable": True,
                        "expected_sources": ["refund_policy.pdf"],
                        "expected_answer": "Answer two.",
                        "relevant_chunk_ids": [],
                    },
                ]),
                encoding="utf-8",
            )

            stored_examples: list[SimpleNamespace] = []

            class FakeLangSmithClient:
                def has_dataset(self, dataset_name: str) -> bool:
                    return len(stored_examples) > 0

                def create_dataset(self, dataset_name: str, description: str = ""):
                    return SimpleNamespace(id="ds-stateful")

                def read_dataset(self, dataset_name: str):
                    return SimpleNamespace(id="ds-stateful")

                def list_examples(self, dataset_id: str):
                    return list(stored_examples)

                def create_example(self, inputs, outputs, metadata, dataset_id):
                    ex = SimpleNamespace(
                        id=f"ex-{len(stored_examples) + 1}",
                        inputs=inputs,
                        outputs=outputs,
                        metadata=metadata,
                    )
                    stored_examples.append(ex)
                    return ex

                def update_example(self, example_id, inputs, outputs, metadata):
                    for ex in stored_examples:
                        if ex.id == example_id:
                            ex.inputs = inputs
                            ex.outputs = outputs
                            ex.metadata = metadata

            fake_client = FakeLangSmithClient()
            with patch("backend.app.evaluation.datasets.settings") as mock_settings, \
                 patch("langsmith.Client", return_value=fake_client):
                mock_settings.langsmith_tracing = True
                mock_settings.langsmith_api_key = "test-key"

                # First sync creates 2 examples
                ds1 = sync_dataset_to_langsmith("enterprise-copilot-eval", data_dir=tmpdir)
                self.assertEqual(ds1, "ds-stateful")
                self.assertEqual(len(stored_examples), 2)

                # Second sync must not create duplicates
                ds2 = sync_dataset_to_langsmith("enterprise-copilot-eval", data_dir=tmpdir)
                self.assertEqual(ds2, "ds-stateful")
                self.assertEqual(len(stored_examples), 2)


if __name__ == "__main__":
    unittest.main()
