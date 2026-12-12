"""Unit tests for Ragas evaluation module (offline heuristic + schema checks)."""

from evaluation.ragas_eval import RagasEvaluator


def test_ragas_evaluator_offline_fallback_with_reference():
    evaluator = RagasEvaluator(api_key="")
    samples = [
        {
            "question": "What is the minimum attendance required?",
            "answer": "Students must maintain at least 75% attendance in each course.",
            "contexts": [
                "Students must maintain at least 75% attendance in each course to be eligible for end-semester examinations."
            ],
            "ground_truth": "Students must maintain at least 75% attendance in each course.",
        }
    ]
    summary = evaluator.evaluate_samples(samples, include_reference_metrics=True)

    assert summary.mode == "offline_heuristic"
    assert 0.0 <= summary.faithfulness <= 1.0
    assert 0.0 <= summary.answer_relevancy <= 1.0
    assert summary.context_precision is not None
    assert summary.context_recall is not None
    assert len(summary.per_sample_df) == 1


def test_ragas_evaluator_offline_fallback_without_reference():
    evaluator = RagasEvaluator(api_key="")
    samples = [
        {
            "question": "What are the library hours?",
            "answer": "The Central Library is open from 8:00 AM to 8:00 PM.",
            "contexts": ["The Central Library operates from 8:00 AM to 8:00 PM Monday through Saturday."],
        }
    ]
    summary = evaluator.evaluate_samples(samples, include_reference_metrics=False)

    assert summary.mode == "offline_heuristic"
    assert summary.context_precision is None
    assert summary.context_recall is None
