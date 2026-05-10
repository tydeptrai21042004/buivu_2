import numpy as np

from fraud_detection.modeling import evaluate_model, make_models
from fraud_detection.paper_checks import build_paper_compliance_report


class TinyProbModel:
    def predict_proba(self, X):
        scores = X[:, 0]
        return np.vstack([1.0 - scores, scores]).T


def test_evaluation_metrics_match_paper_metric_set():
    X = np.asarray([[0.1], [0.9], [0.2], [0.8]], dtype=float)
    y = np.asarray([0, 1, 0, 1])
    result = evaluate_model(TinyProbModel(), X, y)
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "confusion_matrix"]:
        assert key in result
    assert result["f1"] == 1.0


def test_model_factory_contains_paper_style_models():
    models = make_models(random_state=0, run_xgboost=False)
    assert "LogisticRegression" in models
    assert "LinearSVM_Calibrated" in models
    assert "RandomForest" in models


def test_paper_compliance_report_flags_main_steps():
    report = build_paper_compliance_report(embed_dim=384).to_dict()
    assert report["has_paragraph_processing"] is True
    assert report["has_embedding_representation"] is True
    assert report["has_fraud_word_categories"] is True
    assert report["has_flattened_feature_vector"] is True
    assert report["has_ml_models"] is True
    assert report["has_evaluation_metrics"] is True
    assert report["has_true_trajectory_module"] is True
    assert "single-filing" in report["limitation_note"]
