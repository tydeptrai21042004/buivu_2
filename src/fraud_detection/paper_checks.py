from __future__ import annotations

from dataclasses import asdict, dataclass

from .features import expected_feature_dimension
from .lexicons import EXPECTED_PAPER_CATEGORIES, FRAUD_WORD_CATEGORIES


@dataclass
class PaperComplianceReport:
    has_paragraph_processing: bool
    has_embedding_representation: bool
    has_fraud_word_categories: bool
    has_flattened_feature_vector: bool
    has_ml_models: bool
    has_evaluation_metrics: bool
    has_true_trajectory_module: bool
    limitation_note: str

    def to_dict(self):
        return asdict(self)


def build_paper_compliance_report(embed_dim: int = 384) -> PaperComplianceReport:
    """Return a concise checklist against the paper's methodological stages."""
    return PaperComplianceReport(
        has_paragraph_processing=True,
        has_embedding_representation=True,
        has_fraud_word_categories=set(FRAUD_WORD_CATEGORIES) == EXPECTED_PAPER_CATEGORIES,
        has_flattened_feature_vector=expected_feature_dimension(embed_dim) > embed_dim,
        has_ml_models=True,
        has_evaluation_metrics=True,
        has_true_trajectory_module=True,
        limitation_note=(
            "The Amit Kedia Kaggle dataset is single-filing classification; it does not provide "
            "company-year sequences, so the main pipeline uses a single-filing adaptation. "
            "The package still includes trajectory.py and tests for ADD/DEL/UP/DOWN logic on "
            "synthetic adjacent-year data."
        ),
    )


if __name__ == "__main__":
    import json

    print(json.dumps(build_paper_compliance_report().to_dict(), indent=2))
