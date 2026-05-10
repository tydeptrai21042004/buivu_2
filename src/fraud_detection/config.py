from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectConfig:
    """Configuration for the open-model fraud detection pipeline."""

    csv_path: str = "/kaggle/input/datasets/amitkedia/financial-statement-fraud-data/Final_Dataset.csv"
    text_col: str = "Fillings"
    label_col: str = "Fraud"

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_words: int = 180
    max_chunks_per_document: int = 80

    test_size: float = 0.20
    random_state: int = 42
    n_splits: int = 5

    cache_dir: str = "./cache_open_fraud_model"
    output_dir: str = "./outputs_open_fraud_model"

    use_document_embedding: bool = True
    use_category_embedding: bool = True
    use_fraud_word_features: bool = True
    run_xgboost: bool = True

    def prepare_dirs(self) -> None:
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
