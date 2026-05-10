"""Kaggle entry point.

Run:
python run_kaggle.py

or customize:
python run_kaggle.py --csv_path /kaggle/input/datasets/amitkedia/financial-statement-fraud-data/Final_Dataset.csv
"""

from fraud_detection.main import parse_args, run_pipeline
from fraud_detection.config import ProjectConfig


if __name__ == "__main__":
    args = parse_args()
    cfg = ProjectConfig(
        csv_path=args.csv_path,
        text_col=args.text_col,
        label_col=args.label_col,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        embedding_model_name=args.embedding_model_name,
        chunk_words=args.chunk_words,
        max_chunks_per_document=args.max_chunks_per_document,
        run_xgboost=not args.no_xgboost,
    )
    run_pipeline(cfg)
