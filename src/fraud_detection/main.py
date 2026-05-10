from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import ProjectConfig
from .data import prepare_dataframe, read_csv_safely
from .embeddings import SentenceTransformerEmbedder
from .features import build_feature_matrix
from .modeling import make_models, run_cross_validation, save_model, train_holdout
from .paper_checks import build_paper_compliance_report
from .preprocessing import attach_chunks


def run_pipeline(config: ProjectConfig):
    config.prepare_dirs()

    print("STEP 1 - Load dataset")
    df_raw = read_csv_safely(config.csv_path)
    print("Raw shape:", df_raw.shape)
    print("Columns:", df_raw.columns.tolist())

    print("\nSTEP 2 - Clean labels and text")
    df = prepare_dataframe(df_raw, config.text_col, config.label_col)
    print("Cleaned shape:", df.shape)
    print("Label counts:", df["label"].value_counts().to_dict())

    print("\nSTEP 3 - Paragraph/chunk processing")
    df = attach_chunks(df, "text", config.chunk_words, config.max_chunks_per_document)
    print("Paragraph count summary:")
    print(df["num_paragraphs"].describe())

    print("\nSTEP 4 - Open-model embedding representation")
    embedder = SentenceTransformerEmbedder(config.embedding_model_name, config.cache_dir)
    print("Embedding dimension:", embedder.dim)

    print("\nSTEP 5 - Build flattened paper-style features")
    X, y, artifacts = build_feature_matrix(
        df,
        embedder,
        config.use_document_embedding,
        config.use_category_embedding,
        config.use_fraud_word_features,
    )
    print("Feature matrix shape:", X.shape)
    print("Label counts:", np.bincount(y))

    out_dir = Path(config.output_dir)
    np.save(out_dir / "X_open_model_features.npy", X)
    np.save(out_dir / "y_labels.npy", y)
    df.drop(columns=["paragraphs"]).to_csv(out_dir / "cleaned_dataset.csv", index=False)
    if "word_features_df" in artifacts:
        artifacts["word_features_df"].to_csv(out_dir / "fraud_word_features.csv", index=False)

    print("\nSTEP 6 - Train and evaluate classifiers")
    models = make_models(config.random_state, config.run_xgboost, y_train=y)
    cv_results = run_cross_validation(models, X, y, config.n_splits, config.random_state)
    cv_results.to_csv(out_dir / "cross_validation_results.csv", index=False)
    print("Cross-validation results:")
    print(cv_results)

    holdout_results, trained_models, details, split = train_holdout(models, X, y, config.test_size, config.random_state)
    holdout_results.to_csv(out_dir / "holdout_test_results.csv", index=False)
    print("Holdout results:")
    print(holdout_results)

    best_name = holdout_results.iloc[0]["model"]
    save_model(trained_models[best_name], out_dir / f"best_model_{best_name}.pkl")
    print("Best model:", best_name)

    report = build_paper_compliance_report(embedder.dim).to_dict()
    with open(out_dir / "paper_compliance_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSTEP 7 - Paper compliance report")
    print(json.dumps(report, indent=2))
    return holdout_results, cv_results, report


def parse_args():
    parser = argparse.ArgumentParser(description="Open-model paper-style financial statement fraud detection")
    parser.add_argument("--csv_path", default=ProjectConfig.csv_path)
    parser.add_argument("--text_col", default=ProjectConfig.text_col)
    parser.add_argument("--label_col", default=ProjectConfig.label_col)
    parser.add_argument("--output_dir", default=ProjectConfig.output_dir)
    parser.add_argument("--cache_dir", default=ProjectConfig.cache_dir)
    parser.add_argument("--embedding_model_name", default=ProjectConfig.embedding_model_name)
    parser.add_argument("--chunk_words", type=int, default=ProjectConfig.chunk_words)
    parser.add_argument("--max_chunks_per_document", type=int, default=ProjectConfig.max_chunks_per_document)
    parser.add_argument("--no_xgboost", action="store_true")
    return parser.parse_args()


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
