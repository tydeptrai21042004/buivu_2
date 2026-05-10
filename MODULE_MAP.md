# Module map against paper-style workflow

| Paper-style requirement | Project module | Test file |
|---|---|---|
| Clean financial filing text | `fraud_detection.data` | `tests/test_data.py` |
| Paragraph-level processing | `fraud_detection.preprocessing` | `tests/test_preprocessing.py` |
| Paragraph/document embedding | `fraud_detection.embeddings`, `fraud_detection.features` | `tests/test_features.py` |
| Fraud-specific word categories | `fraud_detection.lexicons` | `tests/test_lexicons.py` |
| Word/category representation | `fraud_detection.features` | `tests/test_features.py` |
| ADD/DEL/UP/DOWN trajectory logic | `fraud_detection.trajectory` | `tests/test_trajectory.py` |
| ML fraud detection models | `fraud_detection.modeling` | `tests/test_modeling_and_report.py` |
| Evaluation metrics | `fraud_detection.modeling` | `tests/test_modeling_and_report.py` |
| Paper-compliance checklist | `fraud_detection.paper_checks` | `tests/test_modeling_and_report.py` |
