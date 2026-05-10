"""Fraud-specific word categories inspired by LM + LIWC categories in the paper."""

FRAUD_WORD_CATEGORIES = {
    "negative": [
        "abandon", "abandoned", "abnormal", "abuse", "adverse", "allegation",
        "bankruptcy", "breach", "cancel", "challenge", "claim", "concern", "crisis",
        "decline", "default", "defect", "delay", "delinquent", "deny", "deteriorate",
        "discontinue", "dispute", "doubt", "downturn", "fail", "failure", "fraud",
        "impair", "investigation", "lawsuit", "loss", "misconduct", "mislead",
        "misstatement", "negative", "penalty", "problem", "restate", "restatement",
        "risk", "suspect", "terminate", "uncertain", "violate", "weakness",
    ],
    "positive": [
        "able", "achieve", "advantage", "benefit", "better", "effective", "efficiency",
        "favorable", "gain", "growth", "improve", "improvement", "opportunity",
        "positive", "profit", "profitable", "progress", "strong", "success", "successful",
    ],
    "uncertainty": [
        "almost", "approximately", "believe", "could", "depend", "estimate", "expect",
        "forecast", "generally", "likely", "may", "might", "possible", "potential",
        "probable", "risk", "uncertain", "uncertainty", "unknown", "variable", "volatility",
    ],
    "litigious": [
        "allege", "alleged", "claim", "complaint", "court", "enforcement", "investigation",
        "judgment", "justice", "legal", "litigation", "penalty", "proceeding", "regulation",
        "regulatory", "settlement", "sue", "violation",
    ],
    "strong_modal": ["always", "definitely", "must", "never", "required", "shall", "undoubtedly", "will"],
    "weak_modal": ["could", "may", "might", "possibly", "seldom", "sometimes", "unlikely", "would"],
    "comparatives": [
        "above", "below", "better", "deeper", "fewer", "greater", "highest", "increase",
        "increased", "larger", "less", "lower", "more", "reduced", "smaller", "worse",
    ],
    "reward": ["award", "benefit", "bonus", "earn", "earned", "gain", "incentive", "profit", "reward", "return", "value"],
    "discrepancy": ["although", "but", "despite", "except", "however", "hope", "instead", "nevertheless", "ought", "should", "whereas"],
}

EXPECTED_PAPER_CATEGORIES = {
    "negative", "positive", "uncertainty", "litigious", "strong_modal",
    "weak_modal", "comparatives", "reward", "discrepancy",
}
