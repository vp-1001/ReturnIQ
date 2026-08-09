from typing import Dict, Any, List, Tuple
from config import MATCH_THRESHOLD, UNCERTAIN_THRESHOLD


def evaluate_decision(matches: List[Dict[str, Any]]) -> Tuple[str, float]:
    """
    Evaluates top match similarity against threshold configuration values.

    Decision Rules:
    - MATCH: Top similarity >= MATCH_THRESHOLD
    - UNCERTAIN: Top similarity >= UNCERTAIN_THRESHOLD but < MATCH_THRESHOLD
    - MISMATCH: Top similarity < UNCERTAIN_THRESHOLD

    :param matches: List of top match dictionaries (sorted by similarity score descending)
    :return: Tuple of (decision_status, confidence_percentage)
    """
    if not matches:
        return "MISMATCH", 0.0

    top_similarity = matches[0]["similarity_score"]
    confidence_percentage = round(top_similarity * 100.0, 1)

    if top_similarity >= MATCH_THRESHOLD:
        status = "MATCH"
    elif top_similarity >= UNCERTAIN_THRESHOLD:
        status = "UNCERTAIN"
    else:
        status = "MISMATCH"

    return status, confidence_percentage
