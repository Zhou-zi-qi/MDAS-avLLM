"""AVHBench search/test boundaries for the project QA.json ordering."""

import json

SEARCH_START = 2000
SEARCH_STOP = 2200


def load_avh_splits(path):
    with open(path, encoding="utf-8") as f:
        qa = json.load(f)
    if not isinstance(qa, list) or len(qa) < SEARCH_STOP:
        raise ValueError(f"Expected at least {SEARCH_STOP} rows in {path}")
    # Strict separation between search pool and test evaluation.
    test, search = qa[:SEARCH_START], qa[SEARCH_START:SEARCH_STOP]
    for row in test + search:
        if row.get("video_id") is None or not str(row["video_id"]).strip():
            raise ValueError("Missing video_id: cannot verify search/test separation")
    test_ids = {str(row["video_id"]).strip() for row in test}
    search_ids = {str(row["video_id"]).strip() for row in search}
    overlap = test_ids & search_ids
    if overlap:
        examples = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            f"AVHBench search/test video_id overlap ({len(overlap)} IDs; e.g. "
            f"{examples}). Verify the QA.json ordering and split before running."
        )
    return test, search
