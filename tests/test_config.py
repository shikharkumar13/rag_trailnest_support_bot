import config


def test_paths_live_inside_the_project():
    for path in (config.DATA_DIR, config.MANIFEST_FILE, config.HISTORY_FILE,
                 config.TICKETS_DIR, config.FEEDBACK_FILE):
        assert config.HERE in path.parents


def test_retrieval_settings_are_consistent():
    assert config.TOP_K <= config.CANDIDATES
    assert config.SEARCH_MODE in ("hybrid", "vector", "keyword")
    assert config.UPSERT_BATCH <= 96          # Pinecone's cap for indexes with an embed field
    assert 0 <= config.MIN_SCORE <= 1         # rerank scores are 0-1
