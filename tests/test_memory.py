import config
import memory


def test_history_round_trip(tmp_path):
    path = tmp_path / "h.json"
    history = memory.add_turn([], "q", "a", path)
    assert history == [{"role": "user", "text": "q"}, {"role": "model", "text": "a"}]
    assert memory.load_history(path) == history


def test_missing_or_broken_file_gives_empty_history(tmp_path):
    assert memory.load_history(tmp_path / "missing.json") == []
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert memory.load_history(broken) == []


def test_saved_history_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_SAVED_MESSAGES", 4)
    path, history = tmp_path / "h.json", []
    for i in range(5):
        history = memory.add_turn(history, f"q{i}", f"a{i}", path)
    assert len(memory.load_history(path)) == 4 and history[-1]["text"] == "a4"


def test_default_path_is_read_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HISTORY_FILE", tmp_path / "default.json")
    memory.add_turn([], "q", "a")
    assert (tmp_path / "default.json").exists()


def test_recent_returns_the_last_window(monkeypatch):
    monkeypatch.setattr(config, "HISTORY_WINDOW", 2)
    assert memory.recent([1, 2, 3]) == [2, 3]


def test_clear_history(tmp_path):
    path = tmp_path / "h.json"
    path.write_text("[]")
    assert memory.clear_history(path) == [] and not path.exists()


def test_history_that_is_not_a_list_gives_empty_history(tmp_path):
    for text in ("{}", "null"):
        path = tmp_path / "odd.json"
        path.write_text(text)
        assert memory.load_history(path) == []
