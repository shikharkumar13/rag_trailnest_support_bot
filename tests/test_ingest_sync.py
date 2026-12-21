import json
from types import SimpleNamespace

import config
import ingest
from fakes import FakeIndex


def make_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.md").write_text("---\ndoc_type: faq\nstatus: current\n---\n# A\n## One\nFirst.\n## Two\nSecond.",
                               encoding="utf-8")
    (data / "b.md").write_text("---\ndoc_type: policy\nstatus: current\n---\n# B\n## Only\nThird.",
                               encoding="utf-8")
    return data


def test_plan_sync_finds_new_changed_and_removed_files():
    manifest = {"a": {"sha256": "h1", "ids": []}, "b": {"sha256": "old", "ids": []},
                "gone": {"sha256": "x", "ids": []}}
    changed, removed = ingest.plan_sync({"a": "h1", "b": "new", "c": "h3"}, manifest)
    assert changed == ["b", "c"] and removed == ["gone"]


def test_stale_ids_are_the_old_ids_no_longer_produced():
    assert ingest.stale_ids(["f#0", "f#1", "f#2"], ["f#0"]) == ["f#1", "f#2"]


def test_first_sync_uploads_everything(tmp_path):
    data, index = make_data(tmp_path), FakeIndex()
    changed, removed, expected = ingest.sync(index, data, tmp_path / "m.json")
    assert changed == ["a.md", "b.md"] and removed == [] and expected == 3
    assert set(index.records) == {"a.md#0", "a.md#1", "b.md#0"}


def test_second_sync_with_no_changes_uploads_nothing(tmp_path):
    data, index, manifest = make_data(tmp_path), FakeIndex(), tmp_path / "m.json"
    ingest.sync(index, data, manifest)
    index.calls.clear()
    assert ingest.sync(index, data, manifest) == ([], [], 3)
    assert index.calls == []


def test_edited_file_drops_its_stale_chunks(tmp_path):
    data, index, manifest = make_data(tmp_path), FakeIndex(), tmp_path / "m.json"
    ingest.sync(index, data, manifest)
    (data / "a.md").write_text("---\ndoc_type: faq\nstatus: current\n---\n# A\n## One\nOnly one now.",
                               encoding="utf-8")
    ingest.sync(index, data, manifest)
    assert set(index.records) == {"a.md#0", "b.md#0"}
    assert index.records["a.md#0"]["chunk_text"] == "A › One\nOnly one now."


def test_removed_file_is_deleted(tmp_path):
    data, index, manifest = make_data(tmp_path), FakeIndex(), tmp_path / "m.json"
    ingest.sync(index, data, manifest)
    (data / "b.md").unlink()
    changed, removed, expected = ingest.sync(index, data, manifest)
    assert removed == ["b.md"] and expected == 2
    assert set(index.records) == {"a.md#0", "a.md#1"}
    assert "b.md" not in json.loads(manifest.read_text())


def test_rebuild_deletes_everything_and_uploads_again(tmp_path):
    data, index, manifest = make_data(tmp_path), FakeIndex(), tmp_path / "m.json"
    ingest.sync(index, data, manifest)
    index.records["junk#0"] = {"chunk_text": "left over"}
    changed, _, expected = ingest.sync(index, data, manifest, rebuild=True)
    assert changed == ["a.md", "b.md"] and expected == 3
    assert set(index.records) == {"a.md#0", "a.md#1", "b.md#0"}


def test_uploads_are_batched(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UPSERT_BATCH", 1)
    index = FakeIndex()
    ingest.sync(index, make_data(tmp_path), tmp_path / "m.json")
    assert [c for c in index.calls if c[0] == "upsert"] == [("upsert", 1)] * 3


def test_data_changed_compares_files_with_the_manifest(tmp_path):
    data, manifest = make_data(tmp_path), tmp_path / "m.json"
    assert ingest.data_changed(data, manifest)
    ingest.sync(FakeIndex(), data, manifest)
    assert not ingest.data_changed(data, manifest)


def test_wait_for_count_polls_until_records_arrive():
    counts = iter([0, 1, 3])
    index = SimpleNamespace(namespaces=SimpleNamespace(
        describe=lambda name: SimpleNamespace(record_count=next(counts))))
    sleeps = []
    assert ingest.wait_for_count(index, 3, sleep=sleeps.append)
    assert sleeps == [5, 5]


def test_wait_for_count_gives_up_after_the_timeout():
    index = SimpleNamespace(namespaces=SimpleNamespace(
        describe=lambda name: SimpleNamespace(record_count=0)))
    sleeps = []
    assert not ingest.wait_for_count(index, 3, timeout=10, poll=5, sleep=sleeps.append)
    assert sleeps == [5, 5]
