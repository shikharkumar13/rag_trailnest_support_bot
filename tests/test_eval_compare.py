from evals import compare


def case(scores, question="q"):
    return {"question": question, "group": "g", "scores": scores}


def test_right_file_wrong_chunk_is_flagged():
    found = compare.find_disagreements([case({"pipeline/hit@4": 1.0})], [case({"pipeline/context_recall": 0.2})])
    assert [(d["mode"], d["kind"]) for d in found] == [("pipeline", "right file, wrong chunk")]


def test_answer_in_an_unlabelled_place_is_flagged():
    found = compare.find_disagreements([case({"vector/hit@4": 0.0})], [case({"vector/context_recall": 0.8})])
    assert [d["kind"] for d in found] == ["answer in an unlabelled place"]


def test_agreement_is_not_flagged():
    assert compare.find_disagreements([case({"hybrid/hit@4": 1.0})], [case({"hybrid/context_recall": 0.9})]) == []


def test_faithfulness_disagreement_is_flagged():
    found = compare.find_disagreements([case({"answer/faithful": 1.0})], [case({"answer/faithfulness": 0.2})])
    assert [d["kind"] for d in found] == ["faithfulness judges disagree"]


def test_questions_missing_from_ragas_are_ignored():
    assert compare.find_disagreements([case({"pipeline/hit@4": 1.0}, "only basic")], []) == []


def test_header_rows_line_up(capsys, monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(compare, "BASIC_FILE", tmp_path / "b.json")
    monkeypatch.setattr(compare, "RAGAS_FILE", tmp_path / "r.json")
    for f in (compare.BASIC_FILE, compare.RAGAS_FILE):
        f.write_text(json.dumps({"settings": {}, "per_case": [case({"pipeline/hit@4": 1.0, "pipeline/mrr": 1.0,
                                                                     "pipeline/context_recall": 1.0})]}))
    compare.main()
    lines = [l for l in capsys.readouterr().out.splitlines() if "|" in l]
    assert len({l.index("|") for l in lines}) == 1      # every table row has its "|" in the same column
