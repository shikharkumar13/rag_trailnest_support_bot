import config
import ingest

DATA = config.DATA_DIR


def test_front_matter_is_read_and_removed():
    meta, body = ingest.read_front_matter("---\ndoc_type: policy\nstatus: archived\n---\n# Title\nText")
    assert meta == {"doc_type": "policy", "status": "archived"}
    assert body == "# Title\nText"


def test_text_without_front_matter_is_unchanged():
    assert ingest.read_front_matter("# T\nx") == ({}, "# T\nx")


def test_markdown_splits_at_headings_with_contextual_headers():
    chunks = ingest.chunk_markdown("# Returns Policy\n## Window\n30 days.\n## Exceptions\nSale items are final.")
    assert chunks == [
        ("Window", "Returns Policy › Window\n30 days."),
        ("Exceptions", "Returns Policy › Exceptions\nSale items are final."),
    ]


def test_long_section_is_split_and_every_piece_keeps_the_header():
    body = "# Guide\n## Care\n" + "Dry the tent fully before storing it. " * 60
    chunks = ingest.chunk_markdown(body, size=300, overlap=50)
    header = "Guide › Care\n"
    assert len(chunks) > 1
    assert all(text.startswith(header) and len(text) <= 300 + len(header) for _, text in chunks)


def test_the_care_guide_shows_long_section_splitting():
    records = ingest.load_file(DATA / "manuals" / "sb10_care_guide.md")
    washing = [r for r in records if r["section"] == "Washing and drying"]
    assert len(washing) > 1      # longer than CHUNK_SIZE, so it is split
    assert all(r["chunk_text"].startswith("SB-10 Summit Down Bag Care Guide › Washing and drying\n") for r in washing)
    assert {(r["doc_type"], r["sku"]) for r in records} == {("manual", "SB-10")}


def test_product_row_becomes_one_sentence():
    row = {"sku": "HX-200", "name": "Trail Tent 2", "category": "tents", "price": "189",
           "colour": "green", "weight_kg": "2.1", "description": "Two-person tent."}
    assert ingest.product_text(row) == "HX-200 Trail Tent 2 (tents): £189, green, 2.1 kg. Two-person tent."


def test_manual_sku_comes_from_the_file_name():
    assert ingest.manual_sku("hx200_tent_manual.pdf") == "HX-200"
    assert ingest.manual_sku("notes.pdf") == ""


def test_markdown_records_have_stable_ids_and_metadata():
    records = ingest.load_file(DATA / "returns_policy.md")
    assert [r["_id"] for r in records] == [f"returns_policy.md#{n}" for n in range(len(records))]
    assert {r["doc_type"] for r in records} == {"policy"}
    assert {r["status"] for r in records} == {"current"}
    assert any(r["section"] == "Exceptions" for r in records)
    assert records == ingest.load_file(DATA / "returns_policy.md")     # same file -> same records


def test_csv_gives_one_record_per_product():
    records = ingest.load_file(DATA / "products.csv")
    assert len(records) == 12
    hx300 = next(r for r in records if r["sku"] == "HX-300")
    assert hx300["doc_type"] == "product" and hx300["source"] == "products.csv, HX-300"
    assert hx300["chunk_text"].startswith("HX-300 Trail Tent 3")


def test_pdf_records_cite_their_page():
    records = ingest.load_file(DATA / "manuals" / "hx200_tent_manual.pdf")
    assert records[0]["_id"] == "manuals/hx200_tent_manual.pdf#0"
    assert {r["sku"] for r in records} == {"HX-200"}
    assert {r["doc_type"] for r in records} == {"manual"}
    assert any(r["source"] == "hx200_tent_manual.pdf, page 3" for r in records)


def test_archived_status_is_carried_into_records():
    assert {r["status"] for r in ingest.load_file(DATA / "returns_policy_2024.md")} == {"archived"}


def test_data_files_finds_every_document():
    names = {p.name for p in ingest.data_files()}
    assert names == {"faq.md", "returns_policy.md", "returns_policy_2024.md", "shipping.md",
                     "warranty.md", "products.csv", "hx200_tent_manual.pdf", "sb10_care_guide.md"}


def test_no_record_has_empty_text():   # Pinecone rejects an empty embed field with a 400
    for path in ingest.data_files():
        assert all(r["chunk_text"].strip() for r in ingest.load_file(path))


def test_data_files_skips_hidden_files(tmp_path):
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "._a.md").write_text("junk")        # macOS resource-fork file
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "b.md").write_text("x")
    assert [p.name for p in ingest.data_files(tmp_path)] == ["a.md"]
