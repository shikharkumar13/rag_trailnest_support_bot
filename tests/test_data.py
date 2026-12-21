import csv

from pypdf import PdfReader

import config

DATA = config.DATA_DIR


def front_matter(path):
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{path.name} needs a front-matter block"
    header = text[4:].split("\n---\n")[0]
    return dict(line.split(": ", 1) for line in header.splitlines())


def test_every_markdown_file_declares_its_metadata():
    for path in DATA.glob("*.md"):
        meta = front_matter(path)
        assert meta["doc_type"] in ("faq", "policy")
        assert meta["status"] in ("current", "archived")


def test_only_the_2024_returns_policy_is_archived():
    archived = [p.name for p in DATA.glob("*.md") if front_matter(p)["status"] == "archived"]
    assert archived == ["returns_policy_2024.md"]


def test_the_archived_trap_is_set():
    assert "30 days" in (DATA / "returns_policy.md").read_text(encoding="utf-8")
    assert "60 days" in (DATA / "returns_policy_2024.md").read_text(encoding="utf-8")
    assert "30 days" in (DATA / "faq.md").read_text(encoding="utf-8")   # the "unlabelled place" eval case


def test_products_csv_has_near_identical_skus():
    with (DATA / "products.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert set(rows[0]) == {"sku", "name", "category", "price", "colour", "weight_kg", "description"}
    assert len(rows) == 12
    assert {"HX-200", "HX-300"} <= {r["sku"] for r in rows}


def test_manual_pdf_has_four_readable_pages():
    reader = PdfReader(DATA / "manuals" / "hx200_tent_manual.pdf")
    assert len(reader.pages) == 4
    assert "zip" in reader.pages[2].extract_text().lower()
