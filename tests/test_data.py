import csv

from pypdf import PdfReader

import config

DATA = config.DATA_DIR


def test_the_current_rule_is_in_two_documents():
    assert "30 days" in (DATA / "returns_policy.md").read_text(encoding="utf-8")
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
