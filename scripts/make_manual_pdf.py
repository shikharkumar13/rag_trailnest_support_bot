"""
Build the sample tent manual PDF (run once; the PDF is committed to git):

    python scripts/make_manual_pdf.py

The text uses only Latin-1 characters, because fpdf2's built-in fonts support nothing else.
"""

from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "manuals" / "hx200_tent_manual.pdf"

PAGES = [
    ("HX-200 Trail Tent 2 - Owner's Manual",
     "Thank you for choosing the HX-200 Trail Tent 2, a two-person backpacking tent.\n\n"
     "In the bag: outer tent with the inner tent attached, 2 colour-coded poles, 12 pegs, "
     "4 guy lines and 1 pole repair sleeve.\n\nPacked weight: 2.1 kg."),
    ("Pitching your tent",
     "1. Lay the tent flat with the door facing away from the wind.\n"
     "2. Push the colour-coded poles into the matching sleeves: red to red, blue to blue.\n"
     "3. Peg out the four corners, then the porches.\n"
     "4. Attach and tighten the guy lines.\n\n"
     "Pitching takes about 10 minutes. The tent pitches outer-first, so the inner tent stays dry "
     "when you pitch it in the rain."),
    ("Troubleshooting",
     "Condensation inside the tent: open both roof vents. Condensation is normal and is not a leak.\n\n"
     "Zip keeps sticking: clean the zip with water and never force it. Apply a little zip lubricant.\n\n"
     "Broken pole: slide the repair sleeve over the break and tape it in place, then contact us - "
     "tent poles are covered by the 2-year warranty.\n\n"
     "Water pooling on the roof: tighten the guy lines. If water comes through a seam, contact us."),
    ("Care and storage",
     "Never store the tent wet. Dry it fully within 24 hours to prevent mould - mould is not covered "
     "by the warranty.\n\n"
     "Clean the tent with lukewarm water only. Do not use detergent.\n\n"
     "Keep stoves away from the tent: the fabric is not fireproof.\n\n"
     "Do not leave the tent pitched in strong sun for weeks, because UV light weakens the fabric."),
]


def main():
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    for title, body in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
