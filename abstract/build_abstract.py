"""Build the Fall 2026 abstract as a Word file in the sample format."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor


BODY = (
    "The objective of this investigation is to train a network intrusion detector "
    "across separate sites without collecting their raw traffic, and to see whether "
    "that shared model still catches attacks when some of the sites send poisoned "
    "updates. Federated IDS papers often stop at clean accuracy, which can stay "
    "high even after one attack type is trained out. We used the official "
    "UNSW-NB15 split (175,341 training records and 82,332 testing records). Row "
    "ids, attack names and TCP sequence numbers were dropped so the model cannot "
    "memorise a flow. Logistic regression and a small two-hidden-layer network "
    "(192-64-32-2) were trained as a binary detector. On the official test set the "
    "neural net reached an attack F1 of 0.895 and a false positive rate of 0.194, "
    "against 0.862 and 0.281 for logistic regression. That network is kept as the "
    "centralized ceiling. The same network is then trained with Federated "
    "Averaging on ten clients, even and uneven attack mixes. Then 10%, 20% and "
    "30% of the clients relabel one attack class as benign before local training. "
    "FedAvg is compared with trimmed mean and with a cosine-distance filter that "
    "drops updates far from the median. We quote F1 of the hidden attack class, "
    "not overall accuracy, which hardly moves when most flows are labelled right. "
    "The server is assumed honest; leakage from the updates is not measured. The "
    "comparison asks whether a cheap check on those updates can keep the hidden "
    "attack visible without any site handing over its packets."
)


def set_run_font(run, name="Times New Roman", size=12, bold=False, italic=False):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)


def add_centered(doc, text, size=11, bold=False, italic=False, space_after=0):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)
    return paragraph


def build():
    words = BODY.split()
    print(f"Abstract body word count: {len(words)}")
    if len(words) > 250:
        raise SystemExit(f"Body is {len(words)} words; the limit is 250.")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    add_centered(
        doc,
        "Department: CSE    Theme: Network Intrusion Detection using Federated Learning",
        size=12,
        bold=False,
        italic=False,
        space_after=10,
    )
    add_centered(
        doc,
        "Federated Learning for Network Intrusion Detection against Label-Flipping Attacks on UNSW-NB15",
        size=12,
        bold=True,
        italic=False,
        space_after=8,
    )
    add_centered(
        doc,
        "Abrar Shahriar Raiyan*",
        size=11,
        bold=False,
        italic=True,
        space_after=2,
    )
    add_centered(
        doc,
        "Department of Computer Science and Engineering, Bangladesh Army International University of Science and Technology, Cumilla.",
        size=11,
        bold=False,
        italic=True,
        space_after=2,
    )
    add_centered(
        doc,
        "*Corresponding author: [your.email@baiust.edu.bd] (01XXX-XXXXXX)",
        size=11,
        bold=False,
        italic=True,
        space_after=2,
    )
    add_centered(
        doc,
        "Supervisor: Khandakar Md. Shafin, Lecturer, Dept. of CSE",
        size=11,
        bold=False,
        italic=False,
        space_after=12,
    )

    body = doc.add_paragraph()
    body.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    body.paragraph_format.space_before = Pt(0)
    body.paragraph_format.space_after = Pt(0)
    body.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    body.paragraph_format.first_line_indent = Inches(0)
    run = body.add_run(BODY)
    set_run_font(run, size=12, bold=False, italic=False)

    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "Abstract_Fall_2026.docx"
    doc.save(out_path)
    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    build()
