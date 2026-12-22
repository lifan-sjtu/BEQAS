"""Render the project's Chinese findings, with explicit page boundaries."""
from pathlib import Path
import sys
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.enum.text import WD_ALIGN_PARAGRAPH

version = "v3" if "--v3" in sys.argv else "v2"
root = Path("docs") / f"formal_{version}"
doc = Document()
section = doc.sections[0]
section.page_width = Cm(21)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.05)
section.bottom_margin = Cm(2.1)
section.left_margin = section.right_margin = Cm(2.05)
doc.core_properties.author = "BEQAS"
doc.core_properties.title = "BEQAS 有限预算量子线路搜索 · 项目成果与实验验证"


def run(p, s, sz=10.5, bold=False, color="233443"):
    r = p.add_run(s)
    r.bold = bold
    r.font.name = "Calibri"
    r.font.size = Pt(sz)
    r.font.color.rgb = RGBColor.from_string(color)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    return r


def para(p, before=0, after=6, height=17):
    f = p.paragraph_format
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    f.line_spacing = Pt(height)
    return p


run(
    para(section.header.paragraphs[0]),
    f"BEQAS     /     项目成果与实验验证                                      算法研究分支     ·     FORMAL {version.upper()}",
    9,
    True,
    "637683",
)
p = section.footer.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run(p, "BEQAS     /     ", 9)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
p._p.append(field)
lines = (root / "report.md").read_text(encoding="utf8").splitlines()
chapter = 0
while lines:
    line = lines.pop(0)
    if not line:
        continue
    if line.startswith("## "):
        chapter += 1
        p = para(doc.add_paragraph(), 0, 12, 28)
        p.paragraph_format.page_break_before = chapter > 1
        run(p, line[3:], 17, True, "154D51")
    elif line.startswith("### "):
        run(para(doc.add_paragraph(), 6, 5, 21), line[4:], 12, True, "9C3A1C")
    elif line.startswith("# "):
        run(para(doc.add_paragraph(), 6, 14, 35), line[2:], 22, True)
    elif line.startswith("|"):
        rows = [line]
        lines.pop(0)
        while lines and lines[0].startswith("|"):
            rows.append(lines.pop(0))
        cols = len(line.strip("|").split("|"))
        widths = {
            1: [4.4, 12.5],
            2: [3.1, 8.5, 5.3],
            3: [4.2, 3.3, 3.5, 5.9],
            4: [6.3, 3.6, 7.0],
            5: [4.1, 3.2, 3.2, 3.2, 3.2],
            7: [2, 7.6, 7.3],
        }[chapter]
        tbl = doc.add_table(rows=0, cols=cols)
        tbl.autofit = False
        for col, w in zip(tbl.columns, widths):
            col.width = Cm(w)
        for i, row in enumerate(rows):
            cells = tbl.add_row().cells
            for c, v, w in zip(cells, row.strip("|").split("|"), widths):
                c.width = Cm(w)
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "205657" if not i else ("EAF1F0" if i % 2 else "F5F7F6"))
                c._tc.get_or_add_tcPr().append(shade)
                run(para(c.paragraphs[0], 3, 3, 15), v, 9.5, not i, "FFFFFF" if not i else "1F3640")
    elif line.startswith("!["):
        doc.add_picture(str(root / line.split("(")[-1][:-1]), width=Cm(16.5))
    else:
        run(para(doc.add_paragraph(), 3), line)
doc.save(root / "BEQAS-report.docx")
