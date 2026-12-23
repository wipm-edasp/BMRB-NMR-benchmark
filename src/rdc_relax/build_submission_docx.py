"""Build a submission-ready DOCX from the Markdown manuscript and SI.

This is a deliberately small, dependency-light converter (python-docx only) that
handles the constructs used in this project: ATX headings, paragraphs, bullet
and numbered lists, pipe tables, images, bold/italic/code inline spans, and
horizontal rules. It is not a general Markdown parser.

Usage:
    python build_submission_docx.py \
        --md paper/manuscript_submission_en.md \
        --out paper/manuscript_submission_en.docx \
        --base paper
"""
from __future__ import annotations

import argparse
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


INLINE_RE = re.compile(r"(\*\*.+?\*\*|`.+?`|\*[^*\n]+?\*)")


def _set_cell_shading(cell, fill="F2F2F2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _add_inline(paragraph, text, base_size=None, bold=False):
    for tok in INLINE_RE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
        else:
            r = paragraph.add_run(tok)
            if bold:
                r.bold = True
        if base_size:
            r.font.size = Pt(base_size)


def _setup_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = normal.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.15
    for level, size in ((1, 15), (2, 13), (3, 11.5), (4, 11)):
        st = doc.styles[f"Heading {level}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True


def _add_table(doc, rows, base_dir):
    ncol = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, row in enumerate(rows):
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            txt = row[j] if j < len(row) else ""
            _add_inline(p, txt, base_size=8.5, bold=(i == 0))
            if i == 0:
                _set_cell_shading(cell)
    # simple column widths: first column wider for tables with many columns
    return table


def _add_image(doc, path, alt, width_in=6.2):
    if not os.path.exists(path):
        p = doc.add_paragraph()
        _add_inline(p, f"[missing image: {alt} — {path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(path, width=Inches(width_in))
    if alt:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(alt)
        r.italic = True
        r.font.size = Pt(9)
        cap.paragraph_format.space_after = Pt(10)


def build(md_path, out_path, base_dir):
    text = open(md_path, encoding="utf-8").read()
    lines = text.splitlines()
    doc = Document()
    _setup_styles(doc)
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(1.0)
    sec.top_margin = sec.bottom_margin = Inches(1.0)

    i = 0
    para_buf = []
    in_refs = False

    def flush_para():
        nonlocal para_buf
        if not para_buf:
            return
        raw = " ".join(s.strip() for s in para_buf).strip()
        para_buf = []
        if not raw:
            return
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _add_inline(p, raw)

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush_para()
            i += 1
            continue
        if s.startswith("<!--"):
            i += 1
            continue
        if s == "---":
            flush_para()
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush_para()
            level = len(m.group(1))
            title = m.group(2).strip()
            if level == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(title)
                r.bold = True
                r.font.size = Pt(16)
                r.font.name = "Times New Roman"
                p.paragraph_format.space_after = Pt(12)
            else:
                doc.add_heading(title, level=min(level - 1, 4))
            in_refs = title.lower().startswith("references")
            i += 1
            continue
        # image
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", s)
        if m:
            flush_para()
            alt, rel = m.group(1), m.group(2)
            img_path = rel if os.path.isabs(rel) else os.path.join(base_dir, rel)
            _add_image(doc, img_path, alt)
            i += 1
            continue
        # table
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            flush_para()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_s = lines[i].strip()
                if re.match(r"^\|[\s:|-]+\|$", row_s):
                    i += 1
                    continue
                cells = [c.strip() for c in row_s.strip("|").split("|")]
                rows.append(cells)
                i += 1
            _add_table(doc, rows, base_dir)
            continue
        # bullets
        if s.startswith("- ") or s.startswith("* "):
            flush_para()
            p = doc.add_paragraph(style="List Bullet")
            _add_inline(p, s[2:].strip())
            p.paragraph_format.space_after = Pt(3)
            i += 1
            continue
        # numbered item (keep literal number; safer than restarting Word lists)
        m = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m:
            flush_para()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.first_line_indent = Inches(-0.3)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(f"{m.group(1)}. ")
            r.bold = False
            _add_inline(p, m.group(2).strip())
            i += 1
            continue
        # code fence: render as monospace block
        if s.startswith("```"):
            flush_para()
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            r = p.add_run("\n".join(code_lines))
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
            p.paragraph_format.left_indent = Inches(0.25)
            continue
        para_buf.append(s)
        i += 1

    flush_para()
    doc.save(out_path)
    print(f"wrote {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="base dir for relative image paths; default dirname(md)")
    args = ap.parse_args()
    base = args.base or os.path.dirname(os.path.abspath(args.md))
    build(args.md, args.out, base)


if __name__ == "__main__":
    main()