# -*- coding: utf-8 -*-
"""生成《项目设计报告.docx》：仿照课程 Demo 结构，全部数据、图表与截图来自本项目真实运行结果。

用法（项目根目录执行）：
    python report/build_report.py
输出：report/项目设计报告.docx
"""
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content as C  # noqa: E402

FIG = C.FIG
OUT = C.OUT


# --------------------------------------------------------------------------- 字体与段落工具
def set_run(run, size=12, ea="宋体", latin="Times New Roman", bold=None, color=None):
    run.font.size = Pt(size)
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), ea)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def shade_paragraph(p, fill):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_table_borders(table, sz=4, color="7F7F7F"):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def remove_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def set_table_width_pct(table, pct=100):
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "pct")
    tblW.set(qn("w:w"), str(int(pct * 50)))


def mark_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def mark_cant_split(row):
    """禁止表格行在分页处被拆成两半。"""
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def add_rich_text(p, text, size=12):
    """支持 `等宽字体` 行内代码。"""
    for i, part in enumerate(text.split("`")):
        if not part:
            continue
        r = p.add_run(part)
        if i % 2 == 1:
            set_run(r, size - 1, ea="宋体", latin="Consolas")
        else:
            set_run(r, size)


def body_paragraph(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(21)
    pf.line_spacing = 1.28
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich_text(p, text, 10.5)
    return p


def caption_paragraph(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.line_spacing = 1.0
    pf.space_before = Pt(3)
    pf.space_after = Pt(3)
    pf.keep_with_next = text.startswith("表")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_run(r, 9.5, bold=True)
    return p


def heading_paragraph(doc, text, level):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.add_run(text)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def add_table(doc, rows):
    n_rows, n_cols = len(rows), len(rows[0])
    table = doc.add_table(rows=n_rows, cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_width_pct(table, 100)
    set_table_borders(table, sz=4, color="8C9BAE")
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.space_before = Pt(1.5)
            pf.space_after = Pt(1.5)
            pf.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            set_run(r, 9.5, bold=True if i == 0 else None)
            if i == 0:
                shade_cell(cell, "D9E2F3")
    mark_header_row(table.rows[0])
    for row in table.rows:
        mark_cant_split(row)
    set_column_widths(table, rows)
    if n_rows <= 6:
        for row in table.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    return table


def set_column_widths(table, rows, total_cm=15.4):
    """按每列最大文本长度分配列宽，避免等宽列造成大量换行。"""
    ncol = len(rows[0])
    weights = []
    for j in range(ncol):
        mx = max(len(str(r[j])) for r in rows)
        weights.append(min(max(mx, 4), 30))
    tot = sum(weights)
    widths = [max(1.5, min(9.8, total_cm * w / tot)) for w in weights]
    scale = total_cm / sum(widths)
    widths = [w * scale for w in widths]
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
        for cell in table.columns[j].cells:
            cell.width = Cm(w)


def add_code_block(doc, text):
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Pt(0)
        pf.left_indent = Cm(0.3)
        pf.line_spacing = 1.0
        pf.space_before = Pt(4 if idx == 0 else 0)
        pf.space_after = Pt(4 if idx == len(lines) - 1 else 0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        shade_paragraph(p, "F2F4F7")
        r = p.add_run(line if line else " ")
        set_run(r, 7.5, ea="宋体", latin="Consolas")


def add_image(doc, filename, caption, width_cm):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    p.add_run().add_picture(str(FIG / filename), width=Cm(width_cm * (0.64 if filename == "fig_frontend.png" else (0.74 if filename == "fig_curves.png" else 0.80))))
    caption_paragraph(doc, caption)


# --------------------------------------------------------------------------- 封面
def build_cover(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(2.6)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(90)
    r = p.add_run("课程项目设计报告")
    set_run(r, 18, ea="黑体", bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(44)
    r = p.add_run("CSGO 人物识别系统")
    set_run(r, 30, ea="黑体", bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run("基于 PyTorch 与 MobileNetV2 迁移学习的\nCT / T 阵营图像分类")
    set_run(r, 14, ea="宋体")

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(80)

    info = [("课程名称", "深度学习案例"), ("专业班级", "____________________"),
            ("学生姓名", "____________________"), ("学　　号", "____________________"),
            ("提交日期", "2026 年 12 月")]
    table = doc.add_table(rows=len(info), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)
    for i, (k, v) in enumerate(info):
        table.rows[i].height = Cm(1.05)
        table.rows[i].height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        for j, txt in enumerate((k, v)):
            cell = table.cell(i, j)
            cell.width = Cm(3.6) if j == 0 else Cm(7.4)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            para = cell.paragraphs[0]
            para.paragraph_format.first_line_indent = Pt(0)
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = para.add_run(txt)
            set_run(run, 14)
    for col, w in zip(table.columns, (Cm(3.6), Cm(7.4))):
        col.width = w


def add_page_number_footer(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def add_field(instr):
        r1 = p.add_run()
        fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); r1._r.append(fc)
        r2 = p.add_run()
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "
        r2._r.append(it)
        r3 = p.add_run()
        fs = OxmlElement("w:fldChar"); fs.set(qn("w:fldCharType"), "separate"); r3._r.append(fs)
        r4 = p.add_run("1")
        r5 = p.add_run()
        fe = OxmlElement("w:fldChar"); fe.set(qn("w:fldCharType"), "end"); r5._r.append(fe)
        for r in (r1, r2, r3, r4, r5):
            set_run(r, 9)

    r = p.add_run("第 ")
    set_run(r, 9)
    add_field("PAGE")
    r = p.add_run(" 页，共 ")
    set_run(r, 9)
    add_field("NUMPAGES")
    r = p.add_run(" 页")
    set_run(r, 9)


# --------------------------------------------------------------------------- 主流程
def configure_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.get_or_add_rPr()
    rfonts = normal.element.rPr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        normal.element.rPr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    for level, size, before, after in ((1, 15, 10, 4), (2, 12.5, 6, 2)):
        st = doc.styles[f"Heading {level}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.insert(0, rf)
        rf.set(qn("w:eastAsia"), "黑体")
        rf.set(qn("w:ascii"), "Times New Roman")
        rf.set(qn("w:hAnsi"), "Times New Roman")
        pf = st.paragraph_format
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = 1.3
        pf.keep_with_next = True
        pf.first_line_indent = Pt(0)


def render_markdown(doc, text):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("## "):
            heading_paragraph(doc, line[3:].strip(), 2)
            i += 1
        elif line.startswith("# "):
            heading_paragraph(doc, line[2:].strip(), 1)
            i += 1
        elif line.strip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
        else:
            stripped = line.strip()
            if (stripped.startswith("表 ") or stripped.startswith("图 ")) and len(stripped) < 60:
                caption_paragraph(doc, stripped)
            else:
                body_paragraph(doc, stripped)
            i += 1


def main():
    doc = Document()
    doc.core_properties.title = "CSGO 人物识别系统项目设计报告"
    configure_styles(doc)
    build_cover(doc)

    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.page_width, body.page_height = Cm(21.0), Cm(29.7)
    body.top_margin = body.bottom_margin = Cm(2.54)
    body.left_margin, body.right_margin = Cm(3.0), Cm(2.6)
    add_page_number_footer(body)

    for item in C.ITEMS:
        kind = item[0]
        if kind == "md":
            render_markdown(doc, item[1])
        elif kind == "img":
            add_image(doc, item[1], item[2], item[3])
        elif kind == "code":
            add_code_block(doc, item[1])

    # 文档以表格结尾时 Word 会补一个空段落，这里放一个 1pt 的极小段落避免产生空白页
    tail = doc.add_paragraph()
    tail.paragraph_format.space_before = Pt(0)
    tail.paragraph_format.space_after = Pt(0)
    tail.paragraph_format.line_spacing = Pt(1)
    tail.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    tr = tail.add_run(" ")
    set_run(tr, 1)

    doc.save(str(OUT))
    print("报告已生成:", OUT)


if __name__ == "__main__":
    main()
