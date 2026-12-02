import re, sys
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

src = open('report.md', encoding='utf-8').read().splitlines()
doc = Document()
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(11)
for s in doc.sections: s.left_margin = s.right_margin = Inches(1); s.top_margin = s.bottom_margin = Inches(1)

def runs(p, text):
    # **bold**, *italic*, `code`
    for tok in re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)', text):
        if not tok: continue
        if tok.startswith('**'): r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith('`'): r = p.add_run(tok[1:-1]); r.font.name = 'Courier New'; r.font.size = Pt(10)
        elif tok.startswith('*') and len(tok) > 2: r = p.add_run(tok[1:-1]); r.italic = True
        else: p.add_run(tok)

i = 0; first_h1 = True
while i < len(src):
    ln = src[i]
    if not ln.strip() or ln.strip() == '---': i += 1; continue
    m = re.match(r'^(#{1,3}) (.*)', ln)
    if m:
        lvl = len(m.group(1)); t = m.group(2)
        if lvl == 1 and first_h1:
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(t); r.bold = True; r.font.size = Pt(16); first_h1 = False
        else:
            h = doc.add_heading(t, level=lvl - 1 if lvl > 1 else 1)
        i += 1; continue
    m = re.match(r'^!\[.*?\]\((.*?)\)', ln)
    if m:
        path = m.group(1)
        doc.add_picture(path, width=Inches(6.3)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        i += 1; continue
    if ln.startswith('|'):
        rows = []
        while i < len(src) and src[i].startswith('|'):
            if not re.match(r'^\|[\s:|-]+\|$', src[i]):
                rows.append([c.strip() for c in src[i].strip().strip('|').split('|')])
            i += 1
        t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = 'Table Grid'
        for ri, row in enumerate(rows):
            for ci, c in enumerate(row[:len(rows[0])]):
                cell = t.cell(ri, ci); cell.text = ''
                p = cell.paragraphs[0]; runs(p, c)
                for r in p.runs:
                    r.font.size = Pt(9)
                    if ri == 0: r.bold = True
        doc.add_paragraph(); continue
    m = re.match(r'^(\s*)[-*] (.*)', ln)
    if m and not ln.startswith('**'):
        p = doc.add_paragraph(style='List Bullet'); runs(p, m.group(2)); i += 1; continue
    m = re.match(r'^\d+\. (.*)', ln)
    if m:
        p = doc.add_paragraph(style='List Number'); runs(p, m.group(1)); i += 1; continue
    # paragraph (merge consecutive lines)
    buf = [ln]; i += 1
    while i < len(src) and src[i].strip() and not re.match(r'^(#|\||!\[|\s*[-*] |\d+\. |---)', src[i]):
        buf.append(src[i]); i += 1
    text = ' '.join(b.strip() for b in buf)
    p = doc.add_paragraph()
    if text.startswith('*Figure') or text.startswith('*Table') or text.startswith('**Table'):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    runs(p, text)
doc.save('report.docx'); print('saved')
