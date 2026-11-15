"""Export the agreed Markdown plan/rules/checklists, without historical superseded rules.

Document tooling only; optional dependencies: reportlab, markdown-it-py, pypdf.
No dataset/model imports. Run from the repository root.
"""
import hashlib
import json
import os
import re
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, KeepTogether, LongTable, PageBreak, Paragraph,
                               Preformatted, SimpleDocTemplate, Spacer, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['docs/GIAO-VIEC.md', 'docs/QUY-UOC.md', 'docs/huong-dan/quang-anh.md',
           'docs/huong-dan/thanh.md', 'docs/huong-dan/bao.md']
MD = MarkdownIt('commonmark').enable('table')
WIDTH = A4[0] - 84


def current_text(path):
    text = path.read_text(encoding='utf-8')
    if '<!-- CURRENT-BEGIN -->' in text:
        text = text.split('<!-- CURRENT-BEGIN -->\n')[1].split('<!-- CURRENT-END -->')[0]
        text = re.sub(r'^#(?=#{1,4} )', '', text, flags=re.M)
    return text


def clean(text):
    for old in ('\u2010', '\u2011', '\u2012', '\u2013', '\u2014', '\u2212'):
        text = text.replace(old, '-')
    return text.replace('✅', '[x]').replace('→', '->').replace('\u00a0', ' ')


def inline(content):
    output, plain = [], []
    for token in MD.parseInline(content)[0].children:
        value = clean(token.content)
        if token.type in ('text', 'code_inline'):
            plain.append(value)
            text = escape(value)
            output.append(f'<font name="Mono" color="#334155">{text}</font>'
                          if token.type == 'code_inline' else text)
        elif token.type in ('softbreak', 'hardbreak'):
            output.append(' '); plain.append(' ')
        elif token.type in ('strong_open', 'strong_close', 'em_open', 'em_close'):
            tag = 'b' if token.type.startswith('strong') else 'i'
            output.append(f'</{tag}>' if token.type.endswith('close') else f'<{tag}>')
    return ''.join(output) or ' ', ''.join(plain)


def setup_styles():
    fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    for name, filename in [('Body', 'arial.ttf'), ('Body-Bold', 'arialbd.ttf'),
                           ('Body-Italic', 'ariali.ttf'), ('Mono', 'consola.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Body-Bold', italic='Body-Italic')
    styles = getSampleStyleSheet()
    for key in ['Normal', 'BodyText', 'Heading1', 'Heading2', 'Heading3', 'Heading4']:
        styles[key].fontName = 'Body-Bold' if key.startswith('Heading') else 'Body'
    styles['Normal'].fontSize, styles['Normal'].leading = 9, 12
    styles['Normal'].spaceAfter = 3
    for level, size in [(1, 18), (2, 12), (3, 10), (4, 9)]:
        style = styles[f'Heading{level}']
        style.fontSize, style.leading = size, size + 4
        style.textColor, style.keepWithNext = colors.HexColor('#123047'), False
    styles.add(ParagraphStyle('Cell', parent=styles['Normal'], fontSize=7.5, leading=10,
                              spaceAfter=0, alignment=TA_LEFT))
    styles.add(ParagraphStyle('WorkCode', fontName='Mono', fontSize=6.8, leading=9,
                              backColor=colors.HexColor('#f1f5f9'), borderPadding=7))
    return styles


def table_block(tokens, start, styles, evidence):
    rows, row, i = [], [], start + 1
    while tokens[i].type != 'table_close':
        token = tokens[i]
        if token.type == 'tr_open': row = []
        if token.type == 'inline':
            markup, plain = inline(token.content)
            row.append(Paragraph(markup, styles['Cell'])); evidence.append(plain)
        if token.type == 'tr_close': rows.append(row)
        i += 1
    count = len(rows[0])
    widths = [WIDTH / count] * count
    header = ''.join(p.getPlainText() for p in rows[0])
    if count == 3:
        ratios = (.20, .18, .62) if 'Xong khi' in header else (.15, .65, .20)
        if 'Trạng thái' in header: ratios = (.25, .48, .27)
        widths = [WIDTH * r for r in ratios]
    table = LongTable(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e5edf4')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8fafc')]),
        ('GRID', (0, 0), (-1, -1), .3, colors.HexColor('#b9c8d4')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    return [table, Spacer(1, 8)], i


def render_markdown(text, styles, evidence):
    tokens, result, i, lists, prefix = MD.parse(text), [], 0, [], ''
    while i < len(tokens):
        token = tokens[i]
        if token.type == 'table_open':
            flow, i = table_block(tokens, i, styles, evidence); result.extend(flow)
        elif token.type in ('bullet_list_open', 'ordered_list_open'):
            lists.append(1 if token.type == 'ordered_list_open' else None)
        elif token.type in ('bullet_list_close', 'ordered_list_close'): lists.pop()
        elif token.type == 'list_item_open':
            prefix = '- ' if lists[-1] is None else str(lists[-1]) + '. '
            if lists[-1] is not None: lists[-1] += 1
        elif token.type == 'heading_open':
            i += 1; markup, plain = inline(tokens[i].content); evidence.append(plain)
            result.append(CondPageBreak(95))
            result.append(Paragraph(markup, styles['Heading' + str(min(4, int(token.tag[1:])))]))
        elif token.type == 'paragraph_open':
            i += 1; markup, plain = inline(tokens[i].content); evidence.append(plain)
            result.append(KeepTogether([Paragraph(escape(prefix) + markup, styles['Normal'])]))
            prefix = ''
        elif token.type == 'fence':
            value = clean(token.content); evidence.append(value)
            result.append(KeepTogether([Preformatted(value, styles['WorkCode'], maxLineLength=112,
                                                     splitChars=' ', newLineChars='')])); result.append(Spacer(1, 8))
        i += 1
    return result


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont('Body', 8); canvas.setFillColor(colors.HexColor('#526575'))
    canvas.drawString(42, A4[1] - 24, 'CO3117 | Nhom 9 | Ke hoach dong bo 10/11/2026')
    canvas.drawRightString(A4[0] - 42, 24, str(doc.page)); canvas.restoreState()


def main():
    styles, story, evidence = setup_styles(), [], []
    for source in SOURCES:
        if story: story.append(PageBreak())
        story.extend(render_markdown(current_text(ROOT / source), styles, evidence))
    output = ROOT / 'docs/BTL_PhanViec.pdf'
    SimpleDocTemplate(str(output), pagesize=A4, leftMargin=42, rightMargin=42,
                      topMargin=45, bottomMargin=42, title='CO3117 - Ke hoach hoan thanh 17/11',
                      author='Nhom 9').build(story, onFirstPage=footer, onLaterPages=footer)
    record = {'sources': {s: hashlib.sha256((ROOT / s).read_text(encoding='utf-8').encode('utf-8')).hexdigest() for s in SOURCES},
              'source_hash_normalization': 'UTF-8 text with LF line endings',
              'pdf_sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'source_blocks': evidence,
              'note': 'PDF is rendered from current Markdown only; historical rules stay in the five guides.'}
    path = ROOT / 'reports/evidence/plans/2026-11-10-pdf.json'
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Exported {output}; {len(evidence)} source blocks')


if __name__ == '__main__':
    main()
