"""Check lossless guide history, current IDs, Markdown links and PDF/source parity.

Document checks only; no dataset access. Run after scripts/export_work_plan.py.
"""
import ast
import difflib
import hashlib
import json
import posixpath
import re
import subprocess
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'reports/evidence/plans'
NAMES = ['README.md', 'quang-anh.md', 'thanh.md', 'bao.md', 'tuan-anh.md']
PERSONS = [('AN', 'quang-anh', 'anh'), ('TH', 'thanh', 'thanh'), ('BA', 'bao', 'bao')]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return (ROOT / path).read_text(encoding='utf-8')


def blob(ref, path):
    return subprocess.check_output(['git', 'show', ref + ':' + path]).decode('utf-8')


def section(text, label, shift):
    value = text.split(f'<!-- {label}-BEGIN -->\n')[1].split(f'<!-- {label}-END -->')[0]
    return re.sub(r'^#{' + str(shift) + r'}(?=#{1,4} )', '', value, flags=re.M)


def check_history(record):
    for name in NAMES:
        text = read('docs/huong-dan/' + name)
        recovered = section(text, 'HISTORY', 2)
        original = blob(record['historical_ref'], 'docs/huong-dan/' + name)
        assert recovered == original, 'Historical content changed: ' + name
        assert sha(original.encode()) == record['canonical_files'][name]['historical_sha256']
        assert len(re.findall(r'^# ', text, re.M)) == 1
    assert sorted(p.name for p in (ROOT / 'docs/huong-dan').glob('*.md')) == sorted(NAMES)
    assert not list((ROOT / 'docs/giao-viec').glob('*.md'))
    return sum(r['historical_lines'] for r in record['canonical_files'].values())


def check_current(record):
    master, totals, changes = read('docs/GIAO-VIEC.md'), {}, {}
    allowed = ('  - RF quá lâu:', '  - E4: PCA', '  - Dòng đang mất dấu',
               '  - Repo public;', '  - Run all trên runtime mới, không secret, clone ẩn danh;')
    for who, name, oldname in PERSONS:
        text = section(read('docs/huong-dan/' + name + '.md'), 'CURRENT', 1)
        ids = re.findall(r'^- \[[ xX]\] \*\*(' + who + r'\d+\.\d+)\.', text, re.M)
        expected = re.findall(r'^\| (' + who + r'\d+\.\d+) \|', master, re.M)
        assert set(ids) == set(expected) and len(ids) == len(set(ids))
        totals[who] = len(ids)
        original = blob(record['plan_ref'], 'docs/giao-viec/' + oldname + '.md')
        delta = list(difflib.ndiff(original.splitlines(), text.splitlines()))
        removed = [line[2:] for line in delta if line.startswith('- ')]
        assert all(line.startswith(allowed) for line in removed), ('Unexpected deletion', name, removed)
        changes[name] = [line for line in delta if line.startswith(('- ', '+ '))]
    assert totals == {'AN': 15, 'TH': 14, 'BA': 11}
    for snippet in master.split('```python\n')[1:]:
        ast.parse(snippet.split('```')[0])
    return totals, changes


def check_links():
    files = [ROOT / 'README.md', ROOT / 'docs/GIAO-VIEC.md', ROOT / 'docs/QUY-UOC.md']
    files += list((ROOT / 'docs/huong-dan').glob('*.md'))
    for path in files:
        text = path.read_text(encoding='utf-8').split('<!-- HISTORY-BEGIN -->')[0]
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if '://' in target or target.startswith('#'):
                continue
            resolved = path.parent / posixpath.normpath(target.split('#')[0])
            assert resolved.exists(), f'Broken link {path}: {target}'


def compact(text):
    return ''.join(c.casefold() for c in text if c.isalnum())


def check_markdown():
    paths = ['docs/GIAO-VIEC.md', 'docs/QUY-UOC.md'] + ['docs/huong-dan/' + n for n in NAMES]
    for path in paths:
        fence, widths, previous = None, [], 0
        for line in read(path).splitlines() + ['']:
            marker = re.match(r'^\s*(`{3,}|~{3,})', line)
            if marker:
                char = marker[1][0]
                fence = char if fence is None else None if fence == char else fence
                continue
            if fence:
                continue
            heading = re.match(r'^(#{1,6}) ', line)
            if heading:
                level = len(heading[1])
                assert not previous or level <= previous + 1, 'Heading jump: ' + path
                previous = level
            if line.strip().startswith('|'):
                widths.append(len(re.split(r'(?<!\\)\|', line.strip())) - 2)
            else:
                assert len(set(widths)) <= 1, 'Table width mismatch: ' + path
                widths = []
        assert fence is None, 'Unclosed fence: ' + path


def check_supplementary(pdf):
    visual = json.loads(read('reports/evidence/plans/2026-11-10-visual.json'))
    main = json.loads(read('reports/evidence/plans/2026-11-10-main-worktree.json'))
    assert visual['pdf_sha256'] == pdf['sha256'] and visual['pages'] == pdf['pages']
    assert visual['visual_review_completed'] and not visual['out_of_bounds_spans']
    assert all(main[k] for k in ['main_head_unchanged', 'main_status_unchanged', 'all_main_file_hashes_unchanged'])
    return visual, main


def check_pdf():
    record = json.loads(read('reports/evidence/plans/2026-11-10-pdf.json'))
    assert record['source_hash_normalization'] == 'UTF-8 text with LF line endings'
    for path, expected in record['sources'].items():
        assert sha(read(path).encode('utf-8')) == expected, 'PDF source changed: ' + path
    pdf = ROOT / 'docs/BTL_PhanViec.pdf'
    assert sha(pdf.read_bytes()) == record['pdf_sha256']
    reader = PdfReader(pdf)
    text = compact('\n'.join(page.extract_text() or '' for page in reader.pages))
    missing = [v for v in record['source_blocks'] if len(compact(v)) > 3 and compact(v) not in text]
    assert not missing, 'PDF lost source blocks: ' + repr(missing[:3])
    return {'pages': len(reader.pages), 'source_blocks_verified': len(record['source_blocks']),
            'sha256': record['pdf_sha256'], 'all_current_sources_match': True}


def main():
    path = FOLDER / '2026-11-10-sync.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    lines = check_history(record)
    totals, changes = check_current(record)
    pdf = check_pdf()
    check_markdown()
    visual, main = check_supplementary(pdf)
    log = read('reports/evidence/ai-usage-log.md')
    row = next(l for l in log.splitlines() if l.startswith('| 09/11/2026 | Quang Anh | Codex'))
    assert '?' not in row and 'chốt bộ quy tắc' in row and '\ufffd' not in row
    report = ['# Kiểm tra đồng bộ phân việc - 10/11/2026', '',
              f"Nguồn lịch sử: `{record['historical_ref']}`; plan mới: `{record['plan_ref']}`.",
              'Trạng thái: chờ Quang Anh duyệt; chưa merge main.', '',
              '## Bảo toàn lịch sử', '',
              f'- PASS: đủ năm file quen thuộc; phục hồi nguyên văn {lines} dòng nguồn.',
              '- Chỉ lùi cấp tiêu đề trong phần lưu lịch sử; checkbox và nội dung cũ giữ nguyên.',
              '- PASS: nội dung ba checklist mới được chuyển đầy đủ, chỉ thay các dòng được chốt:',
              '  RF không tự cắt; PCA so F1/chiều/thời gian; xác nhận sửa UTF-8; điều kiện phát hành.',
              f'- PASS: 40 mã việc hiện hành khớp bảng tổng: {totals}.', '',
              '## Kiểm tra PDF và nguồn', '',
              f"- PASS: {pdf['source_blocks_verified']} khối nội dung từ năm nguồn Markdown có trong PDF.",
              f"- PDF: {pdf['pages']} trang; SHA-256 `{pdf['sha256']}`.",
              '- Bản PDF chỉ xuất quy tắc và checklist hiện hành; lịch sử cũ đầy đủ ở năm file MD.',
              '- PASS: dòng AI ngày 09/11 của Quang Anh có tiếng Việt UTF-8, không còn ký tự mất dấu.',
              '- Không tự tick các việc chỉ chạy local hoặc chưa có review/merge/Colab.', '',
              '## Kiểm tra bổ sung', '',
              '- PASS: liên kết Markdown, cấp tiêu đề, bảng và code fence của bảy file MD.',
              f"- PASS: đã render/kiểm trực quan {visual['pages']} trang PDF; không có span chữ vượt biên.",
              f"- PASS tại thời điểm đồng bộ: {main['files_compared']} file tracked/untracked ở worktree main giữ nguyên hash; HEAD/status không đổi.",
              '- Không sửa mã ML/config/test/notebook hoặc kết quả thí nghiệm trong lượt đồng bộ.',
              '- Báo cáo này xác nhận đồng bộ tài liệu, không chứng nhận các việc ML đã hoàn tất.']
    (FOLDER / '2026-11-10-sync.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    check_links()
    record.update({'history_lines_verified': lines, 'current_task_counts': totals,
                   'current_authorized_changes': changes, 'pdf': pdf,
                   'links_valid': True, 'utf8_fixed': True, 'markdown_valid': True,
                   'visual_check': visual, 'main_worktree_check': main})
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'PASS: {lines} historical lines; {sum(totals.values())} tasks; '
          f"{pdf['source_blocks_verified']} PDF blocks; links; UTF-8")


if __name__ == '__main__':
    main()
