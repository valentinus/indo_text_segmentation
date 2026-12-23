#!/usr/bin/env python3
"""Build the annotator materials for the summary-ranking study, and collect the results.

build    articles.json + summaries.json + key.csv  ->  booklet (HTML, and PDF through Chromium
         when Node.js Playwright is available) with each article and its four anonymous summaries, and an Excel rating
         form with 1-4 dropdowns and duplicate-rank warnings. Texts in Indonesian.
collect  filled rating forms (.xlsx)  ->  long CSV for `human_eval.py analyze`.

Examples
--------
python scripts/build_study.py build --dir study_jv --lang jv
python scripts/build_study.py collect --forms "study_jv/filled/*.xlsx" --out study_jv/filled_all.csv
python scripts/human_eval.py analyze --key study_jv/key.csv --sheets study_jv/filled_all.csv --out study_jv/analysis
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
from collections import defaultdict

CRITERIA_SETS = {
    'three': [('informativeness', 'Keinformatifan'), ('coherence', 'Koherensi'), ('conciseness', 'Keringkasan')],
    # one overall ranking that weighs informativeness and coherence together (length is fixed by design)
    'overall': [('overall', 'Peringkat keseluruhan')],
}
CRITERIA = CRITERIA_SETS['three']
LANG_ID = {'jv': 'Jawa', 'su': 'Sunda', 'mad': 'Madura', 'ban': 'Bali', 'min': 'Minangkabau', 'id': 'Indonesia'}


def summary_of(summ: dict, sets: str) -> str:
    """Summary text for a label's condition; 'D+E' stands for conditions with one identical summary."""
    texts = {(summ[s] or '').strip() for s in sets.split('+')}
    assert len(texts) == 1, f'merged conditions {sets} do not have identical summaries'
    return summ[sets.split('+')[0]]


def load(dir_: str):
    articles = json.load(open(os.path.join(dir_, 'articles.json'), encoding='utf-8'))
    summaries = json.load(open(os.path.join(dir_, 'summaries.json'), encoding='utf-8'))
    key = defaultdict(dict)
    with open(os.path.join(dir_, 'key.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            key[row['article_id']][row['label']] = row['set']
    missing = [a['article_id'] for a in articles if a['article_id'] not in summaries]
    if missing:
        raise SystemExit(f'summaries.json lacks {len(missing)} articles, e.g. {missing[:3]}')
    return articles, summaries, key


def booklet(articles, summaries, key, lang: str, out_html: str) -> None:
    """Reading booklet as HTML (renders every script: Latin, Arabic/Pegon, Javanese), and as
    PDF through Chromium when Node.js Playwright is available."""
    import html as H

    css = """
    body{font-family:'Noto Serif','DejaVu Serif','FreeSerif',serif;font-size:11pt;line-height:1.45;color:#111;margin:0}
    .page{page-break-after:always;padding:0}
    h1{font-size:20pt;margin:0 0 4pt} h2{font-size:14pt;margin:0 0 8pt;border-bottom:1px solid #999}
    h3{font-size:11.5pt;margin:12pt 0 4pt}
    .src{background:#f2f2f2;padding:8pt 10pt;border-radius:4pt;font-size:10pt;text-align:justify}
    .sum{border:1px solid #bbb;border-radius:4pt;padding:6pt 10pt;margin:6pt 0}
    .lab{font-weight:700;margin-right:8pt}
    .note{color:#444;font-size:10pt}
    @page{size:A4;margin:20mm 18mm}
    """
    parts = [f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>Buku Bacaan</title>'
             f'<style>{css}</style></head><body>',
             '<div class="page"><h1>Buku Bacaan Penilaian Ringkasan</h1>'
             f'<p>Bahasa {H.escape(LANG_ID.get(lang, lang))} &mdash; {len(articles)} artikel</p>'
             '<p>Untuk setiap artikel, bacalah <b>teks sumber</b> terlebih dahulu, lalu semua ringkasannya '
             '(biasanya <b>S1&ndash;S4</b>; pada sebagian artikel lebih sedikit). Isilah peringkat pada <b>Formulir '
             'Penilaian</b> (berkas Excel): 1 = terbaik, '
             + ('angka terbesar = terburuk, satu peringkat keseluruhan per artikel yang mempertimbangkan '
                'keinformatifan dan koherensi sekaligus. Setiap angka dipakai tepat satu kali per artikel. '
                if len(CRITERIA) == 1 else
                '4 = terburuk, untuk setiap kriteria (keinformatifan, koherensi, keringkasan). Setiap peringkat '
                '1&ndash;4 dipakai tepat satu kali per kriteria per artikel. ') +
             'Petunjuk lengkap ada di dokumen '
             '<i>Petunjuk Penilaian</i>.</p>'
             '<p class="note">Urutan S1&ndash;S4 diacak untuk setiap artikel; label yang sama di artikel lain '
             'tidak berarti sistem yang sama.</p></div>']
    for a in articles:
        aid = a['article_id']
        parts.append(f'<div class="page"><h2>Artikel {H.escape(aid)}</h2><h3>Teks sumber</h3>'
                     f'<div class="src">{H.escape(" ".join(a["segments"]["A"]))}</div><h3>Ringkasan</h3>')
        for lab in sorted(key[aid], key=lambda x: int(x[1:])):
            text = summary_of(summaries[aid], key[aid][lab]) or '(ringkasan kosong)'
            parts.append(f'<div class="sum"><span class="lab">{lab}</span>{H.escape(text)}</div>')
        parts.append('</div>')
    parts.append('</body></html>')
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(''.join(parts))
    if shutil.which('node'):
        pdf = os.path.splitext(out_html)[0] + '.pdf'
        js = ("const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();"
              "const p=await b.newPage();await p.goto('file://'+process.argv[1]);"
              "await p.pdf({path:process.argv[2],format:'A4',printBackground:true,"
              "displayHeaderFooter:true,headerTemplate:'<span></span>',"
              "footerTemplate:'<div style=\"font-size:8pt;width:100%;text-align:center\">"
              "<span class=\"pageNumber\"></span></div>',margin:{top:'18mm',bottom:'18mm',left:'16mm',right:'16mm'}});"
              "await b.close();})().catch(e=>{console.error(e.message);process.exit(1)});")
        r = subprocess.run(['node', '-e', js, os.path.abspath(out_html), os.path.abspath(pdf)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print('PDF not made (open the HTML in a browser and print to PDF):', r.stderr.strip()[:200])


def form(articles, summaries, key, lang: str, out_xlsx: str) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = 'Penilaian'
    ws['A1'] = 'ID Penilai:'
    ws['A1'].font = Font(bold=True)
    ws['B1'].fill = PatternFill('solid', fgColor='FFF2CC')
    ws['C1'] = 'Isi dengan kode yang diberikan peneliti (bukan nama).'
    ws['A2'] = ('Isi peringkat 1 (terbaik) sampai jumlah ringkasan artikel itu (angka terbesar = terburuk). '
                'Setiap angka dipakai tepat satu kali '
                + ('untuk setiap artikel (peringkat keseluruhan: keinformatifan dan koherensi). '
                   if len(CRITERIA) == 1 else 'per kriteria untuk setiap artikel. ')
                + 'Sel berwarna merah = angka dipakai lebih dari sekali.')
    ws.merge_cells('A2:G2')
    ws['A2'].alignment = Alignment(wrap_text=True)
    ws.row_dimensions[2].height = 30
    head = ['No.', 'Artikel', 'Ringkasan', 'Isi ringkasan'] + [c[1] for c in CRITERIA]
    for j, h in enumerate(head, 1):
        c = ws.cell(row=4, column=j, value=h)
        c.font = Font(bold=True, color='FFFFFF')
        c.fill = PatternFill('solid', fgColor='4F6D7A')
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    last = 4 + len(CRITERIA)
    widths = [5, 10, 10, 90] + [15] * len(CRITERIA)
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + j)].width = w
    dvs = {}
    for n_ in (2, 3, 4):
        nums = ','.join(str(i) for i in range(1, n_ + 1))
        dvs[n_] = DataValidation(type='list', formula1=f'"{nums}"', allow_blank=True, showErrorMessage=True,
                                 errorTitle='Nilai tidak valid', error=f'Isi dengan angka 1 sampai {n_}.')
        ws.add_data_validation(dvs[n_])
    r = 5
    band = PatternFill('solid', fgColor='F3F6F8')
    for n, a in enumerate(articles, 1):
        aid = a['article_id']
        first = r
        labs = sorted(key[aid], key=lambda x: int(x[1:]))
        dv_a = dvs[len(labs)]
        for lab in labs:
            ws.cell(row=r, column=1, value=n)
            ws.cell(row=r, column=2, value=aid)
            ws.cell(row=r, column=3, value=lab).alignment = Alignment(horizontal='center')
            t = ws.cell(row=r, column=4, value=summary_of(summaries[aid], key[aid][lab]))
            t.alignment = Alignment(wrap_text=True, vertical='top')
            for j in range(5, last + 1):
                c = ws.cell(row=r, column=j)
                c.alignment = Alignment(horizontal='center', vertical='center')
                dv_a.add(c)
            if n % 2 == 0:
                for j in range(1, last + 1):
                    ws.cell(row=r, column=j).fill = band
            r += 1
        for j in range(5, last + 1):  # duplicate warning within this article's four rows
            col = chr(64 + j)
            rng = f'{col}{first}:{col}{r - 1}'
            ws.conditional_formatting.add(rng, FormulaRule(
                formula=[f'AND({col}{first}<>"",COUNTIF(${col}${first}:${col}${r - 1},{col}{first})>1)'],
                fill=PatternFill('solid', fgColor='F4B6B6')))
    ws.freeze_panes = 'E5'
    # progress sheet
    ps = wb.create_sheet('Kemajuan')
    ps['A1'] = 'Sel peringkat terisi'
    ps['B1'] = f'=COUNTA(Penilaian!E5:{chr(64 + last)}{r - 1})'
    ps['A2'] = 'Total sel peringkat'
    ps['B2'] = (r - 5) * len(CRITERIA)
    ps['A3'] = 'Persentase selesai'
    ps['B3'] = '=B1/B2'
    ps['B3'].number_format = '0%'
    ps.column_dimensions['A'].width = 26
    wb.save(out_xlsx)


def build(args) -> None:
    global CRITERIA
    CRITERIA = CRITERIA_SETS[args.criteria]
    articles, summaries, key = load(args.dir)
    booklet(articles, summaries, key, args.lang, os.path.join(args.dir, 'buku_bacaan.html'))
    form(articles, summaries, key, args.lang, os.path.join(args.dir, 'formulir_penilaian.xlsx'))
    print(f'Wrote {args.dir}/buku_bacaan.html (+ .pdf via Chromium) and formulir_penilaian.xlsx '
          f'for {len(articles)} articles')


def collect(args) -> None:
    from openpyxl import load_workbook

    rows, files = [], sorted(glob.glob(args.forms))
    for path in files:
        ws = load_workbook(path, data_only=True)['Penilaian']
        annot = str(ws['B1'].value or os.path.splitext(os.path.basename(path))[0]).strip()
        names = {lab: crit for cs in CRITERIA_SETS.values() for crit, lab in cs}
        cols = [(j, names[ws.cell(row=4, column=j).value]) for j in range(5, ws.max_column + 1)
                if ws.cell(row=4, column=j).value in names]
        for r in range(5, ws.max_row + 1):
            aid, lab = ws.cell(row=r, column=2).value, ws.cell(row=r, column=3).value
            if not aid:
                continue
            for j, crit in cols:
                v = ws.cell(row=r, column=j).value
                if v not in (None, ''):
                    rows.append({'annotator': annot, 'article_id': aid, 'criterion': crit, 'label': lab,
                                 'rank': int(v)})
    # completeness / validity report
    by = defaultdict(list)
    for x in rows:
        by[(x['annotator'], x['article_id'], x['criterion'])].append(x['rank'])
    bad = [k for k, v in by.items() if sorted(v) != list(range(1, len(v) + 1))]
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['annotator', 'article_id', 'criterion', 'label', 'rank'])
        w.writeheader()
        w.writerows(rows)
    print(f'{len(files)} forms, {len(rows)} ranks -> {args.out}')
    if bad:
        print(f'WARNING: {len(bad)} article/criterion groups are incomplete or reuse a rank, e.g. {bad[:3]}')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--dir', required=True, help='folder with articles.json, summaries.json, key.csv')
    b.add_argument('--lang', required=True)
    b.add_argument('--criteria', choices=sorted(CRITERIA_SETS), default='three',
                   help="'three': separate ranks for informativeness, coherence, conciseness; "
                        "'overall': one rank per article weighing informativeness and coherence")
    c = sub.add_parser('collect')
    c.add_argument('--forms', required=True, help='glob of filled .xlsx forms')
    c.add_argument('--out', required=True)
    args = p.parse_args()
    {'build': build, 'collect': collect}[args.cmd](args)


if __name__ == '__main__':
    main()
