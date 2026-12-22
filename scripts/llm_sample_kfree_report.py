#!/usr/bin/env python3
"""Summarise results_opus/kfree_scores.json (from llm_sample_kfree.py): mean Pk / WD per method with and
without k, predicted vs gold segment counts, and paired bootstrap CIs against a reference method.
Means are taken over the documents every listed method covers in that language and setting."""
from __future__ import annotations

import argparse
import gzip
import json

import numpy as np


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scores', default='results_opus/kfree_scores.json')
    p.add_argument('--ref', default='opus')
    p.add_argument('--json-out', default='results_opus/kfree_report.json')
    a = p.parse_args()
    S = json.load(open(a.scores))
    rep = {}
    for lang, settings in S.items():
        gold = {json.loads(l)['doc_key']: json.loads(l)['k'] - 1
                for l in gzip.open(f'dataset/llm_sample/{lang}.jsonl.gz', 'rt', encoding='utf-8')}
        for setting, methods in settings.items():
            common = sorted(set.intersection(*(set(v) for v in methods.values())))
            print(f'\n== {lang} / {"k given" if setting == "k" else "k-free"}: {len(common)} docs')
            ref = methods.get(a.ref)
            for m, v in methods.items():
                pk = np.array([v[k][0] for k in common]); wd = np.array([v[k][1] for k in common])
                nb = np.array([v[k][2] for k in common]); gb = np.array([gold[k] for k in common])
                row = {'n': len(common), 'pk': float(pk.mean()), 'wd': float(wd.mean()),
                       'bounds_pred': float(nb.mean()), 'bounds_gold': float(gb.mean())}
                line = f'  {m:12s} Pk={pk.mean():.3f} WD={wd.mean():.3f} bounds {nb.mean():5.2f}/{gb.mean():5.2f}'
                if ref is not None and m != a.ref:
                    rp = np.array([ref[k][0] for k in common]); rw = np.array([ref[k][1] for k in common])
                    row['dpk'] = boot(rp - pk); row['dwd'] = boot(rw - wd)
                    line += ' | {}-{}: dPk={:+.3f} [{:+.3f},{:+.3f}]'.format(a.ref, m, *row['dpk'])
                rep.setdefault(lang, {}).setdefault(setting, {})[m] = row
                print(line)
    json.dump(rep, open(a.json_out, 'w'), indent=1)


if __name__ == '__main__':
    main()
