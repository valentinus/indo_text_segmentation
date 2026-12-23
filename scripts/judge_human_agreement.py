#!/usr/bin/env python3
"""Agreement between human and LLM-judge rankings on the conditions both ranked.

Each source is given as rankings.csv:key.csv (columns annotator,article_id,criterion,label,rank and
article_id,label,set). Humans rank A, B, D, E; the judges rank A-E. Rankings are restricted to the
shared conditions and re-ranked 1..m before comparison, so a judge's extra condition does not count.

Reports, per criterion and overall:
  * mean Kendall tau-b between the human and each judge over article x criterion items, with a
    bootstrap 95% CI over articles; the judge-judge mean tau gives the reference level;
  * top-1 agreement (both put the same condition first);
  * Spearman correlation of the per-condition mean ranks (does the panel order the conditions the same way);
  * Kendall's W over all raters (humans + judges).

Usage:
  python scripts/judge_human_agreement.py --sources human=rankings.csv:key_human.csv \
      opus=judge_opus.csv:key_judges.csv sonnet=judge_sonnet.csv:key_judges.csv haiku=judge_haiku.csv:key_judges.csv \
      --human human --sets ABDE
"""
from __future__ import annotations

import argparse
import csv
import json
import itertools
from collections import defaultdict

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

from human_eval import expand_merged, merge_identical


def load(spec):
    rk, key = spec.split(':')
    lab = {(r['article_id'], r['label']): r['set'] for r in csv.DictReader(open(key, encoding='utf-8'))}
    out = defaultdict(dict)  # (article, criterion) -> {set: rank}
    for r in csv.DictReader(open(rk, encoding='utf-8')):
        out[(r['article_id'], r['criterion'])][lab[(r['article_id'], r['label'])]] = int(r['rank'])
    return {k: expand_merged(v) for k, v in out.items()}


def rerank(d, sets):
    """Ranks 1..len(sets) among the shared conditions; ties get midranks."""
    return dict(zip(sets, rankdata([d[s] for s in sets])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sources', nargs='+', required=True, help='name=rankings.csv:key.csv')
    p.add_argument('--human', default='human', help='name of the human source')
    p.add_argument('--sets', default='ABDE', help='conditions ranked by all sources')
    p.add_argument('--boot', type=int, default=5000)
    p.add_argument('--merge-identical', default=None,
                   help='summaries.json ({article: {set: text}}): conditions with identical summaries get the mean of '
                        'their ranks in every source, as in a study that shows such summaries once')
    a = p.parse_args()
    sets = list(a.sets)
    src = {s.split('=', 1)[0]: load(s.split('=', 1)[1]) for s in a.sources}
    if a.merge_identical:
        summ = json.load(open(a.merge_identical, encoding='utf-8'))
        src = {n: {k: merge_identical(v, summ[k[0]]) for k, v in d.items()} for n, d in src.items()}
    items = sorted(set.intersection(*(
        {k for k, v in d.items() if all(x in v for x in sets)} for d in src.values())))
    R = {n: {k: rerank(d[k], sets) for k in items} for n, d in src.items()}
    crits = sorted({c for _, c in items})
    arts = sorted({a_ for a_, _ in items})
    print(f'{len(items)} article x criterion items, {len(arts)} articles, conditions {"".join(sets)}')
    rng = np.random.default_rng(0)

    def tau(x, y, keys):
        return np.array([kendalltau([R[x][k][s] for s in sets], [R[y][k][s] for s in sets])[0] for k in keys])

    for crit in crits + ['all']:
        keys = [k for k in items if crit == 'all' or k[1] == crit]
        print(f'\n== {crit} ({len(keys)} items)')
        others = [n for n in R if n != a.human]
        for o in others:
            t = tau(a.human, o, keys)
            by_art = defaultdict(list)
            for k, v in zip(keys, t):
                by_art[k[0]].append(v)
            A = list(by_art)
            bs = [np.mean(np.concatenate([by_art[A[i]] for i in rng.integers(0, len(A), len(A))])) for _ in range(a.boot)]
            best = lambda r: {s for s in sets if r[s] == min(r.values())}
            top = np.mean([bool(best(R[a.human][k]) & best(R[o][k])) for k in keys])
            print(f'  human-{o:8s} tau={t.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]  top-1 agree={top:.2f}')
        jj = [tau(x, y, keys).mean() for x, y in itertools.combinations(others, 2)]
        if jj:
            print(f'  judge-judge mean tau={np.mean(jj):+.3f} (range {min(jj):+.3f} to {max(jj):+.3f})')
        means = {n: [np.mean([R[n][k][s] for k in keys]) for s in sets] for n in R}
        for o in others:
            print(f'  mean-rank order human vs {o}: spearman={spearmanr(means[a.human], means[o])[0]:+.2f}  '
                  f'human {dict(zip(sets, np.round(means[a.human], 2)))}  {o} {dict(zip(sets, np.round(means[o], 2)))}')
        # Kendall's W over raters, averaged over items
        m, n_r = len(sets), len(R)
        W = []
        for k in keys:
            S = np.array([[R[r][k][s] for s in sets] for r in R]).sum(0)
            W.append(12 * ((S - S.mean()) ** 2).sum() / (n_r ** 2 * (m ** 3 - m)))
        print(f"  Kendall's W (all {n_r} raters, mean over items) = {np.mean(W):.2f}")


if __name__ == '__main__':
    main()
