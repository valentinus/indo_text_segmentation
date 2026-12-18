#!/usr/bin/env python3
"""Extractive summaries of Sets A-D for the summary-ranking study.

Every summary is made of whole sentences copied from the source, so it is always in the
article's own language and contains no invented content. All four sets of an article get the
same word budget (as in summarize_packet.py: --budget-ratio x article words, clipped to
--budget-min/--budget-max), so the sets differ only in how the input was divided:

  Set A (one segment)   sentences ranked by TF-IDF centrality to the whole article;
  Sets B-D (segments)   sentences ranked by centrality to their own segment, then taken
                        round-robin over the segments (largest segment first), so each
                        segment contributes in turn until the budget is filled.

Sentences are added while the summary stays within --slack x budget words; the first sentence
is always added, so a summary is never empty. Selected sentences are output in source order.

  python scripts/extractive_summaries.py --articles study_jv/test_set/articles.json \
      --out study_jv/test_set/summaries_extractive.json
"""
import argparse
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SENT = re.compile(r'(?<=[.!?])\s+(?=\S)')


ABBREV = re.compile(r"(?:^|\s)(?:[A-Za-z]{1,3}|Prof|Drs|Dra|Ir|Hj|Jl|No|Vol|hlm|dkk|etc|vs|St|Mt|Kab|Kec|Kel|Prov)\.$")


def sentences(text: str):
    """Split on sentence-final punctuation, but not after abbreviations or initials (Dr., H., Jl.)."""
    out = []
    for piece in SENT.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if out and ABBREV.search(out[-1]):
            out[-1] += ' ' + piece
        else:
            out.append(piece)
    return out


def usable(s: str) -> bool:
    """A sentence worth extracting: at least 5 words, mostly alphabetic (not a list of names or numbers)."""
    toks = s.split()
    return len(toks) >= 5 and sum(any(c.isalpha() for c in t) for t in toks) / len(toks) >= 0.7


def centrality(sents, fit_on):
    """Cosine of each sentence's TF-IDF vector to the mean vector of its unit."""
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w[\w'’-]*\b")
    try:
        vec.fit(fit_on)
        X = vec.transform(sents).toarray()
    except ValueError:  # empty vocabulary
        return np.zeros(len(sents))
    c = X.mean(axis=0)
    norm = np.linalg.norm(X, axis=1) * (np.linalg.norm(c) or 1.0)
    return (X @ c) / np.where(norm == 0, 1.0, norm)


def summarize(segments, budget, slack, article_sents):
    units = [sentences(seg) for seg in segments]
    flat = [(u, i) for u, ss in enumerate(units) for i in range(len(ss))]
    words = {(u, i): len(units[u][i].split()) for u, i in flat}
    queues = []
    for u, ss in enumerate(units):
        if not ss:
            continue
        sc = centrality(ss, article_sents)
        order = [int(i) for i in np.argsort(-sc, kind='stable')]
        # usable sentences first, by centrality; the rest only as a last resort
        queues.append((u, [i for i in order if usable(ss[i])] + [i for i in order if not usable(ss[i])]))
    queues.sort(key=lambda q: -len(units[q[0]]))  # largest segment first
    chosen, total, limit = [], 0, slack * budget
    progress = True
    while progress:
        progress = False
        for u, q in queues:
            while q:
                i = q.pop(0)
                w = words[(u, i)]
                if not chosen or total + w <= limit:
                    chosen.append((u, i)); total += w; progress = True
                    break
            if total >= budget:
                progress = False
                break
    chosen.sort()
    return ' '.join(units[u][i] for u, i in chosen)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--articles', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--budget-ratio', type=float, default=0.08)
    p.add_argument('--budget-min', type=int, default=40)
    p.add_argument('--budget-max', type=int, default=120)
    p.add_argument('--slack', type=float, default=1.1, help='allowed overshoot of the word budget')
    a = p.parse_args()
    arts = json.load(open(a.articles, encoding='utf-8'))
    out, budgets = {}, {}
    for art in arts:
        full = ' '.join(art['segments']['A'])
        n = len(full.split())
        b = int(min(a.budget_max, max(a.budget_min, round(a.budget_ratio * n))))
        budgets[art['article_id']] = b
        article_sents = sentences(full)
        out[art['article_id']] = {s: summarize(art['segments'][s], b, a.slack, article_sents) for s in 'ABCD'}
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    lens = {s: float(np.median([len(v[s].split()) for v in out.values()])) for s in 'ABCD'}
    same = sum(1 for v in out.values() if v['C'] == v['D'])
    json.dump({'backend': 'extractive-tfidf-centrality', 'budget_ratio': a.budget_ratio, 'budget_min': a.budget_min,
               'budget_max': a.budget_max, 'slack': a.slack, 'budgets': budgets, 'median_words': lens,
               'identical_C_D': same}, open(a.out.rsplit('.', 1)[0] + '.meta.json', 'w'), indent=1)
    print(f'{a.out}: {len(out)} articles; median words {lens}; C==D in {same}')


if __name__ == '__main__':
    main()
