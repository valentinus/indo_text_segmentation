#!/usr/bin/env python3
"""Select the articles of a summarization study (Sets A-D) for one language.

Takes the per-document results of the Set C segmenter (a main.py pickle) and the cleaned
JSONL dataset, and picks N articles stratified by the Set C error max(Pk, WD) (default
strata <=0.1, <=0.2, <=0.3, N/3 each). An article is eligible if it has --min-sent to
--max-sent sentences, is written in Latin script, is not list-like (mean sentence length
>= 9 words), is not about religion, and reads as the target language rather than Indonesian
(function-word score of the language >= --min-score and above the Indonesian score).
A stratum with too few eligible articles is filled from the next stratum, and the
shortfall is reported. Labels S1-S4 are shuffled per article.

Writes articles.json (same format as human_eval.py prepare), key.csv and backups.json.

python scripts/select_eval_articles.py --results v2/su/bayesseg/stripped.pkl \
    --dataset dataset/su.clean.jsonl.gz --lang su --out study_su
"""
import argparse, collections, csv, gzip, json, os, pickle, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human_eval import split, fixed_bounds, SETS  # noqa: E402

FUNCTION_WORDS = {
    'jv': 'lan ing iku kang saka karo dadi ora uga yaiku utawa marang kanggo ana nanging sing wis bisa dening déning '
          'menawa yèn yen mau iki kuwi wae mung luwih banget nalika nganti nduwé nduwe duwé duwe dene déné punika '
          'ingkang saha dipun wonten kaliyan inggih saking boten mboten kados kanthi menika sampun badhé saged ugi '
          'amargi sarta kagem dados mekaten tiyang dhateng kangge ngantos',
    'su': 'nu jeung ka ti téh teh anu ieu éta eta kana tina keur ku aya henteu teu ogé oge salaku nyaéta nyaeta '
          'dina urang sareng kitu mangrupa mangrupakeun loba kungsi bari geus tapi atawa ngaliwatan sarta kalawan '
          'nalika saperti ngeunaan dumasar pikeun leuwih ngan masih tempat taun',
    'min': 'jo nan indak alah dek iko ado adolah untuak sabagai pado sarato inyo baliau alun kok ciek duo tigo '
           'sampai banyak mambuek dibuek nagari urang taun daerah dalam tu ko ditampekan baliak lai kini acok',
    'ban': 'ring lan sane puniki punika wantah ten nenten sareng olih saking utawi ngangge sakadi mangda irika '
           'iriki sampun wenten ane ento tusing nganggon uli teken taler kantun malih akeh dados ngamargiang '
           'kawastanin madue maduwe genah warsa kabupatén kecamatan desa',
    'mad': 'bân sè è dâri ka tor bâdâ ta\' kalabân ollè ghâbây korang ghi\' bisa sareng otabâ rèng ngennèng '
           'bânnya\' ḍâlem dâlem èbâdâ èkoca\' èsebbhut kabbhi ban daerah taon kalabhân dhâlem jhâ\' sè èkaghâbây '
           'bhâsa ka\'dinto ka\'ḍinto pon bânnyak',
}
INDONESIAN = set('yang dan dengan adalah untuk tidak akan oleh pada sebagai juga telah merupakan karena tersebut '
                 'ini itu dapat bahwa atau sudah'.split())
RELIG = re.compile(r'(islam|kristen|katolik|alkitab|injil|nabi|rasul|allah|gusti|yesus|natal|salat|shalat|masjid|'
                   r'gréja|greja|gereja|kadis|hadits|quran|qur|paulus|santo|buddha|hindhu|hindu|agama|pura\b)', re.I)
TOK = re.compile(r"[a-zà-ÿḍḍṭ']+")


def scores(text, lang):
    toks = TOK.findall(text.lower())
    if not toks:
        return 0.0, 0.0
    fw = set(FUNCTION_WORDS[lang].split())
    return sum(t in fw for t in toks) / len(toks), sum(t in INDONESIAN for t in toks) / len(toks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--lang', required=True, choices=sorted(FUNCTION_WORDS))
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=30)
    p.add_argument('--bins', default='0.1,0.2,0.3')
    p.add_argument('--min-sent', type=int, default=30)
    p.add_argument('--max-sent', type=int, default=100)
    p.add_argument('--min-score', type=float, default=0.10)
    p.add_argument('--fixed', type=int, default=8)
    p.add_argument('--exclude', default='', help='comma-separated titles to exclude (e.g. rejected in review)')
    p.add_argument('--seed', type=int, default=2027)
    a = p.parse_args()

    rs = pickle.load(open(a.results, 'rb'))
    docs = [json.loads(l) for l in gzip.open(a.dataset, 'rt', encoding='utf-8')]
    assert len(docs) == len(rs), (len(docs), len(rs))
    excl = {t.strip() for t in a.exclude.split(',') if t.strip()}

    def eligible(i):
        r = rs[i]; t = ' '.join(r.sentences); n = len(r.sentences)
        if not a.min_sent <= n <= a.max_sent or docs[i]['title'] in excl:
            return False
        if any(ord(c) > 0x24F and not c.isspace() and c not in '–—‘’“”…•·°×€£ḍḌṭṬ' for c in t):
            return False
        if RELIG.search(docs[i]['title']) or len(RELIG.findall(t)) > 3:
            return False
        if sum(len(s.split()) for s in r.sentences) / n < 9:
            return False
        own, ind = scores(t, a.lang)
        return own >= a.min_score and own > ind

    bins = [float(x) for x in a.bins.split(',')]
    labels = [f'<={b:g}' for b in bins]
    per = a.n // len(bins)
    pools = []
    lo = -1.0
    for b in bins:
        pool = [i for i, r in enumerate(rs) if lo < max(r.pk_scores, r.windiff_scores) <= b and eligible(i)]
        random.Random(a.seed + int(b * 100)).shuffle(pool)
        pools.append(pool); lo = b
    chosen, carry = [], 0
    report = {}
    for k, (lab, pool) in enumerate(zip(labels, pools)):
        want = per + carry + (a.n - per * len(bins) if k == len(bins) - 1 else 0)
        take = pool[:want]
        carry = want - len(take)
        chosen += [(lab, i) for i in take]
        report[lab] = {'eligible': len(pool), 'taken': len(take)}
    if carry:
        report['shortfall'] = carry
    rng = random.Random(a.seed)
    arts, keyrows = [], []
    for n, (lab, i) in enumerate(chosen, 1):
        r = rs[i]; aid = f'{a.lang}-{n:03d}'
        arts.append({'article_id': aid, 'stratum': lab, 'result_index': i, 'pk_C': r.pk_scores, 'wd_C': r.windiff_scores,
                     'segments': {'A': [' '.join(r.sentences)], 'B': split(r.sentences, fixed_bounds(len(r.sentences), a.fixed)),
                                  'C': split(r.sentences, r.pred_boundaries), 'D': split(r.sentences, r.true_boundaries)},
                     'title': docs[i]['title'], 'url': docs[i].get('url'), 'n_sentences': len(r.sentences)})
        L = SETS[:]; rng.shuffle(L)
        keyrows += [{'article_id': aid, 'label': f'S{k+1}', 'set': L[k], 'stratum': lab} for k in range(4)]
    used = {i for _, i in chosen}
    backups = [{'stratum': lab, 'result_index': i, 'title': docs[i]['title']}
               for lab, pool in zip(labels, pools) for i in pool if i not in used][:3 * len(bins) * 3]
    os.makedirs(a.out, exist_ok=True)
    json.dump(arts, open(os.path.join(a.out, 'articles.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, 'key.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['article_id', 'label', 'set', 'stratum']); w.writeheader(); w.writerows(keyrows)
    json.dump({'backups': backups, 'selection': report}, open(os.path.join(a.out, 'backups.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(a.lang, report, '| articles', len(arts), '| segments',
          sum(len(v) for x in arts for v in x['segments'].values()))
    for x in arts:
        print(f"  {x['article_id']} {x['stratum']:>6} n={x['n_sentences']:3d}  {x['title']}")


if __name__ == '__main__':
    main()
