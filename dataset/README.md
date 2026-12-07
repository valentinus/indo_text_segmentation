# Wikipedia text segmentation datasets for Indonesian and five regional languages

Gold topic boundaries come from Wikipedia section headings. Exported on 7 December 2026.

## Files

One gzipped JSON Lines file per language and setting:

| File | Setting |
| --- | --- |
| `<lang>.clean.jsonl.gz` | **Benchmark setting.** The section heading that WikiExtractor repeats as the first sentence of every section is removed. |
| `<lang>.with_echo.jsonl.gz` | Setting of the earlier conference paper. Each segment starts with its heading as a sentence, which leaks the boundary. Use only for comparison with earlier results. |

Languages: `id` Indonesian, `jv` Javanese, `su` Sundanese, `mad` Madurese, `ban` Balinese,
`min` Minangkabau. `stats.json` has the counts below in machine-readable form.

The Indonesian files are split into four parts each (`id.clean.part1of4.jsonl.gz` ...
`part4of4`) to stay under GitHub's file-size limit. The parts keep the original document
order; read them in turn, or rebuild one file with
`cat id.clean.part*of4.jsonl.gz > id.clean.jsonl.gz` (gzip streams can be concatenated).

## Record format

```json
{"id": "45060", "url": "https://id.wikipedia.org/wiki?curid=45060", "title": "...",
 "lang": "id", "sentences": ["...", "..."], "boundaries": [7, 16, 23],
 "n_sentences": 31, "n_segments": 4}
```

`boundaries` lists the indices of the sentences that start a new segment. Segment *i* is
`sentences[b_i : b_{i+1}]`, with `b_0 = 0` and the last segment ending at `len(sentences)`.

```python
import gzip, json
for line in gzip.open('jv.clean.jsonl.gz', 'rt', encoding='utf-8'):
    doc = json.loads(line)
    cuts = [0] + doc['boundaries'] + [doc['n_sentences']]
    segments = [doc['sentences'][a:b] for a, b in zip(cuts, cuts[1:])]
```

## Statistics (clean setting)

| Language | Documents | Sentences | Segments | Sentences/doc | Segments/doc |
| --- | --- | --- | --- | --- | --- |
| Indonesian | 49,177 | 3,130,816 | 341,352 | 63.7 | 6.9 |
| Javanese | 1,865 | 85,479 | 10,889 | 45.8 | 5.8 |
| Sundanese | 1,701 | 100,996 | 11,809 | 59.4 | 6.9 |
| Madurese | 340 | 14,834 | 1,911 | 43.6 | 5.6 |
| Balinese | 221 | 8,794 | 1,418 | 39.8 | 6.4 |
| Minangkabau | 1,196 | 66,414 | 7,334 | 55.5 | 6.1 |

With the heading echo kept there are more documents (60,798 / 2,361 / 2,065 / 444 / 585 /
1,401), because sections reduced to one sentence are dropped once the echo is removed.

## How documents were selected

From the WikiExtractor (HTML mode) output of each Wikipedia dump:

1. boilerplate sections (references, see also, external links, notes, gallery) are dropped,
   using a heading list per language;
2. sentences are split with a rule-based sentencizer;
3. sections with one sentence or fewer are dropped;
4. documents need at least three headings, three boundaries and 11 sentences.

Escaped link markup is removed, and for regional languages leftover HTML entities are
decoded. The Indonesian text is unchanged from the conference corpus. The lead section
(before the first heading) is not included.

Code: `scripts/export_jsonl.py` rebuilds these files from `data/wiki/<lang>/usable`.

## License

Wikipedia text is available under the Creative Commons Attribution-ShareAlike 4.0 License
(CC BY-SA 4.0). Redistribution must credit Wikipedia contributors (the `url` field links to
each article) and keep the same license.
