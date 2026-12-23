#!/usr/bin/env python3
"""Summarize the segments of a human-evaluation set (Sets A-D).

Reads the articles.json written by `scripts/human_eval.py prepare` (fixed articles and
segments), summarizes every segment of every set, and writes summaries.json:

    {"jv-001": {"A": "...", "B": "...", "C": "...", "D": "..."}, ...}

For B-D the per-segment summaries are joined in order with a space. Run this on a
machine with a GPU, then give summaries.json to scripts/build_study.py.

Backends
--------
  hf-seq2seq  a summarization model, e.g. csebuetnlp/mT5_multilingual_XLSum
              (no Javanese in XL-Sum: output may drift to Indonesian)
  hf-chat     a local instruction-tuned LLM prompted to summarize in the article's
              language, e.g. GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct (add --4bit)
  claude      Claude through the Anthropic API (needs ANTHROPIC_API_KEY)
  lead        first sentence of each segment; no model, for testing the pipeline only

Length budget: with --budget-words N every set gets about N words in total (Set A one summary of
about N words; Sets B-D about N / number-of-segments words per segment), so that the sets are
compared at equal length. With --budget-ratio R the budget is R x the article's length in
words (clipped to --budget-min/--budget-max), still the same for all four sets of an article.

Examples
--------
python scripts/summarize_packet.py --articles jv/articles.json --lang jv --backend hf-seq2seq \
    --model csebuetnlp/mT5_multilingual_XLSum --out jv/summaries.json
python scripts/summarize_packet.py --articles jv/articles.json --lang jv --backend hf-chat \
    --model GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct --4bit --out jv/summaries.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from tqdm import tqdm

LANG_NAMES = {'jv': ('Javanese', 'basa Jawa'), 'su': ('Sundanese', 'basa Sunda'),
              'mad': ('Madurese', 'bhâsa Madhurâ'), 'ban': ('Balinese', 'basa Bali'),
              'min': ('Minangkabau', 'baso Minang'), 'id': ('Indonesian', 'bahasa Indonesia')}


def prompt(text: str, lang: str, words: int = None) -> str:
    en, native = LANG_NAMES.get(lang, (lang, lang))
    size = f"in about {words} words" if words else "in one or two sentences"
    return (f"Summarize the following {en} text in {en} ({native}), {size}. "
            f"Keep the main facts. Reply with the summary only, in {en}.\n\n{text}")



def _no_compile(torch, mdl):
    """Generate without torch.compile. Recent transformers compile the generation step for models with a
    static/hybrid cache (Gemma 2, e.g. Sahabat-AI); on Windows with the Microsoft Store Python this fails with
    OSError [Errno 22] on python.exe, and it brings nothing for one-at-a-time generation."""
    try:
        torch._dynamo.config.disable = True
    except Exception:
        pass
    try:
        mdl.generation_config.disable_compile = True
    except Exception:
        pass


class Summarizer:
    def __init__(self, backend: str, model: str, lang: str, four_bit: bool = False, max_new_tokens: int = 96,
                 tokens_per_word: float = 2.1):
        self.backend, self.model, self.lang = backend, model, lang
        self.four_bit, self.max_new_tokens = four_bit, max_new_tokens
        self.tokens_per_word = tokens_per_word
        self._pipe = self._tok = self._mdl = self._client = None

    def __call__(self, text: str, words: int = None) -> str:
        """Summarize `text`; with `words`, aim for about that many words (length budget)."""
        text = text.strip()
        if not text:
            return ''
        max_new = round(words * self.tokens_per_word) + 4 if words else self.max_new_tokens
        min_new = max(2, round(0.7 * words * self.tokens_per_word)) if words else None
        if self.backend == 'lead':
            if words:
                return ' '.join(text.split()[:words])
            return re.split(r'(?<=[.!?])\s+', text)[0]
        if self.backend == 'hf-seq2seq':
            # Direct generate() call: transformers 5 removed the 'summarization' pipeline.
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            if self._mdl is None:
                self._tok = AutoTokenizer.from_pretrained(self.model)
                self._mdl = AutoModelForSeq2SeqLM.from_pretrained(self.model).eval()
                if torch.cuda.is_available():
                    self._mdl = self._mdl.to('cuda')
            enc = self._tok(text, truncation=True, max_length=512, return_tensors='pt').to(self._mdl.device)
            with torch.no_grad():
                out = self._mdl.generate(**enc, max_new_tokens=max_new, min_new_tokens=min_new, max_length=None,
                                         num_beams=4, no_repeat_ngram_size=3, early_stopping=True)
            return self._tok.decode(out[0], skip_special_tokens=True).strip()
        if self.backend == 'hf-chat':
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if self._mdl is None:
                self._tok = AutoTokenizer.from_pretrained(self.model)
                kw = dict(device_map='auto')
                if self.four_bit:
                    from transformers import BitsAndBytesConfig
                    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                                   bnb_4bit_compute_dtype=torch.bfloat16)
                else:
                    kw['torch_dtype'] = torch.bfloat16
                self._mdl = AutoModelForCausalLM.from_pretrained(self.model, **kw).eval()
                _no_compile(torch, self._mdl)
            msgs = [{'role': 'user', 'content': prompt(text, self.lang, words)}]
            try:
                ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt',
                                                    enable_thinking=False)
            except Exception:
                ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt')
            ids = (ids['input_ids'] if hasattr(ids, 'keys') else ids).to(self._mdl.device)
            with torch.no_grad():
                out = self._mdl.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                         max_new_tokens=max(max_new, 2 * max_new) if words else max_new,
                                         pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id)
            ans = self._tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            return re.sub(r'<think>.*?</think>', '', ans, flags=re.S).strip()
        if self.backend == 'claude':
            import anthropic
            if self._client is None:
                self._client = anthropic.Anthropic(max_retries=6)
            resp = self._client.messages.create(
                model=self.model, max_tokens=16000, output_config={'effort': 'low'},
                messages=[{'role': 'user', 'content': prompt(text, self.lang, words)}])
            if resp.stop_reason == 'refusal':
                return '[no summary]'
            return next((b.text for b in resp.content if b.type == 'text'), '').strip()
        raise ValueError(self.backend)


def clean_summary(t: str) -> str:
    """Rule-based clean-up applied identically to every set (--clean): drops empty or
    unbalanced brackets, runs of punctuation, isolated single letters, spaced-letter runs
    ("d e l") and an unfinished fragment after the last sentence end. Content is not changed."""
    t = re.sub(r'\(([^()]*)\)', lambda m: '(' + m.group(1) + ')' if re.search(r'\w{2}', m.group(1)) else ' ', t)
    t = re.sub(r'\([^()\w]*$', '', t)
    t = re.sub(r'\(\s*(?=[^)]*$)([^\w(]*)', '', t)
    t = re.sub(r'(?:[(\[]\s*[,.;\'"]*\s*)+(?=[\s,.]|$)', '', t)
    t = re.sub(r'(?<=[\s,])[A-Za-z](?=\s*[,.]|\s*$)', '', t)
    t = re.sub(r'(?:(?<=\s)|(?<=^))(?:[A-Za-z]\s){2,}[A-Za-z]?(?=[\s.,]|$)', '', t)
    t = re.sub(r'(?<=\.)\s*[a-z]\.', '', t)
    t = re.sub(r'(?<=\s)["\']\s*(?=[,.\s])', '', t)
    t = re.sub(r'\s*([,.;:?!])(\s*[,.;:?!])+', r'\1', t)
    t = re.sub(r'\s+([,.;:?!])', r'\1', t)
    t = re.sub(r'\s{2,}', ' ', t).strip()
    if not re.search(r'[.!?]["\')]?$', t):
        m = list(re.finditer(r'[.!?]["\')]?(?=\s|$)', t))
        if m and m[-1].end() > 0.6 * len(t):
            t = t[:m[-1].end()]
    return t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--articles', required=True, help='articles.json from human_eval.py prepare')
    p.add_argument('--lang', required=True)
    p.add_argument('--backend', required=True, choices=['hf-seq2seq', 'hf-chat', 'claude', 'lead'])
    p.add_argument('--model', default='csebuetnlp/mT5_multilingual_XLSum')
    p.add_argument('--4bit', dest='four_bit', action='store_true', help='hf-chat: load in 4-bit')
    p.add_argument('--max-new-tokens', type=int, default=96)
    p.add_argument('--budget-words', type=int, default=None,
                   help='Length-matched design: every set gets about this many words in total '
                        '(A: one summary of this length; B-D: the budget split evenly over their segments)')
    p.add_argument('--budget-ratio', type=float, default=None,
                   help='Dynamic budget: every set gets RATIO x (words in the source article), the same for '
                        'all four sets of an article (e.g. 0.08); clipped to --budget-min/--budget-max')
    p.add_argument('--budget-min', type=int, default=40)
    p.add_argument('--budget-max', type=int, default=120)
    p.add_argument('--tokens-per-word', type=float, default=2.1,
                   help='Tokens per word of the summarizer, to turn the budget into token limits')
    p.add_argument('--a-tokens-per-word', type=float, default=None,
                        help='Tokens per word for Set A only (one long generation needs a firmer minimum; 3.0 used in the paper)')
    p.add_argument('--clean', action='store_true',
                        help='Apply clean_summary() to every summary of every set; the raw output is kept in <out>.raw.json')
    p.add_argument('--sets', default='ABCD',
                   help="sets to summarize, e.g. 'CE' to add or redo only those (others are kept from --out)")
    p.add_argument('--out', required=True)
    args = p.parse_args()

    articles = json.load(open(args.articles, encoding='utf-8'))
    summarize = Summarizer(args.backend, args.model, args.lang, args.four_bit, args.max_new_tokens,
                           args.tokens_per_word)
    done = json.load(open(args.out, encoding='utf-8')) if os.path.exists(args.out) else {}
    total = sum(len(segs) for a in articles for s, segs in a['segments'].items() if s in args.sets)
    t0, bar = time.time(), tqdm(total=total, desc='segments')
    def budget_for(a):
        if args.budget_ratio:
            n = len(' '.join(a['segments']['A']).split())
            return int(min(args.budget_max, max(args.budget_min, round(args.budget_ratio * n))))
        return args.budget_words

    budgets = {}
    for a in articles:
        budgets[a['article_id']] = budget_for(a)
        if a['article_id'] in done and all(done[a['article_id']].get(s) for s in args.sets):
            bar.update(sum(len(v) for s, v in a['segments'].items() if s in args.sets))
            continue
        out = dict(done.get(a['article_id'], {}))
        for s in args.sets:
            parts = []
            segs = a['segments'][s]
            b = budgets[a['article_id']]
            per = max(4, round(b / len(segs))) if b else None
            tpw = summarize.tokens_per_word
            if s == 'A' and args.a_tokens_per_word:
                summarize.tokens_per_word = args.a_tokens_per_word
            for seg in segs:
                parts.append(summarize(seg, per))
                bar.update(1)
            summarize.tokens_per_word = tpw
            out[s] = ' '.join(x for x in parts if x)
        done[a['article_id']] = out
        with open(args.out, 'w', encoding='utf-8') as f:  # save after every article (resumable)
            json.dump(done, f, ensure_ascii=False, indent=1)
    bar.close()
    if args.clean:
        with open(os.path.splitext(args.out)[0] + '.raw.json', 'w', encoding='utf-8') as f:
            json.dump(done, f, ensure_ascii=False, indent=1)
        done = {a: {s: (clean_summary(v) if s in args.sets else v) for s, v in d.items()} for a, d in done.items()}
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(done, f, ensure_ascii=False, indent=1)
    meta = {'backend': args.backend, 'model': args.model if args.backend != 'lead' else None,
            'budget_words': args.budget_words, 'budget_ratio': args.budget_ratio,
            'budget_min': args.budget_min, 'budget_max': args.budget_max, 'budgets': budgets,
            'a_tokens_per_word': args.a_tokens_per_word, 'clean': args.clean, 'sets': args.sets,
            'lang': args.lang, 'articles': len(done), 'segments': total, 'seconds': round(time.time() - t0)}
    with open(os.path.splitext(args.out)[0] + '.meta.json', 'w') as f:
        json.dump(meta, f, indent=1)
    print(f'Wrote {args.out}: {len(done)} articles, {total} segments summarized ({meta})')


if __name__ == '__main__':
    main()
