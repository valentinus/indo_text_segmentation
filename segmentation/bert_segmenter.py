from __future__ import annotations
from typing import List, Optional

import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

import torch
from transformers import AutoTokenizer, AutoModel
class BertSegmenter:
    def __init__(self, model_name: str = 'LazarusNLP/congen-indobert-base', device: Optional[str] = None,
                 pooling: str = 'mean', prefix: str = ''):
        # pooling: 'mean' (Congen, NusaBERT, LaBSE-style mean, e5), 'cls' (bge-m3) or
        # 'last' (decoder embedders such as Qwen/Qwen3-Embedding-0.6B: last non-pad token);
        # prefix: text prepended to each sentence (e5 expects 'query: ').
        self.pooling, self.prefix = pooling, prefix
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, sentences: List[str], batch_size: int = 32) -> np.ndarray:
        # batches of similar length (less padding; same embeddings), returned in the original order
        order = sorted(range(len(sentences)), key=lambda j: len(sentences[j]))
        reps = []
        for i in range(0, len(sentences), batch_size):
            batch = [self.prefix + sentences[j] for j in order[i:i+batch_size]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=256, return_tensors='pt').to(self.device)
            out = self.model(**enc)
            last_hidden = out.last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            if self.pooling == 'cls':
                pooled = last_hidden[:, 0]
            elif self.pooling == 'last':
                m = enc['attention_mask']
                if bool(m[:, -1].all()):  # left padding: the last position is real for every row
                    pooled = last_hidden[:, -1]
                else:
                    idx = m.sum(dim=1) - 1
                    pooled = last_hidden[torch.arange(last_hidden.size(0), device=last_hidden.device), idx]
            else:
                pooled = summed / counts
            pooled = pooled.float()
            reps.append(pooled.cpu().numpy())
        X = np.vstack(reps)
        out = np.empty_like(X)
        out[order] = X
        return out

    def segment(self, sentences: List[str], k_segments: Optional[int] = None, window: int = 3) -> List[int]:
        n = len(sentences)
        if n < 2*window + 1:
            return []
        X = self.encode(sentences)
        sims = []
        for i in range(window, n - window):
            a = X[i-window:i].mean(axis=0, keepdims=True)
            b = X[i:i+window].mean(axis=0, keepdims=True)
            sims.append(float(cosine_similarity(a, b)[0,0]))
        sims = np.array(sims)
        loc_min = []
        for j in range(1, len(sims)-1):
            if sims[j] <= sims[j-1] and sims[j] <= sims[j+1]:
                loc_min.append((sims[j], j + window))
        loc_min.sort(key=lambda x: x[0])
        if k_segments is None or k_segments <= 1:
            thr = sims.mean() - 0.5 * sims.std()
            boundaries = [idx for val, idx in loc_min if val <= thr]
        else:
            boundaries = [idx for _, idx in loc_min[:k_segments-1]]
        boundaries = sorted(set([b for b in boundaries if 0 < b < n]))
        return boundaries

