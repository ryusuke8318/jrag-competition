"""Contextual Retrieval(Anthropic)の簡易版: 各チャンクに「記事の冒頭の 1 文」を足して ruri の文書ベクトルを作り直す。
チャンクの本文は変えない(読み手に渡す本文は元のまま)。変えるのはベクトルだけ(説明資料 p.9「ベクトルの更新や追加は可」)。

  python training/index/build_ctx_index.py [--shards 0-244] [--check-only]   # 途中で止まっても、できたシャードは飛ばして続きから作る

文書側の文: 配布の形(「検索文書: 」+ 記事名 + 改行 + (節見出し + 改行) + 本文。ctx_format_check.py で類似度 1.0000)に、記事の冒頭の 1 文を足す。
  「検索文書: 」+ 記事名 + 改行 + 冒頭の 1 文 + 改行 + (節見出し + 改行) + 本文   (記事の最初のチャンクは冒頭の 1 文を足さない)
冒頭の 1 文: その記事で chunk_id が最小のチャンクの本文の、最初の「。」まで(最大 100 文字)。
出力: /cache/rag_data/index/ruri-v3-310m-ctx/(emb_%05d.npy と index_config.json。形は配布と同じ)
"""
import json
from pathlib import Path


SRC = "/cache/rag_data/index/ruri-v3-310m"
DST = "/cache/rag_data/index/ruri-v3-310m-ctx"
SHARD = 4096
LEAD_MAX = 100


def load_chunks():
    import glob
    text, title, raw = {}, {}, {}
    for f in sorted(glob.glob("/cache/rag_data/data/chunks/chunks-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            sec = r.get("section_heading") or ""
            c = r["chunk_id"]
            # 配布の文書ベクトルの形: 記事名 + 改行 + (節見出し + 改行) + 本文(ctx_format_check.py で類似度 1.0000 を確認)
            text[c], title[c], raw[c] = (sec + "\n" if sec else "") + r["text"], r["title"], r["text"]
    first = {}
    for c in sorted(text):
        first.setdefault(title[c], c)
    lead = {}
    for t, c in first.items():
        s = raw[c].strip()
        i = s.find("。")
        lead[t] = (s[:i + 1] if 0 <= i < LEAD_MAX else s[:LEAD_MAX]).strip()
    return text, title, first, lead


def doc(c, text, title, first, lead, ctx=True):
    t = title[c]
    if ctx and first[t] != c and lead[t]:
        return "検索文書: " + t + "\n" + lead[t] + "\n" + text[c]
    return "検索文書: " + t + "\n" + text[c]


class Enc:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.cfg = torch, cfg
        self.tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
        self.tok.padding_side = "right"
        self.model = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval()

    def encode(self, texts, bs=64):
        import numpy as np
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        with torch.inference_mode():
            for i in range(0, len(order), bs):
                idx = order[i:i + bs]
                tk = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=self.cfg["max_length"], return_tensors="pt").to("cuda")
                h = self.model(**tk).last_hidden_state
                m = tk["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1).clamp_min(1)).float(), p=2, dim=1).cpu().numpy()
                for j, x in zip(idx, v):
                    out[j] = x
        return np.stack(out)


def work(shards: list, check: bool):
    import os

    import numpy as np
    cfg = json.load(open(SRC + "/index_config.json"))["embed"]
    text, title, first, lead = load_chunks()
    enc = Enc(cfg)
    os.makedirs(DST, exist_ok=True)
    rep = {}
    for s in shards:
        orig = np.load("%s/emb_%05d.npy" % (SRC, s))
        ids = list(range(s * SHARD, s * SHARD + orig.shape[0]))
        if check:   # 配布の形を再現できているか(先頭 256 件)
            v = enc.encode([doc(c, text, title, first, lead, ctx=False) for c in ids[:256]])
            cos = (v * (orig[:256].astype(np.float32) / np.linalg.norm(orig[:256].astype(np.float32), axis=1, keepdims=True))).sum(1)
            rep["plain_cos"] = [float(cos.mean()), float(cos.min())]
            rep["dtype"] = str(orig.dtype)
            print("check", rep, flush=True)
            continue
        v = enc.encode([doc(c, text, title, first, lead) for c in ids]).astype(orig.dtype)
        np.save("%s/emb_%05d.npy" % (DST, s), v)
        print("shard", s, v.shape, flush=True)
    return rep


def main(shards: str = "", check_only: bool = False):
    import math
    import os
    n_shards = math.ceil(1003139 / SHARD)
    print(work([0], True))
    if check_only:
        return
    if shards:
        a, b = (int(x) for x in shards.split("-"))
        todo = list(range(a, b + 1))
    else:
        todo = list(range(n_shards))
    todo = [s for s in todo if not os.path.exists("%s/emb_%05d.npy" % (DST, s))]   # 1 台で順に作る。できたものは飛ばす
    work(todo, False)
    finish(n_shards)


def finish(n_shards: int):
    import os
    have = sorted(f for f in os.listdir(DST) if f.startswith("emb_"))
    cfg = json.load(open(SRC + "/index_config.json"))
    cfg["context"] = "検索文書: + 記事名 + 改行 + 記事の冒頭の 1 文(最大 %d 文字、記事の最初のチャンクは無し) + 改行 + (節見出し + 改行) + 本文" % LEAD_MAX
    cfg["status"] = "complete" if len(have) == n_shards else "partial"
    json.dump(cfg, open(DST + "/index_config.json", "w"), ensure_ascii=False, indent=2)
    print("shards", len(have), "/", n_shards, cfg["status"])


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main)
