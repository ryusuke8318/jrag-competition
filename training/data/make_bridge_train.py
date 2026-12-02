"""橋渡しの語の抽出器(bx2)の学習用に、2 段の直列(TS・非 TS)と 3 段の合流の問いを作る。make_devtest.py と同じ規則(chain_core)で、LLM は使わない。

  python training/data/make_bridge_train.py [--n-serial 1500 --n-merge 1500]

make_devtest.py との違い:
- 問いの元は JSQuAD の train、JaQuAD の train、auto-wiki-qa の train(学習用の分)。r6 の学習の元との重なりは気にしない。
- dev / test に分けず、すべて train として出す。
出力: 手元の colab_abl/bridge_train/chains.jsonl(dev.jsonl と同じ形 + "form")と log.txt。
"""
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
ABL = ROOT / "colab_abl"
CAP_EDGE, CAP_BRIDGE, CAP_FINAL, PAIRS_PER_BRIDGE = 2, 3, 3, 200


def _grams(s):
    return {s[i:i + 3] for i in range(max(0, len(s) - 2))}


def _titles_job(args):
    import sys
    sys.path.insert(0, str(HERE))
    import chain_core as cc
    rows, titles = args
    out = []
    for q, ans in rows:
        ft = cc.find_titles(q, titles)
        ment = []
        for t in ft:
            i = q.find(t)
            if t != ans and q.count(t) == 1 and i + len(t) < len(q) and q[i + len(t)] in cc._AFTER:
                ment.append(t)
        out.append((ment, [t for t in ft if t != ans]))
    return out


def build(n_serial: int, n_merge: int, seed: int, ban_titles: list, ban_chunks: list):
    import glob
    import hashlib
    import random
    import sys
    import time
    from collections import Counter, defaultdict
    from multiprocessing import Pool

    import pandas as pd

    sys.path.insert(0, str(HERE))
    import chain_core as cc
    from chain_core import norm

    t0, log = time.time(), []

    def say(*a):
        s = "[%5.0f s] " % (time.time() - t0) + " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    r6_q, r6_c = set(), set(ban_chunks)   # 評価(dev・test・人手 50 問)の根拠チャンクは使わない
    ban_t = set(ban_titles)
    # ---- 配布チャンク
    text, title_of, by_title = {}, {}, defaultdict(list)
    for f in sorted(glob.glob("/cache/rag_data/data/chunks/chunks-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            text[r["chunk_id"]], title_of[r["chunk_id"]] = r["text"], r["title"]
            by_title[r["title"]].append(r["chunk_id"])
    titles = {t for t in by_title if 2 <= len(t) <= 30}
    say("chunks", len(text), "titles", len(titles))

    # ---- 1 段の QA
    qa = []
    for src, pat in (("jsquad_train", "/cache/abl/raw/train-v1.3.json"), ("jaquad_train", "/cache/abl/raw/jaquad_train_*.json")):
        n0 = len(qa)
        for f in sorted(glob.glob(pat)):
            d = json.load(open(f, encoding="utf-8"))
            for art in d["data"]:
                t = art["title"].split("[SEP]")[0].strip() if isinstance(art.get("title"), str) else None
                for p in art["paragraphs"]:
                    ctx = p["context"]
                    tt = t or ctx.split("[SEP]")[0].strip()
                    for q in p["qas"]:
                        if q.get("answers") and tt in by_title:
                            qa.append((src, q["question"], q["answers"][0]["text"].strip(), tt, ctx))
        say(src, len(qa) - n0)
    n0 = len(qa)
    for f in sorted(glob.glob("/cache/abl/raw/data/train-*.parquet")):
        df = pd.read_parquet(f, columns=["query", "answer", "text", "title"])
        df = df[df["title"].isin(by_title)]
        qa += [("awq", r.query, str(r.answer).strip(), r.title, r.text) for r in df.itertuples() if norm(r.query) not in r6_q]
    say("awq", len(qa) - n0)

    cnt, seen_q, mapped = Counter(), set(), []
    for src, q, a, t, passage in qa:
        q = q.strip()
        if not a or len(norm(a)) > 20 or norm(a) in norm(q) or (q, a) in seen_q or norm(q) in r6_q:
            cnt["drop_basic"] += 1
            continue
        seen_q.add((q, a))
        na = norm(a)
        cands = [c for c in by_title[t] if na in norm(text[c])]
        if not cands:
            cnt["drop_no_chunk"] += 1
            continue
        if len(cands) > 1:
            pg = _grams(norm(passage))
            cands.sort(key=lambda c: -len(pg & _grams(norm(text[c]))))
        if cands[0] in r6_c or t in ban_t:
            cnt["drop_r6_chunk"] += 1
            continue
        mapped.append((src, q, a, cands[0]))
        cnt["mapped_" + src] += 1
    del qa
    say("mapped", len(mapped), dict(cnt))

    B = 20000
    parts = [([(q, a) for _, q, a, _ in mapped[i:i + B]], titles) for i in range(0, len(mapped), B)]
    with Pool(16) as pool:
        res = [x for part in pool.map(_titles_job, parts) for x in part]
    edges = []
    for (src, q, a, cid), (ment, anchors) in zip(mapped, res):
        np_ = cc.to_np(q)
        e = {"id": "%s:%d:%d" % (src, cid, len(edges)), "kind": "qa", "attr": None, "value": None, "question": q, "np": np_, "answer": a,
             "ans_title": a in titles, "mentions": ment, "anchors": anchors, "src": src,
             "chunk": {"chunk_id": cid, "title": title_of[cid], "text": text[cid]}, "gold": [cid], "distractors": []}
        if (e["ans_title"] and np_ and anchors) or ment:
            edges.append(e)
    bridges = [e for e in edges if e["ans_title"] and e["np"] and e["anchors"]]
    by_m = defaultdict(list)
    for e in edges:
        for m in e["mentions"]:
            by_m[m].append(e)
    say("edges", len(edges), "bridges", len(bridges), Counter(e["src"] for e in bridges))

    split_of = lambda key: "train"  # noqa: E731

    # ---- 2 段の直列
    rng = random.Random(seed)
    cand, why = {"ts": [], "nonts": []}, Counter()
    for a in bridges:
        bs = [b for b in by_m.get(a["answer"], []) if b is not a and b["answer"] not in ("YES", "NO") and b["chunk"]["title"] != a["chunk"]["title"]]
        if len(bs) > PAIRS_PER_BRIDGE:
            bs = rng.sample(bs, PAIRS_PER_BRIDGE)
        for b in bs:
            c = cc.make_chain([a, b])
            if c is None:
                why["finish_none"] += 1
                continue
            iss = cc.quality_issues(c)
            if iss:
                why[iss[0]] += 1
                continue
            form = "ts" if norm(b["chunk"]["title"]) == norm(a["answer"]) else "nonts"
            if a["answer"] in ban_t:
                continue
            c.update(form=form, split=split_of(a["answer"]), bridge_src=a["src"], final_src=b["src"])
            cand[form].append(c)
    say("valid pairs", {k: len(v) for k, v in cand.items()}, dict(why.most_common(8)))

    out = []
    for form, lst in cand.items():
        rng.shuffle(lst)
        for split in ("train",):
            use, ent, fans, seen, n = Counter(), Counter(), Counter(), set(), 0
            for c in lst:
                if c["split"] != split:
                    continue
                s1, s2 = c["steps"]
                if (use[s1["edge"]] >= CAP_EDGE or use[s2["edge"]] >= CAP_EDGE or ent[s1["answer"]] >= CAP_BRIDGE
                        or fans[c["answers"][0]] >= CAP_FINAL or c["question"] in seen):
                    continue
                use[s1["edge"]] += 1; use[s2["edge"]] += 1; ent[s1["answer"]] += 1; fans[c["answers"][0]] += 1  # noqa: E702
                seen.add(c["question"])
                out.append(c)
                n += 1
                if n >= n_serial:
                    break
            say(form, split, n)

    # ---- 3 段の合流
    merges, info = cc.build_chains(edges, n_merge * 4, seed=seed, hops=(3,), max_use=2, ratio={"merge": 1})
    say("merge", len(merges), info)
    nm = Counter()
    for c in merges:
        sp = split_of(c["steps"][-1]["chunk"]["title"])
        if any(st["answer"] in ban_t for st in c["steps"]):
            continue
        if nm[sp] >= n_merge:
            continue
        c.update(form="merge", split=sp)
        out.append(c)
        nm[sp] += 1
    say("merge per split", dict(nm))
    say("final", Counter((c["split"], c["form"]) for c in out), "src", Counter((c["form"], c.get("bridge_src")) for c in out if c["form"] != "merge"))
    files = {}
    for split in ("train",):
        files["chains.jsonl"] = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out if c["split"] == split).encode()
    files["log.txt"] = "\n".join(log).encode()
    return files


def main(n_serial: int = 1500, n_merge: int = 1500, seed: int = 1):
    dev = [json.loads(l) for sp in ("dev", "test") for l in open(ABL / f"devtest/{sp}.jsonl", encoding="utf-8")]
    human = [json.loads(l) for l in open(ABL / "devtest/human50.jsonl", encoding="utf-8")]
    ban_titles = sorted({s["chunk"]["title"] for c in dev for s in c["steps"]} | {s["answer"] for c in dev for s in c["steps"]})
    ban_chunks = sorted({s["chunk"]["chunk_id"] for c in dev + human for s in c["steps"] if s.get("chunk")})
    files = build(n_serial, n_merge, seed, ban_titles, ban_chunks)
    dst = ABL / "bridge_train"
    dst.mkdir(exist_ok=True)
    for name, data in files.items():
        (dst / name).write_bytes(data)
        print("保存:", dst / name, len(data), "bytes")


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main)
