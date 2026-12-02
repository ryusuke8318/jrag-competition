"""2 段の直列(橋渡し)の学習データを大量に作る(r8 用。r9 は SERIAL_OUT=/cache/serial3 で、新しい dev/test の記事・段の問い・根拠チャンクも除く)。

  python training/data/make_serial2_data.py [--n-chains 6000 --n-examples 5000]

段階:
1. build(CPU): 1 段の QA(auto-wiki-qa の train 全 4 ファイル、JSQuAD train、/cache/abl/raw にある JaQuAD train)を配布チャンクに対応づける。
   記事名 -> その記事のチャンクのうち答えの文字列を含むもの -> 元の段落と文字 3-gram が最も重なるものを根拠にする。
   QA を辺にし(colab_abl/chain_core.py と同じ規則: to_np・mentions_of・find_titles)、記事の冒頭から取った生年月日・出身地の辺も足す。
   橋渡しの辺 a(答えが記事名で、問いを名詞句にできる) -> 最後の辺 b(問いに a の答えの記事名が出てくる)の組を make_chain でつなぎ、quality_issues で検査する。
   偏りを抑える上限: 辺ごと 3 回、橋渡しの記事ごと 10 回、最終の答えごと 4 回。「人物 -> 出身地 -> 都道府県の問い」は全体の 5% まで、生年月日の問いは 10% まで。
   held-out の鎖(2 段の直列 94 問と鎖の held-out)と評価セットの 2 段の問い(comp・jem)の正解チャンクの記事を、根拠や橋渡しの記事に使う鎖は除く。
2. examples(T4): 資料 = 1 段目の正解 + 2 段目の正解 + 紛らわしい資料(各正解チャンクの Ruri ベクトルの近傍のうち、別の記事で答えを含まないもの)。
   件数は 3〜6 をランダム、並びもランダム。出力は {"answer", "chunk_id"}(chunk_id は 2 段目の正解)。プロンプトは rag_final_exam_005 の answer_prompt と同じ文面。
出力: /cache/serial2/(chains_train.jsonl、examples.jsonl、exclude_titles.json、log.txt)。作業フォルダの colab_abl/serial2/ に鎖の一部と記録を書く。
"""
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
ABL = ROOT / "colab_abl"
import os
OUT = os.environ.get("SERIAL_OUT", "/cache/serial2")   # r9 は SERIAL_OUT=/cache/serial3(新しい dev/test を除く)
CAP_EDGE, CAP_BRIDGE_ENT, CAP_FINAL_ANS, SHARE_ORIGIN, SHARE_BIRTH, PAIRS_PER_BRIDGE = 3, 10, 4, 0.05, 0.10, 300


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


def build(n_chains: int, seed: int, out_dir: str = "/cache/serial2"):
    global OUT
    OUT = out_dir   # 環境変数はコンテナに渡らないので、引数で受ける
    import glob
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

    Path(OUT).mkdir(exist_ok=True)
    # ---- 配布チャンク
    text, title_of, by_title = {}, {}, defaultdict(list)
    for f in sorted(glob.glob("/cache/rag_data/data/chunks/chunks-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            text[r["chunk_id"]], title_of[r["chunk_id"]] = r["text"], r["title"]
            by_title[r["title"]].append(r["chunk_id"])
    titles = {t for t in by_title if 2 <= len(t) <= 30}
    say("chunks", len(text), "articles", len(by_title), "titles", len(titles))

    # ---- 1 段の QA
    qa = []   # (source, question, answer, title, passage)
    for f in sorted(glob.glob("/cache/abl/raw/data/train-*.parquet")):
        df = pd.read_parquet(f, columns=["query", "answer", "text", "title"])
        df = df[df["title"].isin(by_title)]
        qa += [("awq", r.query, str(r.answer).strip(), r.title, r.text) for r in df.itertuples()]
    say("awq rows (title in corpus)", len(qa))
    for src, pat in (("jsquad", "/cache/abl/raw/train-v1.3.json"), ("jaquad", "/cache/abl/raw/jaquad_train_*.json")):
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
        say(src, "rows", len(qa) - n0)
    cnt = Counter()
    seen_q, mapped = set(), []
    for src, q, a, t, passage in qa:
        q = q.strip()
        if not a or len(norm(a)) > 20 or norm(a) in norm(q) or (q, a) in seen_q:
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
        mapped.append((src, q, a, cands[0]))
        cnt["mapped_" + src] += 1
    del qa
    say("mapped", len(mapped), dict(cnt))

    # ---- 辺(記事名の照合は並列)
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
    n_qa = len(edges)
    first = ({"chunk_id": cid, "title": title_of[cid], "text": text[cid]} for t in by_title for cid in by_title[t][:1])
    attr = cc.edges_from_chunks(first, titles)
    for e in attr:
        e["src"] = "attr:" + e["attr"]
    edges += attr
    bridges = [e for e in edges if e["ans_title"] and e["np"] and (e["attr"] or e["anchors"])]
    by_m = defaultdict(list)
    for e in edges:
        for m in e["mentions"]:
            by_m[m].append(e)
    say("edges qa", n_qa, "attr", len(attr), "bridges", len(bridges), Counter(e["src"] for e in bridges))

    # ---- 除く記事
    # 正解チャンクの記事(と held-out の橋渡しの記事)だけを照合する。答えの語(「日本」など)まで照合すると、大半の組が落ちる
    excl = set()
    dt_q, dt_c = set(), set()   # 新しい dev/test(reader/make_devtest.py)の段の問いと根拠チャンク
    for path in (ABL / "devtest/dev.jsonl", ABL / "devtest/test.jsonl"):
        for l in open(path, encoding="utf-8"):
            c = json.loads(l)
            dt_q |= {norm(s["sub_question"]) for s in c["steps"]}
            dt_c |= {s["chunk"]["chunk_id"] for s in c["steps"]}
    for path in (ABL / "chains_full/chains_heldout_serial2.jsonl", ABL / "chains_full/chains_heldout.jsonl", ABL / "devtest/dev.jsonl", ABL / "devtest/test.jsonl"):
        for l in open(path, encoding="utf-8"):
            c = json.loads(l)
            excl |= {s["chunk"]["title"] for s in c["steps"]} | {s["answer"] for s in c["steps"][:-1] if s["answer"] in titles}
    for l in open(ABL / "data/eval_set.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["kind"] in ("comp", "jem"):   # 2 段の評価の記事(1 段の評価の記事まで除くと、日本などの拠点の記事が使えなくなる)
            excl |= set(r.get("titles", [])) | {g["title"] for g in r.get("gold_ctx", [])}
    hub = Counter()
    say("excluded titles", len(excl))
    say("devtest questions", len(dt_q), "chunks", len(dt_c))

    def touches(c):
        return (bool({s["chunk"]["title"] for s in c["steps"]} & excl) or c["steps"][0]["answer"] in excl
                or any(norm(s["sub_question"]) in dt_q or s["chunk"]["chunk_id"] in dt_c for s in c["steps"]))

    # ---- 組を作って検査
    rng = random.Random(seed)
    cand, why = [], Counter()
    for a in bridges:
        bs = [b for b in by_m.get(a["answer"], []) if b is not a and b["answer"] not in ("YES", "NO")
              and b["chunk"]["title"] != a["chunk"]["title"]]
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
            if touches(c):
                why["heldout_or_eval"] += 1
                hub[c["steps"][0]["answer"]] += 1
                continue
            c["bridge_src"], c["final_src"] = a["src"], b["src"]
            cand.append(c)
    say("valid pairs", len(cand), dict(why.most_common()))
    say("excluded by bridge entity (top)", hub.most_common(15))

    # ---- 偏りを抑えて選ぶ
    rng.shuffle(cand)
    use, ent, fans, seen = Counter(), Counter(), Counter(), set()
    out, n_origin, n_birth = [], 0, 0
    for c in cand:
        s1, s2 = c["steps"]
        is_origin, is_birth = s1["attr"] == "origin", s2["attr"] == "birth"
        if (use[s1["edge"]] >= CAP_EDGE or use[s2["edge"]] >= CAP_EDGE or ent[s1["answer"]] >= CAP_BRIDGE_ENT
                or fans[c["answers"][0]] >= CAP_FINAL_ANS or c["question"] in seen):
            continue
        if is_origin and n_origin >= SHARE_ORIGIN * n_chains:
            continue
        if is_birth and n_birth >= SHARE_BIRTH * n_chains:
            continue
        use[s1["edge"]] += 1; use[s2["edge"]] += 1; ent[s1["answer"]] += 1; fans[c["answers"][0]] += 1
        seen.add(c["question"]); n_origin += is_origin; n_birth += is_birth
        out.append(c)
        if len(out) >= n_chains:
            break
    say("selected", len(out), "bridge_src", dict(Counter(c["bridge_src"] for c in out)), "final_src", dict(Counter(c["final_src"] for c in out)),
        "distinct bridge entities", len({c["steps"][0]["answer"] for c in out}), "distinct final answers", len({c["answers"][0] for c in out}))
    with open(OUT + "/chains_train.jsonl", "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    Path(OUT + "/exclude_titles.json").write_text(json.dumps(sorted(excl), ensure_ascii=False), encoding="utf-8")
    Path(OUT + "/log_build.txt").write_text("\n".join(log), encoding="utf-8")
    return {"log": log, "sample": [{"q": c["question"], "a": c["answers"][0], "bridge": c["steps"][0]["answer"],
                                    "path": [s["sub_question"] for s in c["steps"]]} for c in out[:40]]}


def examples(n_examples: int, seed: int, out_dir: str = "/cache/serial2", same_art: int = 0, chains_from: str = ""):
    # same_art > 0 (serial4): 正解と同じ記事の別チャンク(答えを含まないもの)を 1〜same_art 件、負例に必ず入れ、
    #   近傍の負例も記事の重なりを許す(r6 の comp が使う実検索の文脈に近づける)。chains_from: 鎖を読む別のフォルダ(既定は out_dir)

    global OUT
    OUT = out_dir
    import glob
    import os
    import random
    import re
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, str(HERE))
    from chain_core import norm
    from loop_core import answer_prompt

    chains = [json.loads(l) for l in open((chains_from or OUT) + "/chains_train.jsonl", encoding="utf-8")][:n_examples]
    text, title_of = {}, {}
    for f in sorted(glob.glob("/cache/rag_data/data/chunks/chunks-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            text[r["chunk_id"]], title_of[r["chunk_id"]] = r["text"], r["title"]
    by_title: dict = {}
    for cid, t in title_of.items():
        by_title.setdefault(t, []).append(cid)
    files = sorted(glob.glob("/cache/rag_data/index/ruri-v3-310m/emb_*.npy"), key=lambda p: int(re.search(r"(\d+)", os.path.basename(p)).group(1)))
    shards, n = [], 0
    for f in files:
        arr = np.load(f)
        shards.append((n, arr))
        n += len(arr)
    assert n == len(text)

    def vec(row):
        for off, arr in shards:
            if row < off + len(arr):
                return arr[row - off]

    q_rows = sorted({s["chunk"]["chunk_id"] for c in chains for s in c["steps"]})
    K = 40
    nn = {}
    for i in range(0, len(q_rows), 4096):
        part = q_rows[i:i + 4096]
        Q = torch.tensor(np.stack([vec(r) for r in part]), dtype=torch.float32, device="cuda")
        bs = torch.full((len(part), K), -1e9, device="cuda"); bi = torch.full((len(part), K), -1, device="cuda", dtype=torch.long)
        for off, arr in shards:
            s = Q @ torch.from_numpy(arr.astype(np.float32)).cuda().T
            v, ix = torch.topk(s, min(K, len(arr)), dim=1)
            cs, ci = torch.cat([bs, v], 1), torch.cat([bi, ix + off], 1)
            bs, o = torch.topk(cs, K, dim=1); bi = ci.gather(1, o)
        for k, r in enumerate(part):
            nn[r] = bi[k].tolist()
    rng = random.Random(seed)
    out = []
    for c in chains:
        s1, s2 = c["steps"]
        g1, g2 = s1["chunk"]["chunk_id"], s2["chunk"]["chunk_id"]
        arts = {title_of[g1], title_of[g2]}
        ans = [norm(a) for a in c["answers"]] + [norm(s1["answer"])]
        def ok(x):
            return x not in (g1, g2) and title_of[x] not in arts and not any(a in norm(text[x]) for a in ans[:1])
        pool = []
        if same_art:
            fins = [a for a in ans[:-1] if len(a) >= 2]   # 最終の答え(別表記を含む)を含むチャンクは負例にしない

            def ok(x):  # noqa: F811
                return x not in (g1, g2) and not any(a in norm(text[x]) for a in fins)
            same = [x for t in (title_of[g1], title_of[g2]) for x in by_title.get(t, []) if ok(x)]
            rng.shuffle(same)
            pool = same[:rng.randint(1, same_art)]
        for a, b in zip(nn[g1], nn[g2]):   # 1 段目と 2 段目の近傍を交互に
            for x in (b, a):
                if ok(x) and x not in pool and (same_art or title_of[x] not in {title_of[p] for p in pool}):
                    pool.append(x)
        k = rng.choice((3, 4, 5, 6))
        ctx = [g1, g2] + pool[:k - 2]
        rng.shuffle(ctx)
        ctx = [{"chunk_id": x, "title": title_of[x], "text": text[x]} for x in ctx]
        out.append({"task": "serial2", "chain": c["id"], "prompt": answer_prompt(c["question"], ctx),
                    "output": json.dumps({"answer": c["answers"][0], "chunk_id": g2}, ensure_ascii=False, separators=(",", ":"))})
    os.makedirs(OUT, exist_ok=True)
    with open(OUT + "/examples.jsonl", "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    lens = sorted(len(x["prompt"]) for x in out)
    return {"n": len(out), "prompt_chars_median": lens[len(lens) // 2], "prompt_chars_max": lens[-1], "example": out[0]["prompt"][-400:] + " => " + out[0]["output"]}


def main(n_chains: int = 6000, n_examples: int = 5000, seed: int = 0, stage: str = "all", same_art: int = 0, chains_from: str = ""):
    dst = ABL / Path(OUT).name
    dst.mkdir(exist_ok=True)
    if stage in ("all", "build"):
        r = build(n_chains, seed, OUT)
        (dst / "log_build.txt").write_text("\n".join(r["log"]), encoding="utf-8")
        (dst / "sample.json").write_text(json.dumps(r["sample"], ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n".join(r["log"]))
        for s in r["sample"][:10]:
            print(s)
    if stage in ("all", "examples"):
        r = examples(n_examples, seed, OUT, same_art, chains_from)
        (dst / "log_examples.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(r)


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main)
