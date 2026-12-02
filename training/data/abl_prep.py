"""データセット比較実験の下準備。調整用で、提出用ではない。

  python training/data/abl_prep.py

やること
1. 使用可能データセット(NIILC、JSQuAD、JaQuAD、JEMHopQA、auto-wiki-qa)を取得する。
2. 正解チャンクを機械的に探す: 元記事と同じタイトルで、答えの文字列を含むチャンク。
   単一記事の問いは、元の段落(auto-wiki-qa は元のパッセージ)と文字 3-gram の重なりが最も大きいチャンクを根拠(target)にする。
3. 評価セットを作る(NIILC、JEMHopQA dev、2 段の合成 dev、JSQuAD valid、JaQuAD dev)。評価に出てくる記事タイトルは学習側から除く。
4. 学習データの候補(JSQuAD、JaQuAD、JEMHopQA、2 段の合成問題、auto-wiki-qa)を作る。
5. 全部の問いを提出用と同じ検索にかける: BM25 + Ruri の等重み RRF → 上位 50 件を Ruri のリランカーで並べ替え、上位 12 件を残す。
   学習側は、根拠のチャンクが上位 12 件に入る問いだけを残す(データセット一覧が推奨する絞り込み)。

結果は /cache/abl/ (Colab では Google Drive 上) に保存し、集計を tuning_results/abl/prep_summary.json に書く。
"""
import json
import os
import re
import unicodedata
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nb_parts import cells as nb_cells_of  # noqa: E402   notebook のセルの写し (training/nb_parts/)

GH = "https://raw.githubusercontent.com"
URLS = {
    "niilc": [GH + "/mynlp/niilc-qa/master/data/NIILC-ECQA2015_dev.xml", GH + "/mynlp/niilc-qa/master/data/NIILC-ECQA2015_test.xml"],
    "jsquad_train": [GH + "/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"],
    "jsquad_valid": [GH + "/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/valid-v1.3.json"],
    "jaquad_train": [GH + "/SkelterLabsInc/JaQuAD/main/data/train/jaquad_train_%04d.json" % i for i in range(30)],
    "jaquad_dev": [GH + "/SkelterLabsInc/JaQuAD/main/data/dev/jaquad_dev_%04d.json" % i for i in range(4)],
    "jem_train": [GH + "/aiishii/JEMHopQA/main/corpus_ver1.2/train_ver1.2.json"],
    "jem_dev": [GH + "/aiishii/JEMHopQA/main/corpus_ver1.2/dev_ver1.2.json"],
}
AWQ_REPO = "cl-nagoya/auto-wiki-qa"
AWQ_FILES = ["data/train-%05d-of-00004.parquet" % i for i in range(4)]

# 件数(学習側は絞り込み前の候補数。絞り込み後に条件ごとの必要数 1,500 を超えるように多めに取る)
N_EVAL_SINGLE = 300      # JSQuAD valid、JaQuAD dev から評価に使う数
N_EVAL_COMP = 300        # 2 段の合成 dev の上限
N_TRAIN = {"jsquad": 7000, "jaquad": 3000, "comp": 3000, "awq": 3500}

KEEP = 12
SEED = 0

norm = lambda s: "".join(unicodedata.normalize("NFKC", str(s)).split())   # noqa: E731

# ---- 2 段の合成問題(reader/make_comp_data.py と同じ規則)
_Q = re.compile(r"^(?P<np>.+?)(?:とは|は|って)(?:何|なに|誰|だれ|どれ|どこ|何と呼ばれて|何と言って|何という|何ですか|なんですか|何か|何ですか。)?[?？。]?$")
_BAD = re.compile(r"(何|なに|誰|だれ|いつ|どこ|どれ|どの|どう|いくつ|どんな|なぜ|か[?？]?$)")


def q_to_np(q):
    m = _Q.match(norm(q).rstrip())
    if not m:
        return None
    np_ = m.group("np")
    if len(np_) < 6 or len(np_) > 40 or _BAD.search(np_) or "は" in np_ or "、" in np_:
        return None
    return np_


def compose(r1, r2):
    a1 = norm(r1["answers"][0])
    if norm(r2["titles"][0]) != a1 or norm(r1["titles"][0]) == norm(r2["titles"][0]):
        return None
    q2 = norm(r2["question"])
    np1 = q_to_np(r1["question"])
    if np1 is None or a1 not in q2 or a1 in np1 or (a1 + "の") not in q2:
        return None
    return q2.replace(a1 + "の", np1 + "の", 1)


# ---- BM25 を複数プロセスで回す(fork で索引を共有する)
_BM = None


def _bm_search(q):
    return _BM.search(q)


def grams(s):
    s = norm(s)
    return {s[i:i + 3] for i in range(max(0, len(s) - 2))}


def prep(tune_cells: list[str]):
    import multiprocessing as mp
    import os
    import random
    import time
    import urllib.request
    import xml.etree.ElementTree as ET

    import pandas as pd

    global _BM
    token = next(os.environ[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_READ_TOKEN") if os.environ.get(k))
    os.environ["HF_READ_TOKEN"] = os.environ["HF_TOKEN"] = token
    T0 = time.time()
    log = lambda *a: print("[%5.0fs]" % (time.time() - T0), *a, flush=True)   # noqa: E731

    # ---- 提出用と同じ検索の部品(rag_tuning.ipynb のセルをそのまま実行する)
    ns: dict = {"__name__": "__main__"}
    for i, src in enumerate(tune_cells):
        src = (src.replace('"/content/rag_data"', '"/cache/rag_data"').replace('"/content/drive/MyDrive"', '"/cache/drive"')
               .replace('RETRIEVERS = ["bm25", "ruri", "bge", "qwen"]', 'RETRIEVERS = ["bm25", "ruri"]')
               .replace("EMBED_BATCH_SIZE = 1 ", "EMBED_BATCH_SIZE = 32 ")
               .replace("snapshot_download(repo_id=HF_REPO", "snapshot_download(max_workers=4, repo_id=HF_REPO"))
        log("cell", i, src.split("\n")[0][:60])
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    get_chunks, TITLE_INDEX = ns["get_chunks"], ns["TITLE_INDEX"]

    # ---- データセットの取得と読み込み
    raw = "/cache/abl/raw"
    os.makedirs(raw, exist_ok=True)

    def fetch(url):
        path = os.path.join(raw, url.split("/")[-1])
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        return path

    def load_squad(key, source):
        items = []
        for p in [fetch(u) for u in URLS[key]]:
            d = json.load(open(p, encoding="utf-8"))
            for art in (d["data"] if isinstance(d, dict) else d):
                for para in art.get("paragraphs", []):
                    for qa in para.get("qas", []):
                        ans = sorted({a["text"] for a in qa.get("answers", []) if a["text"].strip()})
                        if ans and not qa.get("is_impossible"):
                            items.append({"id": "%s:%s" % (source, qa["id"]), "kind": source, "question": qa["question"], "answers": ans,
                                          "titles": [art.get("title", "")], "passage": para.get("context", "")})
        return items

    def load_niilc():
        items = []
        for p in [fetch(u) for u in URLS["niilc"]]:
            for q in ET.parse(p).getroot().iter("question"):
                text = (q.findtext("text") or "").strip()
                ans = [a.text.strip() for a in q.iter("answer") if a.text and a.text.strip()]
                meta = q.find("meta")
                tag = lambda *names: next(((meta.findtext(n) or "").strip() for n in names if meta is not None and meta.find(n) is not None), "")  # noqa: E731
                e1, e3 = tag("E.1", "E1"), tag("E.3", "E3")   # 配布データは E.1・E.3(sample.xml だけ E1・E3)
                titles = [t.strip() for t in re.split(r"[;；]", e3) if t.strip()] if e1 == "Y" else []
                if text and ans:
                    items.append({"id": "niilc:" + q.get("id", str(len(items))), "kind": "niilc", "question": text, "answers": ans,
                                  "titles": titles, "passage": ""})
        return items

    def load_jem(key):
        items = []
        for r in json.load(open(fetch(URLS[key][0]), encoding="utf-8")):
            hops = [(d[0], [str(o) for o in (d[2] if isinstance(d[2], list) else [d[2]]) if str(o).strip()]) for d in r["derivations"]]
            items.append({"id": "jem:" + str(r["qid"]), "kind": "jem", "question": r["question"], "answers": [r["answer"]],
                          "titles": sorted({h[0] for h in hops}), "hops": hops, "type": r.get("type")})
        return items

    def load_awq():
        from huggingface_hub import hf_hub_download

        parts = []
        for f in AWQ_FILES:   # 4 ファイルすべて(2 段の合成問題の母数を増やすため)
            p = hf_hub_download(AWQ_REPO, f, repo_type="dataset", local_dir=raw, token=token)
            df = pd.read_parquet(p, columns=["passage_id", "query", "answer", "text", "title"])
            parts.append(df[df["title"].isin(TITLE_INDEX)])   # 元記事が配布コーパスにある行だけ(機械的な絞り込み)
        df = pd.concat(parts, ignore_index=True)
        df = df.sample(frac=1.0, random_state=SEED)   # 並びを無作為にする(単一記事の候補は、この並びの先頭から取る)
        out = []
        for i, r in enumerate(df.itertuples()):
            a = str(r.answer).strip()
            if a and len(norm(a)) <= 20 and norm(a) in norm(r.text):
                out.append({"id": "awq:%d:%d" % (r.passage_id, i), "kind": "awq", "question": r.query, "answers": [a],
                            "titles": [r.title], "passage": r.text})
        return out

    D = {"niilc": load_niilc(), "jsquad_train": load_squad("jsquad_train", "jsquad"), "jsquad_valid": load_squad("jsquad_valid", "jsquad"),
         "jaquad_train": load_squad("jaquad_train", "jaquad"), "jaquad_dev": load_squad("jaquad_dev", "jaquad"),
         "jem_train": load_jem("jem_train"), "jem_dev": load_jem("jem_dev"), "awq": load_awq()}
    summary = {"loaded": {k: len(v) for k, v in D.items()}}
    log("loaded", summary["loaded"])

    # ---- 正解チャンク
    text_cache: dict = {}

    def ctext(cid):
        if cid not in text_cache:
            text_cache[cid] = norm(get_chunks([cid])[0]["text"])
        return text_cache[cid]

    gram_cache: dict = {}

    def set_gold(it, relaxed=False):
        """it["gold"](根拠になりうるチャンク)と it["target"](出力に使う根拠)を付ける。見つからなければ False。
        relaxed=True(JEMHopQA の評価用): 記事がコーパスにあれば、目的語が見つからない段は記事の先頭チャンクを根拠にする。"""
        if it.get("hops"):   # JEMHopQA: 段ごとに、目的語を含むチャンクの先頭を使う
            per = []
            for title, objs in it["hops"]:
                on = [norm(o) for o in objs if norm(o)]
                cids = TITLE_INDEX.get(title, [])
                hit = [c for c in cids if any(o in ctext(c) for o in on)]
                if not hit and relaxed and cids:
                    hit = [cids[0]]
                if not hit:
                    return False
                per.append(hit[0])
            it["gold"] = sorted(set(per))
            it["target"] = per[-1]
            if it.get("type") == "comparison":   # 答えが記事名の比較問題は、その記事のチャンクを根拠にする
                for (title, _), g in zip(it["hops"], per):
                    if norm(title) == norm(it["answers"][0]):
                        it["target"] = g
            return True
        if not it["titles"] or not it["titles"][0]:
            return False
        an = [norm(a) for a in it["answers"] if norm(a)]
        gold = sorted({c for t in it["titles"] for c in TITLE_INDEX.get(t, []) if any(a in ctext(c) for a in an)})
        if not gold:
            return False
        it["gold"] = gold
        if it.get("passage"):
            key = it["passage"][:200]
            if key not in gram_cache:
                gram_cache[key] = grams(it["passage"])
            pg = gram_cache[key]
            it["target"] = max(gold, key=lambda c: (len(pg & grams(ctext(c))), -c))
        else:
            it["target"] = gold[0]
        return True

    def gold_filter(items, name, relaxed=False):
        out = [it for it in items if set_gold(it, relaxed)]
        summary.setdefault("gold_found", {})[name] = {"n": len(items), "found": len(out)}
        log("gold", name, len(out), "/", len(items))
        return out

    rng = random.Random(SEED)

    # ---- 評価セット
    ev_niilc = gold_filter(D["niilc"], "niilc")
    ev_jem = gold_filter(D["jem_dev"], "jem_dev", relaxed=True)
    js_valid = gold_filter(D["jsquad_valid"], "jsquad_valid")
    ev_js = rng.sample(js_valid, min(N_EVAL_SINGLE, len(js_valid)))
    jq_dev = gold_filter(D["jaquad_dev"], "jaquad_dev")
    ev_jq = rng.sample(jq_dev, min(N_EVAL_SINGLE, len(jq_dev)))

    # ---- 2 段の合成問題: JSQuAD・JaQuAD・auto-wiki-qa の train 側を合わせた集合から作る
    #   r1(答え a1 が別の記事のタイトル、問いを名詞句にできる)と r2(記事タイトルが a1、問いに「a1の」を含む)をつなぐ。
    #   r2 の正解チャンクは、組になったときだけ探す(全件を探すと時間がかかるため)。
    src_pool = D["jsquad_train"] + D["jaquad_train"] + D["awq"]
    by_title: dict = {}
    for r in src_pool:
        by_title.setdefault(norm(r["titles"][0]), []).append(r)
    r1_cands = [r for r in src_pool if norm(r["answers"][0]) in by_title and q_to_np(r["question"])]
    rng.shuffle(r1_cands)
    COMP, per_a1, seen = [], {}, set()
    for r1 in r1_cands:
        a1 = norm(r1["answers"][0])
        if per_a1.get(a1, 0) >= 6 or len(COMP) >= N_EVAL_COMP + N_TRAIN["comp"] + 2000:
            continue
        for r2 in by_title.get(a1, []):
            q = compose(r1, r2)
            if not q or (q, r2["id"]) in seen or per_a1.get(a1, 0) >= 6:
                continue
            if "gold" not in r1 and not set_gold(r1):
                break
            if "gold" not in r2 and not set_gold(r2):
                continue
            per_a1[a1] = per_a1.get(a1, 0) + 1
            seen.add((q, r2["id"]))
            COMP.append({"id": "comp:%s>%s" % (r1["id"], r2["id"]), "kind": "comp", "question": q, "answers": r2["answers"],
                         "titles": sorted({r1["titles"][0], r2["titles"][0]}), "gold": sorted({r1["target"], r2["target"]}),
                         "target": r2["target"]})
    summary["comp_built"] = len(COMP)
    log("comp built", len(COMP))
    # dev 用を先に取り、その記事を評価の記事に加える。train 用は、評価の記事を含まないものだけ(no_leak で除く)
    base_titles = {norm(t) for it in ev_niilc + ev_jem + ev_js + ev_jq for t in it["titles"]}
    ev_comp, dev_titles = [], set()
    for it in COMP:
        ts = {norm(t) for t in it["titles"]}
        if len(ev_comp) < N_EVAL_COMP and not (ts & base_titles):
            ev_comp.append(it)
            dev_titles |= ts
    _dev_ids = {it["id"] for it in ev_comp}
    comp_rest = [it for it in COMP if it["id"] not in _dev_ids]
    EVAL = ev_niilc + ev_jem + ev_comp + ev_js + ev_jq
    eval_titles = base_titles | dev_titles
    eval_questions = {norm(it["question"]) for it in EVAL}
    summary["eval"] = {"niilc": len(ev_niilc), "jem": len(ev_jem), "comp": len(ev_comp), "jsquad": len(ev_js), "jaquad": len(ev_jq),
                       "titles": len(eval_titles)}
    log("eval", summary["eval"])

    # ---- 学習データの候補(評価の記事と問いを除く)
    def no_leak(items, name):
        out = [it for it in items if not ({norm(t) for t in it["titles"]} & eval_titles) and norm(it["question"]) not in eval_questions]
        summary.setdefault("leak_removed", {})[name] = len(items) - len(out)
        return out

    js_tr = no_leak(gold_filter(D["jsquad_train"], "jsquad_train"), "jsquad")
    comp_tr = no_leak(comp_rest, "comp")[:N_TRAIN["comp"]]
    rng.shuffle(js_tr)
    jq_tr = no_leak(gold_filter(D["jaquad_train"], "jaquad_train"), "jaquad")
    rng.shuffle(jq_tr)
    jem_tr = no_leak(gold_filter(D["jem_train"], "jem_train"), "jem")
    awq_tr = no_leak(gold_filter(D["awq"][:3 * N_TRAIN["awq"]], "awq"), "awq")
    TRAIN = {"jsquad": js_tr[:N_TRAIN["jsquad"]], "jaquad": jq_tr[:N_TRAIN["jaquad"]], "jem": jem_tr, "comp": comp_tr, "awq": awq_tr[:N_TRAIN["awq"]]}
    summary["train_candidates"] = {k: len(v) for k, v in TRAIN.items()}
    log("train candidates", summary["train_candidates"])

    # ---- 検索(提出用と同じ構成)
    all_items = EVAL + [it for v in TRAIN.values() for it in v]
    queries = list(dict.fromkeys(it["question"] for it in all_items))
    # 検索結果のキャッシュ(スクリプトを直して再実行するとき、検索とリランクをやり直さない)
    cache_path = "/cache/abl/ranked_cache.json"
    ranked = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
    log("queries", len(queries), "/ cached", sum(q in ranked for q in queries))
    queries = [q for q in queries if q not in ranked]
    _BM = ns["bm25"]
    with mp.get_context("fork").Pool(8) as pool:
        bm = dict(zip(queries, pool.map(_bm_search, queries, chunksize=64)))
    log("bm25 done")
    dn = ns["search_dense_index"]("ruri", queries)
    log("ruri done")
    rr = ns["Reranker"](dict(ns["RERANKER_CONFIGS"]["ruri"], batch_size=64))
    ctx_cache = {}
    for n, q in enumerate(queries):
        cands = ns["fuse_ranked"]({"bm25": bm[q], "ruri": dn[q]})[:ns["RERANK_CANDIDATES"]]
        chunks = get_chunks(cands)
        sc = rr.score(q, [c["title"] + "\n" + c["text"] for c in chunks])
        order = sorted(range(len(cands)), key=lambda i: (-sc[i], cands[i]))[:KEEP]
        ranked[q] = [cands[i] for i in order]
        for i in order:
            ctx_cache[cands[i]] = {"chunk_id": cands[i], "title": chunks[i]["title"], "text": chunks[i]["text"]}
        if (n + 1) % 1000 == 0:
            log("rerank", n + 1, "/", len(queries))
    os.makedirs("/cache/abl", exist_ok=True)
    json.dump(ranked, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)

    def ctx_of(cid):
        if cid not in ctx_cache:
            c = get_chunks([cid])[0]
            ctx_cache[cid] = {"chunk_id": cid, "title": c["title"], "text": c["text"]}
        return ctx_cache[cid]

    def record(it):
        rec = {k: it.get(k) for k in ("id", "kind", "question", "answers", "titles", "gold", "target", "type")}
        rec["contexts"] = [ctx_of(c) for c in ranked[it["question"]]]
        rec["gold_ctx"] = [ctx_of(c) for c in it["gold"]]
        return rec

    os.makedirs("/cache/abl", exist_ok=True)
    with open("/cache/abl/eval_set.jsonl", "w", encoding="utf-8") as f:
        for it in EVAL:
            f.write(json.dumps(record(it), ensure_ascii=False) + "\n")
    ev_stats = {}
    for kind in ("niilc", "jem", "comp", "jsquad", "jaquad"):
        its = [it for it in EVAL if it["kind"] == kind]
        if its:
            ev_stats[kind] = {"n": len(its),
                              "target@6": sum(it["target"] in ranked[it["question"]][:6] for it in its) / len(its),
                              "all_gold@6": sum(set(it["gold"]) <= set(ranked[it["question"]][:6]) for it in its) / len(its)}
    summary["eval_retrieval"] = ev_stats

    kept = {}
    with open("/cache/abl/train_pool.jsonl", "w", encoding="utf-8") as f:
        for name, items in TRAIN.items():
            ok = [it for it in items if it["target"] in ranked[it["question"]]]   # 根拠のチャンクが上位 12 件に入る問いだけ
            kept[name] = len(ok)
            for it in ok:
                f.write(json.dumps(record(it), ensure_ascii=False) + "\n")
    summary["train_kept_top12"] = kept
    summary["sec"] = round(time.time() - T0)
    Path("/cache/abl/prep_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log("done", json.dumps(summary, ensure_ascii=False))
    return summary


def main():
    res = prep(nb_cells_of("rag_tuning"))   # 検索の調整用 notebook の、評価セットより前のセル (設定〜リランカー)
    out = ROOT / "tuning_results" / "abl"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prep_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main)
