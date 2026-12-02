# [tune.2 metrics] 評価セットの作り方と指標(入出力のない関数だけ)
import itertools
import random
import unicodedata


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def build_jsquad_items(data, title_index, get_chunks, n, seed=0):
    """JSQuAD(SQuAD 形式)から、正解チャンクが配布コーパスに見つかる問いを n 問選ぶ。
    正解 = 問いの記事と同じタイトルで、解答の文字列を含むチャンク。"""
    qas = [(a["title"], qa) for a in data["data"] for p in a["paragraphs"] for qa in p["qas"] if not qa.get("is_impossible")]
    random.Random(seed).shuffle(qas)
    items, texts = [], {}
    for title, qa in qas:
        cids = title_index.get(title, [])
        if not cids:
            continue
        for cid in cids:
            if cid not in texts:
                texts[cid] = norm(get_chunks([cid])[0]["text"])
        answers = {norm(a["text"]) for a in qa["answers"] if a["text"].strip()}
        gold = {cid for cid in cids if any(a in texts[cid] for a in answers)}
        if gold:
            items.append({"id": "js:" + qa["id"], "kind": "jsquad", "question": qa["question"], "gold": gold,
                          "answers": sorted({a["text"] for a in qa["answers"] if a["text"].strip()})})
            if len(items) >= n:
                break
    return items


def build_jem_items(data, title_index):
    """JEMHopQA の問いのうち、推論に使う記事(derivations の先頭要素)が全部コーパスにあるもの。"""
    items = []
    for row in data:
        titles = {d[0] for d in row["derivations"]}
        if titles and all(t in title_index for t in titles):
            items.append({"id": "jem:" + row["qid"], "kind": "jem", "question": row["question"], "gold_titles": titles,
                          "answers": [row["answer"]]})
    return items


def fuse_ranked(results, weights=None, k=60):
    """results: {検索名: [(chunk_id, スコア), ...]}。重み付き RRF で統合した chunk_id のリスト。"""
    scores = {}
    for name, ranked in results.items():
        w = 1.0 if weights is None else weights.get(name, 1.0)
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def item_metrics(item, ranked, title_of, ks):
    """1 問の指標。jsquad: hit@k と RR、jem: 両方の記事が入る(all)・入った記事の割合(part)。"""
    out = {}
    if item["kind"] == "jsquad":
        first = next((r for r, c in enumerate(ranked, 1) if c in item["gold"]), None)
        out["rr"] = 1.0 / first if first else 0.0
        for k in ks:
            out["hit@%d" % k] = float(first is not None and first <= k)
    else:
        for k in ks:
            got = {title_of(c) for c in ranked[:k]} & item["gold_titles"]
            out["all@%d" % k] = float(len(got) == len(item["gold_titles"]))
            out["part@%d" % k] = len(got) / len(item["gold_titles"])
    return out


def evaluate(items, rankings, title_of, ks=(3, 6, 10, 20, 50)):
    """rankings: {item id: [chunk_id, ...]}。評価セットごとの平均と、総合 obj@k(JSQuAD の hit@k と JEMHopQA の all@k の平均)。"""
    acc = {"jsquad": [], "jem": []}
    for it in items:
        acc[it["kind"]].append(item_metrics(it, rankings[it["id"]], title_of, ks))
    res = {}
    for kind, rows in acc.items():
        for key in (rows[0] if rows else {}):
            res["%s.%s" % (kind, key)] = sum(r[key] for r in rows) / len(rows)
    for k in ks:
        a, b = res.get("jsquad.hit@%d" % k), res.get("jem.all@%d" % k)
        res["obj@%d" % k] = (a + b) / 2 if a is not None and b is not None else (a if a is not None else b)
    return res


def rank_scores(scores):
    """リランカーのスコアを、1 位 = 1.0、最下位 = 0.0 の順位スコアに直す(v2 の EnsembleReranker と同じ)。"""
    n = len(scores)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    out = [0.0] * n
    for r, i in enumerate(order):
        out[i] = 1.0 - r / max(1, n - 1)
    return out


def combine(score_lists, weights):
    """複数のリランカーのスコア(同じ候補の並び)を、順位スコアの加重和にする。"""
    total = [0.0] * len(score_lists[0])
    for sc, w in zip(score_lists, weights):
        for i, s in enumerate(rank_scores(sc)):
            total[i] += w * s
    return total


def reorder(cands, scores):
    return [cands[i] for i in sorted(range(len(cands)), key=lambda i: (-scores[i], cands[i]))]
