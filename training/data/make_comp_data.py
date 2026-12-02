"""2 段の合成質問(複数の手がかりをたどる形)の学習データを作る。調整用で、提出用ではない。

  python training/data/make_comp_data.py

使用可能データセット(JSQuAD の train)だけから、LLM を使わずに、テンプレートで作る。
  質問 A の答え a1 が、別の記事(質問 B の記事)のタイトルと一致し、質問 B の文中に a1 が現れるとき、
  B の中の a1 を「A の質問を名詞句にしたもの」に置き換える。
    A: 「バイオリンと似た弦楽器は」(答え チェロ)  B: 「チェロの弦の数は？」
    -> 「バイオリンと似た弦楽器の弦の数は？」(答え B の答え)
  答えの根拠は 2 つの記事にまたがる。文脈には両方の正解チャンクを必ず入れる。
配布の questions.json は使わない。dev の合成版(comp_dev)も同じ手順で JSQuAD の dev から作る(学習と記事が重ならない分割)。
結果: /cache/reader/train_contexts_comp.jsonl(学習。既存の train_contexts.jsonl の行を再利用)。
"""
import json
import re
import unicodedata
import urllib.request
from pathlib import Path


TRAIN = "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"
norm = lambda s: unicodedata.normalize("NFKC", s).strip()
_Q = re.compile(r"^(?P<np>.+?)(?:とは|は|って)(?:何|なに|誰|だれ|どれ|どこ|何と呼ばれて|何と言って|何という|何ですか|なんですか|何か|何ですか。)?[?？。]?$")
_BAD = re.compile(r"(何|なに|誰|だれ|いつ|どこ|どれ|どの|どう|いくつ|どんな|なぜ|か[?？]?$)")


def q_to_np(q: str):
    """質問 A を名詞句にする(「…は」「…とは」で終わる形だけ)。変換できなければ None。"""
    m = _Q.match(norm(q).rstrip())
    if not m:
        return None
    np_ = m.group("np")
    if len(np_) < 6 or len(np_) > 40 or _BAD.search(np_) or "は" in np_ or "、" in np_:
        return None
    return np_


def compose(r1: dict, t1: str, r2: dict, t2: str):
    a1 = norm(r1["answers"][0])
    if norm(t2) != a1 or norm(t1) == norm(t2):
        return None
    q2 = norm(r2["question"])
    np1 = q_to_np(r1["question"])
    if np1 is None or a1 not in q2 or a1 in np1 or (a1 + "の") not in q2:
        return None   # 「a1 の …」の形だけ(自然につながる)
    return q2.replace(a1 + "の", np1 + "の", 1)


def build(seed: int = 0):
    import random

    d = json.loads(urllib.request.urlopen(TRAIN, timeout=60).read())
    title_of = {}
    for a in d["data"]:
        for p in a["paragraphs"]:
            for qa in p["qas"]:
                title_of[norm(qa["question"])] = a["title"]
    rows = [json.loads(l) for l in open("/cache/reader/train_contexts.jsonl", encoding="utf-8")]
    js = [r for r in rows if r["kind"] == "jsquad" and norm(r["question"]) in title_of]
    by_title: dict[str, list[dict]] = {}
    for r in js:
        by_title.setdefault(norm(title_of[norm(r["question"])]), []).append(r)
    rng = random.Random(seed)
    out, seen, per_a1 = [], set(), {}
    for r1 in js:
        a1 = norm(r1["answers"][0])
        for r2 in by_title.get(a1, []):
            q = compose(r1, title_of[norm(r1["question"])], r2, title_of[norm(r2["question"])])
            if not q or (q, r2["id"]) in seen or per_a1.get(a1, 0) >= 6:
                continue   # 同じ答えに偏らないよう、1 つの a1 につき 6 件まで
            per_a1[a1] = per_a1.get(a1, 0) + 1
            seen.add((q, r2["id"]))
            by_id1 = {c["chunk_id"]: c for c in r1["contexts"]}
            by_id2 = {c["chunk_id"]: c for c in r2["contexts"]}
            if r1["target"] not in by_id1 or r2["target"] not in by_id2:
                continue   # 上位 12 件に正解チャンクがなく、本文が手元にない
            gold_ctx = [by_id1[r1["target"]], by_id2[r2["target"]]]
            a2 = norm(r2["answers"][0])
            pool = [c for c in list(r1["contexts"]) + list(r2["contexts"])
                    if c["chunk_id"] not in {g["chunk_id"] for g in gold_ctx} and a2 not in norm(c["text"]) and a1 not in norm(c["text"])]
            uniq = list({c["chunk_id"]: c for c in pool}.values())
            rng.shuffle(uniq)
            ctx = gold_ctx + uniq[:10]
            out.append({"id": f"comp:{r1['id']}>{r2['id']}", "kind": "comp", "split": "comp", "question": q, "answers": r2["answers"],
                        "gold": sorted({r1["target"], r2["target"]}), "target": r2["target"], "contexts": ctx, "q1": r1["question"], "a1": r1["answers"][0]})
    Path("/cache/reader/train_contexts_comp.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    return {"jsquad_rows": len(js), "composed": len(out), "examples": [{"q": r["question"], "q1": r["q1"], "a1": r["a1"], "a": r["answers"][0]} for r in out[:8]]}


def main():
    res = build()
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main)
