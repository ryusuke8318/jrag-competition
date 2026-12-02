"""014 の検索で取り直した資料 (tuning_results/ctx_dump/ctx014) から、読み手 r13 の追加の学習例を作る (2026-11-25)。

  python3 reader/build_r13.py tuning_results/gen_eval/chunks_ctx014.json tuning_results/reader_rl/r13_extra.jsonl
- 問い: colab_abl/bridge_train/meta.json (規則で作った 1 段・2 段の合成問題。評価の問い・根拠チャンクは除いてある)。
- 資料: Step 6.4 の後の 6 件 (本番と同じ並び)。作り方:
  * 7 割: 欠けた正解チャンク (全段) を、正解でないものと入れ替えてランダムな位置に入れる。答えを含む「正解でない」チャンクは外す (r12 と同じ)。
  * 3 割: 検索の結果のまま (正解を差し込まない)。最後の段の正解が無ければ、答えの文字列を含む資料を根拠にする。どれにも無ければ作らない。
  * どちらも半分は資料の順番をランダムに並べ替える (位置の癖を取る)。
- プロンプトは notebook 014 の answer_prompt、出力は {"answer","chunk_id"} の JSON。LLM は使わない。
"""
import glob
import json
import os
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nb_parts import cells as nb_cells_of  # noqa: E402   notebook のセルの写し (training/nb_parts/)
norm = lambda s: "".join(unicodedata.normalize("NFKC", str(s)).split())  # noqa: E731
import re  # noqa: E402
_ERA = re.compile(r"[（(〈][^）)〉]*?(明治|大正|昭和|平成|令和|嘉永|安政|文久|慶応|天保)[^）)〉]*?[）)〉]")
_YOMI = re.compile(r"[（(][ぁ-ゖァ-ヺー・\s]+[）)]")


def clean_answer(a):
    """和暦の括弧 (例: 1984年（昭和59年）5月31日 → 1984年5月31日) と読み仮名の括弧を外す。外して空になるなら元のまま。"""
    b = _YOMI.sub("", _ERA.sub("", a)).strip()
    return b or a


def main(chunk_path, out_path, seed=0):
    chunk = {int(k): v for k, v in json.load(open(chunk_path, encoding="utf-8")).items()}
    final = {}
    for f in glob.glob(str(ROOT / "tuning_results/ctx_dump/ctx014/m*/part_*.json")):
        final.update(json.load(open(f, encoding="utf-8"))["final"])
    meta = json.load(open(ROOT / "colab_abl/bridge_train/meta.json", encoding="utf-8"))
    qtext = {q["q_id"]: q["question"] for q in json.load(open(ROOT / "colab_abl/bridge_train/questions.json", encoding="utf-8"))}
    c71 = next(c for c in nb_cells_of("rag_final_exam_014") if c.startswith("# [step7.1"))
    ns = {}
    exec(c71.split("print(\"GENERATOR:")[0], ns)
    prompt = ns["answer_prompt"]
    rng = random.Random(seed)
    rows, st = [], {"ins": 0, "nat": 0, "skip": 0, "nat_alt": 0, "shuf": 0}
    for m in meta:
        q = m["q_id"]
        if q not in final or q not in qtext or any(g not in chunk for g in m["gold"]):
            st["skip"] += 1
            continue
        ans, gold, tgt = clean_answer(m["answers"][0]), m["gold"], m["target"]
        if ans != m["answers"][0]:
            st["clean"] = st.get("clean", 0) + 1
        a = norm(ans)
        ids = [c for c in final[q] if c in chunk][:6]
        if rng.random() < 0.7:
            bad = lambda c: c not in gold and len(a) >= 2 and a in norm(chunk[c]["text"])  # noqa: E731
            ids = [c for c in ids if not bad(c)]
            for g in gold:
                if g not in ids:
                    nong = [i for i, c in enumerate(ids) if c not in gold]
                    if len(ids) >= 6 and nong:
                        ids.pop(rng.choice(nong))
                    ids.insert(rng.randrange(len(ids) + 1), g)
            cid, kind = tgt, "ins"
        else:
            if tgt in ids:
                cid = tgt
            else:
                hit = [c for c in ids if len(a) >= 2 and a in norm(chunk[c]["text"])]
                if not hit:
                    st["skip"] += 1
                    continue
                cid = hit[0]
                st["nat_alt"] += 1
            kind = "nat"
        if rng.random() < 0.5:
            rng.shuffle(ids)
            st["shuf"] += 1
        st[kind] += 1
        ctx = [{"chunk_id": c, "title": chunk[c]["title"], "text": chunk[c]["text"]} for c in ids]
        out = json.dumps({"answer": ans, "chunk_id": cid}, ensure_ascii=False, separators=(",", ":"))
        rows.append({"task": f"r13_{kind}_{m['form']}", "chain": q, "prompt": prompt(qtext[q], ctx), "output": out})
    rng.shuffle(rows)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(st, "rows", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
