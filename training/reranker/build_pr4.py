"""2 段目専用リランカー pr4 の学習データ (2026-11-27)

  python3 reader/build_pr4.py tuning_results/pr4/pr4_dump.json <配布チャンクの data dir の親>
pr3 (build_pr3.py) との違い = 外れのビームを規則でまねするのでなく、本番と同じ構成 (024v) で学習用の問題を Step 6.4 まで回したときの
「実際の呼び出し」(たどったチャンクつきの問い, 採点した候補) をそのまま使う (pr4_dump_remote.py の出力)。
- 1 回の呼び出し = 1 組。問いの 2 行目 (たどった記事名) が 1 段目の正解の記事なら「正解のビーム」: 正解チャンク (最後の段) をラベル 1
  (候補に無ければ足す)。それ以外のビームは「外れのビーム」: 候補はすべて 0。
- 答えの文字列を含む正解でないチャンクは、どちらの組にも入れない (正解か外れか決められないため)。
- 外れのビームの候補に正解チャンクがある組: pr4 は組ごと捨てた (5,323 組)。pr4b (--sorted) は正解チャンクだけ抜いて、残りを外れとして使う。
- 候補は多い (1 組 数十件) ので、外れを最大 7 件に絞る。記録が ruri の点の順 (pr4b 用の pr4_dump_remote.py) なら上位 4 件 + 残りから無作為に 3 件、
  そうでなければ (pr4) 候補の末尾 = pool の上位から 2 件、先頭 = リンク候補の上位から 2 件、残りから無作為に 3 件。1 問 最大 4 組。
- 新 dev・test・人手 50 問の記事・根拠チャンクを含む問いは外す。確認用と学習用は、同じ正解チャンク・同じ質問 (? の違いを無視) が
  分かれないように分ける (pr4 では確認用 300 問のうち 88 問で同じ正解チャンクが学習側にあった)。
- 出力の形は pr3 と同じ ({"q_id","groups":[{"query","docs","labels","kinds"}]})。train_pr3.py でそのまま学習できる。
出力: tuning_results/pr4/pr4_train.jsonl・pr4_hold.jsonl (300 問は確認用)。--out=pr5 なら tuning_results/pr5/pr5_*.jsonl。
11-28 (pr6): --pr6 なら、正解のビームは 1 段目の正解チャンクをたどったものを優先し、正解の組に正解の記事の答えを含まない別チャンクを 2 件足し、
  外れのビームに正解チャンクがある組も、逆引き・正解の記事を除いた候補を外れとして使う。
11-28 (pr5): --mention なら、外れにリンク候補の先頭 2 件・逆引きの先頭 2 件・末尾 (pool) 2 件を必ず入れ、残りから無作為に足して 7 件。
"""
import collections
import glob
import json
import os
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
NEG, GROUPS = 7, 4
norm = lambda s: "".join(unicodedata.normalize("NFKC", str(s)).split())  


def main(dump_path, root, sorted_calls=False, use_mention=False, out_dir="pr4", pr6=False):
    d = json.load(open(dump_path, encoding="utf-8"))
    dev = [json.loads(l) for s in ("dev", "test") for l in open(ROOT / f"colab_abl/devtest/{s}.jsonl", encoding="utf-8")]
    human = [json.loads(l) for l in open(ROOT / "colab_abl/devtest/human50.jsonl", encoding="utf-8")]
    ban_titles = {s["chunk"]["title"] for c in dev for s in c["steps"]}
    ban_chunks = {s["chunk"]["chunk_id"] for c in dev + human for s in c["steps"] if s.get("chunk")}
    meta = {m["question"]: m for m in json.load(open(ROOT / "colab_abl/bridge_train/meta.json", encoding="utf-8")) if m["form"] in ("comp2", "ts", "nonts")}
    need = {c for _, cs in d["calls"] for c in cs} | {g for m in meta.values() for g in m["gold"]}
    text, title = {}, {}
    for f in sorted(glob.glob(root + "/data/chunks/chunks-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["chunk_id"] in need:
                text[r["chunk_id"]], title[r["chunk_id"]] = r["text"], r["title"]
    art = collections.defaultdict(list)   # pr6: 正解の記事の全チャンク (同じ記事の負例用)
    if pr6:
        tt = {title[m["target"]] for m in meta.values() if m["target"] in title}
        for f in sorted(glob.glob(root + "/data/chunks/chunks-*.jsonl")):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                if r["title"] in tt:
                    art[r["title"]].append(r["chunk_id"])
                    text.setdefault(r["chunk_id"], r["text"])
                    title.setdefault(r["chunk_id"], r["title"])
    by_q = collections.defaultdict(list)
    for query, cs in d["calls"]:
        q = query.split("\n", 1)[0]
        if q in meta:
            by_q[q].append((query, cs))
    rng = random.Random(0)
    out, st = [], collections.Counter()
    for q, calls in by_q.items():
        m = meta[q]
        tgt = m["target"]
        if tgt not in text or set(m["gold"]) & ban_chunks or {title.get(g) for g in m["gold"]} & ban_titles:
            st["skip"] += 1
            continue
        h1t = {title.get(g) for g in m["gold"] if g != tgt}
        a = norm(m["answers"][0])
        ok = lambda c: c in text and c != tgt and not (len(a) >= 2 and a in norm(text[c]))  
        doc = lambda c: title[c] + "\n" + text[c]  # noqa: E731
        seen, groups = set(), []
        good = [x for x in calls if x[0].split("\n")[1] in h1t]
        if pr6:   # 1 段目の正解チャンクそのものをたどったビームを優先する
            h1txt = [text[g][:300] for g in m["gold"] if g != tgt and g in text]
            good.sort(key=lambda x: not any(h and h in x[0] for h in h1txt))
        bad = [x for x in calls if x[0].split("\n")[1] not in h1t]
        for kind, sel in (("good", good[:1]), ("bad", bad)):
            for query, cs in sel:
                if query in seen or len(groups) >= GROUPS:
                    continue
                seen.add(query)
                negs = [c for c in dict.fromkeys(cs) if ok(c)]
                # 候補の並びは「記事ごとのリンク候補 (先頭側)」+「Step 6.3 のリランク上位 = pool (末尾側)」。紛らわしい外れはその両端に
                # 多いので、末尾から 2 件・先頭から 2 件・残りから無作為に 3 件
                if pr6 and kind == "bad" and tgt in cs:   # pr6: 組ごと捨てず、逆引き・正解の記事を除いたビーム固有の候補 (先頭側) を外れに
                    mset = set(d.get("mention", {}).get(q, []))
                    negs = [c for c in negs if c not in mset and title.get(c) != title.get(tgt)]
                    pick = negs[:4]
                elif sorted_calls:
                    pick = negs[:4]
                elif use_mention:   # pr5: 候補の並びは「リンク候補 + 逆引き + pool」。逆引きの先頭 2 件も必ず入れる
                    mset = set(d.get("mention", {}).get(q, []))
                    pick = list(dict.fromkeys(negs[:2] + [c for c in negs if c in mset][:2] + negs[-2:]))
                else:
                    pick = list(dict.fromkeys(negs[-2:] + negs[:2]))
                rest = [c for c in negs if c not in pick]
                rng.shuffle(rest)
                negs = (pick + rest)[:NEG]
                if pr6 and kind == "good":   # pr6: 正解の記事の、答えを含まない別チャンクを 2 件 (問いと 2-gram が重なる順) 必ず入れる
                    qg = {norm(q)[i:i + 2] for i in range(len(norm(q)) - 1)}
                    same = [c for c in art.get(title[tgt], []) if c != tgt and ok(c)]
                    same.sort(key=lambda c: -len(qg & {norm(text[c])[i:i + 2] for i in range(len(norm(text[c])) - 1)}))
                    same2 = [c for c in same if c not in negs][:2]
                    negs = (same2 + [c for c in negs if c not in same2])[:NEG + 2]
                    st["same2"] += len(same2)
                if kind == "good":
                    docs, labels = [doc(tgt)] + [doc(c) for c in negs], [1] + [0] * len(negs)
                    st["good_in_cand" if tgt in cs else "good_added"] += 1
                else:
                    if tgt in cs:   # 外れのビームの候補に正解チャンクがある組
                        st["bad_has_tgt"] += 1
                        if not sorted_calls and not pr6:   # pr4: 組ごと使わない (正解とも外れとも言いにくい)
                            continue
                        # pr4b: 正解チャンクだけ抜いて (negs は ok() で tgt を除いてある)、残りを外れとして使う。本番で正解と競り合った候補
                    docs, labels = [doc(c) for c in negs], [0] * len(negs)
                if len(docs) >= 2:
                    groups.append({"query": query, "docs": docs, "labels": labels, "kinds": [kind] * len(docs)})
                    st[kind] += 1
        if groups and groups[0]["kinds"][0] == "good":
            out.append({"q_id": m["q_id"], "groups": groups})
        else:
            st["no_good_beam"] += 1
    # 確認用と学習用を、同じ正解チャンク・同じ質問がまたがらないように分ける (正解チャンクでまとめた塊ごとに割り当てる)
    qid2m = {m["q_id"]: m for m in meta.values()}
    key = lambda x: (qid2m[x["q_id"]]["target"])  
    blocks = collections.defaultdict(list)
    for x in out:
        blocks[key(x)].append(x)
    keys = sorted(blocks)
    rng.shuffle(keys)
    hold, train = [], []
    for k in keys:
        (hold if len(hold) < 300 else train).extend(blocks[k])
    qn = lambda x: "".join(unicodedata.normalize("NFKC", qid2m[x["q_id"]]["question"]).split()).rstrip("?")  
    hq = {qn(x) for x in hold}
    st["train_dup_question_dropped"] = sum(qn(x) in hq for x in train)
    train = [x for x in train if qn(x) not in hq]
    rng.shuffle(train)
    (ROOT / "tuning_results" / out_dir).mkdir(exist_ok=True)
    for name, data in ((out_dir + "_train.jsonl", train), (out_dir + "_hold.jsonl", hold)):
        with open(ROOT / "tuning_results" / out_dir / name, "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(dict(st), "問い", len(by_q), "train", len(train), "hold", len(hold),
          "組/問", round(sum(len(x["groups"]) for x in out) / max(1, len(out)), 2), "候補/問", round(sum(len(g["docs"]) for x in out for g in x["groups"]) / max(1, len(out)), 1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sorted_calls="--sorted" in sys.argv[3:], use_mention="--mention" in sys.argv[3:], pr6="--pr6" in sys.argv[3:],
         out_dir=next((a.split("=", 1)[1] for a in sys.argv[3:] if a.startswith("--out=")), "pr4"))
