"""pr4 の学習データのための実行 (2026-11-27)。学習用の合成問題を notebook (024v) のとおり Step 6.4 まで回し、
Step 6.4 で 2 段目の候補を採点した呼び出し (たどったチャンクつきの問い, 候補の chunk_id) をすべて書き出す。読み手 (Step 7 以降) は回さない。
コンペの質問ファイルは読まない (自前の問いを questions.json として置く)。

  python pr4_dump_remote.py job.json out.json     # job.json: {"cells": [...], "questions": [{"q_id","question"}]}
出力: {"calls": [[問い, [chunk_id...]], ...], "first12": {q_id: [...]}, "draft": {q_id: 仮の答え}}
11-27 改 (pr4b 用): 候補は ruri の点の高い順に並べて記録する (本番で ruri が実際に上位に置いた紛らわしい外れを拾うため。採点の結果と
multihop への戻り値は変えない)。4,900 問を回すので、検索の埋め込み・リランカーのバッチを 64 に、仮の答えの最大トークン数を 64 にする
(出力の中身はほぼ同じで、速くなる)。? の全角・半角の違いだけの重複した問いは 1 つにまとめる。Step 6.3 の後に途中経過を保存する。
"""
import json, os, sys, time

HOOK_OLD = "    generation_inputs_mh = []\n"
HOOK_NEW = """    _orig_mh_score = mh_score

    def mh_score(query, chunks):   # pr4b のデータ: 2 段目の候補の採点を、ruri の点の高い順に記録する (戻り値は元のまま)
        res = _orig_mh_score(query, chunks)
        if chunks and "\\n" in query:
            order = sorted(range(len(chunks)), key=lambda i: (-res[i], chunks[i]["chunk_id"]))
            MH_CALLS.append([query, [chunks[i]["chunk_id"] for i in order]])
        return res

    generation_inputs_mh = []
"""


def main(job_path, out_path):
    job = json.load(open(job_path, encoding="utf-8"))
    work = "/tmp/drive/LLM講座最終コンペ_work"
    os.makedirs(work, exist_ok=True)
    import unicodedata
    seen, qs = set(), []
    for q in job["questions"]:   # ? の全角・半角の違いだけの重複を 1 つにまとめる
        k = "".join(unicodedata.normalize("NFKC", q["question"]).split()).rstrip("?")
        if k not in seen:
            seen.add(k)
            qs.append(q)
    print("問い", len(job["questions"]), "->", len(qs), flush=True)
    json.dump(qs, open(f"{work}/questions.json", "w", encoding="utf-8"), ensure_ascii=False)
    ns = {"__name__": "__main__", "MH_CALLS": []}
    t_all = time.time()
    for src in job["cells"]:
        if src.startswith("# [step0.1"):
            continue
        if src.startswith("# [step7"):
            break
        src = src.replace('"/content/drive/MyDrive"', '"/tmp/drive"')
        src = src.replace('drive.mount("/content/drive", force_remount=False)', 'pass')
        src = src.replace("from google.colab import userdata", "raise ImportError")
        src = src.replace("DRAFT_TIMEOUT_SEC = 45 * 60", "DRAFT_TIMEOUT_SEC = 240 * 60")
        if src.startswith("# [step1.1"):   # 4,900 問を回すので、バッチを大きく (出力の中身はほぼ同じ)
            assert src.count("EMBED_BATCH_SIZE = 1") == 1 and src.count('"batch_size": 4') == 3
            src = src.replace("EMBED_BATCH_SIZE = 1", "EMBED_BATCH_SIZE = 64").replace('"batch_size": 4', '"batch_size": 64')
        if src.startswith("# [step6.3"):   # 仮の答えは名前 1 つの JSON なので 64 トークンで足りる (まれな繰り返しの暴走も防ぐ)
            assert src.count("'max_new_tokens': 1024") == 1
            src = src.replace("'max_new_tokens': 1024", "'max_new_tokens': 64")
        if src.startswith("# [step6.4"):
            assert src.count(HOOK_OLD) == 1
            src = src.replace(HOOK_OLD, HOOK_NEW)
        name = src.splitlines()[0]
        t0 = time.time()
        print("=====", name, flush=True)
        exec(compile(src, name, "exec"), ns)
        print(f"[time] {name} {time.time() - t0:.0f}s", flush=True)
        if name.startswith("# [step6.2"):
            qtext = {it["q_id"]: it["question"] for it in ns["generation_inputs"]}
        if name.startswith("# [step6.3"):
            draft = {it["q_id"]: d for it, d in zip(ns["generation_inputs_two"], ns["drafts"])}
            json.dump({"first12": {q: ns["RERANKED_IDS"].get(t, []) for q, t in qtext.items()}, "draft": draft},
                      open(out_path + ".step63", "w", encoding="utf-8"), ensure_ascii=False)   # 途中経過
    out = {"calls": ns["MH_CALLS"], "first12": {q: ns["RERANKED_IDS"].get(t, []) for q, t in qtext.items()}, "draft": draft}
    json.dump(out, open(out_path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(out_path + ".tmp", out_path)
    print(f"[done] calls {len(out['calls'])} total {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
