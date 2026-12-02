"""多段の問いを 1 段ずつ解くループと、そのプロンプト

標準ライブラリだけで動く。学習データを作る chain_core.py と、提出用 notebookの両方がこのファイルを使う。
notebook には build_nb006.py がこのファイルの中身をそのまま埋め込むので、直すときはこのファイルを直して notebook を作り直す。

1 段の流れ(最大 max_hops 回):
  計画(次に調べる問いを出す)→ 検索して読む(答えと根拠チャンク)→ 質問の書き換え(次の段の検索に使う)
最終回答は notebook の Step 8 が出す。元の質問は変えず、判明した事実を contexts[0]["facts"] に入れて資料の前に書く。
"""
import json
import re
import unicodedata

DONE = "完了"
HOP_CHARS = 300   # リランカーに渡す「たどったチャンク」の本文の長さ(notebook の [step6.4] と同じ)


def norm(s):
    return "".join(unicodedata.normalize("NFKC", str(s)).split())


# ---------------------------------------------------------------------------
# プロンプト(学習と推論で同じものを使う)
# ---------------------------------------------------------------------------
def answer_prompt(question, contexts):
    # 事実がなければ rag_final_exam_005 と同じ文面になる。事実は contexts[0]["facts"](文字列のリスト)で渡す
    facts = contexts[0].get("facts", []) if contexts else []
    fact_rule = "- 「判明した事実」がある場合は、それを使って資料から最終的な答えを出す。事実と資料が食い違うときは資料に従う。\n" if facts else ""
    fact_text = ("判明した事実:\n" + "\n".join("- " + f for f in facts) + "\n\n") if facts else ""
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "あなたは日本語Wikipediaの資料を読んで質問に答える、正確な回答者です。\n"
        "次の資料を根拠に質問へ答えてください。\n"
        "ルール:\n"
        "- answer は、質問が尋ねている事柄だけを、資料中の表記のまま短い語句で書く(人名・地名・数値・日付・名称など)。文にしない。説明や単位以外の言い換えは付けない。\n"
        "- 質問が「どちら」「何年」「誰」などの場合は、それに対応する語句だけを答える。\n"
        "- 答えが複数の資料にまたがる場合は、資料を順にたどって最終的な答えを出す。\n"
        "- 資料から確定できなくても、最も可能性が高い答えを必ず書く。「わからない」とは書かない。\n"
        "- chunk_id は、answer の根拠が直接書かれている資料の chunk_id(整数)を1つだけ選ぶ。null にしない。\n"
        + fact_rule +
        "JSONだけを返してください。キーは answer と chunk_id の2つです。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        + fact_text + "資料:\n" + context_text + "\n\n質問: " + question
    )


def plan_prompt(question, facts):
    fact_text = "\n".join("- " + f for f in facts) if facts else "(なし)"
    return (
        "質問に答えるために、次に調べる問いを1つだけ書いてください。\n"
        "ルール:\n"
        "- 質問の中で、最初に特定しなければならない事柄を尋ねる、短い1つの問いを answer に書く。\n"
        "- 質問がそのまま1回の調べで答えられるなら、質問をそのまま書く。\n"
        "- 必要な事柄がすべて「判明した事実」にあるなら「" + DONE + "」と書く。\n"
        "- chunk_id は null にする。\n"
        'JSONだけを返してください。形式: {"answer":"次に調べる問い","chunk_id":null}\n\n'
        "判明した事実:\n" + fact_text + "\n\n質問: " + question
    )


def rewrite_prompt(question, sub_question, answer):
    return (
        "質問の一部が判明しました。判明した部分を答えの語句で置き換えて、質問を書き直してください。\n"
        "ルール:\n"
        "- 質問の中で「調べた問い」にあたる部分だけを、「その答え」で置き換える。ほかの部分は変えない。\n"
        "- 置き換える部分がなければ、質問をそのまま書く。\n"
        "- chunk_id は null にする。\n"
        'JSONだけを返してください。形式: {"answer":"書き直した質問","chunk_id":null}\n\n'
        "質問: " + question + "\n調べた問い: " + sub_question + "\nその答え: " + answer
    )


def fact_line(sub_question, answer):
    return sub_question + " → " + answer


def hop_query(question, path_chunks):
    return question + "".join("\n" + c["title"] + "\n" + c["text"][:HOP_CHARS] for c in path_chunks)


# ---------------------------------------------------------------------------
# 比較: 2 つの答えを規則で比べて、事実に 1 行足す(判定そのものは最終回答のモデルが行う)
# ---------------------------------------------------------------------------
_DATE_V = re.compile(r"^(?:紀元前)?(\d{1,4})年(?:(\d{1,2})月(?:(\d{1,2})日)?)?$")
_NUM_V = re.compile(r"^約?([0-9][0-9,]*(?:\.[0-9]+)?)(万|億|兆)?([^0-9]{0,8})$")
_SCALE = {None: 1, "万": 1e4, "億": 1e8, "兆": 1e12}


def parse_value(text):
    """答えの文字列を、比べられる値にする。("date", (年, 月, 日)) / ("num", 値, 単位) / None。"""
    s = unicodedata.normalize("NFKC", str(text)).strip()
    m = _DATE_V.match(s)
    if m:
        y = int(m.group(1)) * (-1 if s.startswith("紀元前") else 1)
        return ("date", (y, int(m.group(2) or 0), int(m.group(3) or 0)))
    m = _NUM_V.match(s)
    if m:
        return ("num", float(m.group(1).replace(",", "")) * _SCALE[m.group(2)], m.group(3).strip())
    return None


def compare_line(a1, a2):
    """2 つの答えを比べた 1 行。日付は前後、同じ単位の数値は大小、それ以外は同じかどうか。"""
    v1, v2 = parse_value(a1), parse_value(a2)
    if v1 and v2 and v1[0] == v2[0] == "date":
        # 年だけ・年月だけの答えは、そろっている桁までで比べる
        n = min(3 if v1[1][2] else 2 if v1[1][1] else 1, 3 if v2[1][2] else 2 if v2[1][1] else 1)
        x, y = v1[1][:n], v2[1][:n]
        return "比較: %s は %s %s" % (a1, a2, "と同じ時期" if x == y else "より前" if x < y else "より後")
    if v1 and v2 and v1[0] == v2[0] == "num" and v1[2] == v2[2]:
        return "比較: %s は %s %s" % (a1, a2, "と同じ" if v1[1] == v2[1] else "より小さい" if v1[1] < v2[1] else "より大きい")
    return "比較: 「%s」と「%s」は%s" % (a1, a2, "同じ" if norm(a1) == norm(a2) else "異なる")


def final_facts(steps, compared):
    """最終回答に渡す事実の行。steps: [(調べた問い, 答え), ...]。compared が真なら、最後の 2 つの答えを比べた行を足す。"""
    lines = [fact_line(q, a) for q, a in steps]
    if compared and len(steps) >= 2:
        lines.append(compare_line(steps[-2][1], steps[-1][1]))
    return lines


# ---------------------------------------------------------------------------
# ループ
# ---------------------------------------------------------------------------
def _slim(c):
    return {"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}


def step_score(answer, chunk, rank):
    """1 段の候補の点(規則だけ)。答えの文字列が根拠チャンクの本文に書かれていれば 1、なければ 0(作り話の疑い)。
    それに、根拠チャンクのリランク順位(0 始まり)が高いほど大きい 0.5 / (1 + rank) を足す。"""
    a = norm(answer)
    return (1.0 if a and a in norm(chunk["title"] + chunk["text"]) else 0.0) + 0.5 / (1 + rank)


def run_loop(items, llm, search, get_chunks, max_hops=4, k_ctx=6, beam=2, log=print):
    """多段の問いを 1 段ずつ解き、最終回答に渡す資料と事実を作る。

    items: [{"q_id", "question", "contexts"}](ここまでの検索の結果。1 段の問いは、これをそのまま返す)
    llm(prompts, contexts_list) -> [(answer, chunk_id), ...]   配布の推論コードで生成する。資料なしの呼び出しは contexts が空
    search(queries) -> {query: {"top": [chunk_id...], "candidates": [chunk_id...]}}   top はリランク後の順
    get_chunks(chunk_ids) -> [{"chunk_id", "title", "text"}, ...]
    beam: 1 問あたりに残す候補(仮説)の数。2 以上なら、各段で根拠チャンクを除いた資料でもう一度読み、答えが違えば枝を分ける。
    戻り値: (新しい items, 記録 {q_id: {...}})。記録は chain_core.score_hops で段ごとに集計できる(点が最も高い候補の記録)。
    """
    def new_hyp(it):
        return {"q": it["question"], "steps": [], "ev": [], "log": [], "asked": set(), "score": 0.0, "status": "active"}

    def fork(h):
        return dict(h, steps=list(h["steps"]), ev=list(h["ev"]), log=list(h["log"]), asked=set(h["asked"]))

    def stop(h, done=False):
        h["status"] = ("done" if done else "final") if h["steps"] else "single"

    def mean(h):
        return h["score"] / max(1, len(h["steps"]))

    beams = {it["q_id"]: [new_hyp(it)] for it in items}
    for hop in range(max_hops):
        active = [(qid, h) for qid, hs in beams.items() for h in hs if h["status"] == "active"]
        if not active:
            break
        # 1) 計画
        plans = llm([plan_prompt(h["q"], [fact_line(q, a) for q, a in h["steps"]]) for _, h in active], [[] for _ in active])
        readers = []
        for (qid, h), (sub, _) in zip(active, plans):
            sub = (sub or "").strip()
            if norm(sub) == norm(DONE):
                stop(h, done=True)
            elif not sub or norm(sub) == norm(h["q"]) or norm(sub) in h["asked"]:
                stop(h)   # 1 段で答えられる(または同じ問いを繰り返した)
            else:
                h["sub"] = sub
                h["asked"].add(norm(sub))
                readers.append((qid, h))
        if not readers:
            break
        # 2) 検索して読む。beam が 2 以上なら、1 回目の根拠を除いた資料でもう一度読む
        found = search([h["sub"] for _, h in readers])
        ctx1 = [[_slim(c) for c in get_chunks(found[h["sub"]]["top"][:k_ctx])] for _, h in readers]
        out1 = llm([answer_prompt(h["sub"], c) for (_, h), c in zip(readers, ctx1)], ctx1)
        ctx2 = [None] * len(readers)
        if beam > 1:
            for i, ((_, h), (_, cid)) in enumerate(zip(readers, out1)):
                rest = [c for c in found[h["sub"]]["top"] if c != cid]
                if len(rest) >= 2:
                    ctx2[i] = [_slim(c) for c in get_chunks(rest[:k_ctx])]
            idx = [i for i, c in enumerate(ctx2) if c]
            out2 = dict(zip(idx, llm([answer_prompt(readers[i][1]["sub"], ctx2[i]) for i in idx], [ctx2[i] for i in idx])))
        else:
            out2 = {}
        children = []
        for i, (qid, h) in enumerate(readers):
            top = found[h["sub"]]["top"]
            cands = []
            for ctx, (ans, cid) in [(ctx1[i], out1[i])] + ([(ctx2[i], out2[i])] if i in out2 else []):
                ans = (ans or "").strip()
                if not ans or not ctx or any(norm(ans) == norm(a) for a, _, _ in cands):
                    continue
                by_id = {c["chunk_id"]: c for c in ctx}
                cid = cid if cid in by_id else ctx[0]["chunk_id"]
                cands.append((ans, cid, step_score(ans, by_id[cid], top.index(cid) if cid in top else len(top))))
            if not cands:
                stop(h)
                continue
            branches = [h] + [fork(h) for _ in cands[1:]]   # 書き込む前に複製する(複製に 1 つ目の答えが混ざらないように)
            for j, ((ans, cid, sc), c) in enumerate(zip(cands, branches)):
                c["steps"].append((h["sub"], ans))
                c["ev"].append(cid)
                c["score"] += sc
                c["log"].append({"sub_question": h["sub"], "answer": ans, "chunk_id": cid, "score": sc,
                                 "top": top[:k_ctx], "candidates": found[h["sub"]]["candidates"]})
                children.append((qid, c, j > 0))
        # 枝を足して、1 問あたり beam 個までに絞る(点の平均が高い順。止まった候補も比べる対象に入れる)
        for qid, c, is_new in children:
            if is_new:
                beams[qid].append(c)
        for qid in {q for q, _, _ in children}:
            beams[qid] = sorted(beams[qid], key=lambda x: -mean(x))[:max(1, beam)]
        writers = [(qid, c) for qid, c, _ in children if any(c is x for x in beams[qid])]
        # 3) 質問の書き換え(次の段の検索と計画に使う。最終回答には元の質問を渡す)
        if writers:
            news = llm([rewrite_prompt(c["q"], *c["steps"][-1]) for _, c in writers], [[] for _ in writers])
            for (_, c), (new, _) in zip(writers, news):
                new, ans = (new or "").strip(), c["steps"][-1][1]
                if new and norm(ans) in norm(new) and len(new) <= len(c["q"]) + len(ans) + 5:
                    c["q"] = new   # 答えが入っていない・長すぎる書き換えは使わない
        log("[loop] %d 段目: 計画 %d / 読み %d / 候補 %d" % (hop + 1, len(active), len(readers), len(writers)))
    # 段数の上限に達した候補: 比較かどうかだけを計画に尋ねる(「完了」なら比較、それ以外は最後の 1 段を検索する)
    left = [h for hs in beams.values() for h in hs if h["status"] == "active"]
    if left:
        plans = llm([plan_prompt(h["q"], [fact_line(q, a) for q, a in h["steps"]]) for h in left], [[] for _ in left])
        for h, (sub, _) in zip(left, plans):
            stop(h, done=norm((sub or "").strip()) == norm(DONE))

    # 点が最も高い候補を選ぶ。多段の候補があれば、1 段のままの候補より優先する
    best = {qid: sorted(hs, key=lambda x: (x["status"] == "single", -mean(x)))[0] for qid, hs in beams.items()}
    finals = [h for h in best.values() if h["status"] == "final"]
    found = search(list(dict.fromkeys(h["q"] for h in finals))) if finals else {}
    out, logs = [], {}
    for it in items:
        qid, h = it["q_id"], best[it["q_id"]]
        others = [x for x in sorted(beams[qid], key=lambda x: -mean(x)) if x is not h and x["steps"]]
        logs[qid] = {"status": h["status"], "final_question": h["q"], "steps": h["log"], "score": mean(h),
                     "beams": [{"score": mean(x), "status": x["status"], "answers": [a for _, a in x["steps"]]} for x in beams[qid]]}
        if h["status"] == "single":
            out.append(it)
            continue
        ev = list(reversed(h["ev"]))
        alt = [cid for x in others for cid in reversed(x["ev"])]   # 次点の候補の根拠(読み手が誤りに気づけるように)
        if h["status"] == "final":
            top = found[h["q"]]["top"]
            logs[qid]["final_top"], logs[qid]["final_candidates"] = top[:k_ctx], found[h["q"]]["candidates"]
            order = top[:1] + ev + top[1:2] + alt + top[2:]   # 最終段の根拠になりそうなチャンクを先頭、次に途中の段の根拠
        else:
            order = ev + alt + [c["chunk_id"] for c in it["contexts"]]
        order = list(dict.fromkeys(order))[:max(k_ctx, 1)]
        ctx = [_slim(c) for c in get_chunks(order)]
        if not ctx:
            out.append(it)
            continue
        ctx[0]["facts"] = final_facts(h["steps"], compared=h["status"] == "done")
        out.append({"q_id": qid, "question": it["question"], "contexts": ctx})
    n = {k: sum(1 for h in best.values() if h["status"] == k) for k in ("single", "final", "done")}
    log("[loop] 1 段のまま %d 問 / 多段 %d 問 / 比較 %d 問 / 枝分かれした問い %d" % (
        n["single"], n["final"], n["done"], sum(1 for hs in beams.values() if len(hs) > 1)))
    return out, logs
