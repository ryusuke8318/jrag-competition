"""3〜4 段の問い(鎖)の学習データと評価セットを作る

標準ライブラリだけで動く。LLM を使うのは filter 段だけで、使うのは Qwen3.5-0.8B(abl_core と同じ配布の推論コード)。

  python chain_core.py edges    --pool data/train_pool.jsonl --out chains/edges.jsonl [--titles title_index.json] [--chunks <chunks dir>]
  python chain_core.py filter   --edges chains/edges.jsonl --out chains/edges_ok.jsonl --cells gen_cells.json --model <読み手>   # Colab(GPU)
  python chain_core.py chains   --edges chains/edges_ok.jsonl --out-dir chains --n 3000
  python chain_core.py examples --chains chains/chains_train.jsonl --out chains/examples_train.jsonl

用語
- 辺: 1 段の問い。「問い → 答え → 根拠チャンク」。答えが記事名なら、次の辺へつなげる(橋渡し)。
- 鎖: 辺をつないだ多段の問い。型は chain(直列)・merge(合流)・bridge_comp(橋渡し + 比較)。
- 事実: 解いた段の「問い → 答え」。最終回答のプロンプトで、資料の前に書く。
"""
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

from loop_core import DONE, answer_prompt, fact_line, final_facts, hop_query, norm, plan_prompt, rewrite_prompt

RATIO = {"chain": 5, "merge": 4, "bridge_comp": 1}   # 直列 : 合流 : 比較混じり
COMPARE_KINDS = ("bridge_comp", "compare")           # 最後に 2 つの答えを比べる型(compare は 2 人を名前のまま比べる 2 段の問い)

# ---------------------------------------------------------------------------
# 文字列の道具(find_titles は提出用 notebook の [step6.4] と同じ処理)
# ---------------------------------------------------------------------------
_SKIP = re.compile(r"^([0-9０-９]+(年|月|日|世紀|年代|月\d+日)?|[ぁ-ゖー]+)$")
_KATA = re.compile(r"^[ァ-ヺー・]+$")


def _is_kata(ch):
    return "ァ" <= ch <= "ヺ" or ch in "ー・"


def find_titles(text, titles, max_len=30):
    """本文から、記事名に一致する語を左から最長一致で拾う。数字だけ・年月日・ひらがなだけ・カタカナ語の途中の一致は除く。"""
    out, i = [], 0
    while i < len(text):
        hit = next((text[i:i + L] for L in range(min(max_len, len(text) - i), 1, -1) if text[i:i + L] in titles), None)
        if hit is None:
            i += 1
            continue
        if _KATA.match(hit) and ((i > 0 and _is_kata(text[i - 1])) or (i + len(hit) < len(text) and _is_kata(text[i + len(hit)]))):
            i += 1
            continue
        if not _SKIP.match(hit) and hit not in out:
            out.append(hit)
        i += len(hit)
    return out


_WH = re.compile(r"^(.+?)(?:と)?は、?(何|なに|誰|だれ|どこ|いつ)(?:です|でしょう|だ)?(?:か)?$")
_HEAD = {"誰": "人物", "だれ": "人物", "どこ": "場所", "何": "もの", "なに": "もの", "いつ": "時"}
_VERB_END = set("たるだいうくすつぬむぶぐ")


def to_np(question):
    """「AのBは何?」→「AのB」。「〜したのは誰?」→「〜した人物」。この形に合わない問いは None(名詞句にしない)。"""
    q = question.strip().rstrip("?？。 　")
    m = _WH.match(q)
    if not m:
        return None
    p, wh = m.group(1), m.group(2)
    if len(p) >= 2 and p[-1] == "の" and p[-2] in _VERB_END:
        p = p[:-1] + _HEAD[wh]
    if not 3 <= len(p) <= 40 or re.search(r"[。()（）「」?？]", p):
        return None
    return p


_AFTER = set("のはがをにでとへもや、,")


def mentions_of(question, titles, answer):
    """問いに出てくる記事名のうち、置き換えてよいもの。直後が助詞か読点で、問いの中に 1 回だけ出るものに限る
    (「群馬県前橋市」の「群馬県」や「ハンガリー共和国」の「ハンガリー」は、置き換えると別の語になるので除く)。"""
    out = []
    for t in find_titles(question, titles):
        i = question.find(t)
        if t != answer and question.count(t) == 1 and i + len(t) < len(question) and question[i + len(t)] in _AFTER:
            out.append(t)
    return out


# ---------------------------------------------------------------------------
# 辺を集める
# ---------------------------------------------------------------------------
def _slim(c):
    return {"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}


def edges_from_rows(rows, titles):
    """1 段の QA(train_pool.jsonl の jsquad・jaquad・awq の行)を辺にする。"""
    out = []
    for r in rows:
        if r["kind"] not in ("jsquad", "jaquad", "awq") or not r.get("answers"):
            continue
        ans, q = r["answers"][0], r["question"]
        target = next((c for c in r.get("gold_ctx", []) + r["contexts"] if c["chunk_id"] == r["target"]), None)
        if target is None or norm(ans) in norm(q) or norm(ans) not in norm(target["text"]):
            continue
        gold = set(r["gold"])
        out.append({
            "id": r["id"], "kind": "qa", "attr": None, "value": None, "question": q, "np": to_np(q), "answer": ans,
            "ans_title": ans in titles, "mentions": mentions_of(q, titles, ans), "anchors": [t for t in find_titles(q, titles) if t != ans],
            "chunk": _slim(target), "gold": sorted(gold),
            # 答えを含む「正解でない」チャンクは、紛らわしい資料として使わない
            "distractors": [_slim(c) for c in r["contexts"] if c["chunk_id"] not in gold and norm(ans) not in norm(c["text"])][:8],
        })
    return out


_BIRTH = re.compile(r"[（(][^（）()]{0,60}?(\d{3,4})年(\d{1,2})月(\d{1,2})日\s*[-－–—〜~]")
_PREFS = ("北海道 青森県 岩手県 宮城県 秋田県 山形県 福島県 茨城県 栃木県 群馬県 埼玉県 千葉県 東京都 神奈川県 新潟県 富山県 石川県 福井県 "
          "山梨県 長野県 岐阜県 静岡県 愛知県 三重県 滋賀県 京都府 大阪府 兵庫県 奈良県 和歌山県 鳥取県 島根県 岡山県 広島県 山口県 徳島県 "
          "香川県 愛媛県 高知県 福岡県 佐賀県 長崎県 熊本県 大分県 宮崎県 鹿児島県 沖縄県 東京府").split()
# 都道府県名の直前は漢字でないこと(「東京都府中市」の途中の「京都府」を拾わない)。「府中市」は市区町村の部分として読む
_ORIGIN = re.compile(r"(?<![一-龥])(" + "|".join(sorted(_PREFS, key=len, reverse=True)) + r")(?:[一-龥ぁ-んァ-ヶ]{1,8}[市区町村郡])?(?:の)?出身")


def edges_from_chunks(chunks, titles):
    """記事の冒頭のチャンクから、生年月日と出身地を正規表現で取り出して辺にする(規則だけ。LLM は使わない)。"""
    out, seen = [], set()
    for c in chunks:
        t = c["title"]
        if t in seen or not norm(c["text"][:len(t) + 12]).startswith(norm(t)):
            continue   # 記事名で始まるチャンク(= 記事の冒頭)だけを使う
        seen.add(t)
        head = c["text"][:220]
        base = {"kind": "attr", "mentions": [t], "anchors": [t], "chunk": _slim(c), "gold": [c["chunk_id"]], "distractors": []}
        m = _BIRTH.search(head)
        if m:
            y, mo, d = (int(x) for x in m.groups())
            if 1 <= mo <= 12 and 1 <= d <= 31:
                out.append(dict(base, id="attr:birth:%d" % c["chunk_id"], attr="birth", value=[y, mo, d], question=t + "の生年月日はいつ?",
                                np=t + "の生年月日", answer="%d年%d月%d日" % (y, mo, d), ans_title=False))
        m = _ORIGIN.search(head)
        if m and m.group(1) != t:
            out.append(dict(base, id="attr:origin:%d" % c["chunk_id"], attr="origin", value=None, question=t + "の出身地はどこ?",
                            np=t + "の出身地", answer=m.group(1), ans_title=m.group(1) in titles))
    return out


def iter_chunk_dir(path):
    for name in sorted(os.listdir(path)):
        if name.startswith("chunks-") and name.endswith(".jsonl"):
            with open(os.path.join(path, name), encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)


# ---------------------------------------------------------------------------
# 辺のふるい(0.8B の読み手)
# ---------------------------------------------------------------------------
def filter_edges(edges, read_fn, rng, n_distract=3):
    """根拠チャンクを渡すと正答し、渡さないと正答しない辺だけを残す。
    read_fn([(question, contexts), ...]) -> [answer, ...]。紛らわしい資料がない辺は、渡した場合だけを確かめる。"""
    with_gold, without = [], []
    for e in edges:
        d = e["distractors"][:n_distract]
        ctx = d + [e["chunk"]]
        rng.shuffle(ctx)
        with_gold.append((e["question"], ctx))
        if d:
            without.append((e["question"], d))
    a_with = read_fn(with_gold)
    a_without = iter(read_fn(without))
    kept, stat = [], {"total": len(edges), "wrong_with_gold": 0, "right_without_gold": 0}
    for e, a in zip(edges, a_with):
        ok = norm(a or "") == norm(e["answer"])
        leak = bool(e["distractors"][:n_distract]) and norm(next(a_without) or "") == norm(e["answer"])
        stat["wrong_with_gold"] += not ok
        stat["right_without_gold"] += ok and leak
        if ok and not leak:
            kept.append(e)
    stat["kept"] = len(kept)
    return kept, stat


# ---------------------------------------------------------------------------
# 辺をつないで鎖にする
# ---------------------------------------------------------------------------
def _sub(text, old, new):
    return text.replace(old, new, 1) if text.count(old) == 1 else None


def _step(e, question_before):
    return {"edge": e["id"], "attr": e["attr"], "question_before": question_before, "sub_question": e["question"], "answer": e["answer"],
            "mentions": e["mentions"], "anchors": e.get("anchors", e["mentions"]), "np": e.get("np"), "chunk": e["chunk"], "distractors": e["distractors"]}


def _finish(kind, steps, question, answer, final_question, target=None):
    """鎖として成り立つか確かめて、1 件にまとめる。成り立たなければ None。"""
    if question is None or any(s["question_before"] is None for s in steps) or len(question) > 120:
        return None
    answers = [s["answer"] for s in steps]
    chunk_ids = [s["chunk"]["chunk_id"] for s in steps]
    if len({norm(a) for a in answers}) < len(answers) or len(set(chunk_ids)) < len(chunk_ids):
        return None
    qn, an = norm(question), norm(answer)
    if any(norm(a) in qn for a in answers) or (an in qn and kind not in COMPARE_KINDS):
        return None   # 途中の答えや最終の答えが、問いの文に出ている(比較は、名前のまま出した側が答えになってよい)
    if kind not in COMPARE_KINDS and any(an in norm(s["chunk"]["text"]) for s in steps[:-1]):
        return None   # 近道: 途中の根拠チャンクに最終の答えが書かれている
    return {"id": "%s:%s" % (kind, hashlib.md5("|".join(s["edge"] for s in steps).encode()).hexdigest()[:12]),
            "kind": kind, "hops": len(steps), "question": question, "answers": [answer], "final_question": final_question,
            "steps": steps, "gold": sorted(set(chunk_ids)), "target": chunk_ids[-1] if target is None else target}


def make_chain(es):
    """直列。es[k+1] の問いは es[k] の答え(記事名)を含む。途中の辺は名詞句にできること。"""
    n = len(es)

    def question_from(k):   # k 段目より前が解けた後の問い(k 段目の記事名はそのまま、その先は名詞句に入れ子)
        if k == n - 1:
            return es[k]["question"]
        cur = es[k]["np"]
        for j in range(k + 1, n - 1):
            cur = _sub(es[j]["np"], es[j - 1]["answer"], cur)
            if cur is None:
                return None
        return _sub(es[-1]["question"], es[-2]["answer"], cur)

    steps = [_step(e, question_from(k)) for k, e in enumerate(es)]
    return _finish("chain", steps, steps[0]["question_before"], es[-1]["answer"], es[-1]["question"])


def make_merge(branch_a, branch_b, final):
    """合流。final の問いは 2 つの記事名を含み、それぞれを別の枝(1〜2 段)で求める。"""
    def np_of(branch):
        cur = branch[0]["np"]
        for j in range(1, len(branch)):
            cur = _sub(branch[j]["np"], branch[j - 1]["answer"], cur)
            if cur is None:
                return None
        return cur

    ent_a, ent_b = branch_a[-1]["answer"], branch_b[-1]["answer"]
    np_a, np_b = np_of(branch_a), np_of(branch_b)
    if np_a is None or np_b is None:
        return None
    q_b = _sub(final["question"], ent_b, np_b)                    # a が解けた後
    q_full = _sub(q_b, ent_a, np_a) if q_b else None
    steps, cur_q = [], q_full
    for i, e in enumerate(branch_a):
        steps.append(_step(e, cur_q))
        nxt = np_of(branch_a[i + 1:]) if i + 1 < len(branch_a) else None
        cur_q = _sub(q_b, ent_a, nxt) if (nxt and q_b) else q_b
    for i, e in enumerate(branch_b):
        steps.append(_step(e, cur_q))
        nxt = np_of(branch_b[i + 1:]) if i + 1 < len(branch_b) else None
        cur_q = _sub(final["question"], ent_b, nxt) if nxt else final["question"]
    steps.append(_step(final, final["question"]))
    return _finish("merge", steps, q_full, final["answer"], final["question"])


def make_bridge_comp(branch_a, branch_b, birth_a, birth_b):
    """橋渡し + 比較。2 人をそれぞれ求め(片方は名前のままでもよい)、生年月日を比べる。答えは先に生まれた方の名前。"""
    ent_a, ent_b = birth_a["mentions"][0], birth_b["mentions"][0]
    if birth_a["value"] == birth_b["value"]:
        return None
    tmpl = "%sと%sでは、どちらが先に生まれましたか?"
    np_a = branch_a[0]["np"] if branch_a else ent_a
    np_b = branch_b[0]["np"] if branch_b else ent_b
    q_full, q_a, q_ab = tmpl % (np_a, np_b), tmpl % (ent_a, np_b), tmpl % (ent_a, ent_b)
    steps = []
    if branch_a:
        steps.append(_step(branch_a[0], q_full))
    if branch_b:
        steps.append(_step(branch_b[0], q_a))
    steps += [_step(birth_a, q_ab), _step(birth_b, q_ab)]
    first = birth_a if birth_a["value"] < birth_b["value"] else birth_b
    if norm(ent_a) in norm(q_full) or (branch_b and norm(ent_b) in norm(q_full)):
        return None   # 枝で求める人の名前が、問いに出ている
    return _finish("bridge_comp", steps, q_full, first["mentions"][0], q_ab, target=first["chunk"]["chunk_id"])


def build_chains(edges, n_total, seed=0, hops=(3, 4), max_use=3, tries_per_item=400, ratio=None):
    """ratio(既定は RATIO)の比で鎖を作る。足りない型は、作れた分だけ返す(他の型で埋めない)。戻り値: (鎖の列, 型ごとの件数)。"""
    rng = random.Random(seed)
    bridges = [e for e in edges if e["ans_title"] and e["np"]]           # 途中に置ける辺
    by_ans, by_mention = {}, {}
    for e in bridges:
        by_ans.setdefault(e["answer"], []).append(e)
    for e in edges:
        for m in e["mentions"]:
            by_mention.setdefault(m, []).append(e)
    births = {e["mentions"][0]: e for e in edges if e["attr"] == "birth"}
    finals2 = [(e, [m for m in e["mentions"] if m in by_ans]) for e in edges if e["attr"] is None]
    finals2 = [(e, ms) for e, ms in finals2 if len(ms) >= 2]
    used, seen, out = {}, set(), []
    ratio = ratio or RATIO
    total = sum(ratio.values())
    quota = {k: round(n_total * v / total) for k, v in ratio.items()}

    def walk(start, length):   # start から mention でつながる辺を length 本たどる(最後以外は橋渡しの辺)
        path = [start]
        while len(path) < length:
            last = len(path) == length - 1
            cand = [e for e in by_mention.get(path[-1]["answer"], [])
                    if e not in path and (last or (e["ans_title"] and e["np"] and path[-1]["answer"] in e["np"]))
                    and e["answer"] not in ("YES", "NO")]
            if not cand:
                return None
            path.append(rng.choice(cand))
        return path

    def branch_to(entity, length):   # entity を答えにする枝(1〜2 段)。逆向きにたどる
        if entity not in by_ans:
            return None
        b = [rng.choice(by_ans[entity])]
        while len(b) < length:
            prev = [e for m in b[0]["mentions"] if m in b[0]["np"] for e in by_ans.get(m, []) if e not in b]
            if not prev:
                return None
            b.insert(0, rng.choice(prev))
        return b

    def propose(kind, n):
        if kind == "chain":
            if not bridges:
                return None
            p = walk(rng.choice(bridges), n)
            return (make_chain(p), p) if p else None
        if kind == "merge":
            if not finals2:
                return None
            f, ms = rng.choice(finals2)
            ma, mb = rng.sample(ms, 2)
            ba, bb = branch_to(ma, n - 2), branch_to(mb, 1)
            return (make_merge(ba, bb, f), ba + bb + [f]) if ba and bb else None
        people = [t for t in births if (t in by_ans)]
        if len(births) < 2 or not people:
            return None
        a = rng.choice(people)
        b = rng.choice(people if n == 4 else list(births))
        if a == b:
            return None
        ba = [rng.choice(by_ans[a])]
        bb = [rng.choice(by_ans[b])] if n == 4 else []
        return make_bridge_comp(ba, bb, births[a], births[b]), ba + bb + [births[a], births[b]]

    counts, n_bad = {k: 0 for k in ratio}, {}
    # 段数ごとに枠を等分し、足りない段数の分は最後にほかの段数で埋める
    plan = [(kind, n, -(-quota[kind] // len(hops))) for kind in ratio for n in hops] + [(kind, None, quota[kind]) for kind in ratio]
    for kind, n_hops, limit in plan:
        made = 0
        for _ in range(limit * tries_per_item):
            if counts[kind] >= quota[kind] or made >= limit:
                break
            got = propose(kind, n_hops or rng.choice(hops))
            if not got or got[0] is None or got[0]["id"] in seen or got[0]["question"] in seen:
                continue
            c, es = got
            if quality_issues(c):
                n_bad[kind] = n_bad.get(kind, 0) + 1
                continue
            if any(used.get(e["id"], 0) >= max_use for e in es) or len({e["id"] for e in es}) < len(es):
                continue
            for e in es:
                used[e["id"]] = used.get(e["id"], 0) + 1
            seen.update((c["id"], c["question"]))
            counts[kind] += 1
            made += 1
            out.append(c)
    return out, {"quota": quota, "made": counts, "rejected_by_quality": n_bad}


def build_compares(edges, n_total, seed=0):
    """2 つの対象を名前のまま比べる 2 段の問い。答えは YES / NO か、どちらかの名前。
    事実の行と比較の行を読んで答える練習に使う(多段の鎖の比 RATIO には数えない)。"""
    rng = random.Random(seed)
    births = [e for e in edges if e["attr"] == "birth"]
    origins = {}
    for e in edges:
        if e["attr"] == "origin":
            origins.setdefault(e["answer"], []).append(e)
    same = [v for v in origins.values() if len(v) >= 2]
    all_origin = [e for v in origins.values() for e in v]
    out, seen = [], set()
    for _ in range(n_total * 20):
        if len(out) >= n_total:
            break
        form = rng.choice(("first", "older", "is_older", "origin"))
        if form == "origin":
            if len(all_origin) < 2 or not same:
                continue
            a, b = rng.sample(rng.choice(same), 2) if rng.random() < 0.5 else rng.sample(all_origin, 2)   # YES と NO を半々に近づける
        else:
            if len(births) < 2:
                continue
            a, b = rng.sample(births, 2)
            if a["value"] == b["value"]:
                continue
        na, nb = a["mentions"][0], b["mentions"][0]
        if na == nb:
            continue
        a_first = form != "origin" and a["value"] < b["value"]
        if form == "first":
            q, ans, target = "%sと%sでは、どちらが先に生まれましたか?" % (na, nb), (na if a_first else nb), (a if a_first else b)
        elif form == "older":
            q, ans, target = "%sよりも%sのほうが年上ですか?" % (na, nb), ("NO" if a_first else "YES"), a
        elif form == "is_older":
            q, ans, target = "%sと%sで年齢が上なのは、%sですか?" % (na, nb, na), ("YES" if a_first else "NO"), a
        else:
            q, ans, target = "%sと%sは、同じ都道府県の出身ですか?" % (na, nb), ("YES" if a["answer"] == b["answer"] else "NO"), a
        if q in seen:
            continue
        seen.add(q)
        steps = [_step(a, q), _step(b, q)]
        cid = target["chunk"]["chunk_id"]
        out.append({"id": "compare:%s" % hashlib.md5(q.encode()).hexdigest()[:12], "kind": "compare", "hops": 2, "question": q,
                    "answers": [ans], "final_question": q, "steps": steps,
                    "gold": sorted({a["chunk"]["chunk_id"], b["chunk"]["chunk_id"]}), "target": cid})
    return out


# ---------------------------------------------------------------------------
# 問題の質の検査
# ---------------------------------------------------------------------------
QUALITY = {"max_question_len": 90, "max_answer_len": 20, "max_np_len": 40, "max_clauses": 2}
_FACTOID_END = re.compile(r"((何|なに|誰|だれ|どこ|いつ|いくら|いくつ|どれ|どちら|どの|どう|どんな)[^、。]{0,14}|は)[?？]?$")
_BAD_END = re.compile(r"(述べよ|挙げよ|説明せよ|答えよ|書け)[。]?$")
_LIST_ANS = re.compile(r"[、,]|および|及び|ならびに")
_NOT_PERSON = re.compile(r"(競走馬|繁殖牝馬|種牡馬|乗馬|犬|猫|企業|会社|法人|団体|組合|設立|開業|開館|開校|竣工|創業|創立|バンド|グループ|ユニット|"
                         r"船|艦|列車|車両|建物|施設|番組|楽曲|作品|映画|小説|ゲーム|"
                         r"戦|戦い|戦闘|戦争|紛争|事件|事故|災害|地震|台風|条約|大会|選挙|革命|反乱|包囲)(?:の(?:ひとつ|一つ|1つ))?")
_DEICTIC = re.compile(r"(本種|本作|本書|本曲|本社|同社|同作|同書|同曲|同氏|同年|同市|同町|同村|同国|同駅|同校|同局|同党|当時|当初|"
                      r"この|その|あの|これ|それ|上記|前述|後述|彼|彼女)")
_SUBJECTIVE = re.compile(r"(意見|批判|評価|主張|責任|非難|賛否|論争|議論|と言われ|とされ|と考えられ)")
_TOO_BROAD = {"ヨーロッパ", "アジア", "アフリカ", "北アメリカ", "南アメリカ", "オセアニア", "中東", "東南アジア", "東アジア", "西ヨーロッパ",
              "東ヨーロッパ", "世界", "地球", "太平洋", "大西洋", "インド洋", "ユーラシア大陸", "アメリカ大陸"}
_PERSON_WH = re.compile(r"(誰|だれ|人物|者|人)[^、。]{0,6}$")
_VERB_CLAUSE = re.compile(r"(した|する|された|される|している|していた|であった|となった|になった|られた|れた)(?=[^、。]{0,3}[一-龥ァ-ヶ])")


def _is_person_chunk(chunk):
    """記事の冒頭チャンクから、人物の記事かどうかを規則で判定する(生年月日の正規表現が、会社の設立日などを拾うのを防ぐ)。"""
    first = re.split(r"。", chunk["text"], 1)[0]   # 1 文目(「〜は、日本の歌手。」)の述語で判定する
    pred = re.sub(r"[ 　）)]+$", "", first)   # 末尾の語(「〜の映画監督」は人物、「〜の競走馬、繁殖牝馬」は人物でない)
    return not re.search(r"(" + _NOT_PERSON.pattern + r")$", pred)


def quality_issues(c):
    """鎖 1 本の問題点(理由の列)。空なら合格。規則は QUALITY と下の正規表現だけで決まる(LLM による判定はしない)。"""
    q, steps, kind = c["question"], c["steps"], c["kind"]
    issues = []
    compared = kind in COMPARE_KINDS
    # 1. 長すぎる問い(入れ子が深く、文として読めなくなりやすい)
    if len(q) > QUALITY["max_question_len"]:
        issues.append("問いが長い")
    # 2. 最終の答えが短答でない(列挙・文・長い名詞句)
    ans = c["answers"][0]
    if not compared and (len(ans) > QUALITY["max_answer_len"] or _LIST_ANS.search(ans) or re.search(r"[。]|ます|です$", ans)):
        issues.append("答えが短答でない")
    # 3. 最終の問いが、事実を尋ねる形で終わっていない(「挙げよ」「〜とは」など)
    if not compared and (_BAD_END.search(q) or not _FACTOID_END.search(re.sub(r"(ですか|ますか|でしょうか|か)?[。?？ ]*$", "", q) + "?")):
        issues.append("問いの形が短答向きでない")
    # 4. 途中の段の問いが、記事名を 1 つも含まない(何についての問いか決まらず、答えが一意にならない)
    for s in steps[:-1] if not compared else steps:
        if not s["attr"] and not s.get("anchors", s["mentions"]):
            issues.append("手がかりのない途中の問い")
            break
    # 4b. 途中の問いが、前の文脈に頼る指示語や、意見・評価で対象を決める言い方を含む / 橋渡しの答えが広すぎる
    for s in steps:
        if not s["attr"] and _DEICTIC.search(s["sub_question"]):
            issues.append("文脈に頼る指示語")
            break
    for s in steps[:-1] if not compared else steps:
        if not s["attr"] and _SUBJECTIVE.search(s["sub_question"]):
            issues.append("意見や評価で対象を決める問い")
            break
    if any(s["answer"] in _TOO_BROAD for s in steps[:-1]):
        issues.append("広すぎる橋渡し")
    # 5. 途中の問いを入れ子にした名詞句が長い、または節を重ねすぎている
    for s in steps:
        np_ = s.get("np")
        if np_ and s["question_before"] and np_ in s["question_before"]:
            if len(np_) > QUALITY["max_np_len"] or len(_VERB_CLAUSE.findall(np_)) > QUALITY["max_clauses"]:
                issues.append("入れ子の名詞句が長い")
                break
    # 6. 句点・読点の直後に名詞句が来て、修飾先がわからなくなる(「1976年、〜した場所の経済学者」)
    first_np = steps[0].get("np")
    if first_np and not compared:
        i = q.find(first_np)
        if (i > 0 and q[i - 1] in "、," and re.search(r"\d{3,4}年$", q[:i - 1])) or re.search(r"\d{1,4}(年|月|日)の$", q[:i]):
            issues.append("修飾先があいまい")
    # 7. 比較: 比べる相手が人物の記事であること。枝の問いが人を尋ねていること
    if compared:
        for s in steps:
            if s["attr"] == "birth" and not _is_person_chunk(s["chunk"]):
                issues.append("人物でない記事の生年月日")
                break
        for s in steps:
            if not s["attr"] and not _PERSON_WH.search(s["sub_question"].rstrip("?？。 ")):
                issues.append("人を尋ねていない枝")
                break
    # 8. 同じ記事を 2 段で使っている(根拠のチャンクが違っても、記事が同じなら 1 段で答えられる)
    arts = [s["chunk"]["title"] for s in steps]
    if len(set(arts)) < len(arts) and not compared:
        issues.append("同じ記事を2段で使う")
    return issues


def filter_quality(chains):
    """合格の鎖と、不合格の鎖(理由つき)に分ける。"""
    kept, dropped = [], []
    for c in chains:
        iss = quality_issues(c)
        (dropped if iss else kept).append(dict(c, issues=iss) if iss else c)
    return kept, dropped


def chain_titles(c):
    """鎖に関わる記事名(根拠チャンクの記事と、各段の答え)。"""
    return {s["chunk"]["title"] for s in c["steps"]} | {s["answer"] for s in c["steps"]}


def split_chains(chains, n_heldout, seed=0):
    """held-out を型の比を保って選び、held-out と記事が 1 つでも重なる鎖を train から外す。
    戻り値: (train, heldout, held-out の記事名)。記事名は、読み手の学習データから同じ記事を外すのに使う。"""
    rng = random.Random(seed)
    order = list(chains)
    rng.shuffle(order)
    total = max(1, len(order))
    held, taken = [], {}
    for c in order:
        cap = round(n_heldout * sum(1 for x in chains if x["kind"] == c["kind"]) / total)
        if taken.get(c["kind"], 0) < cap:
            taken[c["kind"]] = taken.get(c["kind"], 0) + 1
            held.append(c)
    held_ids = {c["id"] for c in held}
    titles = set().union(*[chain_titles(c) for c in held]) if held else set()
    train = [c for c in order if c["id"] not in held_ids and not (chain_titles(c) & titles)]
    return train, held, sorted(titles)


_DATE = re.compile(r"^\d{3,4}年\d{1,2}月\d{1,2}日$")


def _target(answer, chunk_id):
    return json.dumps({"answer": answer, "chunk_id": chunk_id}, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 鎖から学習例を作る
# ---------------------------------------------------------------------------
def build_examples(chains, seed=0, k_ctx=6, p_partial=0.25, p_wrong=0.15):
    """1 本の鎖から、計画・書き換え・途中の読み・最終回答(SFT 用の prompt と output)と、リランカー用の組を作る。
    最終回答の事実は 3 種類: すべて正しい / 途中まで(p_partial)/ 1 つ誤り(p_wrong)。
    比較の型(COMPARE_KINDS)は、事実の最後に比較の行が付く。"""
    rng = random.Random(seed)
    all_answers = [s["answer"] for c in chains for s in c["steps"]]
    sft, rerank = [], []
    for c in chains:
        steps, compared = c["steps"], c["kind"] in COMPARE_KINDS
        facts = []
        for i, s in enumerate(steps):
            q = s["question_before"]
            last = i + 1 == len(steps)
            # 計画: 今の問いと事実 → 次に調べる問い
            sft.append({"task": "plan", "chain": c["id"], "prompt": plan_prompt(q, facts), "output": _target(s["sub_question"], None)})
            if last and not compared:
                break   # 直列・合流の最後の段は、最終回答(Step 8)が読む。ループの中では読まない
            # 途中の読み: 1 段の問い + 資料 → 答えと根拠
            ctx = s["distractors"][:rng.choice((2, 3, 4, 5))] + [s["chunk"]]
            rng.shuffle(ctx)
            sft.append({"task": "read", "chain": c["id"], "prompt": answer_prompt(s["sub_question"], ctx),
                        "output": _target(s["answer"], s["chunk"]["chunk_id"])})
            # 書き換え: 毎段。問いが変わらない段(比較の属性など)は、そのまま返す
            q_next = q if last else steps[i + 1]["question_before"]
            sft.append({"task": "rewrite", "chain": c["id"], "prompt": rewrite_prompt(q, s["sub_question"], s["answer"]),
                        "output": _target(q_next, None)})
            facts = facts + [fact_line(s["sub_question"], s["answer"])]
        # リランカー: 質問 + これまでの経路 → 次の段のチャンク
        for i, s in enumerate(steps):
            neg = [d["chunk_id"] for d in s["distractors"]]
            if neg or s["attr"]:   # 規則で取り出した辺は負例を持たない。rerank_train.py が同じ記事の別チャンクを負例に足す
                rerank.append({"chain": c["id"], "hop": i + 1, "query": hop_query(c["question"], [p["chunk"] for p in steps[:i]]),
                               "pos": s["chunk"]["chunk_id"], "neg": neg, "answer": s["answer"]})
        if compared:
            sft.append({"task": "plan", "chain": c["id"], "prompt": plan_prompt(c["final_question"], facts), "output": _target(DONE, None)})
        # 最終回答: 元の質問 + 事実 + 資料(最終段の根拠が先頭、次に途中の段の根拠、残りは紛らわしい資料)
        known = [(s["sub_question"], s["answer"]) for s in (steps if compared else steps[:-1])]
        r, variant = rng.random(), "full"
        swappable = [j for j, s in enumerate(steps[:len(known)]) if not (compared and s["attr"])]   # 比べる値そのものは誤らせない
        if r < p_wrong and swappable:
            j = rng.choice(swappable)
            is_date = bool(_DATE.match(known[j][1]))
            wrong = rng.choice([a for a in all_answers if bool(_DATE.match(a)) == is_date] or all_answers)
            if norm(wrong) not in {norm(s["answer"]) for s in steps}:
                known = known[:j] + [(known[j][0], wrong)] + known[j + 1:]
                variant = "wrong"
        elif r < p_wrong + p_partial and len(known) >= 2 and not compared:
            known = known[:rng.randrange(1, len(known))]
            variant = "partial"
        target_chunk = next(s["chunk"] for s in steps if s["chunk"]["chunk_id"] == c["target"])
        gold_ctx = [target_chunk] + [s["chunk"] for s in reversed(steps) if s["chunk"]["chunk_id"] != c["target"]]
        fill = [d for s in reversed(steps) for d in s["distractors"] if d["chunk_id"] not in c["gold"]]
        seen, ctx = set(), []
        for x in gold_ctx + fill:
            if x["chunk_id"] not in seen and len(ctx) < max(k_ctx, len(gold_ctx)):
                seen.add(x["chunk_id"])
                ctx.append(dict(_slim(x)))
        if compared and rng.random() < 0.5:
            ctx[:len(gold_ctx)] = rng.sample(ctx[:len(gold_ctx)], len(gold_ctx))   # 比較は、答えの側の根拠が先頭とは限らない
        ctx[0]["facts"] = final_facts(known, compared)
        sft.append({"task": "final", "variant": variant, "chain": c["id"], "prompt": answer_prompt(c["question"], ctx),
                    "output": _target(c["answers"][0], c["target"])})
    return sft, rerank


# ---------------------------------------------------------------------------
# 段ごとの計測(§3): 多段のループが残す記録を集計する
# ---------------------------------------------------------------------------
def score_hops(chains, logs, answers=None):
    """多段のループの記録(loop_core.run_loop の戻り値)を、段ごとに集計する。
    logs: {鎖の id: {"status", "steps": [{"answer", "chunk_id", "top", "candidates"}, ...], "final_top", "final_candidates"}}
    answers: {鎖の id: (最終の答え, 根拠の chunk_id)}。Step 8 の出力があるときだけ渡す。
    candidates はリランク前の候補、top はリランク後に読み手へ渡した資料。直列・合流の最後の段は final_* を見る。"""
    hop, n, n_all, n_em, n_cite, status = {}, 0, 0, 0, 0, {}
    for c in chains:
        log = logs.get(c["id"])
        if log is None:
            continue
        n += 1
        status[log["status"]] = status.get(log["status"], 0) + 1
        compared = c["kind"] in COMPARE_KINDS
        all_ok = True
        for i, s in enumerate(c["steps"]):
            h = hop.setdefault(i + 1, {"n": 0, "in_candidates": 0, "in_top": 0, "bridge_em": 0, "n_read": 0})
            h["n"] += 1
            cid = s["chunk"]["chunk_id"]
            if i + 1 == len(c["steps"]) and not compared:   # 最後の段: 検索だけを見る(読むのは Step 8)
                h["in_candidates"] += cid in log.get("final_candidates", [])
                h["in_top"] += cid in log.get("final_top", [])
                continue
            got = log["steps"][i] if i < len(log["steps"]) else {}
            h["in_candidates"] += cid in got.get("candidates", [])
            h["in_top"] += cid in got.get("top", [])
            ok = norm(got.get("answer") or "") == norm(s["answer"])
            h["n_read"] += 1
            h["bridge_em"] += ok
            all_ok = all_ok and ok
        n_all += all_ok
        if answers and c["id"] in answers:
            a, cid = answers[c["id"]]
            n_em += norm(a or "") in {norm(x) for x in c["answers"]}
            n_cite += cid in c["gold"]
    out = {"n": n, "status": status, "all_hops_ok": n_all / max(1, n), "hops": {}}
    if answers:
        out.update(em=n_em / max(1, n), cite=n_cite / max(1, n))
    for k, v in sorted(hop.items()):
        out["hops"][k] = {"n": v["n"], "in_candidates": v["in_candidates"] / v["n"], "in_top": v["in_top"] / v["n"],
                          "bridge_em": (v["bridge_em"] / v["n_read"]) if v["n_read"] else None}
    return out


# ---------------------------------------------------------------------------
# コマンド
# ---------------------------------------------------------------------------
def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _vllm_read_fn(cells_path, model, revision=None, gpu_mem=0.8, batch=64):
    """配布の推論コード([step7.2] の VLLMGenerator・answer_schema・parse_answer)をそのまま使う読み手。abl_core.evaluate_impl と同じ組み立て方。"""
    import time

    cells = json.loads(Path(cells_path).read_text(encoding="utf-8"))
    ns = {"__name__": "__main__", "json": json, "re": re, "os": os, "time": time, "SEED": 42}
    exec(cells["c25"], ns)
    c27 = cells["c27"]
    exec(c27[c27.index("def answer_schema"):c27.index("# 検索とリランクが終わった")], ns)
    spec = dict(ns["GENERATOR"], model=model, revision=revision, gpu_memory_utilization=gpu_mem)
    gen = ns["VLLMGenerator"](spec)

    def read(items):
        out = []
        for s in range(0, len(items), batch):
            part = items[s:s + batch]
            raw = gen.generate([answer_prompt(q, c) for q, c in part], [ns["answer_schema"](c) for _, c in part])
            out += [ns["parse_answer"](o)[0] for o in raw]
        return out

    return read


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["titles", "edges", "filter", "chains", "quality", "examples", "questions", "score"])
    ap.add_argument("--pool", help="1 段の QA(train_pool.jsonl と同じ形式)")
    ap.add_argument("--titles", help="記事名 -> chunk_id の索引(提出用 notebook が作る title_index.json)。なければ --pool の資料の記事名を使う")
    ap.add_argument("--chunks", help="配布チャンクのフォルダ(chunks-*.jsonl)。なければ --pool の資料から冒頭のチャンクを探す")
    ap.add_argument("--edges")
    ap.add_argument("--chains")
    ap.add_argument("--out")
    ap.add_argument("--out-dir")
    ap.add_argument("--n", type=int, default=3000, help="作る鎖の数(train と held-out の合計)")
    ap.add_argument("--n-heldout", type=int, default=600, help="held-out に回す鎖の数(3 段・4 段で各 300 を目安)")
    ap.add_argument("--n-compare", type=int, default=None, help="2 人を名前のまま比べる 2 段の問いの数(既定は --n の 1/5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default="", help="chains: 作る型を限る(例 chain)。指定すると比較の問いは --n-compare を指定しない限り作らない")
    ap.add_argument("--hops", default="3,4", help="chains: 段数(例 2)")
    ap.add_argument("--max-use", type=int, default=3, help="chains: 1 本の辺を使ってよい鎖の数")
    ap.add_argument("--cells", help="提出用 notebook の 2 セル(c25, c27)を入れた JSON")
    ap.add_argument("--model", help="ふるいに使う読み手(Qwen3.5-0.8B か、それを追加学習したもの)")
    ap.add_argument("--submission", help="score: 提出用 notebook が作った submission.json")
    ap.add_argument("--loop-log", help="score: 提出用 notebook が作った loop_log.json(なければ最終の成績だけを出す)")
    args = ap.parse_args()

    if args.stage == "titles":   # 記事名 -> chunk_id の索引(提出用 notebook の title_index.json と同じ形)
        index = {}
        for row in iter_chunk_dir(args.chunks):
            index.setdefault(row["title"], []).append(row["chunk_id"])
        Path(args.out).write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
        print("[titles] 記事 %d -> %s" % (len(index), args.out))
    elif args.stage == "questions":   # 鎖を、提出用 notebook の questions.json の形にする(held-out の鎖を notebook で解くため)
        chains = _read_jsonl(args.chains)
        Path(args.out).write_text(json.dumps([{"q_id": c["id"], "question": c["question"]} for c in chains], ensure_ascii=False, indent=1), encoding="utf-8")
        print("[questions] %d 問 -> %s" % (len(chains), args.out))
    elif args.stage == "quality":   # 作り済みの鎖に、質の検査だけをかけ直す(--chains を上書きし、不合格は *_dropped.jsonl へ)
        chains = _read_jsonl(args.chains)
        kept, dropped = filter_quality(chains)
        _write_jsonl(args.chains, kept)
        _write_jsonl(str(args.chains).replace(".jsonl", "_dropped.jsonl"), dropped)
        reasons = {}
        for c in dropped:
            for r in c["issues"]:
                reasons[r] = reasons.get(r, 0) + 1
        print("[quality] %s: 合格 %d / 不合格 %d %s" % (args.chains, len(kept), len(dropped), json.dumps(reasons, ensure_ascii=False)))
    elif args.stage == "score":
        chains = _read_jsonl(args.chains)
        sub = {x["q_id"]: (x["answer"], x["chunk"]) for x in json.loads(Path(args.submission).read_text(encoding="utf-8"))}
        table = {}
        for c in chains:
            if c["id"] not in sub:
                continue
            a, cid = sub[c["id"]]
            t = table.setdefault("%s:%d段" % (c["kind"], c["hops"]), {"n": 0, "em": 0, "cite": 0})
            t["n"] += 1
            t["em"] += norm(a or "") in {norm(x) for x in c["answers"]}
            t["cite"] += cid in c["gold"]
        print("## 最終の成績(型と段数ごと)")
        for k, t in sorted(table.items()):
            print("  %-16s n=%-4d EM %.3f 根拠 %.3f" % (k, t["n"], t["em"] / t["n"], t["cite"] / t["n"]))
        if args.loop_log:
            r = score_hops(chains, json.loads(Path(args.loop_log).read_text(encoding="utf-8")), sub)
            print("## ループの記録: n=%d 状態 %s / 途中の段がすべて正答 %.3f" % (r["n"], r["status"], r["all_hops_ok"]))
            print("  段  n     候補に根拠  資料に根拠  途中の答えの正答")
            for k, h in r["hops"].items():
                print("  %d   %-5d %.3f       %.3f       %s" % (k, h["n"], h["in_candidates"], h["in_top"], "-" if h["bridge_em"] is None else "%.3f" % h["bridge_em"]))
    elif args.stage == "edges":
        rows = _read_jsonl(args.pool)
        pool_chunks = {c["chunk_id"]: c for r in rows for c in r["contexts"] + r.get("gold_ctx", [])}
        titles = set(json.loads(Path(args.titles).read_text(encoding="utf-8"))) if args.titles else {c["title"] for c in pool_chunks.values()}
        titles = {t for t in titles if 2 <= len(t) <= 30}
        edges = edges_from_rows(rows, titles)
        chunks = iter_chunk_dir(args.chunks) if args.chunks else pool_chunks.values()
        edges += edges_from_chunks(chunks, titles)
        _write_jsonl(args.out, edges)
        print("[edges] %d 本(橋渡しにできる %d、生年月日 %d)-> %s" % (
            len(edges), sum(1 for e in edges if e["ans_title"] and e["np"]), sum(1 for e in edges if e["attr"] == "birth"), args.out))
    elif args.stage == "filter":
        edges = _read_jsonl(args.edges)
        qa = [e for e in edges if e["kind"] == "qa"]
        kept, stat = filter_edges(qa, _vllm_read_fn(args.cells, args.model), random.Random(args.seed))
        _write_jsonl(args.out, kept + [e for e in edges if e["kind"] != "qa"])   # 規則で取り出した辺はそのまま残す
        print("[filter]", json.dumps(stat, ensure_ascii=False))
    elif args.stage == "chains":
        edges = _read_jsonl(args.edges)
        kinds = [k for k in args.kinds.split(",") if k]
        chains, stat = build_chains(edges, args.n, seed=args.seed, hops=tuple(int(h) for h in args.hops.split(",")), max_use=args.max_use,
                                    ratio={k: RATIO[k] for k in kinds} if kinds else None)
        n_cmp = args.n_compare if args.n_compare is not None else (0 if kinds else args.n // 5)
        if n_cmp:
            chains += build_compares(edges, n_cmp, seed=args.seed)
        chains, dropped = filter_quality(chains)
        _write_jsonl(Path(args.out_dir) / "chains_dropped.jsonl", dropped)
        reasons = {}
        for c in dropped:
            for r in c["issues"]:
                reasons[r] = reasons.get(r, 0) + 1
        print("[quality] 合格 %d / 不合格 %d %s" % (len(chains), len(dropped), json.dumps(reasons, ensure_ascii=False)))
        train, held, titles = split_chains(chains, min(args.n_heldout, len(chains) // 4), seed=args.seed)
        out = Path(args.out_dir)
        _write_jsonl(out / "chains_train.jsonl", train)
        _write_jsonl(out / "chains_heldout.jsonl", held)
        (out / "heldout_titles.json").write_text(json.dumps(titles, ensure_ascii=False), encoding="utf-8")
        print("[chains] 辺 %d -> 鎖 %d %s" % (len(edges), len(chains), json.dumps(stat, ensure_ascii=False)))
        for name, cs in (("train", train), ("heldout", held)):
            table = {}
            for c in cs:
                key = "%s:%d段" % (c["kind"], c["hops"])
                table[key] = table.get(key, 0) + 1
            print("[chains] %s %d %s" % (name, len(cs), json.dumps(dict(sorted(table.items())), ensure_ascii=False)))
        print("[chains] 記事の重なりで train から外した鎖 %d / held-out の記事名 %d" % (len(chains) - len(train) - len(held), len(titles)))
    else:
        chains = _read_jsonl(args.chains)
        sft, rerank = build_examples(chains, seed=args.seed)
        _write_jsonl(args.out, sft)
        _write_jsonl(str(args.out).replace(".jsonl", "_rerank.jsonl"), rerank)
        tasks = {}
        for x in sft:
            key = x["task"] + (":" + x["variant"] if "variant" in x else "")
            tasks[key] = tasks.get(key, 0) + 1
        print("[examples] SFT %d %s / リランカー %d -> %s" % (len(sft), json.dumps(tasks, ensure_ascii=False), len(rerank), args.out))


if __name__ == "__main__":
    main()
