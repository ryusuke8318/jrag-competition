"""データセット比較実験(docs/experiment_plan_data_ablation.md)の学習と評価の本体。実行環境に依存しない。

training/reader_sft/abl_train.py がこのファイルを使う。

  python abl_core.py train --cond A --seed 0 --epochs 2 --pool train_pool.jsonl --models models
  python abl_core.py eval  --run A_s0_e2 --eval-set eval_set.jsonl --cells gen_cells.json --models models --out run_A_s0_e2.json

- 学習データ: 条件ごとに総数 5,480 例(2 段の問いは 3 回繰り返して数える)にそろえる。
    A: JSQuAD + JEMHopQA / B: JSQuAD の 1,365 例を 2 段の合成問題 455 件 × 3 に / C・D: JSQuAD の 1,500 例を JaQuAD・auto-wiki-qa に置き換える。
    E: A に auto-wiki-qa の学習行をすべて足す(置き換えではなく追加。量を増やす効果を見る)。
- 文脈(RAFT 方式): 検索結果の上位 k 件(k は 3〜6 をランダム)。根拠のチャンクが入っていなければランダムな位置に差し込む。
    2 段の問い(JEMHopQA・合成問題)は、たどる記事すべての根拠チャンクを入れる。答えを含む「正解でない」チャンクは外す。
- 評価: 提出用 notebook(rag_final_exam_001.ipynb)と同じプロンプト・生成設定・出力形式で解く。渡す件数は 6。
"""
import json
import re
import os
from pathlib import Path

BASE = "Qwen/Qwen3.5-0.8B"
REV = "2fc06364715b967f1860aea9cf38778875588b17"

CONDITIONS = {"A": None, "B": "comp", "C": "jaquad", "D": "awq", "E": "awq", "R": None, "M": "comp", "P": "comp", "Q": "comp"}
# M・P: A の行に 2 段の合成問題(既存 455 + 数値約半分の新しい 434、計 889 行)をすべて足す。
#   M は資料を提出 004 と同じ多段検索(mh2_two)で付け直した train_pool_mh.jsonl、P は同じ行で元の資料の train_pool_plus.jsonl。
POOLS = {"M": "train_pool_mh.jsonl", "P": "train_pool_plus.jsonl", "Q": "train_pool_q.jsonl"}
# Q: P の行に、2 段の合成問題を増やしたもの(comp2x)と 3 段の合成問題(hop3tr)を足す。どれも kind は comp(全段の根拠を入れる、3 回繰り返す)。資料は生成時の検索結果(P と同じ扱い)。
# R: A と同じ学習行で、出力を {"evidence": 根拠の文, "answer", "chunk_id"} にする(根拠の文は規則で切り出す。LLM は使わない)。
#    推論時は JSON 制約を外す(配布の answer_schema は evidence を許さないため)。プロンプトは evidence_c25() で書き換える。
EVIDENCE = {"R"}
ADD_ALL = {"E", "M", "P", "Q"}   # 置き換えずに、そのデータセットの学習行をすべて A に足す(総数は 5,480 を超える)
TOTAL, N_SWAP = 5480, 1500
REPEAT = {"jem": 3, "comp": 3}   # 件数の少ない 2 段の問いは 3 回繰り返して数える
MULTI_GOLD = {"jem", "comp", "compy"}
# compy: 条件 Q で足す、つなぎの語を問いの記事名に限らずに作った 2 段の合成問題(数が多く意味の崩れも多いので、繰り返さない)
EXTRA_KINDS = {"Q": ["compy"]}


def run_name(cond, seed, epochs):
    return f"{cond}_s{seed}_e{epochs}" if cond in CONDITIONS else f"{cond}_s{seed}"


def make_cfg(cond, seed, epochs, lr=2e-4, rank=32, tag=None):
    # tag: 鎖の学習例を足した回などを区別する名前(run 名の末尾に付く)
    return {"run": run_name(cond, seed, epochs) + ("_" + tag if tag else ""), "cond": cond, "seed": int(seed), "epochs": int(epochs), "lr": lr, "rank": rank,
            "batch": 16, "micro": 4, "max_len": 3600, "pool": POOLS.get(cond, "train_pool.jsonl")}


def norm(s):
    import unicodedata

    return "".join(unicodedata.normalize("NFKC", str(s)).split())


def compose_rows(rows, cond, seed):
    """条件ごとの学習行。JSQuAD の並びは seed だけで決め、A の JSQuAD の先頭部分を B・C・D でも使う(入れ子にして比べやすくする)。"""
    import random

    by: dict = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    js = sorted(by["jsquad"], key=lambda r: r["id"])
    random.Random(seed).shuffle(js)
    jem = by.get("jem", [])
    n_js = TOTAL - REPEAT["jem"] * len(jem)
    extra = []
    src = CONDITIONS[cond]
    if src:
        pool = sorted(by.get(src, []), key=lambda r: r["id"])
        random.Random(seed).shuffle(pool)
        rep = REPEAT.get(src, 1)
        if cond in ADD_ALL:
            extra = pool
            more = [r for kd in EXTRA_KINDS.get(cond, []) for r in by.get(kd, [])]
            counts = {"jsquad": n_js, "jem": len(jem), src: len(extra)} | {kd: len(by.get(kd, [])) for kd in EXTRA_KINDS.get(cond, [])}
            return js[:n_js] + jem + extra + more, counts
        n_rows = min(len(pool), N_SWAP // rep)   # 2 段の合成問題は 455 行しかないので、3 回繰り返して 1,365 例にする
        if rep == 1 and n_rows < N_SWAP:
            raise ValueError("%s の学習行が %d しかない(%d 必要)" % (src, len(pool), N_SWAP))
        extra = pool[:n_rows]
        n_js -= n_rows * rep
    if len(js) < n_js:
        raise ValueError("JSQuAD の学習行が %d しかない(%d 必要)" % (len(js), n_js))
    out = js[:n_js] + jem + extra
    return out, {"jsquad": n_js, "jem": len(jem), (src or "none"): len(extra)}


def evidence_c25(c25_src):
    """提出用の [step7.1] セルを、根拠の文を先に書かせる形に書き換える(プロンプトと生成設定だけ)。"""
    old_rule = '        "JSONだけを返してください。キーは answer と chunk_id の2つです。\\n"\n        \'形式: {"answer":"回答文字列","chunk_id":整数}\\n\\n\'\n'
    new_rule = ('        "- evidence には、answer の根拠になる文を資料からそのまま写す(1〜2文。2つの資料をたどる場合は、たどった順に各資料から1文ずつ)。\\n"\n'
                '        "JSONだけを返してください。キーは evidence・answer・chunk_id の3つで、この順に書きます。\\n"\n'
                '        \'形式: {"evidence":"根拠の文","answer":"回答文字列","chunk_id":整数}\\n\\n\'\n')
    assert old_rule in c25_src, "プロンプトの形式の行が見つからない"
    out = c25_src.replace(old_rule, new_rule)
    old_so = '"use_structured_outputs": True,'
    assert old_so in out
    return out.replace(old_so, '"use_structured_outputs": False,')


def _sentences(text):
    import re

    return [s.strip() for s in re.split(r"(?<=。)|\n", text) if len(s.strip()) >= 4]


def _qoverlap(sent, question):
    q = norm(question)
    grams = {q[i:i + 2] for i in range(len(q) - 1)}
    s = norm(sent)
    return sum(g in s for g in grams)


def evidence_text(r):
    """根拠の文: 答えのチャンクから答えを含む文(なければ質問と最も重なる文)、ほかの根拠チャンクから質問と最も重なる文。
    2 段の問いは、答えでない根拠(1 段目)を先、答えのチャンクを後に並べる。各文は 150 字まで。"""
    a = norm(r["answers"][0])
    parts = []
    for g in sorted(r["gold_ctx"], key=lambda g: g["chunk_id"] == r["target"]):
        if g["chunk_id"] != r["target"] and r["kind"] not in MULTI_GOLD:
            continue
        sents = _sentences(g["text"]) or [g["text"][:150]]
        hit = [x for x in sents if len(a) >= 1 and a not in ("yes", "no") and a in norm(x)] if g["chunk_id"] == r["target"] else []
        best = hit[0] if hit else max(sents, key=lambda x: _qoverlap(x, r["question"]))
        parts.append(best[:150])
    return " ".join(parts)


_ERA = re.compile(r"[（(〈][^）)〉]*?(明治|大正|昭和|平成|令和|嘉永|安政|文久|慶応|天保)[^）)〉]*?[）)〉]")
_YOMI = re.compile(r"[（(〈][ぁ-ゖァ-ヺー・\s]+[）)〉]")


def clean_answer(a):
    """11-26: 和暦の括弧 (1984年（昭和59年）5月31日 → 1984年5月31日) と読み仮名の括弧を外す (build_r13/r14 と同じ)。空になるなら元のまま。"""
    b = _YOMI.sub("", _ERA.sub("", a)).strip()
    return b or a


def build_examples(rows, answer_prompt, rng, k_choices=(3, 4, 5, 6), evidence=False, clean=False):
    """RAFT 方式の学習例: (プロンプト, 出力 JSON の文字列)。evidence=True なら出力の先頭に根拠の文を置く。clean=True ならラベルの和暦・読みの括弧を外す。"""
    ex = []
    for r in rows:
        reps = REPEAT.get(r["kind"], 1)
        ans = clean_answer(r["answers"][0]) if clean else r["answers"][0]
        a = norm(ans)
        gold = set(r["gold"])
        need = [g for g in r["gold_ctx"] if r["kind"] in MULTI_GOLD or g["chunk_id"] == r["target"]]
        for _ in range(reps):
            k = rng.choice(k_choices)
            ctx = []
            for c in r["contexts"]:
                if c["chunk_id"] in gold or not (len(a) >= 2 and a not in ("yes", "no") and a in norm(c["text"])):
                    ctx.append(c)   # 答えを含む「正解でない」チャンクは外す
                if len(ctx) >= k:
                    break
            have = {c["chunk_id"] for c in ctx}
            missing = [g for g in need if g["chunk_id"] not in have]
            if missing:
                # 並び順は保ったまま、根拠でないチャンクを後ろから外して場所を空ける(根拠が前に寄る偏りを作らない)
                need_ids = {g["chunk_id"] for g in need}
                n_drop = len(ctx) + len(missing) - k
                for j in range(len(ctx) - 1, -1, -1):
                    if n_drop <= 0:
                        break
                    if ctx[j]["chunk_id"] not in need_ids:
                        del ctx[j]
                        n_drop -= 1
                for g in missing:
                    ctx.insert(rng.randrange(len(ctx) + 1), g)
            ctx = [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx]
            y = ({"evidence": evidence_text(r)} if evidence else {}) | {"answer": ans, "chunk_id": r["target"]}
            ex.append((answer_prompt(r["question"], ctx), json.dumps(y, ensure_ascii=False, separators=(",", ":"))))
    return ex


def train_impl(cfg: dict, c25_src: str, pool_path: str, models_dir: str, max_steps: int | None = None):
    """LoRA で学習し、統合した重みを models_dir/<run> に保存する。戻り値は学習の記録。

    max_steps を与えると、その回数で打ち切り、重みは保存しない(速度の計測用。学習率の予定は打ち切らない場合と同じ)。"""
    import math
    import random
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ns: dict = {}
    ev = cfg["cond"] in EVIDENCE
    exec(evidence_c25(c25_src) if ev else c25_src, ns)   # 提出用 notebook のセル(answer_prompt)
    pool = [json.loads(l) for l in open(pool_path, encoding="utf-8")]
    rows, counts = compose_rows(pool, cfg["cond"], cfg["seed"])
    if cfg.get("exclude_titles"):   # held-out の鎖と同じ記事を学習しない(chain_core.py の chains 段が作る heldout_titles.json)
        excl = set(json.loads(Path(cfg["exclude_titles"]).read_text(encoding="utf-8")))
        n_before = len(rows)
        rows = [r for r in rows if not (set(r.get("titles", [])) & excl)]
        counts["excluded"] = n_before - len(rows)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    examples = build_examples(rows, ns["answer_prompt"], random.Random(cfg["seed"]), evidence=ev, clean=bool(cfg.get("clean_answers")))
    if cfg.get("replay") is not None:   # 続きから学習するとき: 元の学習例は replay 件だけ混ぜる(忘れを抑える)
        random.Random(cfg["seed"]).shuffle(examples)
        examples = examples[:int(cfg["replay"])]
        counts["replay"] = len(examples)
    if cfg.get("extra"):   # 鎖の学習例(chain_core.py の examples 段の出力。各行に prompt と output): 計画・読み・書き換え・最終回答
        extra = [json.loads(l) for l in open(cfg["extra"], encoding="utf-8")]
        for x in extra:
            counts["extra:" + x["task"]] = counts.get("extra:" + x["task"], 0) + 1
        examples += [(x["prompt"], x["output"]) for x in extra]
        random.Random(cfg["seed"]).shuffle(examples)
    print("[data] 出力の例:", examples[0][1][:300], "/", examples[-1][1][:300], flush=True)
    print(f"[data] {cfg['run']}: 行 {len(rows)} {counts} -> 学習例 {len(examples)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    end = tok("<|im_end|>", add_special_tokens=False)["input_ids"]
    assert len(end) == 1, end
    enc = []
    for p, y in examples:
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pi = tok(text, add_special_tokens=False)["input_ids"]
        yi = tok(y, add_special_tokens=False)["input_ids"] + end
        if len(pi) + len(yi) <= cfg["max_len"]:
            enc.append((pi, yi))
    print(f"[data] 長さ上限内 {len(enc)} / 最長 {max(len(p) + len(y) for p, y in enc)} トークン", flush=True)

    dt = torch.bfloat16
    amp16 = bool(cfg.get("amp16")) or torch.cuda.get_device_capability(0)[0] < 8   
    ld = torch.float32 if amp16 else dt
    adt = torch.float16 if amp16 else dt
    scaler = torch.amp.GradScaler("cuda", enabled=amp16)
    if cfg.get("init"):   # 学習済みの重み(統合済み、models_dir の下)から続けて学習する。r9 は r6(P_s1_e2)から
        # 絶対パスならそのまま(models_vllm の重みは配布モデルと同じ構成なので、BASE と同じ読み方で読める)
        model = AutoModelForCausalLM.from_pretrained(cfg["init"] if cfg["init"].startswith("/") else str(Path(models_dir) / cfg["init"]), dtype=ld).cuda()
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=ld).cuda()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
    if not cfg.get("full"):   # full=True はフル FT (LoRA を使わず全パラメータを学習)
        model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    bsz, epochs, micro = cfg["batch"], cfg["epochs"], cfg["micro"]
    steps = epochs * math.ceil(len(enc) / bsz)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    t0, losses = time.time(), []
    ck = cfg.get("ckpt_dir")   # 11-26: 途中保存と再開 (学習する重み・optimizer・scheduler・損失)。on_ckpt があれば保存ごとに呼ぶ (HF に上げる)
    done = 0
    if ck and os.path.exists(os.path.join(ck, "state.pt")):
        st = torch.load(os.path.join(ck, "state.pt"), map_location="cuda", weights_only=False)
        for p_, v_ in zip(params, st["params"]):
            p_.data.copy_(v_)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        if st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        losses, done = st["losses"], st["step"]
        print(f"[ckpt] step {done} から再開", flush=True)
    for ep in range(epochs):
        perm = np.random.default_rng(cfg["seed"] + ep).permutation(len(enc)).tolist()
        for i in range(0, len(perm), bsz):
            if ep * math.ceil(len(enc) / bsz) + i // bsz < done:
                continue
            batch = [enc[j] for j in perm[i:i + bsz]]
            n_tok = sum(len(y) for _, y in batch)
            tot = 0.0
            for m in range(0, len(batch), micro):
                mb = batch[m:m + micro]
                L = max(len(p) + len(y) for p, y in mb)
                ids = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                lab = torch.full((len(mb), L), -100, dtype=torch.long)
                for r, (p, y) in enumerate(mb):
                    n = len(p) + len(y)
                    ids[r, :n], att[r, :n] = torch.tensor(p + y), 1
                    lab[r, len(p):n] = torch.tensor(y)
                ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
                with torch.autocast("cuda", dtype=adt):
                    logits = model(input_ids=ids, attention_mask=att).logits
                sel = lab[:, 1:] != -100
                loss = F.cross_entropy(logits[:, :-1][sel].float(), lab[:, 1:][sel], reduction="sum") / n_tok
                scaler.scale(loss).backward()
                tot += float(loss)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(tot)
            if ck and cfg.get("ckpt_every") and len(losses) % cfg["ckpt_every"] == 0 and len(losses) < steps:
                os.makedirs(ck, exist_ok=True)
                torch.save({"params": [p_.detach() for p_ in params], "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "losses": losses, "step": len(losses), "scaler": scaler.state_dict()}, os.path.join(ck, "state.tmp"))
                os.replace(os.path.join(ck, "state.tmp"), os.path.join(ck, "state.pt"))
                print(f"[ckpt] step {len(losses)} を保存", flush=True)
                if cfg.get("on_ckpt"):
                    cfg["on_ckpt"](os.path.join(ck, "state.pt"), len(losses), model)
            if max_steps:
                torch.cuda.synchronize()
                print(f"  step {len(losses)}/{max_steps} loss {tot:.5f} ({time.time() - t0:.1f}s)", flush=True)
                if len(losses) >= max_steps:
                    break
            elif len(losses) % max(1, steps // 20) == 0 or len(losses) == 1:
                print(f"  step {len(losses)}/{steps} loss {np.mean(losses[-10:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if max_steps and len(losses) >= max_steps:
            break
    if max_steps:
        return {"run": cfg["run"], "max_steps": max_steps, "sec": round(time.time() - t0, 1), "losses": losses,
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    if not cfg.get("full"):
        model = model.merge_and_unload()
    model.eval()
    out = Path(models_dir) / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    model.to(dt).save_pretrained(str(out))
    tok.save_pretrained(str(out))
    return {"run": cfg["run"], "rows": len(rows), "counts": counts, "examples": len(enc), "steps": steps, "sec": round(time.time() - t0),
            "loss_first": float(np.mean(losses[:5])), "loss_last": float(np.mean(losses[-5:]))}


def vllm_dir(run: str, models_dir: str, vllm_models_dir: str) -> str:
    """学習済みの重み(テキストだけの構成)を、配布モデルと同じ構成(視覚部を含む config と重み名)に戻して、vLLM が読める形にする。"""
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src, dst = Path(models_dir) / run, Path(vllm_models_dir) / run
    if (dst / "model.safetensors").exists():
        return str(dst)
    base = Path(snapshot_download(BASE, revision=REV))
    dst.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        if f.suffix != ".safetensors" and f.name != "model.safetensors.index.json" and f.is_file():
            shutil.copy(f, dst / f.name)
    full = {}
    for f in sorted(base.glob("*.safetensors")):
        full.update(load_file(str(f)))
    new = {}
    for f in sorted(src.glob("*.safetensors")):
        new.update(load_file(str(f)))
    miss = []
    for k, v in new.items():
        kk = k if k in full else k.replace("model.", "model.language_model.", 1)
        if kk not in full:
            miss.append(k)
            continue
        full[kk] = v.to(full[kk].dtype)
    if miss:
        raise RuntimeError("対応する重み名がない: %s ..." % miss[:5])
    save_file(full, str(dst / "model.safetensors"), metadata={"format": "pt"})
    return str(dst)


def char_f1(pred, golds):
    from collections import Counter

    best = 0.0
    p = Counter(pred)
    for g in golds:
        gc = Counter(g)
        same = sum((p & gc).values())
        if same:
            prec, rec = same / max(1, len(pred)), same / max(1, len(g))
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def evaluate_impl(run: str, c25_src: str, c27_src: str, eval_path: str, models_dir: str, vllm_models_dir: str, k: int = 6, gpu_mem: float = 0.8):
    """評価セットを解き、問いごとの結果と区分ごとの集計を返す。"""
    import re
    import time

    items = [json.loads(l) for l in open(eval_path, encoding="utf-8")]
    ns: dict = {"__name__": "__main__", "json": json, "re": re, "os": os, "time": time, "SEED": 42}
    exec(evidence_c25(c25_src) if run.split("_")[0] in EVIDENCE else c25_src, ns)
    exec(c27_src[c27_src.index("def answer_schema"):c27_src.index("# 検索とリランクが終わった")], ns)
    spec = dict(ns["GENERATOR"])
    if run.startswith("base"):
        spec["model"], spec["revision"] = BASE, REV
    else:
        spec["model"], spec["revision"] = vllm_dir(run, models_dir, vllm_models_dir), None
    spec["gpu_memory_utilization"] = gpu_mem
    gen = ns["VLLMGenerator"](spec)
    t0 = time.time()
    ctxs = [it["contexts"][:k] for it in items]
    prompts = [ns["answer_prompt"](it["question"], c) for it, c in zip(items, ctxs)]
    outs = []
    for s in range(0, len(prompts), 64):
        outs += gen.generate(prompts[s:s + 64], [ns["answer_schema"](c) for c in ctxs[s:s + 64]])
    recs = []
    for it, o in zip(items, outs):
        a, cid = ns["parse_answer"](o)
        an = norm(a or "")
        g = [norm(x) for x in it["answers"]]
        recs.append({"id": it["id"], "kind": it["kind"], "pred": a, "chunk": cid, "em": float(an != "" and an in g),
                     "f1": char_f1(an, g) if an else 0.0, "cite": float(cid in set(it["gold"])), "raw": o[:400]})
    summ = {"sec": round(time.time() - t0), "n": len(recs)}
    for kind in sorted({r["kind"] for r in recs}):
        rs = [r for r in recs if r["kind"] == kind]
        summ[kind] = {m: sum(r[m] for r in rs) / len(rs) for m in ("em", "f1", "cite")} | {"n": len(rs)}
    print(run, json.dumps(summ, ensure_ascii=False), flush=True)
    return {"run": run, "k": k, "summary": summ, "items": recs}


def _update_json(path, d):
    path = Path(path)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(d)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--cond")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--run")
    ap.add_argument("--pool")
    ap.add_argument("--eval-set")
    ap.add_argument("--cells", required=True, help="提出用 notebook の 2 セル(c25, c27)を入れた JSON")
    ap.add_argument("--models", required=True)
    ap.add_argument("--models-vllm")
    ap.add_argument("--out", required=True, help="結果を追記する run_<run>.json")
    ap.add_argument("--max-steps", type=int, help="この回数で学習を打ち切り、重みを保存しない(速度の計測用)")
    args = ap.parse_args()
    cells = json.loads(Path(args.cells).read_text(encoding="utf-8"))
    if args.stage == "train":
        cfg = make_cfg(args.cond, args.seed, args.epochs)
        res = train_impl(cfg, cells["c25"], args.pool, args.models, args.max_steps)
        print("[train]", json.dumps(res, ensure_ascii=False), flush=True)
        _update_json(args.out, {"cfg": cfg, "bench" if args.max_steps else "train": res})
    else:
        res = evaluate_impl(args.run, cells["c25"], cells["c27"], args.eval_set, args.models, args.models_vllm or args.models + "_vllm")
        _update_json(args.out, {"eval": res})


if __name__ == "__main__":
    main()
