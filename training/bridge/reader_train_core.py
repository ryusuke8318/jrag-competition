"""読み手(Qwen3.5-0.8B)を LoRA で追加学習し(RAFT 方式)、評価セットで比べる。調整用で、提出用ではない。

  python training/bridge/reader_train_core.py --stage train --name r1        # 学習(LoRA)→ マージして /cache/reader/models/<name> に保存
  python training/bridge/reader_train_core.py --stage eval  --name r1        # vLLM(提出用 notebook と同じ生成の設定)で評価
  python training/bridge/reader_train_core.py --stage eval  --name base      # 学習なしの同じ評価

- 学習データ: /cache/reader/train_contexts.jsonl(JSQuAD train と JEMHopQA train、文脈は提出用と同じ検索)。
- 入力は、提出用 notebook の answer_prompt(質問、資料)をそのまま使う。出力は {"answer": ..., "chunk_id": ...} の JSON(提出用の出力形式)。
- 文脈の作り方(RAFT): 検索結果の上位 k 件(k は 3〜6 をランダム)。正解のチャンクが入っていなければ、ランダムな位置に差し込む。
  答えの文字列を含む「正解でないチャンク」は、ラベルが食い違うので文脈から外す(負例に関連文書が混ざると崩れる、という RankRAG 検証での知見)。
- 評価: rag_tuning と同じ評価セット(JSQuAD dev 300 問、JEMHopQA dev)。学習に dev は使わない。
"""
import json
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nb_parts import cells as nb_cells_of  
VLLM_WHEEL = "https://github.com/vllm-project/vllm/releases/download/v0.26.0/vllm-0.26.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
BASE = "Qwen/Qwen3.5-0.8B"
REV = "2fc06364715b967f1860aea9cf38778875588b17"


def nb_cells(name):
    return nb_cells_of(name.replace(".ipynb", ""))


def norm(s):
    import unicodedata

    return "".join(unicodedata.normalize("NFKC", s).split())


def build_examples(rows, answer_prompt, rng, k_choices=(3, 4, 5, 6), jem_repeat=3):
    """RAFT 方式の学習例: (プロンプト, 出力 JSON の文字列)。"""
    ex = []
    for r in rows:
        reps = jem_repeat if r["kind"] == "jem" else 1
        ans = r["answers"][0]
        for _ in range(reps):
            k = rng.choice(k_choices)
            gold = set(r["gold"])
            a = norm(ans)
            ctx = []
            for c in r["contexts"]:
                if c["chunk_id"] in gold or not (len(a) >= 2 and a not in ("yes", "no") and a in norm(c["text"])):
                    ctx.append(c)   # 答えを含む「正解でない」チャンクは外す
                if len(ctx) >= k:
                    break
            if not any(c["chunk_id"] == r["target"] for c in ctx):
                tgt = next((c for c in r["contexts"] if c["chunk_id"] == r["target"]), None)
                if tgt is None:
                    continue   # 上位 12 件に正解がないものは、差し込み用の本文がない
                ctx = ctx[:k - 1]
                ctx.insert(rng.randrange(len(ctx) + 1), tgt)
            ctx = [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in ctx]
            ex.append((answer_prompt(r["question"], ctx), json.dumps({"answer": ans, "chunk_id": r["target"]}, ensure_ascii=False, separators=(",", ":"))))
    return ex


def _train_impl(cfg: dict, c25_src: str):
    import math
    import os
    import random
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_TOKEN"] = next(os.environ[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_READ_TOKEN") if os.environ.get(k))
    ns: dict = {}
    exec(c25_src, ns)   # 提出用 notebook のセル 25(answer_prompt)
    rows = [json.loads(l) for l in open("/cache/reader/train_contexts.jsonl", encoding="utf-8")]
    if cfg.get("jem_only"):
        rows = [r for r in rows if r["kind"] == "jem"]
    random.seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if cfg.get("pairs"):   # 事前に作った (プロンプト, 出力) の組 (橋渡しの語の抽出器など)
        examples = [tuple(x) for x in json.load(open(cfg["pairs"], encoding="utf-8"))]
    else:
        examples = build_examples(rows, ns["answer_prompt"], rng, jem_repeat=cfg.get("jem_repeat", 3))
    print(f"[data] 行 {len(rows)} -> 学習例 {len(examples)}", flush=True)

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

    dt = torch.float16 if cfg.get("fp16") else torch.bfloat16   
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.get("fp16")))
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, dtype=dt).cuda()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
    model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=2 * cfg["rank"], lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    bsz, epochs = cfg["batch"], cfg["epochs"]
    steps = epochs * math.ceil(len(enc) / bsz)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    t0, losses, s = time.time(), [], 0
    micro = cfg["micro"]
    for ep in range(epochs):
        perm = np.random.default_rng(cfg["seed"] + ep).permutation(len(enc)).tolist()
        for i in range(0, len(perm), bsz):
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
                with torch.autocast("cuda", dtype=dt):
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
            if cfg.get("max_steps") and len(losses) >= cfg["max_steps"]:
                break
        if cfg.get("max_steps") and len(losses) >= cfg["max_steps"]:
            break
            s += 1
            if s % max(1, steps // 20) == 0 or s == 1:
                print(f"  step {s}/{steps} loss {np.mean(losses[-10:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
    model = model.merge_and_unload()
    model.eval()
    out = f"/cache/reader/models/{cfg['name']}"
    os.makedirs(out, exist_ok=True)
    model = model.to(dt)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    try:
        from transformers import AutoProcessor

        AutoProcessor.from_pretrained(BASE, revision=REV).save_pretrained(out)
    except Exception as e:  # noqa: BLE001
        print("processor を保存できなかった(テキストだけなら不要):", str(e)[:100])
    return {"name": cfg["name"], "examples": len(enc), "steps": steps, "sec": round(time.time() - t0), "loss_first": float(np.mean(losses[:5])), "loss_last": float(np.mean(losses[-5:]))}


train = _train_impl
train_t4 = _train_impl


def _vllm_dir(name: str) -> str:
    """学習済みの重み(テキストだけの Qwen3_5ForCausalLM)を、配布モデルと同じ構成(視覚部を含む config と重み名)に戻して、vLLM が読める形にする。"""
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src, dst = Path(f"/cache/reader/models/{name}"), Path(f"/cache/reader/models_vllm/{name}")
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


def evaluate(name: str, improved_cells: list[str], ks: list[int], ctx_path: str = "/cache/gen_contexts.json"):
    import os
    import re
    import time

    os.environ["HF_TOKEN"] = next(os.environ[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_READ_TOKEN") if os.environ.get(k))
    data = json.loads(Path(ctx_path).read_text())
    items, contexts = data["items"], data["contexts"]
    ns: dict = {"__name__": "__main__", "json": json, "re": re, "os": os, "time": time}
    c25 = next(c for c in improved_cells if c.startswith("# [step7.1 generation-config]"))
    c27 = next(c for c in improved_cells if c.startswith("# [step7.2 generator]"))
    exec(c25, ns)
    exec(c27[c27.index("def answer_schema"):c27.index("# 検索とリランクが終わった")], ns)
    spec = dict(ns["GENERATOR"])
    if name != "base":
        spec["model"], spec["revision"] = _vllm_dir(name), None
    spec["gpu_memory_utilization"] = 0.6
    if spec.get("revision") is None:   # VLLMGenerator は revision を渡すので、ローカルのパスでは None を許す
        pass
    gen_obj = ns["VLLMGenerator"](spec)
    res = {}
    for k in ks:
        t0 = time.time()
        ctxs = [contexts[it["id"]][:k] for it in items]
        prompts = [ns["answer_prompt"](it["question"], c) for it, c in zip(items, ctxs)]
        outs = []
        for s in range(0, len(prompts), 20):
            b = slice(s, s + 20)
            outs += gen_obj.generate(prompts[b], [ns["answer_schema"](c) for c in ctxs[b]])
        rows = {"jsquad": [], "jem": []}
        parsed = nulls = 0
        lens = []
        for it, c, o in zip(items, ctxs, outs):
            a, cid = ns["parse_answer"](o)
            parsed += a is not None
            nulls += cid is None
            lens.append(len(a or ""))
            g = [norm(x) for x in it["answers"]]
            an = norm(a or "")
            titles = {x["chunk_id"]: x["title"] for x in c}
            cite = float(cid in set(it["gold"])) if it["kind"] == "jsquad" else float(cid in titles and titles[cid] in set(it["gold_titles"]))
            rows[it["kind"]].append({"em": float(an != "" and an in g), "contains": float(an != "" and any(x in an or an in x for x in g)), "cite": cite})
        r = {"parsed": parsed / len(items), "chunk_null": nulls / len(items), "ans_len_mean": sum(lens) / len(lens), "ans_len_max": max(lens), "sec": round(time.time() - t0)}
        for kind, rs in rows.items():
            for key in ("em", "contains", "cite"):
                r[f"{kind}.{key}"] = sum(x[key] for x in rs) / max(1, len(rs))
        res[f"k={k}"] = r
        print(name, k, {a: round(b, 3) for a, b in r.items()}, flush=True)
    return {"name": name, "results": res}


def main(stage: str = "train", name: str = "r1", epochs: int = 2, lr: float = 2e-4, rank: int = 32, seed: int = 0, jem_repeat: int = 3,
         jem_only: bool = False, ks: str = "3,4,6", t4: bool = False, max_steps: int = 0, micro: int = 4, ctx_name: str = "gen_contexts", tag: str = ""):
    v2 = nb_cells("rag_improved_v2.ipynb")
    c25 = next(c for c in v2 if c.startswith("# [step7.1 generation-config]"))
    out = ROOT / "tuning_results"
    out.mkdir(exist_ok=True)
    if stage == "train":
        cfg = dict(name=name, epochs=epochs, lr=lr, rank=rank, seed=seed, batch=16, micro=micro, max_len=3600, jem_repeat=jem_repeat, jem_only=jem_only, fp16=t4, max_steps=max_steps)
        res = (train_t4 if t4 else train)(cfg, c25)
        (out / f"reader_train_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(res)
    else:
        res = evaluate(name, v2, [int(k) for k in ks.split(",")], f"/cache/{ctx_name}.json")
        (out / f"reader_eval_{name}{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print("保存:", out / f"reader_eval_{name}{tag}.json")


def to_vllm_only(name: str):
    return _vllm_dir(name)


def convert(name: str = "bx1"):
    # 学習済みの重み(/cache/reader/models/<name>)を vLLM が読める形にする。例: python training/bridge/reader_train_core.py convert --name bx1
    print("vLLM 形式:", to_vllm_only(name))


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main, convert)
