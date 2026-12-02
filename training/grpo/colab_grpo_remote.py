"""読み手の強化学習 (GRPO) を Colab の VM の上で動かす。(2026-11-24)

  python colab_grpo_remote.py cfg.json
cfg: init (s3r8 を HF から取ったフォルダ)、data (学習用の jsonl)、filter_n (難しい問いを選ぶ候補の数、0 で選ばない)、hf_repo (保存先の名前) など。
"""
import json
import os
import sys

def parse_answer(raw):
    import re
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid


def norm(s):
    import unicodedata
    return "".join(unicodedata.normalize("NFKC", str(s)).split())


def reward(raw, gold_ans, gold_cid):
    a, c = parse_answer(raw)
    em = float(a is not None and norm(a) != "" and norm(a) == norm(gold_ans))
    ch = float(c == gold_cid)
    return 0.5 * em + 0.5 * ch, em, ch


def train(cfg: dict):
    import math
    import random
    import time

    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    src = cfg["init"]
    tok = AutoTokenizer.from_pretrained(src)
    tok.padding_side = "left"
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    rows = [json.loads(l) for l in open(cfg["data"], encoding="utf-8")]
    data = []
    for r in rows:
        o = json.loads(r["output"])
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        data.append({"ids": tok(text, add_special_tokens=False)["input_ids"], "ans": o["answer"], "cid": o["chunk_id"], "task": r["task"]})
    rng = random.Random(cfg["seed"])
    rng.shuffle(data)
    for i, d in enumerate(data):
        d["idx"] = i
    hold, pool = data[:cfg["hold"]], data[cfg["hold"]:]
    print(f"[data] train {len(pool)} hold {len(hold)} 最長 {max(len(d['ids']) for d in data)} トークン", flush=True)

    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16).cuda()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
    model = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["rank"], lora_dropout=0.0, target_modules=targets, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    pad = tok.pad_token_id if tok.pad_token_id is not None else end_id

    def left_pad(seqs):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s); att[i, L - len(s):] = 1
        return ids.cuda(), att.cuda()

    @torch.no_grad()
    def generate(prompts, n, temp):
        model.eval()
        outs = []
        for lo in range(0, len(prompts), cfg["gen_bs"]):
            chunk = prompts[lo:lo + cfg["gen_bs"]]
            ids, att = left_pad(chunk)
            kw = dict(do_sample=True, temperature=temp, top_p=1.0, top_k=0) if temp > 0 else dict(do_sample=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=cfg["max_new"], num_return_sequences=n,
                                   pad_token_id=pad, eos_token_id=[end_id, tok.eos_token_id], **kw)
            g = g[:, ids.shape[1]:].tolist()
            for s in g:
                cut = next((j + 1 for j, t in enumerate(s) if t in (end_id, tok.eos_token_id)), len(s))
                s = s[:cut]
                while s and s[-1] == pad and pad not in (end_id,):
                    s.pop()
                outs.append(s)
        return outs

    def seq_logps(prompts, comps, ref=False):
        """各補完のトークンの対数確率の和と、トークン数。"""
        seqs = [p + c for p, c in zip(prompts, comps)]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for i, (p, c) in enumerate(zip(prompts, comps)):
            s = p + c
            ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; mask[i, len(p):len(s)] = True
        ids, att, mask = ids.cuda(), att.cuda(), mask.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if ref:
                with model.disable_adapter(), torch.no_grad():
                    logits = model(input_ids=ids, attention_mask=att).logits
            else:
                logits = model(input_ids=ids, attention_mask=att).logits
        lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
        m = mask[:, 1:]
        return (lp * m), m

    def evaluate_hold():
        comps = generate([d["ids"] for d in hold], 1, 0.0)
        rs = [reward(tok.decode(c, skip_special_tokens=True), d["ans"], d["cid"]) for c, d in zip(comps, hold)]
        return {k: float(np.mean([r[i] for r in rs])) for i, k in enumerate(("reward", "em", "ch"))}

    def save(step):
        merged = model.merge_and_unload() if False else None   # 学習を続けるので、LoRA の差分を手で足す
        sd = {}
        base_sd = model.get_base_model().state_dict()
        lora = {k: v for k, v in model.state_dict().items() if "lora_" in k}
        scale = cfg.get("alpha", cfg["rank"]) / cfg["rank"]
        for k, v in base_sd.items():
            if "lora_" in k:
                continue
            kk = k.replace(".base_layer.", ".")
            sd[kk] = v
        for k in list(lora):
            if ".lora_A." in k:
                pre = k.split(".lora_A.")[0]
                A = lora[k].float(); B = lora[pre + ".lora_B." + k.split(".lora_A.")[1]].float()
                wk = pre.replace("base_model.model.", "") + ".weight"
                sd[wk] = (sd[wk].float() + scale * (B @ A)).to(torch.bfloat16)
        full = load_file(os.path.join(src, "model.safetensors"))
        miss = 0
        for k, v in sd.items():
            kk = k if k in full else k.replace("model.", "model.language_model.", 1)
            if kk in full:
                full[kk] = v.to(full[kk].dtype)
            else:
                miss += 1
                print("[save] 対応しない重み:", k, tuple(v.shape), flush=True)
        dst = f"/content/out/{cfg['tag']}_s{step}"
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(src):
            if f != "model.safetensors" and os.path.isfile(os.path.join(src, f)):
                os.system(f"cp '{os.path.join(src, f)}' '{dst}/'")
        save_file(full, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
        print(f"[save] {dst} (対応しない重み {miss})", flush=True)
        if cfg.get("hf_repo"):   # HF に private で上げる (VM は消えるため)
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=os.environ["HF_TOKEN"])
                user = api.whoami()["name"]
                rid = f"{user}/{cfg['hf_repo']}-s{step}"
                api.create_repo(rid, private=True, exist_ok=True)
                api.upload_folder(folder_path=dst, repo_id=rid, commit_message="Upload")
                print(f"[hf] {cfg['hf_repo']}-s{step} を上げた", flush=True)
            except Exception as e:
                print("[hf] 失敗:", repr(e)[:200], flush=True)

    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=os.environ["HF_TOKEN"]) if cfg.get("hf_repo") else None
    state_rid = (api.whoami()["name"] + "/" + cfg["hf_repo"] + "-state") if api else None
    if api:
        api.create_repo(state_rid, private=True, exist_ok=True)

    def hf_get(name):   # 状態リポジトリからファイルを取る (無ければ None)
        if not api:
            return None
        try:
            return hf_hub_download(state_rid, name, token=os.environ["HF_TOKEN"], local_dir="/content/state_dl")
        except Exception:
            return None

    def hf_put(path, name):
        if api:
            for _ in range(3):
                try:
                    api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=state_rid, commit_message=name)
                    return
                except Exception as e:
                    print("[hf] 状態の保存に失敗:", repr(e)[:150], flush=True)
                    time.sleep(10)

    log = []
    fc = hf_get("filter.json")
    if fc and cfg.get("filter_n"):   # 前回の選び出しを使う (VM が回収されたあとの再開)
        f = json.load(open(fc))
        by = {d["idx"]: d for d in data}
        pool, hold = [by[i] for i in f["pool"]], [by[i] for i in f["hold"]]
        print(f"[filter] 前回の選び出しを使う: 学習 {len(pool)}、取り分け {len(hold)}", flush=True)
        cfg["filter_n"] = 0
    if cfg.get("filter_n"):   # 難しい問いだけを残す: 学習前のモデルで 8 回答え、正解したりしなかったりする問い (報酬のばらつきがある問い)
        cand = pool[:cfg["filter_n"]]
        keep = []
        for lo in range(0, len(cand), 32):
            part = cand[lo:lo + 32]
            comps = generate([d["ids"] for d in part], cfg["group"], cfg["temp"])
            for i, d in enumerate(part):
                rs = [reward(tok.decode(c, skip_special_tokens=True), d["ans"], d["cid"])[0] for c in comps[i * cfg["group"]:(i + 1) * cfg["group"]]]
                if 0 < sum(rs) < cfg["group"] and max(rs) - min(rs) > 1e-9:
                    keep.append(d)
            print(f"[filter] {lo + len(part)}/{len(cand)} 残り {len(keep)}", flush=True)
        pool = keep
        hk = []   # 取り分けの問いも、難しいものだけで測る (易しい問いでは差が見えない)
        for lo in range(0, len(hold), 32):
            part = hold[lo:lo + 32]
            comps = generate([d["ids"] for d in part], cfg["group"], cfg["temp"])
            for i, d in enumerate(part):
                rs = [reward(tok.decode(c, skip_special_tokens=True), d["ans"], d["cid"])[0] for c in comps[i * cfg["group"]:(i + 1) * cfg["group"]]]
                if 0 < sum(rs) < cfg["group"] and max(rs) - min(rs) > 1e-9:
                    hk.append(d)
        hold = hk
        print(f"[filter] 学習に使う難しい問い {len(pool)}、取り分けの難しい問い {len(hold)}", flush=True)
        json.dump({"pool": [d["idx"] for d in pool], "hold": [d["idx"] for d in hold]}, open("/content/filter.json", "w"))
        hf_put("/content/filter.json", "filter.json")
    start = 0
    st = hf_get("state.pt")
    if st:   # 前回の続きから: LoRA の重み・最適化の状態・記録
        S = torch.load(st, map_location="cuda", weights_only=False)
        model.load_state_dict(S["lora"], strict=False)
        opt.load_state_dict(S["opt"])
        start, log = S["step"], S["log"]
        print(f"[resume] step {start} から再開", flush=True)
    if start == 0:
        h = evaluate_hold()
        print("[hold] step 0", h, flush=True)
        log.append({"step": 0, "hold": h})
    G, P = cfg["group"], cfg["prompts_per_step"]
    for step in range(start, cfg["steps"]):
        t0 = time.time()
        batch = [pool[(step * P + i) % len(pool)] for i in range(P)]
        comps = generate([d["ids"] for d in batch], G, cfg["temp"])
        prompts = [d["ids"] for d in batch for _ in range(G)]
        rs = [reward(tok.decode(c, skip_special_tokens=True), d["ans"], d["cid"]) for c, d in zip(comps, [d for d in batch for _ in range(G)])]
        R = np.array([r[0] for r in rs]).reshape(P, G)
        adv = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-6)
        adv[R.std(1) < 1e-9] = 0.0
        adv = adv.reshape(-1)
        use = [i for i in range(len(adv)) if abs(adv[i]) > 1e-9 and len(comps[i]) > 0]
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_v, kl_v = 0.0, 0.0
        for lo in range(0, len(use), cfg["micro"]):
            idx = use[lo:lo + cfg["micro"]]
            lp, m = seq_logps([prompts[i] for i in idx], [comps[i] for i in idx])
            with torch.no_grad():
                rlp, _ = seq_logps([prompts[i] for i in idx], [comps[i] for i in idx], ref=True)
            ntok = m.sum(1).clamp_min(1)
            a = torch.tensor([adv[i] for i in idx], device=lp.device, dtype=lp.dtype)
            pg = -(a * lp.sum(1) / ntok)
            d = (rlp - lp) * m                     # k3 推定の KL (元のモデルからの離れ)
            kl = ((torch.exp(d) - d - 1) * m).sum(1) / ntok
            loss = (pg + cfg["kl"] * kl).sum() / max(1, len(use))
            loss.backward()
            loss_v += float(loss); kl_v += float(kl.mean()) * len(idx)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)) if use else 0.0
        if use:
            opt.step()
        rec = {"step": step + 1, "reward": float(R.mean()), "em": float(np.mean([r[1] for r in rs])), "ch": float(np.mean([r[2] for r in rs])),
               "used": len(use), "kl": kl_v / max(1, len(use)), "gn": gn, "len": float(np.mean([len(c) for c in comps])), "sec": time.time() - t0}
        if (step + 1) % cfg["eval_every"] == 0:
            rec["hold"] = evaluate_hold()
        if (step + 1) % cfg["save_every"] == 0 or step + 1 == cfg["steps"]:
            save(step + 1)
        log.append(rec)
        print("[train] " + json.dumps(rec, ensure_ascii=False), flush=True)
        json.dump({"cfg": cfg, "log": log}, open(f"/content/{cfg['tag']}.json", "w"), ensure_ascii=False)
        torch.save({"lora": {k: v for k, v in model.state_dict().items() if "lora_" in k}, "opt": opt.state_dict(), "step": step + 1, "log": log},
                   "/content/state.pt")   # 毎 step、LoRA と最適化の状態を HF に (再開用)
        hf_put("/content/state.pt", "state.pt")
        hf_put(f"/content/{cfg['tag']}.json", "log.json")
    return {"cfg": cfg, "log": log}




if __name__ == "__main__":
    train(json.load(open(sys.argv[1], encoding="utf-8")))
