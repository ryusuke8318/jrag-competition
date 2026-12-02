"""2 段目専用のリランカー pr4 の学習。cl-nagoya/ruri-v3-reranker-310m の全パラメータを BCE で学習する。HF のトークンは要らない。

  python train_pr4.py [作業 dir]    # 既定 /cache/work/pr4。pr4_train.jsonl・pr4_hold.jsonl (build_pr4.py の出力) を読み、pr4_model に保存

- データは「組」の並び (1 問 = 正解のビーム 1 組 + 外れのビーム最大 2 組。外れのビームの候補はすべてラベル 0)。
- 1 問分の (問い, 文書) の組をまとめて 1 回で通し、重みの合計で割った BCE にする。組ごとに平均すると、候補が少ない外れの組の
  1 件が重くなり、正解が薄まるため。
- 元の ruri を壊さないよう、学習率 1e-5・1 エポックだけ。提出では単独で使わず、元のモデルと重みを平均して使う (pr4s2 = 元 0.8 + pr4 0.2)。
- 確かめる指標 (確認用の問): beam_top1 = 全ビームの候補をまとめて正解が 1 位になる割合。bad_max>pos = 外れのビームの最高点が
  正解の点を上回った問の割合。top1 = 正解のビームの中での 1 位率。最後に、元のモデルと平均したとき (0.2・0.3・0.5) の成績も出す。
- 環境変数 PR4_MAX_ITEMS で学習する問の数を絞れる (動作確認用)。
"""
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL, REV = "cl-nagoya/ruri-v3-reranker-310m", "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1"
MAX_LEN = 512
LR = float(os.environ.get("PR4_LR", "1e-5"))
EPOCHS = int(os.environ.get("PR4_EPOCHS", "1"))
POS_W = float(os.environ.get("PR4_POS_W", "4.0"))   # 1 問およそ 22 候補に正解 1 件。pr2 と同じくらいの正解の比重になる重み
ITEMS = 4   # 1 step の問い数


def pair_scores(model, tok, queries, docs, bs=64):
    out = []
    amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    for i in range(0, len(docs), bs):
        t = tok(queries[i:i + bs], docs[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=amp):
            out.append(model(**t).logits.float()[:, 0])
    return torch.cat(out)


def scores(model, tok, query, docs, bs=64):
    return pair_scores(model, tok, [query] * len(docs), docs, bs=bs)


@torch.inference_mode()
def evaluate(model, tok, hold):
    model.eval()
    top1 = beam1 = badwin = nbad = 0
    pos_s, bad_s = [], []
    for x in hold:
        g0 = x["groups"][0]
        s0 = scores(model, tok, g0["query"], g0["docs"]).cpu()
        p = float(s0[0])
        in_beam = float(s0[1:].max()) if len(s0) > 1 else -1e9
        bad = [float(scores(model, tok, g["query"], g["docs"]).max()) for g in x["groups"][1:]]
        top1 += p > in_beam
        beam1 += p > max([in_beam] + bad)
        if bad:
            nbad += 1
            badwin += max(bad) > p
            bad_s.append(max(bad))
        pos_s.append(p)
    model.train()
    n = len(hold)
    return {"top1": round(top1 / n, 4), "beam_top1": round(beam1 / n, 4), "bad_max>pos": round(badwin / max(1, nbad), 4),
            "pos_mean": round(sum(pos_s) / n, 3), "badmax_mean": round(sum(bad_s) / max(1, len(bad_s)), 3)}


def main(w):
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if torch.cuda.get_device_capability()[0] < 8:
        print("[info] T4で動作確認", flush=True)
    train = [json.loads(l) for l in open(os.path.join(w, "pr4_train.jsonl"), encoding="utf-8")]
    hold = [json.loads(l) for l in open(os.path.join(w, "pr4_hold.jsonl"), encoding="utf-8")]
    if os.environ.get("PR4_MAX_ITEMS"):   # 動作確認用に絞る
        n = int(os.environ["PR4_MAX_ITEMS"])
        train, hold = train[:n], hold[:max(20, n // 10)]
    print("train", len(train), "hold", len(hold), "LR", LR, "EPOCHS", EPOCHS, "POS_W", POS_W, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REV).cuda()
    base_sd = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}   # 最後に重み平均の成績を出すための控え
    print("[eval] before:", evaluate(model, tok, hold), flush=True)
    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(train) / ITEMS)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    rng, t0, n, losses = random.Random(0), time.time(), 0, []
    model.train()
    for ep in range(EPOCHS):
        rng.shuffle(train)
        for i in range(0, len(train), ITEMS):
            batch = train[i:i + ITEMS]
            tot = 0.0
            for x in batch:   # 1 問 (最大 3 組) をまとめて 1 回で逆伝播する
                qs = [g["query"] for g in x["groups"] for _ in g["docs"]]
                ds = [d for g in x["groups"] for d in g["docs"]]
                y = torch.tensor([lb for g in x["groups"] for lb in g["labels"]], dtype=torch.float32, device="cuda")
                s = pair_scores(model, tok, qs, ds)
                wt = torch.where(y > 0, torch.full_like(y, POS_W), torch.ones_like(y))
                l1 = (F.binary_cross_entropy_with_logits(s, y, weight=wt, reduction="sum") / wt.sum()) / len(batch)
                l1.backward()
                tot += float(l1.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(tot)
            n += 1
            if n % 50 == 0 or n == 1:
                print(f"  ep {ep} step {n}/{steps} loss {sum(losses[-50:]) / len(losses[-50:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
            if n % 300 == 0:
                print(f"[eval] step {n}:", evaluate(model, tok, hold), flush=True)
        print(f"[eval] after ep {ep}:", evaluate(model, tok, hold), flush=True)
    d = os.path.join(w, "pr4_model")
    pr4_sd = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
    model.half().save_pretrained(d)   
    tok.save_pretrained(d)
    model.float()
    for a in (0.2, 0.3, 0.5):   # 本番と同じ使い方 (ruri と重みを平均) の成績
        model.load_state_dict({k: (1.0 - a) * base_sd[k].float() + a * pr4_sd[k].float() if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd})
        print(f"[eval] soup pr4={a}:", evaluate(model, tok, hold), flush=True)
    open(os.path.join(w, "DONE"), "w").write(d)
    print("[done] model", d, sorted(os.listdir(d)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/cache/work/pr4")
