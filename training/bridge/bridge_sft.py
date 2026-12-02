"""提案 5: 橋渡しの語の抽出器。仮の答え(Step 6.3)のモデルを、橋渡しの語を出すように Qwen3.5-0.8B から LoRA で学習する。

学習データ: colab_abl/data/comp2y・comp2x・comp2num の train(自前の合成 2 段の問い)。新 dev・test の記事と、人手 50 問の正解チャンクを含む問いは外す。
入力: bridge_probe.py の B2 プロンプト(009 の DRAFT_PROMPT_MODE="bridge" と同じ形)。資料は、その問いの検索結果の上位 k 件(k は 6 か 8)。
  橋渡しの語が資料に無いときは、1 段目の正解チャンクが上位 12 件にあればランダムな位置に差し込む。無ければ使わない。
出力: {"answer": 橋渡しの語, "chunk_id": 橋渡しの語を含む資料(1 段目の正解を優先)}。
学習後は vLLM が読める形にして /cache/reader/models_vllm/<name> に置く。評価は bridge_probe.py --only <name> で。

  python training/bridge/bridge_sft.py bridge_main --name bx1
"""
import ast
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bridge_prompt import B2  # noqa: E402
from reader_train_core import ROOT, _vllm_dir, nb_cells, train  # noqa: E402


def lit(x):
    return x if isinstance(x, list) else ast.literal_eval(x)


def build_pairs(seed=0, ks=(6, 8), copies=2):
    ns = {}
    exec(B2, ns)
    answer_prompt = ns["answer_prompt"]
    dev = [json.loads(l) for s in ("dev", "test") for l in open(ROOT / f"colab_abl/devtest/{s}.jsonl", encoding="utf-8")]
    human = [json.loads(l) for l in open(ROOT / "colab_abl/devtest/human50.jsonl", encoding="utf-8")]
    ban_titles = {s["chunk"]["title"] for c in dev for s in c["steps"]}
    ban_chunks = {s["chunk"]["chunk_id"] for c in dev + human for s in c["steps"] if s.get("chunk")}
    rng = random.Random(seed)
    pairs, seen, stat = [], set(), {"rows": 0, "ban": 0, "nobridge": 0, "inserted": 0}
    for f in ("comp2y_train", "comp2x_train", "comp2num_train"):
        for l in open(ROOT / f"colab_abl/data/{f}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            stat["rows"] += 1
            titles, gold = lit(r["titles"]), [int(x) for x in lit(r["gold"])]
            if set(titles) & ban_titles or set(gold) & ban_chunks or r["question"] in seen or not r.get("a_parts"):
                stat["ban"] += 1
                continue
            seen.add(r["question"])
            b, g1 = r["a_parts"][0], gold[0]
            for _ in range(copies):
                k = rng.choice(ks)
                ctx = [dict(chunk_id=c["chunk_id"], title=c["title"], text=c["text"]) for c in r["contexts"][:k]]
                if not any(b in c["text"] or b == c["title"] for c in ctx):
                    g = next((c for c in r["contexts"] if c["chunk_id"] == g1), None)
                    if g is None:
                        stat["nobridge"] += 1
                        continue
                    ctx = ctx[:k - 1]
                    ctx.insert(rng.randrange(len(ctx) + 1), dict(chunk_id=g["chunk_id"], title=g["title"], text=g["text"]))
                    stat["inserted"] += 1
                cid = g1 if any(c["chunk_id"] == g1 for c in ctx) else next(c["chunk_id"] for c in ctx if b in c["text"] or b == c["title"])
                pairs.append((answer_prompt(r["question"], ctx), json.dumps({"answer": b, "chunk_id": cid}, ensure_ascii=False, separators=(",", ":"))))
    rng.shuffle(pairs)
    return pairs, stat


def to_vllm(name: str):
    return _vllm_dir(name)


def bridge_main(name: str = "bx1", epochs: int = 2, lr: float = 2e-4, rank: int = 32, seed: int = 0, dry: bool = False):
    pairs, stat = build_pairs(seed)
    print("学習例", len(pairs), stat)
    if dry:
        print(pairs[0][0][-400:], "\n->", pairs[0][1])
        return
    rel = f"reader/bridge_pairs_{name}.json"
    local = Path("/cache") / rel
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    c25 = next(c for c in nb_cells("rag_improved_v2.ipynb") if c.startswith("# [step7.1 generation-config]"))
    cfg = dict(name=name, epochs=epochs, lr=lr, rank=rank, seed=seed, batch=16, micro=4, max_len=3600, pairs="/cache/" + rel)
    res = train(cfg, c25)
    print(res)
    print("vLLM 形式:", to_vllm(name))
    (ROOT / "tuning_results" / f"bridge_train_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(bridge_main)
