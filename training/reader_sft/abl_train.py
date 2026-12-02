"""データセット比較実験(docs/experiment_plan_data_ablation.md)の学習と評価。調整用で、提出用ではない。

  python training/reader_sft/abl_train.py                       # 4 条件 × seed 0,1 を順に学習 → 評価
  python training/reader_sft/abl_train.py --runs A:0,B:0        # 一部だけ
  python training/reader_sft/abl_train.py --stage eval --runs base:0   # 学習なしの評価
  # r9: r6 から、2 段の直列の例(serial3)と元の例 1,500 件を 1 エポック
  python training/reader_sft/abl_train.py --runs P:1 --stage train --epochs 1 --lr 1e-4 \
      --init /cache/abl/models_vllm/P_s1_e2 --replay 1500 --extra ../serial3/examples.jsonl --exclude-titles ../serial2/exclude_titles_p.json --tag r9

- 学習と評価の本体は reader/abl_core.py(Colab でも同じものを使う)。
- 学習データ: reader/abl_prep.py が作る /cache/abl/train_pool.jsonl。条件ごとに、総数 5,480 例(JEMHopQA は 3 回繰り返して数える)にそろえる。
    A: JSQuAD + JEMHopQA / B・C・D: A の JSQuAD のうち 1,500 例を、2 段の合成問題・JaQuAD・auto-wiki-qa に置き換える。
- 文脈(RAFT 方式): 検索結果の上位 k 件(k は 3〜6 をランダム)。根拠のチャンクが入っていなければランダムな位置に差し込む。
    2 段の問い(JEMHopQA・合成問題)は、たどる記事すべての根拠チャンクを入れる。答えを含む「正解でない」チャンクは外す。
- 評価: /cache/abl/eval_set.jsonl を、提出用 notebook(rag_final_exam_001.ipynb)と同じプロンプト・生成設定・出力形式で解く。渡す件数は 6。
- 結果: tuning_results/abl/run_<条件>_s<seed>.json(設定、学習の記録、評価の集計、問いごとの結果)。
"""
import json
import sys
from pathlib import Path

import os


from abl_core import BASE, CONDITIONS, REV, evaluate_impl, make_cfg, train_impl  

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JRAG_WORK", "/cache/work"))   # 作業フォルダ (Colab では Google Drive 上の /cache/work)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nb_parts import cells as nb_cells_of  
VLLM_WHEEL = "https://github.com/vllm-project/vllm/releases/download/v0.26.0/vllm-0.26.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"


def train(cfg: dict, c25_src: str):
    res = train_impl(cfg, c25_src, "/cache/abl/" + cfg.get("pool", "train_pool.jsonl"), "/cache/abl/models")
    return res


def evaluate(run: str, c25_src: str, c27_src: str, k: int = 6):
    res = evaluate_impl(run, c25_src, c27_src, "/cache/abl/eval_set.jsonl", "/cache/abl/models", "/cache/abl/models_vllm", k)
    return res


def main(runs: str = "A:0,B:0,C:0,D:0,A:1,B:1,C:1,D:1", stage: str = "all", epochs: int = 1, lr: float = 2e-4, rank: int = 32, k: int = 6,
         extra: str = "", exclude_titles: str = "", tag: str = "", init: str = "", replay: int = -1):
    # extra / exclude_titles: /cache/abl/ からの相対パス(鎖の学習例と held-out の記事名)。tag は run 名の末尾
    cells = nb_cells_of("rag_final_exam_001")
    c25 = next(c for c in cells if c.startswith("# [step7.1 generation-config]"))
    c27 = next(c for c in cells if c.startswith("# [step7.2 generator]"))
    out = ROOT / "tuning_results" / "abl"
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for spec in runs.split(","):
        cond, seed = spec.split(":")
        cfg = make_cfg(cond, seed, epochs, lr, rank, tag or None)
        if extra:
            cfg["extra"] = "/cache/abl/" + extra
        if exclude_titles:
            cfg["exclude_titles"] = "/cache/abl/" + exclude_titles
        if init:   # 例: --init P_s1_e2(r6)から続けて学習
            cfg["init"] = init
        if replay >= 0:
            cfg["replay"] = replay
        plan.append(cfg)
    results = {c["run"]: {"cfg": c} for c in plan}
    if stage in ("all", "train"):
        for c in [c for c in plan if c["cond"] in CONDITIONS]:   # Colab の 1 台で順に学習する
            run = c["run"]
            try:
                results[run]["train"] = train(c, c25)
                print("[train]", run, results[run]["train"], flush=True)
            except Exception as e:  
                results[run]["train_error"] = repr(e)[:500]
                print("[train] 失敗", run, repr(e)[:300], flush=True)
    if stage in ("all", "eval"):
        for run in [run for run, r in results.items() if "train_error" not in r]:
            try:
                results[run]["eval"] = evaluate(run, c25, c27, k)
            except Exception as e: 
                results[run]["eval_error"] = repr(e)[:500]
                print("[eval] 失敗", run, repr(e)[:300], flush=True)
    for run, r in results.items():
        path = out / f"run_{run}.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        old.update(r)
        path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
        s = r.get("eval", {}).get("summary")
        print("[save]", path.name, json.dumps(s, ensure_ascii=False) if s else "")


if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _cli import run
    run(main)
