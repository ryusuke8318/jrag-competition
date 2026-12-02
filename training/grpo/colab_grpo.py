"""読み手の強化学習を回す (2026-11-24)。

  python3 training/grpo/colab_grpo.py start  --tag rl3 --steps 100 --filter-n 2500 [--gpu A100]
  python3 training/grpo/colab_grpo.py status --tag rl3
  python3 training/grpo/colab_grpo.py stop   --tag rl3

- 出発点は HF の s3r8 (Qwen3.5-0.8B-JRAG-Reader-s3r8)。学習データは $JRAG_WORK/reader_rl/rl_nat_mix.jsonl (検索の結果そのままの資料、正解のチャンクが入っている問い)。
- 最初に難しい問い (8 回答えて正解したりしなかったりする問い) だけを選び、その問いで学習する。取り分けの問いも難しいものだけで測る。
- 保存は HF の private リポジトリ <tag>-s<step> (VM は消えるため)。HF のトークンは表に出さずに渡す。
"""
import argparse
import os
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("JRAG_WORK", "work"))   # 手元の作業フォルダ (学習データ rl_nat_mix.jsonl を置く)
JOBS = WORK / "colab_jobs"


def sh(args, timeout=None, check=True):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    print((r.stdout or "")[-2500:], (r.stderr or "")[-1200:], sep="\n")
    if check and r.returncode != 0:
        raise SystemExit(f"失敗: {' '.join(args[:4])} (exit {r.returncode})")
    return r


def start(a):
    JOBS.mkdir(parents=True, exist_ok=True)
    cfg = dict(tag=a.tag, steps=a.steps, lr=a.lr, kl=a.kl, group=8, prompts_per_step=a.prompts, rank=16, temp=1.0, hold=400,
               save_every=a.save_every, eval_every=a.eval_every, seed=0, init="/content/s3r8", data="/content/rl.jsonl",
               gen_bs=a.gen_bs, micro=a.micro, max_new=64, filter_n=a.filter_n, hf_repo=f"Qwen3.5-0.8B-JRAG-Reader-{a.tag}")
    cp = JOBS / f"{a.tag}_cfg.json"
    cp.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    sh(["colab", "new", "-s", a.tag, "--gpu", a.gpu], timeout=900)
    setup = JOBS / f"{a.tag}_setup.py"
    setup.write_text(r'''
import os, subprocess
r = subprocess.run("pip install -q torch==2.8.0 transformers==5.22.2 peft==0.21.2 accelerate safetensors flash-linear-attention huggingface_hub > /tmp/pip.log 2>&1; echo exit=$?; pip uninstall -y -q torchvision torchaudio torchcodec torchao; tail -2 /tmp/pip.log", shell=True, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-300:])
from huggingface_hub import snapshot_download, HfApi
user = HfApi(token=os.environ["HF_TOKEN"]).whoami()["name"]
snapshot_download(repo_id=user + "/" + os.environ["INIT_REPO"], revision=os.environ.get("INIT_REV") or None, local_dir="/content/s3r8", token=os.environ["HF_TOKEN"])
print("s3r8:", sorted(os.listdir("/content/s3r8")))
''', encoding="utf-8")
    token = Path.home().joinpath(".cache/huggingface/token").read_text().strip()
    r = subprocess.run(["colab", "exec", "-s", a.tag, "-f", str(setup), "--timeout", "0", "--env", f"HF_TOKEN={token}",
                        "--env", f"INIT_REPO={a.init_repo}", "--env", f"INIT_REV={a.init_rev}"],
                       capture_output=True, text=True, timeout=3600)
    print((r.stdout or "").replace(token, "***")[-1500:], (r.stderr or "").replace(token, "***")[-600:])
    sh(["colab", "upload", "-s", a.tag, str(WORK / "reader_rl/rl_nat_mix.jsonl"), "/content/rl.jsonl"], timeout=900)
    sh(["colab", "upload", "-s", a.tag, str(HERE / "colab_grpo_remote.py"), "/content/colab_grpo_remote.py"], timeout=300)
    sh(["colab", "upload", "-s", a.tag, str(cp), "/content/cfg.json"], timeout=300)
    launch = JOBS / f"{a.tag}_launch.py"
    launch.write_text('''
import os, subprocess
assert os.environ.get("HF_TOKEN")
p = subprocess.Popen(["python", "/content/colab_grpo_remote.py", "/content/cfg.json"], stdout=open("/content/rl.log", "w"),
                     stderr=subprocess.STDOUT, env=dict(os.environ), start_new_session=True)
print("started pid", p.pid)
''', encoding="utf-8")
    r = subprocess.run(["colab", "exec", "-s", a.tag, "-f", str(launch), "--env", f"HF_TOKEN={token}", "--env", "TOKENIZERS_PARALLELISM=false", "--env", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
                       capture_output=True, text=True, timeout=300)
    print((r.stdout or "").replace(token, "***")[-400:], (r.stderr or "").replace(token, "***")[-400:])


def status(a):
    code = JOBS / f"{a.tag}_status.py"
    code.write_text('''
import os
t = open("/content/rl.log", encoding="utf-8", errors="replace").read() if os.path.exists("/content/rl.log") else "no log"
print("\\n".join(l for l in t.splitlines() if l.startswith(("[data]", "[filter]", "[hold]", "[train]", "[save]", "[hf]", "Traceback")) or "Error" in l)[-3000:])
''', encoding="utf-8")
    sh(["colab", "exec", "-s", a.tag, "-f", str(code)], timeout=300, check=False)


def stop(a):
    sh(["colab", "stop", "-s", a.tag], timeout=300, check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "status", "stop"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--filter-n", type=int, default=2500)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--init-repo", default="Qwen3.5-0.8B-JRAG-Reader-s3r8")
    ap.add_argument("--init-rev", default="3e11fb49a5fa46b033cf0a1c80f989a296b52bdd")
    ap.add_argument("--gen-bs", type=int, default=2)
    ap.add_argument("--micro", type=int, default=2)
    a = ap.parse_args()
    {"start": start, "status": status, "stop": stop}[a.cmd](a)
