"""学習・データ作りのスクリプトを Colab CLI (colab コマンド) で Colab の VM に送って動かす。

  python3 training/colab_run.py start  -s jrag --gpu T4          # VM を作り、Drive をつなぎ、依存と配布データを入れ、training/ を送る
  python3 training/colab_run.py run    -s jrag -- data/make_devtest.py --n-serial 150 --n-merge 60
  python3 training/colab_run.py run    -s jrag -- reader_sft/abl_train.py --runs P:1 --stage train --epochs 2
  python3 training/colab_run.py status -s jrag                   # ログの末尾
  python3 training/colab_run.py fetch  -s jrag /cache/work/colab_abl/devtest/dev.jsonl work/colab_abl/devtest/dev.jsonl
  python3 training/colab_run.py stop   -s jrag

- 作業の保存先 /cache は Google Drive (マイドライブ/jrag_cache) へのリンク。VM を作り直しても、前の段の出力を次の段で読める。
  各スクリプトの作業フォルダ (JRAG_WORK) は /cache/work、配布データ (チャンクとインデックス) は /cache/rag_data。
- HF のトークンは、手元の ~/.cache/huggingface/token を環境変数 HF_TOKEN で渡す (ファイルには書かない。表示では伏せる)。
- run はバックグラウンドで動かし、ログを /cache/logs/<session>.log に書く。長い学習も colab のタイムアウトに縛られない。
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_REPO = "bumbuboon/llm-course-final-2026"   # 配布のデータとインデックス
PIP = ("torch==2.8.0 transformers==5.22.2 peft==0.21.2 accelerate safetensors huggingface_hub flash-linear-attention "
       "numpy pandas pyarrow sentencepiece protobuf sudachipy sudachidict_core rank_bm25")


def token():
    p = Path.home() / ".cache/huggingface/token"
    return p.read_text().strip() if p.exists() else ""


def sh(args, timeout=None, check=True, secret=""):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    out = ((r.stdout or "")[-3000:] + "\n" + (r.stderr or "")[-1500:])
    print(out.replace(secret, "***") if secret else out)
    if check and r.returncode != 0:
        raise SystemExit(f"失敗: {' '.join(args[:4])} (exit {r.returncode})")
    return r


def vm_exec(session, code, timeout=3600, env=None):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
    args = ["colab", "exec", "-s", session, "-f", f.name, "--timeout", "0"]
    tok = token()
    for k, v in {"HF_TOKEN": tok, **(env or {})}.items():
        args += ["--env", f"{k}={v}"]
    return sh(args, timeout=timeout, check=False, secret=tok)


SETUP = r'''
import os, subprocess
os.makedirs("/content/drive/MyDrive/jrag_cache", exist_ok=True)
if not os.path.islink("/cache"):
    os.symlink("/content/drive/MyDrive/jrag_cache", "/cache")
for d in ("work", "logs", "rag_data"):
    os.makedirs("/cache/" + d, exist_ok=True)
r = subprocess.run("pip install -q %(pip)s > /tmp/pip.log 2>&1; echo pip exit=$?; pip uninstall -y -q torchao torchvision torchaudio", shell=True, capture_output=True, text=True)
print(r.stdout[-400:])
from huggingface_hub import snapshot_download
if not os.path.exists("/cache/rag_data/index"):
    snapshot_download(repo_id="%(repo)s", repo_type="dataset", local_dir="/cache/rag_data", token=os.environ.get("HF_TOKEN") or None, max_workers=4)
print("rag_data:", sorted(os.listdir("/cache/rag_data")))
'''


def start(a):
    sh(["colab", "new", "-s", a.session] + (["--gpu", a.gpu] if a.gpu != "CPU" else []), timeout=900)
    sh(["colab", "drivemount", "-s", a.session], timeout=900)
    vm_exec(a.session, SETUP % {"pip": PIP, "repo": DATA_REPO}, timeout=4 * 3600)
    files = [p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py", ".ipynb") and "__pycache__" not in p.parts]
    for p in files:
        sh(["colab", "upload", "-s", a.session, str(p), "/content/jrag/training/" + p.relative_to(HERE).as_posix()], timeout=600)
    print("送ったファイル", len(files))


def run(a):
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    script, rest = cmd[0], cmd[1:]
    code = f'''
import os, subprocess
d = os.path.dirname("/content/jrag/training/{script}")
env = dict(os.environ, JRAG_WORK="/cache/work", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
p = subprocess.Popen(["python", os.path.basename("{script}")] + {rest!r}, cwd=d, env=env, start_new_session=True,
                     stdout=open("/cache/logs/{a.session}.log", "a"), stderr=subprocess.STDOUT)
print("started pid", p.pid)
'''
    vm_exec(a.session, code, timeout=300)


def status(a):
    vm_exec(a.session, f'''
import os
p = "/cache/logs/{a.session}.log"
print(open(p, encoding="utf-8", errors="replace").read()[-{a.tail}:] if os.path.exists(p) else "no log")
''', timeout=300)


def fetch(a):
    Path(a.local).parent.mkdir(parents=True, exist_ok=True)
    sh(["colab", "download", "-s", a.session, a.remote, a.local], timeout=1800)


def stop(a):
    sh(["colab", "stop", "-s", a.session], timeout=300, check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("start", "run", "status", "fetch", "stop"):
        sp = sub.add_parser(name)
        sp.add_argument("-s", "--session", default="jrag")
        if name == "start":
            sp.add_argument("--gpu", default="T4", help="T4 / L4 / A100 / CPU")
        if name == "status":
            sp.add_argument("--tail", type=int, default=3000)
        if name == "fetch":
            sp.add_argument("remote")
            sp.add_argument("local")
        if name == "run":
            sp.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <training/ からのスクリプトのパス> <引数...>")
    a = ap.parse_args()
    {"start": start, "run": run, "status": status, "fetch": fetch, "stop": stop}[a.action](a)
