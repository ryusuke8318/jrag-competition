# [step1.3 storage]
# 1) 配布済みデータと選択した検索インデックスをReadトークンで取得する
# 2) Drive をマウントし、作業フォルダ（実行結果の保存先）を作る
import json, os, time
from huggingface_hub import snapshot_download, hf_hub_download


def write_json(path, value):
    # 一時ファイルに書いてから置き換える（途中で止まっても壊れたファイルを残さない）
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def get_secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except ImportError:
        value = os.environ.get(name)   
    except Exception:
        value = None
    if value is None:
        raise RuntimeError("Colab のシークレットに %s がない。左の鍵アイコンから追加し、"
                           "「ノートブックからのアクセス」を有効にすること" % name)
    return value


HF_READ_TOKEN = get_secret("HF_READ_TOKEN")
os.environ["HF_TOKEN"] = HF_READ_TOKEN   # モデルの取得にも使う（トークンなしだと遅く、警告も出る）
# 選択した検索のインデックスのフォルダ名
SELECTED_INDEXES = ([BM25_INDEX] if "bm25" in RETRIEVERS else []) + [EMB_INDICES[name] for name in DENSE_NAMES]

t0 = time.time()
snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=LOCAL_DATA,
                  allow_patterns=["data/chunks/chunks-*.jsonl", "data/ATTRIBUTION.jsonl", "data/LICENSE.md", "index/chunk_offsets.npy"] + ["index/%s/*" % folder for folder in SELECTED_INDEXES],
                  token=HF_READ_TOKEN)
print("[storage] 取得した（%.0f s）" % (time.time() - t0))


try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except ImportError:
    print("[storage] Colab 以外の環境である。DRIVE_ROOT 以下をそのまま使う")
os.makedirs(WORK_DIR, exist_ok=True)

# 選択したインデックスがそろっていて、作成が完了しているか確認する
INDEX_CONFIGS = {}
for folder in SELECTED_INDEXES:
    cfg_path = os.path.join(INDEX_ROOT, folder, "index_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError("index/%s/index_config.json がない。BM25_INDEX・EMB_INDICES を確認すること" % folder)
    with open(cfg_path) as f:
        INDEX_CONFIGS[folder] = json.load(f)
    if INDEX_CONFIGS[folder].get("status") != "complete":
        raise RuntimeError("index/%s は作成が完了していない（status=%s）" % (folder, INDEX_CONFIGS[folder].get("status")))
    print("[storage] index/%s: type=%s status=complete" % (folder, INDEX_CONFIGS[folder].get("type")))
