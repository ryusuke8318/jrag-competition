# [tune.1 data] 質問ファイルは読まない。チャンクの取り出し(get_chunks)とタイトル索引だけを用意する
import numpy as np
import torch   # 埋め込み・リランカーのセルが使う(提出用 notebook では環境確認のセルで読み込んでいる)

CHUNK_FILES = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))
OFFSETS_PATH = os.path.join(INDEX_ROOT, "chunk_offsets.npy")
CHUNK_OFFSETS = np.load(OFFSETS_PATH)
N_CHUNKS = len(CHUNK_OFFSETS)
_handles = {}


def get_chunks(chunk_ids):
    out = []
    for cid in chunk_ids:
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        fh = _handles[name]
        fh.seek(int(offset))
        out.append(json.loads(fh.read(int(length))))
    return out


# タイトル -> chunk_id の一覧(全チャンクを 1 回読む。数分かかるので Drive に保存して使い回す)
TITLE_INDEX_PATH = WORK_DIR + "/tuning_title_index.json"
if os.path.exists(TITLE_INDEX_PATH):
    with open(TITLE_INDEX_PATH, encoding="utf-8") as f:
        TITLE_INDEX = json.load(f)
else:
    TITLE_INDEX = {}
    t0 = time.time()
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                TITLE_INDEX.setdefault(row["title"], []).append(row["chunk_id"])
    write_json(TITLE_INDEX_PATH, TITLE_INDEX)
    print("[data] タイトル索引を作った（%.0f s）" % (time.time() - t0))
print("[data] チャンク %d / タイトル %d" % (N_CHUNKS, len(TITLE_INDEX)))
