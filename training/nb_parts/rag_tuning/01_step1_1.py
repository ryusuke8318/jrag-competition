# [step1.1 config]
# =====================================================================
# 1. 検索の組み合わせと実行名
# =====================================================================
# ここだけ変更すれば単体・任意の組み合わせで実行できる。
RETRIEVERS = ["bm25", "ruri", "bge", "qwen"]             # 選択肢: "bm25", "ruri", "bge", "qwen"（独自の埋め込み検索を加えた場合はその名前）
# 例: ["qwen"] / ["ruri", "bge"] / ["bm25", "ruri", "bge", "qwen"]
RUN_ID = "tuning"

# =====================================================================
# 2. インデックス
# =====================================================================
BM25_INDEX = "bm25-sudachi-c"     # index/ 直下のフォルダ名
EMB_INDICES = {"ruri": "ruri-v3-310m", "bge": "bge-m3", "qwen": "qwen3-embedding-0.6b"}

# =====================================================================
# 3. モデル
# =====================================================================
# 質問の埋め込みに使う設定。デフォルト値は配布インデックスの index_config.json と同じ。
# 注意: model・revision・pooling・normalize・trust_remote_code は、文書ベクトルを作ったときと同じにすること。
#       違ってもエラーにはならず、検索精度だけが大きく下がる。
#       文書ベクトルを別の設定で作り直した場合は、EMB_INDICES をそのインデックスに変え、ここも合わせる。
#       query_prefix・max_length は質問側だけの設定なので、変えて試せる。
# index_config.json と食い違う項目は [step3.2 embedding] で表示する。
EMBED_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-310m",
        "revision": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
        "query_prefix": "検索クエリ: ",
        "pooling": "mean",            # "mean" | "cls" | "last"
        "normalize": True,            # True: L2 正規化（内積 = コサイン類似度）
        "max_length": 8192,
        "trust_remote_code": False,
    },
    "bge": {
        "model": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "query_prefix": "",
        "pooling": "cls",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
    "qwen": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "query_prefix": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "pooling": "last",
        "normalize": True,
        "max_length": 8192,
        "trust_remote_code": False,
    },
}
EMBED_BATCH_SIZE = 1              # 質問埋め込みのバッチサイズ（T4の長い質問にも配慮）
DENSE_QUERY_BATCH_SIZE = 32       # 行列検索時にまとめて処理する質問数

# リランカーの設定。kind は計算方法: "cross_encoder"（Ruri・BGE）| "qwen3"（Qwen3-Reranker の yes / no 判定）
RERANKER_CONFIGS = {
    "ruri": {
        "model": "cl-nagoya/ruri-v3-reranker-310m",
        "revision": "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    "bge": {
        "model": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "kind": "cross_encoder",
        "max_length": 512,
        "batch_size": 4,
    },
    "qwen": {
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "kind": "qwen3",
        "instruction": "Given a web search query, retrieve relevant passages that answer the query",
        "max_length": 1024,           # 指示文と書式の分だけ長くなるため、Ruri・BGE より長くする
        "batch_size": 4,
    },
}
USE_RERANKER = True              # False: 統合結果の上位をそのまま使う
RERANKER_NAME = "ruri"            # USE_RERANKER = True のときに使うリランカー: "ruri" | "bge" | "qwen"。
                                  # ["ruri", "qwen"] のようにリストにすると、複数のリランカーの順位を加重平均で統合する
RERANKER_WEIGHTS = {"ruri": 1.0, "bge": 1.0, "qwen": 1.0}   # 複数のリランカーを使うときの重み(単独なら無視)

DEVICE = "auto"                   # 検索側のモデルの置き場所: "auto" | "cuda" | "cpu"

# =====================================================================
# 4. 検索と生成のパラメータ
# =====================================================================
FUSION = "rrf"                    # 複数の検索結果の統合方法: "rrf"（等重み）| "wrrf"（FUSION_WEIGHTS で重み付け）
BM25_K1 = 1.2
BM25_B = 0.75
BM25_TOP_K = 100                  # BM25 の候補数
RURI_TOP_K = 100                  # Ruri の候補数
BGE_TOP_K = 100                   # BGE-M3 の候補数
QWEN_TOP_K = 100                  # Qwen の候補数
# 検索名ごとの候補数。独自の埋め込み検索を加えた場合は、ここにも同じ名前で候補数を加える
RETRIEVER_TOP_K = {"bm25": BM25_TOP_K, "ruri": RURI_TOP_K, "bge": BGE_TOP_K, "qwen": QWEN_TOP_K}
RRF_K = 60
FUSION_WEIGHTS = {"bm25": 1.0, "ruri": 1.0, "bge": 1.0, "qwen": 1.0}   # FUSION = "wrrf" のときの検索ごとの重み
FUSED_TOP_K = 100                 # 統合後に残す件数
RERANK_CANDIDATES = 50            # リランクにかける件数（統合結果の上位から）
CONTEXT_TOP_K = 6                # 生成モデルに渡すチャンク数

# =====================================================================
# 5. データの取得元・結果の保存先と実行範囲
# =====================================================================
HF_REPO = "bumbuboon/llm-course-final-2026"   # データとインデックスを置いた Hugging Face のデータセット
HF_REVISION = "main"              # データセットのブランチ
LOCAL_DATA = "/content/rag_data"  # データとインデックスの取得先（Colab のローカルディスク）
DRIVE_ROOT = "/content/drive/MyDrive"
WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_work"       # 自分の作業フォルダ（Drive）
QUESTION_LIMIT = None             # 例: 10 にすると先頭10問だけ実行する（動作確認用）

# =====================================================================
# ここから下は派生値。編集不要。
# =====================================================================
CHUNKS_DIR = LOCAL_DATA + "/data/chunks"
QUESTIONS_PATH = WORK_DIR + "/questions.json"
INDEX_ROOT = LOCAL_DATA + "/index"   # 配布済みインデックスの取得先
DENSE_NAMES = [name for name in RETRIEVERS if name != "bm25"]
RUN_DIR = WORK_DIR + "/" + RUN_ID
RERANKER_NAMES = [RERANKER_NAME] if isinstance(RERANKER_NAME, str) else list(RERANKER_NAME)
if USE_RERANKER:
    _bad = [n for n in RERANKER_NAMES if n not in RERANKER_CONFIGS]
    if not RERANKER_NAMES or _bad or len(set(RERANKER_NAMES)) != len(RERANKER_NAMES):
        raise ValueError("RERANKER_NAME は RERANKER_CONFIGS にある名前を重複なく指定すること: %r" % (RERANKER_NAME,))
RERANKER = ({n: RERANKER_CONFIGS[n] for n in RERANKER_NAMES} if len(RERANKER_NAMES) > 1 else RERANKER_CONFIGS[RERANKER_NAMES[0]]) if USE_RERANKER else None
if FUSION not in ("rrf", "wrrf"):
    raise ValueError('FUSION は "rrf" か "wrrf" にすること: %r' % FUSION)

# RETRIEVERS の確認: 空・重複は禁止。埋め込み検索は、同じ名前の設定が3つの辞書にそろっている必要がある
if not RETRIEVERS:
    raise ValueError("RETRIEVERS が空である。使う検索を1つ以上指定すること")
_duplicates = sorted({name for name in RETRIEVERS if RETRIEVERS.count(name) > 1})
if _duplicates:
    raise ValueError("RETRIEVERS に同じ名前が重複している: %s" % _duplicates)
for name in RETRIEVERS:
    _tables = {"RETRIEVER_TOP_K": RETRIEVER_TOP_K} if name == "bm25" else {
        "EMB_INDICES": EMB_INDICES, "EMBED_CONFIGS": EMBED_CONFIGS, "RETRIEVER_TOP_K": RETRIEVER_TOP_K}
    _missing = [table for table, values in _tables.items() if name not in values]
    if _missing:
        raise ValueError("RETRIEVERS の %r の設定が %s にない。同じ名前で設定を加えること"
                         % (name, "・".join(_missing)))


print("RUN_ID     :", RUN_ID, "->", RUN_DIR)
print("RETRIEVERS :", RETRIEVERS, "/ FUSION:", FUSION if len(RETRIEVERS) > 1 else "なし")
print("TOP_K      :", {name: RETRIEVER_TOP_K[name] for name in RETRIEVERS})
print("BM25_INDEX :", BM25_INDEX if "bm25" in RETRIEVERS else "使わない")
print("EMB_INDICES:", {name: EMB_INDICES[name] for name in DENSE_NAMES})
print("RERANKER   :", ", ".join("%s（%s）" % (n, RERANKER_CONFIGS[n]["model"]) for n in RERANKER_NAMES) if USE_RERANKER else "使わない")
