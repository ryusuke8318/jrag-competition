# [step7.1 generation-config] 編集可: プロンプト・生成ハイパーパラメータ
# 回答生成モデルは Qwen/Qwen3.5-0.8B を LoRA で追加学習し、Hugging Face に上げたもの（学習データは JSQuAD・JEMHopQA の train のみ。ルール上、追加学習とアップロードは可）
GENERATOR = {
    "model": "ryusuke8318/Qwen3.5-0.8B-JRAG-Reader-s3r8",   # 014: r6・r11・r8 の重みを 1/3 ずつ平均した読み手 (model soup)
    "revision": "3e11fb49a5fa46b033cf0a1c80f989a296b52bdd",
    "max_new_tokens": 1024,
    # サンプリング: モデルカードの推奨値（non-thinking モード・テキスト）
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "max_model_len": 8192,        # 入力+出力の最大トークン数
    "gpu_memory_utilization": 0.5,
    "dtype": "float16",           # T4 は bfloat16 非対応
    "enforce_eager": True,        # True: CUDA グラフを使わない（Qwen3.5 は T4 で False にすると初期化に失敗する）
    "enable_thinking": False,     # True: thinkingを有効にする
    "use_structured_outputs": True, # False: 出力JSONスキーマの制約を使わない
    "text_only": True,            # True: 画像・動画の入力を無効にする（画像も扱えるモデルの起動が速くなる）
}

SEED = 42
GEN_BATCH_SIZE = 10               # 何問ずつまとめて生成するか（1バッチごとに提出ファイルへ途中結果を保存）


ANSWER_PAIR_ORDER = False        # F2: 本文に相手の記事名が出るチャンクの組を、質問の直前に隣り合わせで並べる
ANSWER_RULE_FINAL = False        # F2: 複数の資料にまたがるときのルールを「途中の名称ではなく最終の答えを書く」に替える


def _pair_order(contexts):
    # 前にある資料 a の本文に、後ろにある資料 b の記事名が出る組を探し(記事名の長い組を優先)、a・b を最後(質問の直前)に並べる。
    # 渡す資料は「2 段の検索の上位 → 2 段目の候補」の順なので、a が 1 段目、b が 2 段目になる。見つからなければそのまま
    pairs = [(len(b["title"]), i, j) for i, a in enumerate(contexts) for j, b in enumerate(contexts)
             if i < j and a["title"] != b["title"] and len(b["title"]) >= 2 and b["title"] in a["text"]]
    if not pairs:
        return list(contexts)
    _, i, j = max(pairs, key=lambda x: (x[0], -x[1], -x[2]))
    rest = [c for k, c in enumerate(contexts) if k not in (i, j)]
    return rest + [contexts[i], contexts[j]]


def answer_prompt(question, contexts):
    if ANSWER_PAIR_ORDER:
        contexts = _pair_order(contexts)
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    multi = ("- 答えが複数の資料にまたがる場合は、1つ目の資料で特定した名称(人名・作品名・地名など)の資料へ進み、途中の名称ではなく、質問が最後に尋ねている答えだけを書く。\n"
             if ANSWER_RULE_FINAL else "- 答えが複数の資料にまたがる場合は、資料を順にたどって最終的な答えを出す。\n")
    return (
        "あなたは日本語Wikipediaの資料を読んで質問に答える、正確な回答者です。\n"
        "次の資料を根拠に質問へ答えてください。\n"
        "ルール:\n"
        "- answer は、質問が尋ねている事柄だけを、資料中の表記のまま短い語句で書く(人名・地名・数値・日付・名称など)。文にしない。説明や単位以外の言い換えは付けない。\n"
        "- 質問が「どちら」「何年」「誰」などの場合は、それに対応する語句だけを答える。\n"
        + multi +
        "- 資料から確定できなくても、最も可能性が高い答えを必ず書く。「わからない」とは書かない。\n"
        "- chunk_id は、answer の根拠が直接書かれている資料の chunk_id(整数)を1つだけ選ぶ。null にしない。\n"
        "JSONだけを返してください。キーは answer と chunk_id の2つです。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )

print("GENERATOR:", GENERATOR["model"], "/ batch:", GEN_BATCH_SIZE)
