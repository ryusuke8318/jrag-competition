"""橋渡しの語の抽出器のプロンプト (提出 notebook の DRAFT_PROMPT_MODE="bridge" と同じ形)。exec して answer_prompt を得る。"""
HEAD = '''def answer_prompt(question, contexts):
    context_text = "\\n\\n".join("[chunk_id=%d] %s\\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
'''

B2 = HEAD + '''        "あなたは日本語Wikipediaの資料を読み、2段階の質問を分解する回答者です。\\n"
        "質問は「まず何かの名前を特定し、次にその名前について調べる」形になっています。\\n"
        "ルール:\\n"
        "- answer には、質問の最終的な答えではなく、最初に特定すべき名前(人物・作品・組織・場所など、次に調べる対象の名称)を、資料中の表記のまま短い語句で書く。\\n"
        "- 質問の中にすでに書かれている名前は答えない。資料を読んで新しく分かる名前を書く。\\n"
        "- 文にしない。説明は付けない。「わからない」とは書かない。\\n"
        "- chunk_id は、その名前が書かれている資料の chunk_id(整数)を1つだけ選ぶ。null にしない。\\n"
        "JSONだけを返してください。キーは answer と chunk_id の2つです。\\n"
        '形式: {"answer":"名前","chunk_id":整数}\\n\\n'
        "資料:\\n" + context_text + "\\n\\n質問: " + question +
        "\\n(answer には最終的な答えではなく、最初に特定すべき名前を書くこと)"
    )

'''
