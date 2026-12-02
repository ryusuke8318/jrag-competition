"""学習のコードが使う、notebook のセルの写し (検索の部品・プロンプト・配布の生成器)。

nb_parts/<notebook 名>/ に、元の notebook のコードセルのうち学習で使うものだけを、元の順に .py で置いている。
各ファイルの 1 行目は元のセルの名前 (例: "# [step7.1 generation-config]")。中身は元のセルと同じ。
  - rag_tuning: 検索の調整用 notebook の検索部分 (設定・データ取得・BM25・ruri・リランカー)。data/abl_prep.py が使う
  - rag_final_exam_001 / rag_improved_v2: Step 7.1 (answer_prompt と生成の設定) と Step 7.2 (配布の生成器、変更なし)
  - rag_final_exam_014: Step 7.1 (answer_prompt)。data/build_r13.py が使う
"""
from pathlib import Path

D = Path(__file__).resolve().parent / "nb_parts"


def cells(name):
    """nb_parts/<name>/ のセルを、元の順に文字列のリストで返す。"""
    return [p.read_text(encoding="utf-8") for p in sorted((D / name).glob("*.py"))]
