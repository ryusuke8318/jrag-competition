# LLM講座2 2026 最終課題（日本語 Wikipedia RAG）提出コード

日本語 Wikipedia のチャンクを検索し、Qwen3.5-0.8B が答える RAG のコンペの提出コードです。

- `rag_final_exam_024qfh.ipynb`：提出に使った検索・推論の notebook。
- `training/`：最終構成で使ったモデルの学習用コードと、学習データを作るコード。


## 推論（提出時に使った検索・推論コード）

`rag_final_exam_024qfh.ipynb` を Google Colab の T4 で上から順に実行します（約 97 分）。運営の `rag_baseline.ipynb` を元に、ルールで認められた範囲（Step 4〜6 の検索、設定、プロンプト、推論パラメータ、モデル）だけを変えています。Step 7.2・8.1 の推論コードは、配布の標準コードから変更してません。

| 段 | 内容 |
|---|---|
| Step 4〜6.1 | BM25（Sudachi C）＋ ruri-v3-310m（文脈付き索引）の RRF。上位 50 件を ruri リランカー 0.8 ＋ bge リランカー 0.2 の順位 RRF で並べ替え |
| Step 6.3 | 抽出器 bx1 が橋渡しの語を出し、「質問＋語」「語＋質問の末尾」で再検索して RRF |
| Step 6.4 | 多段検索のビーム（5 本、2 段に固定）。2 段目の候補は、1 段目の本文に出る記事名のチャンクと、橋渡しの語を本文に含むチャンク。2 段目専用のリランカー pr4s2 で採点。資料 8 件 = 1 段目の上位 4 件 ＋ 2 段目の最良 ＋ 残り |
| Step 7〜8 | 読み手 rlq が `{"answer", "chunk_id"}` を JSON で答える（温度 0、構造化出力） |

notebook が Hugging Face から読むモデルとデータ（すべて公開。revision は notebook の設定セルで固定しています）：

| 名前 | 中身 | 元のモデル |
|---|---|---|
| `ryusuke8318/Qwen3.5-0.8B-JRAG-Reader-rlq` | 読み手 | Qwen/Qwen3.5-0.8B（Apache-2.0） |
| `ryusuke8318/Qwen3.5-0.8B-JRAG-Bridge-bx1` | 橋渡しの語の抽出器 | Qwen/Qwen3.5-0.8B |
| `ryusuke8318/JRAG-PathRR-pr4s2` | 2 段目専用のリランカー | cl-nagoya/ruri-v3-reranker-310m（Apache-2.0） |
| `ryusuke8318/JRAG-Index-ruri-ctx` | 文脈付き索引（チャンクのベクトルを作り直したもの） | cl-nagoya/ruri-v3-310m |

## 学習（最終構成のモデルの作り方）

| モデル | 作り方 | コード |
|---|---|---|
| 学習データ | 使用可能データセットの問いを、配布チャンクの根拠に対応づける。2 段の問いは、問いを記事名でつなぐ規則とテンプレートで合成する | `training/data/abl_prep.py`、`make_comp_data.py`、`make_serial2_data.py`、`make_bridge_train.py`、`chain_core.py`、`loop_core.py` |
| 評価用の分割 | 学習に使わない問いから dev/test を作り、その記事と根拠チャンクを学習データから除く | `training/data/make_devtest.py` |
| 読み手 r6・r8・r11 | Qwen3.5-0.8B を LoRA で SFT（rank 32、alpha 64、学習率 2e-4、2 エポック、損失は答えの JSON の部分だけ）。r8・r11 は外れの資料の作り方だけを変えた版 | `training/reader_sft/abl_train.py`、`abl_core.py` |
| 読み手 r13 | 最新の検索で資料を取り直した学習例を足して SFT（1 エポック） | `training/data/build_r13.py`、`training/reader_sft/` |
| 読み手 rl5 | s3r8 を出発点に GRPO（報酬 = 0.5 × 答えの完全一致 ＋ 0.5 × chunk_id の一致、LoRA、KL 0.01）。50 step のものを使用 | `training/grpo/colab_grpo.py`、`colab_grpo_remote.py` |
| 重み平均 | s3r8 = r6・r11・r8 の平均。rlq = s3r8 0.5 ＋ rl5 0.3 ＋ r13 0.2。pr4s2 = 元の ruri リランカー 0.8 ＋ pr4 0.2（float32 で足して元の型で保存） | `training/soup/soup.py` |
| 抽出器 bx1 | 2 段の問いと検索結果の資料から、1 段目の答え（橋渡しの語）を書かせる LoRA SFT（rank 32、学習率 2e-4、2 エポック、5,380 件） | `training/bridge/bridge_sft.py`、`reader_train_core.py`、`bridge_prompt.py` |
| リランカー pr4 | 合成の 2 段の問いを提出と同じ構成で Step 6.4 まで回し、実際に採点された候補を規則で正例・負例にする。ruri リランカーの全パラメータを BCE で学習（学習率 1e-5、1 エポック、正例の重み 4.0） | `training/reranker/pr4_dump_remote.py`、`build_pr4.py`、`train_pr4.py` |
| 文脈付き索引 | チャンクの本文と分割は変えず、埋め込む文にだけ記事名と記事の冒頭 1 文（最大 100 字）を足して、ruri-v3-310m でベクトルを作り直す | `training/index/build_ctx_index.py` |

- 重み平均の材料（r6・r8・r11・r13・s3r8・rl5-s50・pr4）も Hugging Face で公開しています。`soup.py` で平均すると、rlq と pr4s2 を作り直せます。
- `training/nb_parts/` は、学習コードが使う notebook のセルの写しです（検索の部品、プロンプト `answer_prompt`、配布の生成器）。学習とデータ作りのプロンプトを、当時の notebook と同じ形にそろえるために、元のセルをそのまま .py で置いています。

- Hugging Face のトークンは、手元の `~/.cache/huggingface/token` を環境変数 `HF_TOKEN` で VM に渡します。ファイルには書きません。
- 各スクリプトの使い方は、ファイル先頭の説明に書いています。

## 学習データの出典とライセンス

- JSQuAD（JGLUE）：https://github.com/yahoojapan/JGLUE 、CC BY-SA 4.0、train を使用
- JaQuAD：https://github.com/SkelterLabsInc/JaQuAD 、CC BY-SA 3.0、train を使用
- JEMHopQA：https://github.com/aiishii/JEMHopQA 、CC BY-SA 4.0、train を使用（dev は評価にだけ使用）
- cl-nagoya/auto-wiki-qa：https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa 、CC BY-SA 4.0
- NIILC：https://github.com/mynlp/niilc-qa 、CC BY-SA 4.0、評価にだけ使用
- 配布のチャンク集合（日本語 Wikipedia 由来）：CC BY-SA 4.0

