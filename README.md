# LLM講座2 2026 最終課題：推論コードと学習用コード

日本語 Wikipedia のチャンクを検索して質問に答える RAG の、提出時の推論コードと、使ったモデルの学習用コードです。
リーダーボードの自己最高スコアは 0.8039 です。

- 推論は `inference/` の1冊です。
- 学習用は `training/` の64冊です。最終提出で使った6本のモデルについて、学習データ作り・学習・重みの合成・登録までを入れています。
- どのノートブックも Google Colab で実行したものです。必要なコードはすべてセルの中にあり、別のソースコードファイルを読み込みません。データやモデルは、前の段が Google Drive と Hugging Face に保存したものを読みます。

## 推論

`inference/submit_reader139_base_chainall_bridgehalfx_a0c36ecf_rr150ch_9cefdb8_rs165_q30d1_7586c156.ipynb`

運営配布のベースラインを土台にしたノートブックです。リーダーボード 0.8039 の提出ファイルは、このノートブックをそのまま実行して作りました。

### 本番の再現手順

1. Google Colab でこのノートブックを開き、ランタイムを **T4 GPU・標準メモリ** にします。
2. Colab のシークレットに `HF_READ_TOKEN`（Hugging Face の読み取り用トークン）を登録し、このノートブックからのアクセスを許可します。
3. 「すべてのセルを実行」を選びます。2セル目で Google Drive の接続を許可します。
4. ライブラリの導入の直後に、ランタイムが自動で再起動し、「セッションがクラッシュしました」と出ます。意図した再起動です。再接続して、もう一度「すべてのセルを実行」を選びます。
5. 完走すると、`MyDrive/LLM講座最終コンペ_work/<RUN_ID>/submission.json` に提出ファイルができます。同じフォルダに、検索設定 `retrieval_config.json` と生成設定 `generation_config.json` も保存されます。

問題ファイルは、配布ベースラインと同じく Drive の `LLM講座最終コンペ_work/questions.json` があればそれを読み、無ければ運営配布のデータセット（`bumbuboon/llm-course-final-2026`）から取得します。配布チャンクは同じデータセットから取得します。モデルは下の表の6本を revision 固定で取得します。

**提出後に1か所だけ変更が要ります。** このノートブックは、再選択リランカー（rs165）の repo が非公開であることを実行前に確かめます（上から32番目のセルにある関数 `bridge165_submit_check` の `info.private is not True`）。提出の時点では非公開でしたが、運営の依頼で 2026-12-01 に公開にしたため、そのままでは「仕様165のHF事前確認で停止」で止まります。再現するときは、その行の条件を `if info.sha != cfg['revision']:` に変えてください。推論の中身は変わりません。このリポジトリのノートブックは、提出したものから変えていません。
回答の生成は1回だけで、生成の設定は temperature 0・presence_penalty 0・最大256トークンです。

### 推論の流れ

1. 検索：BM25 と密ベクトル検索（Ruri）の結果を順位融合でまとめる。
2. リランキング：検索リランカーで上位5件を選ぶ。
3. 橋渡し：橋渡しモデルが次に読む記事名（または「なし」）を出す。確信度が低いときは再選択リランカーが選び直す。
4. 文脈選択：文脈選択リランカーで6・7件目を選ぶ。
5. 回答生成：回答生成モデルが7件を読み、1回だけ答える。

読み込むモデル（いずれも公開）：

| モデルの種類 | Hugging Face | revision |
|---|---|---|
| 回答生成モデル | [nippipipi/qwen3.5-0.8b-llm2026-reader139-base-chainall-e2e3-half](https://huggingface.co/nippipipi/qwen3.5-0.8b-llm2026-reader139-base-chainall-e2e3-half) | `07d36e860b44d43d16ecac31204536603984e91f` |
| 橋渡しモデル | [nippipipi/qwen3.5-0.8b-llm2026-bridge-v1-134x-half](https://huggingface.co/nippipipi/qwen3.5-0.8b-llm2026-bridge-v1-134x-half) | `a0c36ecf96909da3fa6f0c20ae8fb63793f52591` |
| 検索リランカー | [nippipipi/ruri-v3-reranker-310m-llm2026-rr150ch](https://huggingface.co/nippipipi/ruri-v3-reranker-310m-llm2026-rr150ch) | `9cefdb88a3a60bbca481288227cd309e09c8dd6b` |
| 再選択リランカー | [nippipipi/ruri-v3-reranker-310m-llm2026-rs165](https://huggingface.co/nippipipi/ruri-v3-reranker-310m-llm2026-rs165) | `7586c156944e6d1ce165b63ac918830a11b785cc` |
| 文脈選択リランカー | [nippipipi/ruri-v3-reranker-310m-llm2026-c1v3](https://huggingface.co/nippipipi/ruri-v3-reranker-310m-llm2026-c1v3) | `9a7ca18175e81de4303a1eb3b8490f4205aba65c` |
| 文脈選択リランカー（初期版） | [nippipipi/ruri-v3-reranker-310m-llm2026-c1v2](https://huggingface.co/nippipipi/ruri-v3-reranker-310m-llm2026-c1v2) | `06b8f7382a5ad26861a1b6a7df8a466249cf209f` |

ノートブックは revision を固定して読み込みます。rr150ch・c1v3・c1v2 は、提出のあとに README だけを更新したため、main が上の revision より新しくなっています。重みは同じです。

## 学習

フォルダはモデルごとに分けています。各ノートブックの1セル目に、使う GPU と実行の手順を書いています。

```
training/
├── 00_dev_split/               評価用の分け方と除外リスト（2）
├── 01_shared_data/             複数のモデルが使う学習データ（12）
├── 02_context_reranker_c1v2/   文脈選択リランカー 初期版（2）
├── 03_context_reranker_c1v3/   文脈選択リランカー（2）
├── 04_bridge_model/            橋渡しモデル（9）
├── 05_search_reranker/         検索リランカー（17）
├── 06_answer_model/            回答生成モデル（16）
└── 07_reselect_reranker/       再選択リランカー（4）
```

### フォルダの分け方

- 02〜07 は、推論で読み込むモデルごとのフォルダです。そのモデルだけが使う学習データ作り・学習・重みの合成・登録を入れています。合成で作ったモデル（回答生成・橋渡し・検索リランカー）は、親のモデルのノートブックも同じフォルダに入れています。
- 00 と 01 には、複数のモデルが使うものを入れています。00 は評価用に取り分けた問いの分け方と除外リスト、01 は共通の学習データです。
- フォルダの番号は実行の順番ではありません。たとえば `00_dev_split/c2_build_data_v7` は段5 で実行します。順番は「実行の順番」の表を見てください。
- `05_search_reranker` には、検索リランカーの負例を選ぶ採点役のリランカー M112（`train_reranker_m112`・`c1_upload_m112`）も入れています。M112 は学習データ作りだけに使い、推論では読み込みません。

### ノートブックの名前の読み方

| 名前の部分 | 意味 |
|---|---|
| `c1_`・`c2_` | 作業を始めたときの区分です。`c1_` はリランカーの学習、`c2_` は Qwen3.5-0.8B の追加学習として始めました。あとで別のモデルにも使ったため、今のフォルダと合わないものがあります（例：`c2_search_chain100_s*` は検索リランカーのフォルダ） |
| `build`・`data` | 学習データを作る |
| `search` | 学習データに添える検索結果を作る |
| `mine` | 負例を掘り出す |
| `train` | 学習する |
| `merge` | 重みを合成する |
| `upload` | Hugging Face に登録する |
| `prepare` | 親2本の重みの合成と登録をして、提出用のノートブックを書き出す（`prepare_reader139_base_chainall`） |
| `_s0`〜`_s3` | 1つの処理を分けた分担です。別々のランタイムで並べて実行できます。`c2_search_reader134_chain_s4` は分担ではなく、段17 で足した補充の検索です（s0〜s3 で検索していない文だけを検索します） |
| `_r16`・`_r32` | LoRA の rank です。回答生成モデルは両方を学習し、半々に合成しました |
| `e2e3` | 2周目と3周目の重みの平均です |
| `a050` など | 学習した重みと学習前の重みを合成するときの、学習した重みの割合です（`a050` は 0.5） |
| `half` | 2本のモデルを半々に合成したもの |
| `base`・`chainall` | 回答生成モデルの2つの親の学習データです（1ホップ重視版・マルチホップ重視版） |
| 数字（`v3`・`131`・`134`・`175` など） | 手元の仕様書の番号と版です。ノートブックが表示する行の頭（`reader134.…` など）と対応します |

### 実行の順番

前の段が作ったファイルを、後の段が Google Drive から読みます。この順に実行します。`→` は順に実行、`・` は並べて実行できることを示します。

| 段 | ノートブック | 作るもの |
|---|---|---|
| 1 | `00_dev_split/dev3_eval_a1` | 評価用の分け方（JEMHopQA の学習用と評価用の分割） |
| 2 | `01_shared_data/c2_build_data_v3` | 学習データの第3版 |
| 3 | `02_context_reranker_c1v2/train_reranker_v2` → `c1_upload_v2` | **文脈選択リランカー c1v2** |
| 4 | `01_shared_data/c2_build_data_v3hmix` | 学習データ（資料を7件にした版） |
| 5 | `00_dev_split/c2_build_data_v7` | 評価用の除外リスト（マルチホップの評価問題とその記事） |
| 6 | `03_context_reranker_c1v3/train_reranker_v3` → `c1_upload_v3` | **文脈選択リランカー c1v3** |
| 7 | `04_bridge_model/c2_build_bridge_v1` → `train_bridge_v1` → `c2_upload_bridge_v1` | 橋渡しモデルの親1（bridge-v1） |
| 8 | `01_shared_data/c2_build_data_v9ctx` | 学習データ（文脈を作り直した版） |
| 9 | `01_shared_data/c2_build_bridge_v2` | 橋渡し用のデータ（候補記事の説明つき） |
| 10 | `01_shared_data/c2_build_chain100_pairs` → `05_search_reranker/c2_search_chain100_s0`・`s1`・`s2`・`s3` | 2つの問いをつないだ組と、その検索結果 |
| 11 | `05_search_reranker/train_reranker_m112` → `c1_upload_m112` | 負例を選ぶ採点役のリランカー M112 |
| 12 | `01_shared_data/c2_build_awq131v2a` → `05_search_reranker/c2_build_awq131v2b` | 問いの連結の組 |
| 13 | `05_search_reranker/rr132_mine_s0`・`s1`・`s2`・`s3` → `rr132b_train_main_cl` → `c1_upload_rr132b` | 検索リランカーの親1（rr132b） |
| 14 | `01_shared_data/c2_build_q_v9ctxf` → `c2_search_v9ctxf_s0`・`s1`・`s2`・`s3` → `c2_build_data_v9ctxf` | 回答生成モデル用の学習データの土台 |
| 15 | `06_answer_model/reader134_data`・`c2_search_reader134_chain_s0`〜`s3` → `reader134_train_base_r16`・`_r32` → `reader134_train_merge_base_e2e3` → `reader134_train_upload_base_e2e3` | 回答生成モデルの親1（1ホップ重視版） |
| 16 | `05_search_reranker/rr134_train_main_hardcl` → `c1_upload_rr134_a050a070` | 検索リランカーの親2（rr134） |
| 17 | `06_answer_model/c2_search_reader134_chain_s4` → `reader134_data_chainall` → `reader134_train_chainall_r16`・`_r32` → `reader134_train_merge_chainall_e2e3` → `reader134_train_upload_chainall_e2e3` | 回答生成モデルの親2（マルチホップ重視版） |
| 18 | `06_answer_model/prepare_reader139_base_chainall` | **回答生成モデル**（親1・親2を半々に合成） |
| 19 | `04_bridge_model/bridge141_rows` → `c2_build_bridge134x` → `train_bridge134x` → `c2_upload_bridge134x` | 橋渡しモデルの親2（bridge134x） |
| 20 | `04_bridge_model/c2_merge_bridge_v1_134x_half` → `c2_upload_bridge_v1_134x_half` | **橋渡しモデル**（親1・親2を半々に合成） |
| 21 | `05_search_reranker/c1_merge_rr150` → `c1_upload_rr150` | **検索リランカー**（親1・親2を半々に合成） |
| 22 | `07_reselect_reranker/rs175_search_s0`・`s1` → `rs175_data` → `rs175_a050` | **再選択リランカー**（学習後と学習前の重みを半々に平均） |

太字が、推論で読み込む6本です。学習データ作りの検索では、先に作ったリランカーや橋渡しモデルも使います（例：段7 は c1v2 を使う）。

### 学習データの選び方

学習データの加工と選択は、すべてノートブックのコードの規則で、Colab 上で行いました。人が行の中身を見て採否を決めたことはありません。各ノートブックの1セル目とコードに、規則を書いています。

- 問いの連結：ある問いの答えが別の問いの記事名に一致する組を、文字列の照合で探して1つの問いにしました（`c2_build_chain100_pairs`・`c2_build_awq131v2a`）。
- 学習の文脈：問いと答えは変えず、添える文脈を推論と同じ検索で選び直しました（`c2_build_data_v9ctxf`・`reader134_data` など）。
- 負例：検索の上位に入った別の記事のチャンクを、検索順位やリランカーの点数で選びました（`rr132_mine_s*`・`rr134_train_main_hardcl` など）。
- 除外：評価用に分けた問いとその記事（`00_dev_split`）と重複を、規則で除きました。Qwen が作った問いの行を除く処理は `reader134_data`・`rr132b_train_main_cl`・`rr134_train_main_hardcl`・`bridge141_rows` にあり、`rs175_data` は Qwen 由来の行があれば止まります。

### 再現するときの注意

- 作業場所は Google Drive の `MyDrive/LLM講座最終コンペ_work/` です。Hugging Face のトークンは Colab のシークレット（`HF_READ_TOKEN`・`HF_WRITE_TOKEN` など）から読みます。
- 登録用のノートブックは、`nippipipi` の名前空間に非公開で登録し、アカウント名も確かめます。後の段のノートブックは、前の段のモデルを repo 名と40桁の revision で固定して読みます（例：`c2_build_data_v9ctx` の bridge-v1、`c1_merge_rr150` の親、`prepare_reader139_base_chainall` の親2本）。別のアカウントで再現するときは、repo 名・revision・アカウントの確認を、自分の登録結果に合わせて書き換えてください。
- 段13 の `c1_upload_rr132b` は、2セル目の `RR132B_KEYS` で登録する版を選びます。既定値には最終構成で使わなかった版も入っています。最終構成に要るのは `cl_a050` だけなので、`RR132B_KEYS = ['cl_a050']` にして実行してください。
- 段16 の `c1_upload_rr134_a050a070` も、2セル目の `RR134_KEYS` の既定値で `hardcl_a050` と `hardcl_a070` の2つを登録します。最終構成に要るのは `hardcl_a050`（`nippipipi/ruri-v3-reranker-310m-llm2026-rr134hardcla050`）だけです。段11 の `c1_upload_m112` の `M112_VARIANT` は、既定値の `'a050'` のままで使います。
- 段22 の `rs175_a050` は、学習した重みを、既存の repo `nippipipi/ruri-v3-reranker-310m-llm2026-rs165`（以前の版の再選択リランカー）の上に新しい commit として登録します。全ファイルを上書きするので、以前の版の重みは残りません。推論で読む revision `7586c156` はこの commit です。repo 名が rs165 なのはこのためです。このノートブックは、repo の main が親 commit `08c4027a9b13e11a561c29b3f4eed10db7a48942` であることを確かめてから登録します。別のアカウントで再現するときは、空の repo を作り、この親 commit の確認を外してください。
- 段21 の親2（`nippipipi/ruri-v3-reranker-310m-llm2026-rr134hardcla050`）は、合成に使った revision `8b9a2f52` を削除済みです。同じ重みを同じ repo 名で revision `367749bb7568e73c7c5b2fec3b32db8d7a36bae5` に登録し直してあります（rr150ch の README に記載）。段21 を再現するときは、`c1_merge_rr150` と `c1_upload_rr150` の両方で `8b9a2f52af5aeef4044b9f1ddc0954fe04c69d39` をこの revision に替えてください。登録側は合成の設定が一致することを確かめるので、片方だけ替えると止まります。
- `06_answer_model/prepare_reader139_base_chainall` は、実際に実行した版から実行結果とアカウント情報を消したものです。実行の記録として、各セルの実行時刻と所要時間（`metadata.executionInfo`）だけを残しています。
- 上流の2冊（`c2_build_data_v3`・`c2_build_awq131v2b`）には、Qwen3.5-0.8B で問いを作る処理があります。その行を除く処理の場所は「学習データの選び方」に書いています。
- ノートブックは、手元のスクリプトで組み立てたものです。組み立て用のスクリプトは入れていません。ノートブックの中の `docs/`・`tools/` への言及は手元の資料を指し、このリポジトリには含みません。

### ノートブック内の用語

- 「人手の問い」「人手由来の行」：JEMHopQA など、データセットの作成者が人手で作った公開データの問いを指します。参加者が作った問いではありません。
- 「本番」：提出用の推論の流れを指します。本番の問題ファイルは、提出用ノートブックが実行時に読むだけで、学習用のノートブックは読みません。
- 「Claude に伝える」「Claude が確認する」など：実行手順の連絡先の記述です。コードの作成とレビューにはコーディングエージェント（Claude Code・Codex）を使いました。データの処理・学習・推論は、すべて Colab 上でノートブックとして実行しました。学習データの作成・加工・選別に、外部の LLM は使っていません。

## 使ったデータとライセンス

学習には、運営が使用を許可したデータだけを使いました。データそのものはこのリポジトリに含みません。

| データ | ライセンス |
|---|---|
| [JEMHopQA](https://github.com/aiishii/JEMHopQA) | CC BY-SA 4.0 |
| [NIILC 質問応答](https://github.com/mynlp/niilc-qa) | CC BY-SA 4.0 |
| [JSQuAD v1.3（JGLUE）](https://github.com/yahoojapan/JGLUE) | CC BY-SA 4.0 |
| [cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | CC BY-SA 4.0 |
| [cl-nagoya/ruri-v3-dataset-reranker](https://huggingface.co/datasets/cl-nagoya/ruri-v3-dataset-reranker)（5,000行、検索リランカーだけ） | 出典ごとに異なる（Apache 2.0・CC BY-SA 4.0・CC BY-SA 3.0・CC BY 3.0・二次利用自由） |
| 運営配布の日本語 Wikipedia チャンク | CC BY-SA 4.0 |

追加学習の元のモデルは `Qwen/Qwen3.5-0.8B` と `cl-nagoya/ruri-v3-reranker-310m` です。密ベクトル検索のエンコーダ `cl-nagoya/ruri-v3-310m` は、学習せずにそのまま使いました。

推論ノートブックのうち運営配布のベースラインに由来する部分の権利は、運営に帰属します。このリポジトリにはライセンスを付けていません。

## 含めていないもの

学習データ・評価データ、ノートブックの実行結果、問題ファイル、提出ファイル。
