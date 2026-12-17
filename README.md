# LLM の数学推論チューニング（GENIAC-PRIZE 2026 テーマ2 スクリーニング）

`Qwen/Qwen3-4B-Base` を LoRA でチューニングし、数学の問題を解けるようにした取り組みのノートブック。

- 公式スコア: 0.221（初期の提出）→ **0.375**（最終提出）
- 順位: 324 人中 11 位

## 最終提出の流れ

```
Qwen3-4B-Base
  └─ Stage1: 指示追従データ（Tulu）で LoRA SFT  … 5 条件を比較し C を採用   01, 02
       └─ STaR 第1周: C で数学問題を解かせ、正解した解答を集める             03
            └─ 集めた解答で C の LoRA を継続学習（STaR_R1）                    04, 05
                 └─ Base に 1 回マージして公式評価セットを推論 → 提出
```

| ノートブック | 内容 |
|---|---|
| `01_stage1_tulu_sft_5arms.ipynb` | Tulu 指示追従データの選別と、終端トークン・損失マスク・学習率を変えた 5 条件（A〜E）の 4bit QLoRA 学習 |
| `02_stage1_eval120.ipynb` | 5 条件を固定 120 問（LIMO 60 / PRM800K 40 / GSM8K 20）で比較。ブートストラップで差の信頼区間を算出 |
| `03_star_r1_generate.ipynb` | C で PRM800K の 480 問に Greedy 1 回＋Stochastic 4 回の解答を生成し、最終答えが一致した候補を抽出 |
| `04_star_r1_sft.ipynb` | 自動の品質チェックで選んだ 332 件（学習 310 / 検証 22）で C の LoRA を 1 epoch 継続学習 |
| `05_eval120_c_vs_star.ipynb` | C と STaR_R1 を同じ 120 問・同じ設定で比較 |

## 主な工夫

- **2 段階の SFT**: 先に指示追従で回答形式を整え（Stage1）、その上に数学の学習を重ねる
- **学習データの選別**: Tulu から `repeat_prompt` / `no_comma` 制約付きのデータと短すぎる回答を除外
- **直接 EOS**: assistant の回答直後に `<|endoftext|>` を 1 つだけ置き、生成が止まらない問題を減らす
- **assistant-only loss**: 質問部分は損失から外す
- **STaR（自己生成の正解で再学習）**: Greedy で間違えたが Stochastic で正解できた問題を重視して学習データに加える
- **評価データの隔離**: 公式評価セットや既存の学習データと重なる問題（文字列の近似一致を含む）を学習・検証から外す

## 開発用評価の結果（固定 120 問）

Stage1 の 5 条件（RUN02 比、Greedy）:

| 条件 | 変更点 | 差 |
|---|---|---|
| A | 無選別 4,000 件 | +0.8 pt |
| B | 選別 4,000 件 | +2.5 pt |
| **C** | B ＋ 直接 EOS | **+6.7 pt** |
| D | C ＋ 全系列で損失 | ±0.0 pt |
| E | C ＋ 低学習率 | −6.7 pt |

STaR 第1周（C → STaR_R1）:

| 推論 | C | STaR_R1 | 差（95% CI） |
|---|---|---|---|
| Greedy | 51.7% | 51.7% | ±0.0 pt（−6.7〜+6.7） |
| Stochastic（4 回） | 45.2% | 49.2% | +4.0 pt（+0.6〜+7.5） |

120 問は Stage1 の条件選択にも使った開発用ベンチなので、未使用のテストセットではない。

## 最終提出の推論設定

運営配布の推論ノートブックで、参加者が変更できる設定だけを次のように変えて提出した。

- アダプター: STaR_R1 の LoRA（C を初期値に継続学習したもの）を Base に 1 回だけマージ
- `temperature=0.0`（Greedy）、`max_tokens`: AMPS_Hard / math_comp 2048、olympiad 4096
- `max_model_len=4096`、`dtype=float16`

## 実行環境

- Google Colab（L4 24GB）
- 学習: transformers / peft 0.18.0 / bitsandbytes（4bit NF4 QLoRA、LoRA r=8, alpha=16）
- 推論・評価: vLLM（学習とは別のランタイムで実行）

各ノートブックは Google Drive の `MyDrive/geniac_workspace/` 以下に置いた中間ファイル（アダプター、選別済みデータ、SHA の記録）を前提にしている。

## 含めていないもの

- 運営配布のノートブック（学習・推論の雛形）、`inference_config.json`、評価用パッケージ・評価セット
- 学習済みアダプター、生成データ、セル出力（評価問題が含まれる可能性があるため）
- 03 の候補から 332 件に絞り込んだ自動品質チェックの処理（人手での選別はしていない）

## データの出典

- [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following)（ODC-BY）
- [PRM800K](https://github.com/openai/prm800k)（MIT）
- LIMO、GSM8K（開発用評価のみ）
