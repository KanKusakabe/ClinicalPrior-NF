# ClinicalPrior-NF

健常データのみで学んだ条件付き Normalizing Flow prior を、**患者データで学習せず**臨床集団へ転移できるか——手書き（UCI-395 螺旋）と歩行（PhysioNet gaitndd）の実患者で検証し、転移の境界を地図化する。Reach-SharedControl-NF（合成障害）の実データ×多モダリティ一般化テスト。

▶ **Pages**: https://kankusakabe.github.io/ClinicalPrior-NF/

## 主要数値（正直な地図）
- 歩行 検知AUROC（患者 vs 健常）: PD 0.91 / HD 0.92 / ALS 0.91（Flow NLL -2.24 ≪ GMM -0.37）
- 手書き 検知AUROC（PD vs 健常）: 0.86（Flow -8.57 は GMM -8.81 を上回らず）
- 手書き 意図回復: 半径逸脱 0.087→0.002 だが**テンプレ吸着由来**・ゲート選択性 1.01（≈1.0＝非選択・負の結果）

## 結論
- **検知は多モダリティに転移**（健常prior surprise が患者を分離）。
- **Flow>GMM も 意図回復も モダリティ依存**：歩行では Flow 優位、手書きでは意図回復が単純テンプレ吸着を上回らず。
- ＝「健常で学び障害へ射影」は**逸脱検知として普遍・意図回復として条件付き**、という境界を実データで示した。
- 音声（TORGO/UASpeech）は登録・同意制のため未取得（本人手続きが必要）。

## 再現
```bash
cd rosbag && source .venv/bin/activate
python -m cpnf.gait      # 歩行: 健常prior→検知
python -m cpnf.spiral    # 手書き: 健常prior→検知＋射影＋replay
python -m cpnf.report    # metrics.json → index.html / README
```
生データは配布しない（PhysioNet / UCI から取得）。規模が小さく臨床結論ではなく手法の転移可能性検証。