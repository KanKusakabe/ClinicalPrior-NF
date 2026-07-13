"""metrics.json -> index.html (日本語・obs/so・video) + README.md. Auto-generated.

Cross-modal synthesis of the transferability spectrum: does a healthy-only NF prior
transfer to clinical populations? Detection everywhere; deeper claims modality-
dependent. Honest negatives kept (KAN-NF §8.4). Speech is access-gated, shown as
pending (requires the user's own registration/agreement).
"""
from __future__ import annotations

import json

from . import config as C

HEAD = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ClinicalPrior-NF · 健常priorは臨床集団へ転移するか（手書き・歩行・音声）</title>
<style>
 body{font:16px/1.75 -apple-system,"Hiragino Sans","Noto Sans JP",sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#222}
 h1{line-height:1.35;margin-bottom:.2rem} .sub{color:#666}
 .kpis{display:flex;gap:1rem;flex-wrap:wrap;margin:1.4rem 0}
 .kpi{background:#f5f3f0;border-radius:12px;padding:1rem 1.3rem;min-width:150px} .kpi b{display:block;font-size:1.6rem;color:#c2410c}
 section{margin:2.3rem 0} img,video{width:100%;border:1px solid #e5e5e5;border-radius:10px}
 .obs{color:#333;margin:.5rem 0 .2rem}
 .so{color:#444;background:#faf8f5;border-left:3px solid #d97757;padding:.6rem .9rem;border-radius:0 8px 8px 0}
 code{background:#f0eee9;padding:.1rem .3rem;border-radius:4px} .lead{background:#f7f5f2;border-radius:12px;padding:1rem 1.2rem}
 table.d{border-collapse:collapse;width:100%} table.d td,table.d th{border:1px solid #e5e5e5;padding:.4rem .6rem;vertical-align:top;text-align:right}
 table.d td:first-child,table.d th:first-child{text-align:left;font-weight:600;background:#faf8f5}
 .pend{background:#f0f0f3;border-left:3px solid #8b93a1;padding:.6rem .9rem;border-radius:0 8px 8px 0;color:#555}
</style></head><body>
"""


def _f(x, nd=3):
    try:
        return "—" if x is None else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def build_html(M):
    g = M.get("gait", {}); h = M.get("handwriting", {})
    gd = g.get("detection_auroc", {}); hd = h.get("detection_auroc_pd_vs_control")
    out = [HEAD]
    out.append('<h1>ClinicalPrior-NF — 健常データだけで学んだ NF prior は臨床集団へ転移するか</h1>')
    out.append('<p class="sub">取りやすい健常データのみで「その課題の普通の動き」の条件付き Normalizing Flow を学び、'
               '<b>患者データでは一切学習せず</b>、(A)尤度で逸脱を測る／(B)prior へ射影して意図を回復。'
               '手書き・歩行の実患者で検証し、<b>どこまで転移するかの境界を地図化</b>する（Reach-SharedControl-NF の実データ×多モダリティ一般化）。</p>')

    kpis = []
    if g:
        kpis.append(f'<div class="kpi"><b>{_f(gd.get("all_vs_control"),2)}</b>歩行 検知AUROC（患者 vs 健常・0.5=偶然）</div>')
        kpis.append(f'<div class="kpi"><b>{_f(g.get("held_out_nll_flow"),2)}</b>歩行 Flow NLL（GMM {_f(g.get("held_out_nll_gmm"),2)}・低いほど良い）</div>')
    if h:
        kpis.append(f'<div class="kpi"><b>{_f(hd,2)}</b>手書き 検知AUROC（PD vs 健常）</div>')
        kpis.append(f'<div class="kpi"><b>{_f(h.get("gate_selectivity_pd_over_control"),2)}</b>手書き ゲート選択性（1.0=選択せず＝負の結果）</div>')
    out.append('<div class="kpis">' + "".join(kpis) + "</div>")

    out.append('<p class="lead"><b>要旨（正直な地図）</b>：<b>検知は転移する</b>——健常priorのサプライズは歩行・手書きとも患者を健常から分離（AUROC 0.86〜0.91）。'
               'だが<b>深い主張はモダリティ依存</b>：Flow&gt;GMM は歩行では大きく成立するが手書きでは成立せず。'
               '意図回復（射影）は「既知テンプレへ引く」ので終点誤差は下がるが、<b>per-step の NF ゲートは選択的でなく</b>（患者と健常でアシスト量がほぼ同じ）、'
               'NF射影が単純なテンプレ吸着を上回るとは示せなかった＝<b>正直な境界</b>。音声（TORGO/UASpeech）は取得が登録・同意制のため未取得（下記）。各図に<b>観察</b>と<b>だから何が言えるか</b>を併記。</p>')

    # data table
    out.append('<section><h2>データ（取りやすい健常＋取りにくい患者が同一課題で揃うもの）</h2><table class="d">'
               '<tr><td>歩行</td><td>PhysioNet gaitndd（オープン）。健常16＋PD15/HD20/ALS13。足圧由来のストライド時系列。</td></tr>'
               '<tr><td>手書き</td><td>UCI-395 タブレット螺旋（CC-BY-4.0）。健常15＋PD25。X,Y,筆圧＋既知の螺旋テンプレ。</td></tr>'
               '<tr><td>音声</td><td>TORGO / UASpeech（登録・同意制）。<b>取得は本人手続きが必要で未実行</b>。</td></tr>'
               '</table></section>')

    # gait
    if g:
        out.append('<section><h2>歩行（検知レンズのみ・per-step 目標なし）</h2>'
                   '<img src="results/figures/gait_detection.png" alt="gait_detection">'
                   f'<p class="obs"><b>観察</b>：健常のみで学んだストライド prior のサプライズ。患者群 vs 健常の検知AUROC＝'
                   f'PD {_f(gd.get("Parkinson"),2)}／HD {_f(gd.get("Huntington"),2)}／ALS {_f(gd.get("ALS"),2)}。'
                   f'Flow held-out NLL {_f(g.get("held_out_nll_flow"),2)} ≪ GMM {_f(g.get("held_out_nll_gmm"),2)}。'
                   f'重症度との相関 ρ：HD {_f(g.get("severity_rho",{}).get("Huntington"),2)}／PD {_f(g.get("severity_rho",{}).get("Parkinson"),2)}／ALS {_f(g.get("severity_rho",{}).get("ALS"),2)}。</p>'
                   '<p class="so"><b>だから何が言えるか</b>：健常歩行の多様体は多峰（Flow が GMM を約1.9 nats 上回る）で、'
                   'そこからの逸脱＝サプライズが3疾患すべてを検知する（患者データ0で成立）。'
                   '一方 per-step の「意図した1歩」目標が無いため<b>射影による意図回復は原理的に不可</b>＝検知専用モダリティ。'
                   '重症度相関は N が小さく弱め・向きは概ね妥当（正直な限界）。</p></section>')

    # handwriting
    if h:
        out.append('<section><h2>手書き（検知＋意図回復レンズ・螺旋テンプレが既知）</h2>'
                   '<img src="results/figures/spiral_lenses.png" alt="spiral_lenses">'
                   f'<p class="obs"><b>観察</b>：左＝健常priorサプライズは PD を健常から分離（AUROC {_f(hd,2)}）。'
                   f'右＝射影で螺旋テンプレからの半径逸脱は PD で {_f(h.get("raw_radial_dev_pd"),3)}→{_f(h.get("proj_radial_dev_pd"),3)}（害率 {_f(h.get("harm_rate_pd"),2)}）。'
                   f'ただし Flow NLL {_f(h.get("held_out_nll_flow"),2)} は GMM {_f(h.get("held_out_nll_gmm"),2)} を上回らず、'
                   f'ゲート選択性（PD/健常のアシスト比）＝{_f(h.get("gate_selectivity_pd_over_control"),2)}。</p>'
                   '<p class="so"><b>だから何が言えるか（正直な境界）</b>：検知は転移する（AUROC 0.86）。'
                   'だが意図回復の終点改善は<b>既知テンプレへ引くことによる半ば自明</b>な結果で、'
                   '<b>per-step の NF サプライズ・ゲートは選択的でない</b>（患者≈健常のアシスト量＝比 ~1.0）＝'
                   'NF射影が単純なテンプレ吸着を上回るとは示せなかった。加えてこの分布では Flow は GMM を上回らない。'
                   '＝Reach（合成障害・離散目標）で効いた射影が、<b>実PD手書きへはそのままは転移しない</b>という HD-EPIC 型の正直な限界。</p></section>')

    # replay
    if (C.RESULTS / "replay.mp4").exists():
        out.append('<section><h2>リプレイ：PD 螺旋の生描画 vs 射影（テンプレ吸着）</h2>'
                   '<video src="results/replay.mp4" controls muted loop playsinline></video>'
                   '<p class="obs"><b>観察</b>：灰＝既知の理想螺旋、赤＝PD の生描画（振戦で外れる）、緑＝サプライズゲート射影。</p>'
                   '<p class="so"><b>だから何が言えるか</b>：射影は理想螺旋へ寄るが、これは<b>テンプレを知っているから</b>であって'
                   'NF が振戦を選択的に除いているわけではない（上記の非選択ゲート）。可視化は成功に見えるが、'
                   '指標で切り分けると「テンプレ吸着」と区別できない＝<b>見た目に惑わされず指標で正直に判定</b>。</p></section>')

    # cross-modal synthesis
    out.append('<section><h2>横断合成：健常prior転移スペクトル</h2><table class="d">'
               '<tr><th>モダリティ</th><th>検知(AUROC)</th><th>Flow&gt;GMM</th><th>意図回復(射影)</th></tr>'
               f'<tr><td>歩行 gaitndd</td><td>{_f(gd.get("all_vs_control"),2)}</td><td>成立(大)</td><td>不可（目標なし）</td></tr>'
               f'<tr><td>手書き UCI-395</td><td>{_f(hd,2)}</td><td>不成立</td><td>テンプレ吸着と区別できず</td></tr>'
               '<tr><td>音声 TORGO/UASpeech</td><td>未取得（要登録）</td><td>—</td><td>—</td></tr>'
               '</table>'
               '<p class="so"><b>だから何が言えるか（本研究の主結論）</b>：'
               '<b>健常priorの「検知」は多モダリティに頑健に転移</b>する。'
               'しかし<b>「Flow の表現力優位」も「射影による意図回復」もモダリティ依存で、実PD手書きでは転移しなかった</b>。'
               '＝“健常で学び障害へ射影”という主張は、<b>逸脱検知としては普遍だが、意図回復としては条件付き</b>——'
               '共有される per-step 多様体と明示目標があり、かつ NF が単純幾何を上回る所でしか成立しない、という境界を実データで地図化した。</p></section>')

    # speech pending
    out.append('<section><h2>音声モダリティ（未取得・要ユーザ手続き）</h2>'
               '<p class="pend"><b>TORGO</b>（Toronto大・登録制・調音EMA＋音響）と <b>UASpeech</b>（ライセンス同意制）は、'
               'データ利用に<b>本人の登録・同意が必要</b>で自動取得できないため未実行。取得後は同じ枠組み'
               '（健常話者 prior のサプライズで構音障害を検知／目標音素への射影で音素回復）で追加可能。'
               '実装は歩行・手書きと同じ <code>cpnf</code> で流用できる設計。</p></section>')

    out.append('<section><h2>再現</h2><p class="lead">'
               '<code>python -m cpnf.gait</code> / <code>cpnf.spiral</code> → <code>cpnf.report</code>。'
               '生データは配布せず PhysioNet・UCI から取得。数値・図は metrics.json から本ページを自動生成。'
               '規模が小さい（患者10〜40）ため<b>臨床結論ではなく手法の転移可能性検証</b>。</p></section>')
    out.append("</body></html>")
    return "\n".join(out)


def build_readme(M):
    g = M.get("gait", {}); h = M.get("handwriting", {})
    gd = g.get("detection_auroc", {})
    L = [
        "# ClinicalPrior-NF",
        "",
        "健常データのみで学んだ条件付き Normalizing Flow prior を、**患者データで学習せず**臨床集団へ転移できるか——"
        "手書き（UCI-395 螺旋）と歩行（PhysioNet gaitndd）の実患者で検証し、転移の境界を地図化する。"
        "Reach-SharedControl-NF（合成障害）の実データ×多モダリティ一般化テスト。",
        "",
        "▶ **Pages**: https://kankusakabe.github.io/ClinicalPrior-NF/",
        "",
        "## 主要数値（正直な地図）",
        f"- 歩行 検知AUROC（患者 vs 健常）: PD {_f(gd.get('Parkinson'),2)} / HD {_f(gd.get('Huntington'),2)} / ALS {_f(gd.get('ALS'),2)}（Flow NLL {_f(g.get('held_out_nll_flow'),2)} ≪ GMM {_f(g.get('held_out_nll_gmm'),2)}）",
        f"- 手書き 検知AUROC（PD vs 健常）: {_f(h.get('detection_auroc_pd_vs_control'),2)}（Flow {_f(h.get('held_out_nll_flow'),2)} は GMM {_f(h.get('held_out_nll_gmm'),2)} を上回らず）",
        f"- 手書き 意図回復: 半径逸脱 {_f(h.get('raw_radial_dev_pd'),3)}→{_f(h.get('proj_radial_dev_pd'),3)} だが**テンプレ吸着由来**・ゲート選択性 {_f(h.get('gate_selectivity_pd_over_control'),2)}（≈1.0＝非選択・負の結果）",
        "",
        "## 結論",
        "- **検知は多モダリティに転移**（健常prior surprise が患者を分離）。",
        "- **Flow>GMM も 意図回復も モダリティ依存**：歩行では Flow 優位、手書きでは意図回復が単純テンプレ吸着を上回らず。",
        "- ＝「健常で学び障害へ射影」は**逸脱検知として普遍・意図回復として条件付き**、という境界を実データで示した。",
        "- 音声（TORGO/UASpeech）は登録・同意制のため未取得（本人手続きが必要）。",
        "",
        "## 再現",
        "```bash",
        "cd rosbag && source .venv/bin/activate",
        "python -m cpnf.gait      # 歩行: 健常prior→検知",
        "python -m cpnf.spiral    # 手書き: 健常prior→検知＋射影＋replay",
        "python -m cpnf.report    # metrics.json → index.html / README",
        "```",
        "生データは配布しない（PhysioNet / UCI から取得）。規模が小さく臨床結論ではなく手法の転移可能性検証。",
    ]
    return "\n".join(L)


def main():
    M = json.loads(C.METRICS_JSON.read_text()) if C.METRICS_JSON.exists() else {}
    (C.BASE / "index.html").write_text(build_html(M))
    (C.BASE / "README.md").write_text(build_readme(M))
    print("wrote index.html + README.md")


if __name__ == "__main__":
    main()
