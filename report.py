"""Self-contained local HTML. Embed only original COCO files and plots of measured data."""

from pathlib import Path
import json
import base64
import html
import csv
import io
import numpy as np
from matplotlib import pyplot as plt

root = Path("results")


def read(name):
    return json.loads((root / (name + ".json")).read_text())


def uri(data):
    return base64.b64encode(data).decode()


def webplot(fig, filename):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=165, bbox_inches="tight", facecolor="white")
    (root / (filename + ".png")).write_bytes(buf.getvalue())
    plt.close(fig)
    return (
        '<img class="chart" alt="'
        + filename
        + '" src="data:image/png;base64,'
        + uri(buf.getvalue())
        + '">'
    )


ink = "#11283d"
green = "#007c72"
blue = "#3161ba"
red = "#bf4d2c"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "font.size": 10,
    }
)


def show(plot, tag, method):
    data = np.load(root / (tag + "_" + method + "_metrics.npz"))["metrics"]
    return np.median(data[..., plot], axis=0)


def score(name, method):
    return np.load(root / (name + "_" + method + ".npz"))["score"]


def table(header, rows):
    head = "".join(f"<th>{s}</th>" for s in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def panel(tag):
    return table(
        [
            "설정",
            "맞힌 문항",
            "정확도",
            "쌍 모두 정답",
            "쌍 정답률",
            "잃은 정답",
            "얻은 정답",
            "반응 크기",
            "방향 유사도",
        ],
        [
            [
                "FP16 가중치"
                if tag.startswith("cpu") and r["tag"] == "fp16"
                else r["tag"].upper(),
                f"{round(r['accuracy'] * r['items'])}/{r['items']}",
                f"{100 * r['accuracy']:.2f}%",
                f"{round(r['pair_acc'] * r['pairs'])}/{r['pairs']}",
                f"{100 * r['pair_acc']:.2f}%",
                r["lost"],
                r["gained"],
                f"{r['ratio']:.3f}" if "ratio" in r else "1",
                f"{r['cos']:.4f}" if "cos" in r else "1",
            ]
            for r in read(tag + "_summary")
        ],
    )


def charts():
    x = np.arange(22)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.25), layout="constrained")
    for a, i, title in zip(ax, [0, 1], ["Magnitude ratio", "Direction cosine"]):
        for k, c, label in zip(
            [0, 1, 2],
            [blue, green, red],
            ["Image mean", "Question mean", "Final prompt"],
        ):
            a.plot(
                x,
                show(i, "pope", "rtn4")[:, k],
                label=label,
                color=c,
                lw=2,
                marker=".",
                ms=5,
            )
        a.axhline(1, c=ink, ls=":", lw=0.85)
        a.grid(axis="y", alpha=0.23)
        a.set(xticks=[0, 4, 8, 12, 16, 21], xlabel="Decoder layer")
        a.set_title(title, weight="bold", loc="left")
    ax[1].legend(loc="lower right", frameon=False, fontsize=8)
    line = webplot(fig, "pope_layers")
    fig, axes = plt.subplots(2, 1, figsize=(10, 3.6), layout="constrained")
    for a, tag in zip(axes, ["rtn8", "rtn4"]):
        values = show(2, "pope", tag).T
        im = a.imshow(
            np.log10(values.clip(1e-7)), aspect="auto", vmin=-6, vmax=0, cmap="viridis"
        )
        a.set(
            yticks=[0, 1, 2],
            yticklabels=["Image mean", "Question mean", "Final prompt"],
            xticks=x,
        )
        a.set_title(
            tag.upper() + "   /   median normalized error",
            weight="bold",
            loc="left",
            fontsize=11,
        )
    cb = fig.colorbar(im, ax=axes, ticks=[-6, -4, -2, 0])
    cb.ax.set_yticklabels(["1e-6", "1e-4", "1e-2", "1"])
    heat = webplot(fig, "pope_heatmap")
    fig, a = plt.subplots(figsize=(9, 2.8), layout="constrained")
    for t, c in [("fp16", ink), ("rtn4", red), ("rtn8", green)]:
        y = np.load(root / ("pope_" + t + ".npz"))["attention"].mean(0) * 100
        a.plot(x, y, label=t.upper(), lw=2, c=c, ls="--" if t == "rtn8" else "-")
    a.set(xticks=x, xlabel="Decoder layer", ylabel="Image attention (%)")
    a.grid(axis="y", alpha=0.25)
    a.legend(frameon=False, ncol=3)
    att = webplot(fig, "pope_attention")
    return line, heat, att


def examples(public=False):
    ids = np.load(root / "pope_rtn4_metrics.npz")["idx"]
    rows = read("pope_rows")
    x = score("pope", "fp16")[ids]
    y = score("pope", "rtn4")[ids]
    before = (x[0] >= 0) & (x[1] < 0)
    after = (y[0] >= 0) & (y[1] < 0)
    out = ""
    for name, pick in [
        ("맞혔던 쌍에서 한 답 이상 바뀐 사례", before & ~after),
        ("반대로 두 답을 모두 맞히게 된 사례", ~before & after),
    ]:
        i = int(np.flatnonzero(pick)[0])
        group = ids[:, i]
        out += f'<h3>{name}</h3><b>{html.escape(rows[group[0]]["text"])}</b><div class="pair">'
        for idx in group:
            r = rows[idx]
            path = (
                Path.home() / "TinyLLaVA-PruneQuant/data/eval/pope/val2014" / r["image"]
            )
            if public:
                out += f'<div><a href="https://cocodataset.org/#explore?id={int(path.stem.split("_")[-1])}">COCO {path.stem.split("_")[-1]} ↗</a>'
            else:
                out += (
                    '<div><img class="photo" src="data:image/jpeg;base64,'
                    + uri(path.read_bytes())
                    + '">'
                )
            out += f"<p>정답 <b>{r['label'].upper()}</b> · {r['question_id']}</p>"
            for meth in ["fp16", "rtn4"]:
                s = score("pope", meth)[idx]
                out += f"<div>{meth.upper()}　{'Yes' if s >= 0 else 'No'}　({s:+.3f})</div>"
            out += "</div>"
        out += "</div>"
    return out


def save_csv():
    with (root / "layer_metrics.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "dataset method layer region median_R median_cos median_E median_MSE median_reference_energy".split()
        )
        for path in sorted(root.glob("*_metrics.npz")):
            stems = path.stem.split("_")
            z = np.load(path)["metrics"]
            for i, row in enumerate(np.median(z, axis=0)):
                for region, values in zip(
                    ["image_mean", "question_mean", "prompt_last"], row
                ):
                    w.writerow([stems[0], "_".join(stems[1:-1]), i, region, *values])


def decomposition_plot():
    ids = np.load(root / "pope_rtn4_metrics.npz")["idx"]
    x, y = [score("pope", tag)[ids].astype(float) for tag in ("fp16", "rtn4")]
    err = y - x
    m = err.mean(0)
    d = (err[0] - err[1]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax = axes[0]
    ax.scatter(m, d, s=11, color=green, alpha=0.40, linewidths=0)
    ax.axhline(0, color=ink, lw=0.7)
    ax.axvline(0, color=ink, lw=0.7)
    lim = 1.07 * max(abs(m).max(), abs(d).max())
    ax.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xlabel="Common shift",
        ylabel="Change in contrast",
        title="RTN4 vs FP16   /   765 pairs",
        aspect="equal",
    )
    ax = axes[1]
    budget = read("budget")
    ax.plot(
        [str(r["images"]) for r in budget],
        [r["mse_mean"] for r in budget],
        marker="o",
        color=blue,
    )
    ax.axhline(
        read("offset")["rtn4"]["raw"]["mse"],
        color=red,
        ls="--",
        label="Uncorrected RTN4",
    )
    ax.set(
        xlabel="Calibration images per fold",
        ylabel="Score MSE",
        title="Mean of 200 calibration draws",
        ylim=(0.12, 0.27),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    return webplot(fig, "pope_offset")


def main():
    save_csv()
    line, heat, att = charts()
    b = read("breakdown")["pope_rtn4"]
    shift = read("offset")["rtn4"]
    r = next(r for r in read("pope_summary") if r["tag"] == "rtn4")
    auc = r["auc"]
    s = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TinyLLaVA | 이미지 변화와 양자화</title>
    <style>body{background:#f2f6f8;color:#11283d;font:16px/1.8 system-ui,sans-serif;word-break:keep-all;margin:0}main{max-width:1020px;margin:auto;padding:3vw}section,header{background:white;padding:clamp(18px,4vw,50px);margin-bottom:18px;border-radius:18px}header{background:#102c43;color:white}header b{color:#76e1c7;letter-spacing:2px}h1{font-size:clamp(27px,4vw,45px);line-height:1.3}h2{font-size:24px;line-height:1.45;margin:0 0 12px}h3{color:#007c72}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}td,th{border-bottom:1px solid #dde4ed;text-align:right;padding:11px 7px}th{color:#007c72;background:#eff8f6}td:first-child{text-align:left;font-weight:700}.scroll{overflow:auto}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.chart,.photo{width:100%;margin-top:15px}.photo{height:260px;object-fit:contain;background:#e9f0f3}.note{font-size:14px;color:#486075}code{background:#e8f4f2;padding:3px;border-radius:4px}@media(max-width:560px){.pair{grid-template-columns:1fr}body{font-size:15px}}</style>
    <main><header><b>TINYLLAVA 1.5B　 /　 PTQ</b><h1>이미지가 달라지면<br>양자화 모델의 답도 달라질까?</h1>같은 질문에 정답이 반대인 두 이미지를 비교했다. POPE에서 4비트로 바꾸자 답 81개가 바뀌었지만 정답 수는 3개만 줄었다.</header>"""
    s += "<section><h2>01　POPE에서 무엇이 달라졌나</h2>" + panel("pope")
    s += """<p>POPE random의 이미지 500장 중 48장을 보정용으로 분리했다. 나머지 452장에서는 이미지당 6문항을 평가했다. 같은 질문을 기준으로 Yes와 No 예시를 한 번씩 무작위로 연결해 765쌍을 만들었다. 이미지가 여러 질문에 쓰이므로 쌍은 독립 표본이 아니다.</p>
    <p>Vision Encoder와 Projector, LM Head를 FP16으로 유지하고 22개 Decoder 블록의 7개 투영 가중치만 그룹 크기 128로 반올림했다. RTN은 가장 가까운 정수로 반올림하는 방식이다. 표의 점수는 다음 토큰 Yes와 No 중 큰 쪽을 고른 결과이며 동점은 Yes로 처리했다.</p></section>"""
    s += f"""<p>FP16 대비 RTN4 정확도는 0.11%p 낮았다. 이미지 단위 bootstrap 95% 구간은 {shift["raw_vs_fp16_ci_pp"][0]:+.2f}~{shift["raw_vs_fp16_ci_pp"][1]:+.2f}%p였다. 실제 정수 커널의 속도는 측정하지 않았다.</p>"""
    s += f"""<section><h2>02　반응의 크기와 방향을 나눠 보면</h2>두 이미지의 Hidden State 차이를 D라고 하자. 마지막 프롬프트 토큰에서 RTN4의 반응 크기 비율 중앙값은 <b>{r["ratio"]:.3f}</b>였다. 이미지 반응이 일괄적으로 약해진다는 가설은 이 조건에서 지지되지 않는다.{line}
    <p>마지막 프롬프트 토큰의 방향 유사도는 Layer 8에서 0.836까지 낮아졌다가 마지막 Layer에서 {r["cos"]:.3f}로 회복했다. 이 관찰만으로 Layer 8이 원인이라고 단정할 수 없다.</p>{heat}
    <p class="note">R = ‖Dq‖ / ‖Dfp‖, 방향 유사도 = cos(Dq, Dfp), E = ‖Dq − Dfp‖² / ‖Dfp‖². Image mean과 Question mean은 각 영역의 토큰을 평균한 표현이다. 마지막 프롬프트 토큰은 답을 생성하기 직전의 위치다. Heatmap은 E의 중앙값을 로그 눈금으로 표시했다.</p>
    <h3>이미지 토큰에 배분한 Attention</h3>{att}
    마지막 프롬프트 토큰에서 이미지 729개 토큰으로 향한 Attention의 합을 헤드와 문항에 걸쳐 평균했다. 이는 인과적 중요도를 직접 나타내지 않는다.</section>"""
    s += f"""<section><h2>03　방향 왜곡으로 답이 바뀌는지 예측할 수 있을까?</h2>
    <p>765쌍 중 {auc["changes"]}쌍에서 한 답 이상 바뀌었다. Layer 0~16의 마지막 토큰을 사용한 로지스틱 회귀를 질문 문구 단위로 5등분해 평가했다.</p>
    {table(["입력", "변경 예측 ROC AUC"], [[k, f"{auc[v]:.3f}"] for k, v in [("일반 MSE", "mse"), ("변화량 오차 E", "diff"), ("FP16 답변 점수 차이 + MSE", "base"), ("FP16 답변 점수 차이 + MSE + E", "extended")]])}
    <p>E 단독은 MSE 단독보다 높은 AUC를 보였지만 원래 답변의 확신도를 포함하면 E의 추가 이득은 보이지 않았다. 이 분석은 사후 진단이며 서로 다른 질문에 같은 이미지가 쓰일 수 있다.</p>
    <h3>두 이미지의 점수가 함께 움직인 경우</h3>
    <p>점수 s는 Yes logit에서 No logit을 뺀 값이다. 두 점수를 공통 중심 <code>m=(s₁+s₂)/2</code>와 반응 차이 <code>d=(s₁−s₂)/2</code>로 분리하면 두 점수의 평균 제곱오차는 Δm²+Δd²가 된다. 공통 중심이 전체 오차 에너지의 <b>{100 * b["common_fraction"]:.1f}%</b>를 차지했다.</p>
    <p>이미지 단위 5-fold로 나누고 나머지 네 묶음에서 FP16과 RTN4 점수의 평균 차이를 구해 평가 묶음의 점수에 더했다. 정답 표시는 보정에 쓰지 않았다. 점수의 MSE는 {shift["raw"]["mse"]:.4f}에서 {shift["corrected"]["mse"]:.4f}로 감소했다. 정답 수가 {shift["raw"]["correct"]}개에서 {shift["corrected"]["correct"]}개로 늘었다. 정확도 변화의 이미지 단위 bootstrap 95% 구간은 {shift["delta_ci_pp"][0]:+.2f}~{shift["delta_ci_pp"][1]:+.2f}%p로 0을 포함한다. 같은 데이터에서 가설을 발견해 검증한 탐색적 결과다.</p></section>"""
    s += (
        "<section><h2>04　실제 이미지와 답변</h2>각 유형에서 처음 관측한 쌍이다. 괄호 안 값은 Yes와 No의 점수 차이다. 사진은 POPE에 사용된 COCO val2014 원본이다."
        + examples()
        + "</section>"
    )
    s += f"""<section><h2>05　보정에 필요한 이미지 수</h2>
    <p>같은 5개 평가 묶음을 유지하면서 각 묶음 밖에서 이미지 수를 바꿔 200번씩 표본을 뽑았다. 이미지 한 장당 질문 6개를 사용했다. 평균 점수 오차를 최소화하는 상수는 <code>c = mean(s_FP16 − s_RTN4)</code>이다. 이 상수를 더하면 같은 질문에 대한 두 이미지의 점수 차이는 그대로 유지된다.</p>
    {table(["이미지 수", "평균 점수 MSE", "MSE 감소", "평균 정확도 변화"], [[str(row["images"]), f"{row['mse_mean']:.4f}", f"{row['mse_reduction_pct']:.1f}%", f"{row['delta_pp_mean']:+.3f}%p"] for row in read("budget")])}
    {decomposition_plot()}<p>왼쪽 그림의 점 하나는 같은 질문을 받은 두 이미지다. 가로축은 두 점수가 함께 움직인 정도, 세로축은 두 점수 차이의 절반이 변한 정도다. 오른쪽은 보정 이미지 수를 달리했을 때의 평균 점수 MSE다.</p><p>16장 이후에는 MSE 감소 폭이 작았다. 200회는 같은 평가 데이터에서 보정 표본을 바꾼 횟수다. 독립적인 평가 데이터가 늘어난 것은 아니다.</p>
    <p>RTN4에서 기존에 둘 다 맞혔다가 한 개 이상 틀린 {b["lost"]}쌍 중 FP16의 중심만 복원하면 {b["loss_rescued_by_center"]}쌍, 차이만 복원하면 {b["loss_rescued_by_contrast"]}쌍이 다시 둘 다 정답이었다. 각 쌍의 FP16 결과를 이용한 사후 분석이므로 실제 배포 시 기대 성능으로 해석할 수 없다.</p></section>"""
    for tag, label in [("cpupope32", "POPE 32장"), ("cpuvqa12", "VQAv2 12쌍")]:
        if (root / (tag + "_summary.json")).exists():
            s += (
                "<section><h2>CPU 추가 검증 · "
                + label
                + "</h2>"
                + panel(tag)
                + "<p>FP16으로 저장한 원본 가중치를 FP32로 복원한 참조 모델과 같은 FP32 연산 조건에서 비교했다. GPU 표와 합산하지 않았다."
                + (
                    " VQAv2는 공식 보완 쌍 중 답변자 8명 이상이 동의한 500쌍에서 첫 12쌍만 사용한 예비 실험이다."
                    if tag == "cpuvqa12"
                    else " GPU 평가 이미지 중 첫 32장을 사용했다."
                )
                + "</p></section>"
            )
    if (root / "cpuvqa12_transfer.json").exists():
        data = read("cpuvqa12_transfer")
        s += "<section><h2>POPE 보정값이 VQAv2에서도 통할까?</h2>CPU로 평가한 POPE 192문항에서 구한 상수를 VQAv2에 그대로 더했다. VQAv2에서 추가로 조정한 값은 없다."
        s += (
            table(
                [
                    "설정",
                    "보정 상수",
                    "정답 수 / 24",
                    "두 답 모두 정답 / 12",
                    "점수 MSE",
                ],
                [
                    [
                        k.upper(),
                        f"{v['shift']:+.3f}",
                        *[
                            f"{v['raw'][key]} → {v['adjusted'][key]}"
                            for key in ("correct", "pairs")
                        ],
                        f"{v['raw']['mse']:.3f} → {v['adjusted']['mse']:.3f}",
                    ]
                    for k, v in data.items()
                ],
            )
            + "</section>"
        )
    for tag, label in [("vqa", "VQAv2 500쌍"), ("pilot", "POPE 96장 GPTQ 비교")]:
        if (root / (tag + "_summary.json")).exists():
            s += f"<section><h2>{label}</h2>" + panel(tag) + "</section>"
    if (root / "pilot_comparison.json").exists():
        s += "<section><h2>이미지 쌍이 양자화에 도움이 될까?</h2><p>같은 질문에 답이 반대인 8쌍을 보정에 사용했다. Paired는 마지막 텍스트 위치 4곳의 이미지 간 차이를 추가하고, Shuffled는 No 쪽을 한 칸씩 밀었다. 세 시드의 평균을 표시한다.</p>"
        for dataset, title in [("pilot", "첫 96장"), ("extension", "나머지 356장")]:
            if not (root / (dataset + "_comparison.json")).exists():
                continue
            data = read(dataset + "_comparison")
            methods = data.get("methods", data)
            effect = (
                data["paired_minus"]["gptq4"]
                if dataset == "pilot"
                else data["paired_minus_gptq4"]
            )
            s += f"<h3>{title} · {data['pairs']}쌍</h3>" + table(
                [
                    "방법",
                    "정답률 (%)",
                    "쌍 정답률 (%)",
                    "점수 MSE",
                    "중심 MSE",
                    "차이 MSE",
                ],
                [
                    [key]
                    + [
                        f"{np.mean(methods[key][metric]):.4f}"
                        for metric in [
                            "accuracy",
                            "pair_accuracy",
                            "score_mse",
                            "center_mse",
                            "contrast_mse",
                        ]
                    ]
                    for key in ["gptq4", "paired4", "shuffle4", "pooled4", "rtn4"]
                    if key in methods
                ],
            )
            for key, label in [
                ("accuracy", "정답률 변화 (%p)"),
                ("score_mse", "점수 MSE 변화"),
            ]:
                lo, hi = effect[key]["ci95"]
                s += f"<p>{label}　{effect[key]['mean']:+.4f}　[ {lo:+.4f}, {hi:+.4f} ]</p>"
        s += "<p>괄호 안은 세 시드를 고정하고 이미지 단위로 10,000번 다시 뽑은 95% 구간이다. Paired에서 GPTQ 값을 뺐다. 첫 96장에서는 중심 오차가 줄었지만 차이 오차는 커졌다. 점수 MSE는 전체 문항, 나머지 두 MSE는 짝을 이룬 문항에 한정했다.</p></section>"
    if (root / "gpu_transfer.json").exists():
        s += (
            "<section><h2>POPE에서 추정한 보정값을 VQAv2에 적용하면</h2><p>POPE 2,712문항에서 구한 상수를 고정한 뒤 독립된 VQAv2 1,000문항에 적용했다. 각 칸은 보정 전 → 후 순서다.</p>"
            + table(
                ["조건", "정답 수", "쌍 정답 수", "점수 MSE"],
                [
                    [key]
                    + [
                        " → ".join(
                            f"{v:.4f}" if metric == "mse" else str(v)
                            for v in item[metric]
                        )
                        for metric in ["correct", "pairs", "mse"]
                    ]
                    for key, item in read("gpu_transfer").items()
                ],
            )
            + "</section>"
        )
    s += "<section><h2>범위와 재현성</h2>"
    if not (root / "pilot_summary.json").exists():
        s += "절전 복귀 후 GPU 오류로 전체 실험이 중단됐다. 완료된 조건만 표에 포함했다. "
    s += """관측한 성능 차이는 이 모델의 제한된 Yes/No 과제에 한정된다. 다른 문항과 자유 생성에서의 효과는 미확인이다.</section></main></html>"""
    Path("report.html").write_text(s)
    public = s.replace(examples(), examples(public=True)).replace(
        "사진은 POPE에 사용된 COCO val2014 원본이다.", "사진은 COCO에서 확인할 수 있다."
    )
    assert "image/jpeg" not in public
    Path("docs/report.html").write_text(public)


if __name__ == "__main__":
    main()
