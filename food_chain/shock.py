"""계층별 충격 실험: '어느 계층이 무너졌을 때 생태계 전체가 가장 크게 흔들리는가'(회의 아이디어).

절차(seed · 정책마다)
  1) 평소대로 warmup step 돌려 기준 상태를 만든다(학습이 끝난 정책, 번식 ON).
  2) 그 순간의 세계를 복사해 여러 갈래로 나눈다.
       - control : 아무 일도 없음(대조군)
       - noise   : 난수를 한 번만 더 써서 갈라지게 한 대조군(우연히 생기는 차이의 크기 = 잡음 바닥)
       - plant   : 식생(풀 · 관목) 칸의 fraction을 다 뜯긴 상태로(생산자 충격)
       - rabbit / deer / fox / wolf : 그 종 개체의 fraction을 무작위로 없앰
  3) 각 갈래를 after step 더 돌리고, control과 비교한다.

지표
  - shift[종]   : 충격 후 WINDOW step 동안의 평균 개체수가 대조군보다 몇 % 많은가/적은가(부호 있음,
                  충격 직전 평균 개체수 기준). 진동의 위상이 어긋나는 것(우연)에는 덜 민감하다.
  - cascade     : 충격받지 않은 다른 종들의 |shift| 평균 = 연쇄 효과의 크기.
  - impact[종]  : 충격 후 전 기간 |개체수 − 대조군 개체수| 평균 ÷ 직전 평균(궤적 차이, 참고용).
  - recovery    : 충격받은 종이 충격 직전 평균의 90%로 돌아오기까지 걸린 step(못 돌아오면 after).
  - extinct     : 충격 후 0마리가 된 적이 있는 종(외부 유입으로 다시 생겨도 센다).

실행: python -m food_chain --shock [--policy rule|trained] [--seeds 3]
결과: data/results/shock/shock_summary.csv, shock_runs.csv, 그림 3장
"""
import copy
import csv
from pathlib import Path

from . import config
from .simulation import make_controllers, load_tables
from .world import World

LAYERS = ("plant", "rabbit", "deer", "fox", "wolf")
LAYER_LABEL = {"plant": "식물(생산자)", "rabbit": "토끼", "deer": "사슴", "fox": "여우", "wolf": "늑대",
               "noise": "잡음(대조)", "control": "대조군"}
OUT_DIR = config.RESULTS_DIR / "shock"
WINDOW = 1000


def _apply_shock(world, layer, fraction, controllers):
    if layer == "control":
        return 0
    if layer == "noise":
        world.rng.random()
        return 0
    if layer == "plant":
        return world.damage_plants(fraction)
    return world.cull(layer, fraction, controllers)


def run_one(policy, seed, fraction=0.3, warmup=2000, after=3000, tables=None, layers=LAYERS):
    """한 seed · 정책의 모든 갈래를 돌려 {갈래: 개체수 시계열} 과 기준값을 돌려준다."""
    if policy == "trained" and tables is None:
        tables = load_tables()
    w = World(seed=seed, mode="eval", record_history=False)
    ctrl = make_controllers(policy, w.seed, tables)
    pre = {s: [] for s in config.SPECIES}
    for t in range(warmup):
        w.step(ctrl)
        if t >= warmup - 500:
            for s in config.SPECIES:
                pre[s].append(w.n_alive[s])
    pre_mean = {s: sum(v) / len(v) for s, v in pre.items()}
    branches = {}
    for layer in ("control", "noise") + tuple(layers):
        w2, c2 = copy.deepcopy((w, ctrl))
        removed = _apply_shock(w2, layer, fraction, c2)
        series = {s: [w2.n_alive[s]] for s in config.SPECIES}
        series["grass"] = [w2.stats()["grass_ratio"]]
        for t in range(after):
            w2.step(c2)
            for s in config.SPECIES:
                series[s].append(w2.n_alive[s])
            if t % 10 == 9:
                series["grass"].append(w2.stats()["grass_ratio"])
        branches[layer] = {"series": series, "removed": removed}
    return {"policy": policy, "seed": seed, "fraction": fraction, "pre_mean": pre_mean,
            "branches": branches, "warmup": warmup, "after": after}


def metrics(run):
    ctl = run["branches"]["control"]["series"]
    pre = run["pre_mean"]
    rows = []
    for layer, b in run["branches"].items():
        if layer == "control":
            continue
        ser = b["series"]
        row = {"policy": run["policy"], "seed": run["seed"], "fraction": run["fraction"],
               "layer": layer, "removed": b["removed"]}
        imp = []
        others = []
        for s in config.SPECIES:
            base = max(pre[s], 1.0)
            w = min(WINDOW, len(ser[s]))
            sh = (sum(ser[s][:w]) - sum(ctl[s][:w])) / w / base
            row[f"shift_{s}"] = round(sh, 4)
            if s != layer:
                others.append(abs(sh))
            dev = sum(abs(a - c) for a, c in zip(ser[s], ctl[s])) / len(ser[s]) / base
            row[f"impact_{s}"] = round(dev, 4)
            imp.append(dev)
            row[f"extinct_{s}"] = int(min(ser[s][1:]) == 0 and min(ctl[s][1:]) > 0)
            row[f"min_ratio_{s}"] = round(min(ser[s]) / base, 3)
        row["impact_total"] = round(sum(imp) / len(imp), 4)
        row["cascade"] = round(sum(others) / len(others), 4)
        if layer in config.SPECIES:
            target = 0.9 * pre[layer]
            rec = next((i for i, v in enumerate(ser[layer]) if i > 0 and v >= target), None)
            row["recovery_steps"] = rec if rec is not None else run["after"]
            row["recovered"] = int(rec is not None)
        elif layer == "plant":
            g = ser["grass"]
            g0 = run["branches"]["control"]["series"]["grass"]
            row["recovery_steps"] = next((i * 10 for i, (a, c) in enumerate(zip(g, g0))
                                          if i > 0 and a >= 0.9 * c), run["after"])
            row["recovered"] = int(row["recovery_steps"] < run["after"])
        else:
            row["recovery_steps"] = 0
            row["recovered"] = 1
        rows.append(row)
    return rows


def _job(args):
    policy, seed, fraction, warmup, after = args
    run = run_one(policy, seed, fraction, warmup, after)
    return run, metrics(run)


def run_all(policies=("rule", "trained"), seeds=(1001, 1002, 1003), fractions=(0.3, 0.6),
            warmup=2000, after=3000, out_dir=OUT_DIR, processes=None, out=print):
    from multiprocessing import Pool
    jobs = [(p, s, f, warmup, after) for p in policies for f in fractions for s in seeds]
    out(f"계층별 충격 실험: {len(jobs)}개 작업 (정책 {policies}, 비율 {fractions}, seed {seeds})")
    with Pool(processes) as pool:
        results = pool.map(_job, jobs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for _, rs in results for r in rs]
    with open(out_dir / "shock_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summ = summarize(rows)
    with open(out_dir / "shock_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows(summ)
    paths = plot(summ, results, out_dir)
    for r in summ:
        if r["fraction"] == fractions[0]:
            out(f"[{r['policy']:7}] {LAYER_LABEL[r['layer']]:8} 연쇄 {r['cascade'] * 100:5.1f}%  "
                + " ".join(f"{config.SPECIES_LABEL[s]} {r[f'shift_{s}'] * 100:+6.1f}%" for s in config.SPECIES)
                + f"  회복 {r['recovery_steps']:.0f} step  멸종 {r['extinctions']}")
    return paths


def summarize(rows):
    keys = sorted({(r["policy"], r["fraction"], r["layer"]) for r in rows},
                  key=lambda k: (k[0], k[1], (("noise",) + LAYERS).index(k[2])))
    out = []
    for p, f, layer in keys:
        g = [r for r in rows if (r["policy"], r["fraction"], r["layer"]) == (p, f, layer)]
        n = len(g)
        row = {"policy": p, "fraction": f, "layer": layer, "seeds": n}
        for s in config.SPECIES:
            row[f"shift_{s}"] = round(sum(r[f"shift_{s}"] for r in g) / n, 4)
        for s in config.SPECIES:
            row[f"impact_{s}"] = round(sum(r[f"impact_{s}"] for r in g) / n, 4)
        row["cascade"] = round(sum(r["cascade"] for r in g) / n, 4)
        row["cascade_min"] = min(r["cascade"] for r in g)
        row["cascade_max"] = max(r["cascade"] for r in g)
        row["impact_total"] = round(sum(r["impact_total"] for r in g) / n, 4)
        row["recovery_steps"] = round(sum(r["recovery_steps"] for r in g) / n, 1)
        row["recovered"] = sum(r["recovered"] for r in g)
        row["extinctions"] = sum(r[f"extinct_{s}"] for r in g for s in config.SPECIES)
        out.append(row)
    return out


def plot(summ, results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .plots import _setup_style, COLOR
    _setup_style()
    paths = []
    policies = sorted({r["policy"] for r in summ}, key=lambda p: ("rule", "trained").index(p))
    fractions = sorted({r["fraction"] for r in summ})
    pname = {"rule": "규칙 기반", "trained": "학습"}
    layers = ("noise",) + LAYERS
    # 1) 생태계 전체 영향 막대
    fig, axes = plt.subplots(len(fractions), len(policies), figsize=(6.2 * len(policies), 3.9 * len(fractions)),
                             squeeze=False)
    for i, f in enumerate(fractions):
        for j, p in enumerate(policies):
            ax = axes[i][j]
            g = {r["layer"]: r for r in summ if r["policy"] == p and r["fraction"] == f}
            ys = [g[l]["cascade"] * 100 for l in layers]
            lo = [g[l]["cascade"] * 100 - g[l]["cascade_min"] * 100 for l in layers]
            hi = [g[l]["cascade_max"] * 100 - g[l]["cascade"] * 100 for l in layers]
            cols = ["#adb5bd", COLOR["grass"]] + [COLOR[s] for s in config.SPECIES]
            ax.bar(range(len(layers)), ys, color=cols, yerr=[lo, hi], capsize=3, ecolor="#495057")
            ax.axhline(ys[0], color="#868e96", ls=":", lw=1)
            ax.set_xticks(range(len(layers)))
            ax.set_xticklabels([LAYER_LABEL[l] for l in layers], fontsize=9)
            ax.set_ylabel("다른 종의 평균 개체수 변화(%)")
            ax.set_title(f"{pname[p]} 정책 · {int(f * 100)}% 충격 — 연쇄 효과(다른 종 |변화| 평균)")
            for x, (y, l) in enumerate(zip(ys, layers)):
                ex = g[l]["extinctions"]
                ax.text(x, y + max(hi) * 0.05 + 0.5, f"{y:.0f}%" + (f"\n멸종 {ex}" if ex else ""),
                        ha="center", fontsize=8.5)
    fig.suptitle(f"어느 계층이 흔들렸을 때 다른 종이 가장 크게 달라지는가 — 충격 후 {WINDOW} step 평균, "
                 "대조군 대비 (막대 = seed 평균, 선 = 최소~최대)",
                 fontsize=12)
    fig.tight_layout()
    p1 = Path(out_dir) / "shock_total_impact.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)
    # 2) 충격 계층 × 영향받은 종 열지도
    fig, axes = plt.subplots(len(fractions), len(policies), figsize=(5.6 * len(policies), 4.2 * len(fractions)),
                             squeeze=False)
    for i, f in enumerate(fractions):
        for j, p in enumerate(policies):
            ax = axes[i][j]
            g = {r["layer"]: r for r in summ if r["policy"] == p and r["fraction"] == f}
            M = np.array([[g[l][f"shift_{s}"] * 100 for s in config.SPECIES] for l in layers])
            vm = max(40, float(np.abs(M).max()))
            im = ax.imshow(M, cmap="RdBu", vmin=-vm, vmax=vm)
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    ax.text(b, a, f"{M[a, b]:+.0f}", ha="center", va="center",
                            color="white" if abs(M[a, b]) > 0.6 * vm else "#222", fontsize=10)
            ax.set_xticks(range(len(config.SPECIES)))
            ax.set_xticklabels([config.SPECIES_LABEL[s] for s in config.SPECIES])
            ax.set_yticks(range(len(layers)))
            ax.set_yticklabels([LAYER_LABEL[l] + " 충격" for l in layers])
            ax.set_xlabel(f"영향받은 종 (충격 후 {WINDOW} step 평균, 대조군 대비 %)")
            ax.set_title(f"{pname[p]} 정책 · {int(f * 100)}% 충격")
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("연쇄 효과: 한 계층을 흔들면 다른 종은 늘어나나(파랑) 줄어드나(빨강)", fontsize=12)
    fig.tight_layout()
    p2 = Path(out_dir) / "shock_cascade_heatmap.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)
    # 3) 대표 seed 시계열(첫 정책 · 가장 큰 비율 · 첫 seed)
    run = next(r for r, _ in results if r["fraction"] == max(fractions) and r["policy"] == policies[0])
    paths.append(plot_example(run, out_dir))
    return paths


def plot_example(run, out_dir=OUT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import _setup_style, COLOR
    _setup_style()
    pname = {"rule": "규칙 기반", "trained": "학습"}
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), sharex=True)
    t = list(range(run["after"] + 1))
    ctl = run["branches"]["control"]["series"]
    for ax, layer in zip(axes.flat, ("noise",) + LAYERS):
        ser = run["branches"][layer]["series"]
        for s in config.SPECIES:
            c = COLOR[s]
            ax.plot(t, ctl[s], color=c, lw=0.9, alpha=0.35)
            ax.plot(t, ser[s], color=c, lw=1.6, label=config.SPECIES_LABEL[s])
        ax.set_title(f"{LAYER_LABEL[layer]} 충격 (연한 선 = 대조군)")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_ylim(bottom=0)
    axes[0][0].legend(loc="upper right", fontsize=8, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("충격 후 step")
    fig.suptitle(f"충격 후 개체수 변화 예시 — {pname[run['policy']]} 정책, seed {run['seed']}, "
                 f"{int(run['fraction'] * 100)}% 충격 (세로축 로그)", fontsize=12)
    fig.tight_layout()
    p3 = Path(out_dir) / "shock_timeseries_example.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    return p3
