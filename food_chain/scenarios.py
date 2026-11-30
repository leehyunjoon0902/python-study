"""변수 실험: 화재 · 산성비 · 사람 · 돌연변이 · 강 (회의 '변수 리스트').

같은 seed로 '아무 일도 없는 세계(기준)'와 'event_step에 변수가 생긴 세계'를 나란히 돌려 비교한다.
학습은 다시 하지 않는다(평상시 환경에서 배운 정책이 바뀐 환경에서 어떻게 버티는지를 본다).

실행: python -m food_chain --scenarios [--policy trained|rule] [--seeds 3]
결과: data/results/scenarios/
  - scenarios_summary.csv       : 변수별 · 종별 평균 개체수 변화(기준 대비 %) · 최저점 · 멸종
  - scenarios_timeseries.png    : 변수별 개체수 시계열(연한 선 = 기준)
  - scenarios_change.png        : 변수별 · 종별 평균 변화 막대(seed 평균)
  - mutation_traits.png         : 돌연변이를 켰을 때 종별 평균 속도 형질의 변화(진화 · 군비 경쟁)
  - variables_demo.mp4 / .gif   : 같은 지도에서 변수 6가지를 동시에 보여 주는 영상
  - fire_spread.gif             : 화재가 번지는 장면
"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from . import config, render
from .simulation import make_controllers, load_tables
from .world import World

OUT_DIR = config.RESULTS_DIR / "scenarios"
VARIABLES = ("fire", "acid", "human", "mutation", "river")
LABEL = {"none": "기준(변수 없음)", "fire": "화재", "acid": "산성비", "human": "사람(사냥)",
         "mutation": "돌연변이", "river": "강"}
DESC = {"fire": "식생 18%까지 번짐 · 불탄 곳 늦게 회복",
        "acid": f"{config.ACID_RAIN_STEPS} step 동안 식물 성장 {int(config.ACID_GROWTH * 100)}%",
        "human": "늑대 > 여우 > 사슴 순으로 사냥",
        "mutation": "새끼의 속도 형질이 조금씩 변함",
        "river": "굽이치는 강 + 여울 · 강가 풀밭"}


def trigger(world, var, controllers=None):
    if var == "fire":
        return world.start_fire(controllers=controllers)
    if var == "acid":
        return world.acid_rain()
    if var == "human":
        return world.set_humans(True)
    if var == "mutation":
        return world.set_mutation(True)
    if var == "river":
        return world.add_river(controllers=controllers)
    if var == "none":
        return None
    raise ValueError(var)


def run(var, policy="trained", seed=1001, event_step=1500, steps=6000, tables=None):
    """var를 event_step에 일으키고 steps까지 돌린 개체수 · 형질 시계열."""
    if policy == "trained" and tables is None:
        tables = load_tables()
    w = World(seed=seed, mode="eval", record_history=False)
    ctrl = make_controllers(policy, w.seed, tables)
    ser = {s: [] for s in config.SPECIES}
    ser["grass"], ser["browse"] = [], []
    traits = {s: [] for s in config.SPECIES}
    extra = {}
    for t in range(steps):
        if t == event_step:
            trigger(w, var, ctrl)
        w.step(ctrl)
        for s in config.SPECIES:
            ser[s].append(w.n_alive[s])
        if t % 20 == 0:
            st = w.stats()
            ser["grass"].append(st["grass_ratio"])
            ser["browse"].append(st["browse_ratio"])
            if var == "mutation":
                for s in config.SPECIES:
                    traits[s].append(w.mean_trait(s))
    if var == "fire" and w.fires:
        extra["fire_cells"] = w.fires[0]["cells"]
        extra["fire_killed"] = sum(w.fires[0]["killed"].values())
    if var == "human":
        extra["human_kills"] = {s: w.metrics[f"deaths_{s}_human"] for s in config.SPECIES}
    return {"var": var, "policy": policy, "seed": seed, "event_step": event_step, "series": ser,
            "traits": traits, "extra": extra}


def compare(res, base, window=2500):
    e = res["event_step"]
    rows = []
    for s in config.SPECIES:
        a = res["series"][s][e:e + window]
        b = base["series"][s][e:e + window]
        pre = base["series"][s][max(0, e - 500):e]
        ref = max(1.0, sum(pre) / max(1, len(pre)))
        rows.append({"var": res["var"], "policy": res["policy"], "seed": res["seed"], "species": s,
                     "change": round((sum(a) / len(a) - sum(b) / len(b)) / ref, 4),
                     "min_ratio": round(min(a) / ref, 3),
                     "extinct": int(min(a) == 0 and min(b) > 0)})
    return rows


def _job(args):
    var, policy, seed, event_step, steps = args
    return run(var, policy, seed, event_step, steps)


def run_all(policy="trained", seeds=(1001, 1002, 1003), event_step=1500, steps=6000,
            out_dir=OUT_DIR, processes=None, out=print, video=True):
    from multiprocessing import Pool
    jobs = [(v, policy, s, event_step, steps) for s in seeds for v in ("none",) + VARIABLES]
    out(f"변수 실험: {len(jobs)}개 실행 (정책 {policy}, seed {seeds}, 변수는 step {event_step}에 발생)")
    with Pool(processes) as pool:
        results = pool.map(_job, jobs)
    by = {(r["var"], r["seed"]): r for r in results}
    rows = []
    for s in seeds:
        for v in VARIABLES:
            rows += compare(by[(v, s)], by[("none", s)])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = []
    for v in VARIABLES:
        for sp in config.SPECIES:
            g = [r for r in rows if r["var"] == v and r["species"] == sp]
            summ.append({"var": v, "policy": policy, "species": sp, "seeds": len(g),
                         "change_mean": round(sum(r["change"] for r in g) / len(g), 4),
                         "change_min": min(r["change"] for r in g),
                         "change_max": max(r["change"] for r in g),
                         "min_ratio_mean": round(sum(r["min_ratio"] for r in g) / len(g), 3),
                         "extinct": sum(r["extinct"] for r in g)})
    with open(out_dir / f"scenarios_summary_{policy}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0]))
        wr.writeheader()
        wr.writerows(summ)
    for v in VARIABLES:
        out(f"{LABEL[v]:6}: " + "  ".join(
            f"{config.SPECIES_LABEL[r['species']]} {r['change_mean'] * 100:+6.1f}%"
            + (f"(멸종 {r['extinct']})" if r["extinct"] else "")
            for r in summ if r["var"] == v))
    paths = plot(results, summ, seeds, policy, event_step, out_dir)
    if video:
        paths += demo_video(policy=policy, out_dir=out_dir)
        paths.append(fire_gif(policy=policy, out_dir=out_dir))
    return paths


def plot(results, summ, seeds, policy, event_step, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import _setup_style, COLOR
    _setup_style()
    pname = {"rule": "규칙 기반", "trained": "학습"}[policy]
    by = {(r["var"], r["seed"]): r for r in results}
    seed = seeds[0]
    base = by[("none", seed)]["series"]
    paths = []
    fig, axes = plt.subplots(len(VARIABLES), 2, figsize=(14, 3.0 * len(VARIABLES)),
                             gridspec_kw={"width_ratios": [2.6, 1]})
    for i, v in enumerate(VARIABLES):
        ax = axes[i][0]
        ser = by[(v, seed)]["series"]
        t = range(len(ser["rabbit"]))
        for s in config.SPECIES:
            ax.plot(t, base[s], color=COLOR[s], lw=0.8, alpha=0.3)
            ax.plot(t, ser[s], color=COLOR[s], lw=1.4, label=config.SPECIES_LABEL[s])
        ax.axvline(event_step, color="#c92a2a", lw=1.2, ls="--")
        ax.text(event_step + 40, ax.get_ylim()[1] * 0.85 if False else 1, f"{LABEL[v]} 발생",
                color="#c92a2a", fontsize=9, transform=ax.get_xaxis_transform(), va="top")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{LABEL[v]} — {DESC[v]} (seed {seed}, 연한 선 = 기준)", fontsize=11, loc="left")
        if i == 0:
            ax.legend(loc="upper right", ncol=4, fontsize=8, frameon=False)
        ax2 = axes[i][1]
        g = {r["species"]: r for r in summ if r["var"] == v}
        ys = [g[s]["change_mean"] * 100 for s in config.SPECIES]
        lo = [ys[k] - g[s]["change_min"] * 100 for k, s in enumerate(config.SPECIES)]
        hi = [g[s]["change_max"] * 100 - ys[k] for k, s in enumerate(config.SPECIES)]
        ax2.bar(range(4), ys, color=[COLOR[s] for s in config.SPECIES], yerr=[lo, hi], capsize=3,
                ecolor="#495057")
        ax2.axhline(0, color="#495057", lw=0.8)
        ax2.set_xticks(range(4))
        ax2.set_xticklabels([config.SPECIES_LABEL[s] + (f"\n멸종 {g[s]['extinct']}" if g[s]["extinct"] else "")
                             for s in config.SPECIES], fontsize=9)
        ax2.set_title(f"평균 개체수 변화(%) · seed {len(seeds)}개", fontsize=10)
    axes[-1][0].set_xlabel("step")
    fig.suptitle(f"변수 실험 — {pname} 정책, 변수 발생 후 2500 step을 같은 seed의 기준 세계와 비교", fontsize=13)
    fig.tight_layout()
    p = Path(out_dir) / f"scenarios_{policy}.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(p)
    # 돌연변이: 평균 형질
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for sd in seeds:
        tr = by[("mutation", sd)]["traits"]
        for s in config.SPECIES:
            xs = [i * 20 for i in range(len(tr[s]))]
            axes[0].plot(xs, tr[s], color=COLOR[s], lw=1.6 if sd == seed else 0.8,
                         alpha=1 if sd == seed else 0.45,
                         label=config.SPECIES_LABEL[s] if sd == seed else None)
    axes[0].axhline(1.0, color="#868e96", lw=0.8, ls=":")
    axes[0].axvline(event_step, color="#862e9c", ls="--")
    axes[0].set_title("종별 평균 '속도' 형질 (1.0 = 처음 값, 굵은 선 = 대표 seed)")
    axes[0].set_xlabel("step")
    axes[0].legend(frameon=False)
    ser = by[("mutation", seed)]["series"]
    for s in config.SPECIES:
        axes[1].plot(ser[s], color=COLOR[s], lw=1.3, label=config.SPECIES_LABEL[s])
        axes[1].plot(base[s], color=COLOR[s], lw=0.8, alpha=0.3)
    axes[1].set_yscale("symlog", linthresh=10)
    axes[1].set_ylim(bottom=0)
    axes[1].axvline(event_step, color="#862e9c", ls="--")
    axes[1].set_title("돌연변이를 켠 세계의 개체수 (연한 선 = 기준)")
    axes[1].set_xlabel("step")
    fig.suptitle("돌연변이: 빠를수록 사냥 · 도주에 유리하지만 더 지친다 → 어느 쪽으로 진화하나", fontsize=12)
    fig.tight_layout()
    p = Path(out_dir) / f"mutation_traits_{policy}.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(p)
    return paths


# ── 영상 ───────────────────────────────────────────────────────────────
def demo_video(policy="trained", seed=1002, event_step=60, steps=900, every=3, out_dir=OUT_DIR):
    tables = load_tables() if policy == "trained" else None
    vars_ = ("none",) + VARIABLES
    worlds, ctrls, hists = [], [], []
    for v in vars_:
        w = World(seed=seed, mode="eval")
        worlds.append(w)
        ctrls.append(make_controllers(policy, w.seed, tables))
        hists.append({s: [w.n_alive[s]] for s in config.SPECIES})
    frames = []
    cell = 6
    y_max = 60
    for t in range(steps + 1):
        if t == event_step:
            for v, w, c in zip(vars_, worlds, ctrls):
                trigger(w, v, c)
        if t:
            for w, c, h in zip(worlds, ctrls, hists):
                if w.animals:
                    w.step(c)
                for s in config.SPECIES:
                    h[s].append(w.n_alive[s])
        if t % every:
            continue
        y_max = max(y_max, *(max(h[s]) for h in hists for s in config.SPECIES))
        panels = []
        for v, w, h in zip(vars_, worlds, hists):
            m = render.render_map(w, cell)
            head = Image.new("RGB", (m.width, 40), render.BG)
            d = ImageDraw.Draw(head)
            on = t >= event_step and v != "none"
            d.text((4, 2), LABEL[v], fill=(201, 42, 42) if on else render.INK, font=render.font(17, True))
            sub = DESC.get(v, "비교 기준") if v != "none" else "비교 기준"
            if v == "mutation" and on:
                sub = "평균 속도 " + " ".join(f"{config.SPECIES_LABEL[s]} {w.mean_trait(s):.2f}"
                                           for s in config.SPECIES if w.n_alive[s])
            d.text((4, 22), sub + "   ·   " + "  ".join(f"{config.SPECIES_LABEL[s]} {w.n_alive[s]}"
                                                       for s in config.SPECIES),
                   fill=render.MUTED, font=render.font(11))
            ev = [(event_step, "")] if v != "none" else []
            chart = render.line_chart(h, (m.width, 80), t_max=steps + 1, y_max=y_max, events=ev)
            p = Image.new("RGB", (m.width, 40 + m.height + 80), render.BG)
            p.paste(head, (0, 0))
            p.paste(m, (0, 40))
            p.paste(chart, (0, 40 + m.height))
            panels.append(p)
        pw, ph = panels[0].size
        top = 64
        frame = Image.new("RGB", (3 * pw + 40, top + 2 * (ph + 10)), render.BG)
        d = ImageDraw.Draw(frame)
        d.text((10, 6), "변수 실험 — 같은 생태계에 서로 다른 변수를 넣으면?", fill=render.INK,
               font=render.font(22, True))
        d.text((10, 36), f"step {t:>4} / {steps}   (변수는 step {event_step}에 발생, 재학습 없음, seed {seed})",
               fill=render.MUTED, font=render.font(14))
        frame.paste(render.species_legend((560, 24)), (frame.width - 570, 34))
        for i, p in enumerate(panels):
            r, c = divmod(i, 3)
            frame.paste(p, (10 + c * (pw + 10), top + r * (ph + 10)))
        frames.append(frame)
    out = Path(out_dir)
    paths = [render.save_mp4(frames, out / "variables_demo.mp4", fps=24),
             render.save_gif(frames[::3], out / "variables_demo.gif", fps=8, max_width=900)]
    frames[min(len(frames) - 1, (event_step + 120) // every)].save(out / "variables_demo_frame.png")
    return [p for p in paths if p]


def fire_gif(policy="trained", seed=1002, warmup=300, out_dir=OUT_DIR):
    tables = load_tables() if policy == "trained" else None
    w = World(seed=seed, mode="eval")
    ctrl = make_controllers(policy, w.seed, tables)
    for _ in range(warmup):
        w.step(ctrl)
    w.start_fire(controllers=ctrl)
    frames = []
    t = 0
    while t < 400:
        img = render.render_map(w, 9)
        head = Image.new("RGB", (img.width, 34), render.BG)
        d = ImageDraw.Draw(head)
        f = w.fires[0]
        dead = sum(f["killed"].values())
        d.text((6, 6), f"화재 +{t} step  ·  탄 칸 {f['cells']}  ·  불에 죽은 동물 {dead}  ·  "
                       f"토끼 {w.n_alive['rabbit']} 사슴 {w.n_alive['deer']}",
               fill=render.INK, font=render.font(15, True))
        fr = Image.new("RGB", (img.width, img.height + 34), render.BG)
        fr.paste(head, (0, 0))
        fr.paste(img, (0, 34))
        frames.append(fr)
        k = 1 if w.burning else 5
        for _ in range(k):
            w.step(ctrl)
        t += k
    return render.save_gif(frames, Path(out_dir) / "fire_spread.gif", fps=10, max_width=700)
