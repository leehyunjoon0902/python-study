"""무리 생활 실험: 사슴이 '무리 짓기' 전략을 쓰면 생태계가 어떻게 바뀌는가(회의 아이디어 'ex: 무리생활').

현실의 근거: 무리 안의 개체는 포식자에게 잡힐 확률이 줄어든다(희석 효과 · 다수의 눈 효과).
여기서는 사슴 주변 HERD_RADIUS(2칸) 안의 동료 수 k에 따라 늑대의 포획 확률이 1/(1 + 0.35·k)배가 된다.
보상은 바꾸지 않는다: '무리를 지어라'라고 가르치지 않고, 무리가 유리한 환경만 만들어 둔다.

세 가지 조건을 같은 지도(seed)에서 비교한다.
  A. 기존          : 희석 효과 없음, 원래 Q-Table(data/q_tables)
  B. 희석 효과만   : 희석 효과 있음, 원래 Q-Table(사슴은 동료를 보지 못함 → 행동은 그대로)
  C. 무리 학습     : 희석 효과 있음, 사슴 State에 '가장 가까운 동료 방향'(6가지)을 붙여 4종 모두 새로 학습
                     (data/q_tables_herd). 사슴이 스스로 무리를 짓는 법을 배우는가?
지표: 무리 정도(사슴 1마리당 2칸 안 동료 수), 사슴 · 늑대 평균 수, 늑대의 사슴 사냥 수, 공존 여부.

실행
    python -m food_chain --herd-train      # C 조건 학습(약 6분)
    python -m food_chain --herd            # A/B/C 비교 → data/results/herd/
"""
import csv
from pathlib import Path
from random import Random

from . import config

HERD_Q_DIR = config.ROOT / "data" / "q_tables_herd"
HERD_REWARD_Q_DIR = config.ROOT / "data" / "q_tables_herd_reward"
D_REWARD = 0.02
OUT_DIR = config.RESULTS_DIR / "herd"
CONDS = ("A", "B", "C", "D")
COND_LABEL = {"A": "A. 기존", "B": "B. 희석 효과만(행동 그대로)", "C": "C. 무리 정보로 새로 학습",
              "D": f"D. C + 무리 본능 보상(+{D_REWARD})"}


def enable(q_dir=HERD_Q_DIR, reward=0.0):
    """이 프로세스에서 무리 실험을 켠다(상태 모양이 바뀌므로 Q-Table 폴더도 바꾼다)."""
    from . import rl
    config.HERD_ENABLED = True
    config.HERD_REWARD = reward
    config.Q_TABLE_DIR = Path(q_dir)
    rl.configure()


def train_herd(out=print, reward=False, **kw):
    """C 조건(reward=False) 또는 D 조건(reward=True, 무리 본능 보상)을 학습한다."""
    if reward:
        enable(HERD_REWARD_Q_DIR, D_REWARD)
    else:
        enable()
    from .train import train
    d = OUT_DIR / ("train_D" if reward else "train_C")
    d.mkdir(parents=True, exist_ok=True)
    return train(results_dir=d, out=out, **kw)


class _DropHerd:
    """원래(무리 성분 없는) Q-Table로 행동하는 정책: 관측의 마지막 성분(동료 방향)을 버린다."""

    def __init__(self, base):
        self.base = base

    def act(self, world, a, obs):
        return self.base.act(world, a, obs[:-1])

    def died(self, world, a):
        self.base.died(world, a)


def _run(args):
    cond, seed, steps = args
    from . import rl
    from .world import World
    if cond == "A":
        tables = {s: rl.QTable.load(s) for s in config.SPECIES}
    else:
        orig = {s: rl.QTable.load(s) for s in config.SPECIES} if cond == "B" else None
        enable()
        if cond == "B":
            tables = orig
            rl.STATE_SHAPE["deer"] = rl.STATE_SHAPE["deer"][:-1]        # 원래 표 모양으로 읽고 쓴다
            rl.ENCODERS["deer"] = rl._encoder(rl.STATE_SHAPE["deer"])
        else:
            tables = {s: rl.QTable.load(s) for s in config.SPECIES}
    if cond == "D":
        enable(HERD_REWARD_Q_DIR, 0.0)          # 평가 때는 보상이 행동에 영향을 주지 않는다
        tables = {s: rl.QTable.load(s) for s in config.SPECIES}
    w = World(seed=seed, mode="eval", record_history=False)
    ctrl = {}
    for i, s in enumerate(config.SPECIES):
        rng = Random(w.seed * 1000003 + 17 + i)
        pol = rl.QPolicy(tables[s], epsilon=config.EVAL_EPSILON, learn=False, rng=rng)
        ctrl[s] = _DropHerd(pol) if (cond == "B" and s in config.HERD_SPECIES) else pol
    ser = {s: [] for s in config.SPECIES}
    herd = []
    extinct = {}
    for t in range(steps):
        w.step(ctrl)
        for s in config.SPECIES:
            ser[s].append(w.n_alive[s])
            if w.n_alive[s] == 0 and s not in extinct:
                extinct[s] = t
        if t % 10 == 0:
            herd.append(w.herd_index("deer") if w.n_alive["deer"] else 0.0)
    m = w.metrics
    deer_steps = max(1, m["agent_steps_deer"])
    return {"cond": cond, "seed": seed, "series": ser, "herd": herd,
            "mean": {s: sum(v) / len(v) for s, v in ser.items()},
            "herd_index": sum(herd) / len(herd),
            "wolf_kills_deer": m["kills_wolf_deer"],
            "deer_predation_per_1000": 1000 * m["deaths_deer_predation"] / deer_steps,
            "extinct": extinct}


def compare(seeds=(1001, 1002, 1003, 1004), steps=4000, out_dir=OUT_DIR, processes=None, out=print):
    for d in (HERD_Q_DIR, HERD_REWARD_Q_DIR):
        if not (d / "deer.json").exists():
            raise FileNotFoundError(f"무리 학습 Q-Table이 없습니다: {d} (먼저 --herd-train)")
    from multiprocessing import get_context
    jobs = [(c, s, steps) for s in seeds for c in CONDS]
    # 조건마다 config · 상태 모양을 바꾸므로 작업마다 새 프로세스(spawn, maxtasksperchild=1)
    with get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        res = pool.map(_run, jobs)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in res:
        row = {"cond": r["cond"], "seed": r["seed"], "herd_index": round(r["herd_index"], 3),
               "wolf_kills_deer": r["wolf_kills_deer"],
               "deer_predation_per_1000": round(r["deer_predation_per_1000"], 3),
               "extinct": ",".join(f"{s}@{t}" for s, t in r["extinct"].items())}
        for s in config.SPECIES:
            row[f"mean_{s}"] = round(r["mean"][s], 1)
        rows.append(row)
    with open(out_dir / "herd_compare.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summ = {}
    for c in CONDS:
        g = [r for r in rows if r["cond"] == c]
        summ[c] = {k: sum(r[k] for r in g) / len(g)
                   for k in ("herd_index", "wolf_kills_deer", "deer_predation_per_1000",
                             "mean_deer", "mean_wolf", "mean_rabbit", "mean_fox")}
        summ[c]["extinct_runs"] = sum(1 for r in g if r["extinct"])
        out(f"{COND_LABEL[c]:24} 무리 정도 {summ[c]['herd_index']:.2f}  사슴 {summ[c]['mean_deer']:.0f}  "
            f"늑대 {summ[c]['mean_wolf']:.1f}  늑대의 사슴 사냥 {summ[c]['wolf_kills_deer']:.0f}  "
            f"사슴 포식 사망/1000 {summ[c]['deer_predation_per_1000']:.2f}  멸종 있는 실행 {summ[c]['extinct_runs']}")
    paths = [_plot(res, summ, seeds, out_dir)]
    return paths, summ


SHORT = {"A": "A 기존", "B": "B 희석만", "C": "C 무리 정보", "D": "D 정보+본능 보상"}
CC = {"A": "#868e96", "B": "#4dabf7", "C": "#7048c8", "D": "#e64980"}


def _bars(summ, n_seeds, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import _setup_style
    _setup_style()
    conds = [c for c in CONDS if c in summ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    keys = (("herd_index", "무리 정도\n(사슴 1마리당 2칸 안 동료 수)", "{:.2f}"),
            ("mean_deer", "사슴 평균 수", "{:.0f}"), ("mean_wolf", "늑대 평균 수", "{:.1f}"),
            ("wolf_kills_deer", "늑대가 잡은 사슴 수(4000 step)", "{:.0f}"))
    for ax, (k, title, fmt) in zip(axes, keys):
        ys = [summ[c][k] for c in conds]
        ax.bar(range(len(conds)), ys, color=[CC[c] for c in conds])
        for x, y in enumerate(ys):
            ax.text(x, y, fmt.format(y), ha="center", va="bottom")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([SHORT[c] for c in conds], fontsize=9)
        ax.set_title(title)
    fig.suptitle(f"무리 생활 실험 — 희석 효과(동료 1마리당 포획 확률 ÷(1+{config.HERD_DILUTION})) · "
                 f"seed {n_seeds}개 × 4000 step 평균   "
                 f"(B: 행동 그대로 · C: 동료 방향을 보고 새로 학습 · D: C + 동료 곁에 있으면 +{D_REWARD})",
                 fontsize=11)
    fig.tight_layout()
    p = Path(out_dir) / "herd_compare.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def replot_from_csv(out_dir=OUT_DIR):
    rows = list(csv.DictReader(open(Path(out_dir) / "herd_compare.csv", encoding="utf-8")))
    summ = {}
    for c in CONDS:
        g = [r for r in rows if r["cond"] == c]
        if g:
            summ[c] = {k: sum(float(r[k]) for r in g) / len(g)
                       for k in ("herd_index", "wolf_kills_deer", "mean_deer", "mean_wolf")}
    n = len({r["seed"] for r in rows})
    return _bars(summ, n, out_dir)


def _plot(res, summ, seeds, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import _setup_style
    p = _bars(summ, len(seeds), out_dir)
    _setup_style()
    cc = CC
    # 무리 정도 시계열
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for r in res:
        if r["seed"] == seeds[0]:
            ax.plot([i * 10 for i in range(len(r["herd"]))], r["herd"], color=cc[r["cond"]],
                    label=COND_LABEL[r["cond"]], lw=1.3)
    ax.set_title(f"사슴 무리 정도의 시간 변화 (seed {seeds[0]})")
    ax.set_xlabel("step")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "herd_index_timeseries.png", dpi=140)
    plt.close(fig)
    return p
