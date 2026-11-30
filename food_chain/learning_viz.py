"""학습 과정 시각화: '학습이 진행되면서 행동이 어떻게 바뀌는가'를 영상 · 그림으로 만든다.

먼저 체크포인트가 있어야 한다(학습 중간의 Q-Table):
    python -m food_chain --train-checkpoints      # 약 6분, data/q_tables/checkpoints/ep0000 ~ ep0200
그다음
    python -m food_chain --learning-viz           # data/results/learning/ 에 GIF · MP4 · PNG

만드는 것
  1) learning_stages.mp4/.gif : 같은 지도 · 같은 초기 배치에서 학습 단계별(episode 0, 40, 80, 120, 160, 200)
                                 정책을 동시에 돌린 영상. 학습 전에는 금방 멸종하고, 학습할수록 오래 공존한다.
  2) policy_arrows.gif / policy_arrows_grid.png
                               : 포식자(또는 먹이)를 가운데 두고, 주변 칸에 있는 동물이 학습된 Q-Table에서
                                 어느 쪽으로 움직이는지를 화살표로 그린 '행동 지도'. episode가 지날수록
                                 초식은 도망가는 쪽으로, 육식은 쫓아가는 쪽으로 화살표가 정렬된다.
  3) policy_scores.png        : 위 행동 지도를 점수로 바꾼 학습 곡선
                                 (위협이 가까운 모든 상태 중 '도망'을 고른 비율, 먹이가 보이는 상태 중 '추적' 비율).
  4) policy_compare.mp4/.gif : 무작위 · 규칙 기반 · 학습 정책을 같은 지도에서 나란히 돌린 영상(진동 비교).
"""
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

from . import config, render
from .rl import QTable, make_policy, STATE_SHAPE, decode, ENCODERS
from .world import World, direction

CHECKPOINT_DIR = config.Q_TABLE_DIR / "checkpoints"
OUT_DIR = config.RESULTS_DIR / "learning"
PHASE = {0: "학습 전", 80: "초식 학습 끝", 160: "육식 학습 끝", 200: "최종"}


def checkpoint_episodes(ckpt_dir=CHECKPOINT_DIR):
    d = Path(ckpt_dir)
    return sorted(int(p.name[2:]) for p in d.glob("ep*") if p.is_dir())


def load_checkpoint(ep, ckpt_dir=CHECKPOINT_DIR):
    d = Path(ckpt_dir) / f"ep{ep:04d}"
    return {s: QTable.load(s, d / f"{s}.json") for s in config.SPECIES}


def _phase_label(ep, last):
    if ep == 0:
        return "학습 전"
    if ep <= 80:
        return "① 초식 학습 중" if ep < 80 else "① 초식 학습 끝"
    if ep <= 160:
        return "② 육식 학습 중" if ep < 160 else "② 육식 학습 끝"
    return "③ 번갈아 미세조정" if ep < last else "최종"


# ── 1) 학습 단계별 동시 재생 ─────────────────────────────────────────────
def _controllers(tables_or_mode, seed):
    out = {}
    for i, s in enumerate(config.SPECIES):
        rng = Random(seed * 1000003 + 17 + i)
        if isinstance(tables_or_mode, str):
            out[s] = make_policy(s, tables_or_mode, rng)
        else:
            out[s] = make_policy(s, "trained", rng, tables_or_mode[s])
    return out


def _panel(world, hist, label, sub, cell, t_max, y_max):
    m = render.render_map(world, cell)
    W = m.width
    head = Image.new("RGB", (W, 40), render.BG)
    d = ImageDraw.Draw(head)
    d.text((4, 2), label, fill=render.INK, font=render.font(17, True))
    counts = "  ".join(f"{config.SPECIES_LABEL[s]} {world.n_alive[s]}" for s in config.SPECIES)
    d.text((4, 22), f"{sub}   ·   {counts}", fill=render.MUTED, font=render.font(12))
    chart = render.line_chart(hist, (W, 92), t_max=t_max, y_max=y_max)
    out = Image.new("RGB", (W, 40 + m.height + chart.height), render.BG)
    out.paste(head, (0, 0))
    out.paste(m, (0, 40))
    out.paste(chart, (0, 40 + m.height))
    return out


def run_side_by_side(entries, seed=1002, steps=1500, every=5, cell=6, cols=3, title=""):
    """entries = [(제목, 부제, Q-Table dict 또는 'random'|'rule'|'trained'), ...] → 프레임 목록.

    모든 패널이 같은 seed(같은 지도 · 같은 초기 배치)로 시작한다.
    """
    worlds, ctrls, hists = [], [], []
    for _, _, pol in entries:
        w = World(seed=seed, mode="eval")
        worlds.append(w)
        ctrls.append(_controllers(pol, seed))
        hists.append({s: [w.n_alive[s]] for s in config.SPECIES})
    y_max = 60.0
    frames = []
    rows = (len(entries) + cols - 1) // cols
    for t in range(steps + 1):
        if t:
            for w, c, h in zip(worlds, ctrls, hists):
                if w.animals:
                    w.step(c)
                for s in config.SPECIES:
                    h[s].append(w.n_alive[s])
        if t % every:
            continue
        y_max = max(y_max, *(max(h[s]) for h in hists for s in config.SPECIES))
        panels = [_panel(w, h, e[0], e[1], cell, steps + 1, y_max)
                  for w, h, e in zip(worlds, hists, entries)]
        pw, ph = panels[0].size
        top = 64
        frame = Image.new("RGB", (cols * pw + (cols + 1) * 10, top + rows * (ph + 10)), render.BG)
        d = ImageDraw.Draw(frame)
        d.text((10, 6), title, fill=render.INK, font=render.font(22, True))
        d.text((10, 36), f"step {t:>5} / {steps}   (같은 지도 · 같은 초기 배치 seed {seed})",
               fill=render.MUTED, font=render.font(14))
        frame.paste(render.species_legend((560, 24)), (frame.width - 570, 34))
        for i, p in enumerate(panels):
            r, c = divmod(i, cols)
            frame.paste(p, (10 + c * (pw + 10), top + r * (ph + 10)))
        frames.append(frame)
    return frames, hists


def learning_stages(ckpt_dir=CHECKPOINT_DIR, out_dir=OUT_DIR, episodes=(0, 40, 80, 120, 160, 200),
                    seed=1002, steps=1500, every=5):
    eps = checkpoint_episodes(ckpt_dir)
    episodes = [e for e in episodes if e in eps]
    last = eps[-1]
    entries = [(f"episode {e}", _phase_label(e, last), load_checkpoint(e, ckpt_dir))
               for e in episodes]
    frames, hists = run_side_by_side(entries, seed=seed, steps=steps, every=every,
                                     title="학습 단계별 정책 비교 — 같은 생태계에 학습 중간의 Q-Table을 넣어 돌린 결과")
    out = Path(out_dir)
    paths = [render.save_mp4(frames, out / "learning_stages.mp4", fps=24),
             render.save_gif(frames[::4], out / "learning_stages.gif", fps=8, max_width=900)]
    frames[-1].save(out / "learning_stages_last.png")
    frames[len(frames) // 3].save(out / "learning_stages_mid.png")
    survive = {e: {s: next((i for i, v in enumerate(h[s]) if v == 0), None) for s in config.SPECIES}
               for e, h in zip(episodes, hists)}
    return [p for p in paths if p], survive


def policy_compare(out_dir=OUT_DIR, seed=1002, steps=4000, every=10):
    entries = [("무작위 정책", "학습 없음 (비교 기준)", "random"),
               ("규칙 기반 정책", "사람이 짠 규칙", "rule"),
               ("학습된 정책", "SARSA · Q-Learning 200 episode", "trained")]
    frames, _ = run_side_by_side(entries, seed=seed, steps=steps, every=every, cols=3,
                                 title="정책 비교 — 무작위 · 규칙 기반 · 학습")
    out = Path(out_dir)
    paths = [render.save_mp4(frames, out / "policy_compare.mp4", fps=24),
             render.save_gif(frames[::5], out / "policy_compare.gif", fps=8, max_width=900)]
    frames[-1].save(out / "policy_compare_last.png")
    return [p for p in paths if p]


# ── 2) 행동 지도(화살표) · 3) 행동 점수 ────────────────────────────────────
ARROW = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}       # 방향 코드 → (dx, dy) 화면 좌표

# (보는 종, 상대 종, 설명, 관측 튜플을 만드는 함수(방향, 거리 구간), '좋은 행동' 판정)
def _obs_rabbit(d, near):
    return (2, 2, 0, 0, d, near)


def _obs_deer(d, near):
    return (2, 2, 0, 0, d, near, 0)


def _obs_fox(d, near):
    return (0, 2, d, near, 0)


def _obs_wolf(d, near):
    return (0, 2, d, near, 0, 2)


OPP = {1: 2, 2: 1, 3: 4, 4: 3}
PANELS = (
    ("rabbit", "fox", "토끼: 여우를 보면?", _obs_rabbit, "flee"),
    ("deer", "wolf", "사슴: 늑대를 보면?", _obs_deer, "flee"),
    ("fox", "rabbit", "여우(배고픔): 토끼를 보면?", _obs_fox, "chase"),
    ("wolf", "deer", "늑대(배고픔): 사슴을 보면?", _obs_wolf, "chase"),
)


def _greedy(table, species, obs):
    row = table.q[ENCODERS[species](obs)]
    best = max(row)
    if all(v == 0.0 for v in row):
        return None                                  # 한 번도 학습되지 않은 상태
    return row.index(best)


def _vote(table, sp, kind, d, near):
    """(상대 방향 d, 거리 구간 near)인 모든 상태(배고픔 · 목마름 · 먹이/물 방향 등 나머지 성분 전부) 가운데
    학습된 상태들의 greedy 행동을 세어 가장 많은 행동과 그 비율을 돌려준다(없으면 (None, 0))."""
    counts = [0] * 5
    for idx, row in enumerate(table.q):
        if all(v == 0.0 for v in row):
            continue
        o = decode(sp, idx)
        od, odist = (o[4], o[5]) if kind == "flee" else (o[2], o[3])
        if od != d or odist != near:
            continue
        if kind == "chase" and o[0] == 2:            # 배부르면 사냥하지 않으므로 제외
            continue
        counts[row.index(max(row))] += 1
    n = sum(counts)
    if not n:
        return None, 0.0
    best = max(range(5), key=lambda i: counts[i])
    return best, counts[best] / n


def _good(kind, d, action):
    """d = 상대가 있는 방향. 도망 = 반대쪽으로, 추적 = 그쪽으로(덮치기 포함)."""
    if action is None:
        return None
    return action == (OPP[d] if kind == "flee" else d)


def policy_scores(tables):
    """종별 '좋은 행동' 비율과 학습된 상태 비율.

    대상 상태 = 위협(초식) / 먹이(육식)가 시야 안에 있는 모든 상태. 그중 Q 값이 한 번이라도
    갱신된 상태만 세고(coverage), 가장 높은 Q의 행동이 도망(반대 방향) / 추적(그 방향)이면 정답.
    """
    out = {}
    for sp, _, _, _, kind in PANELS:
        table = tables[sp]
        shape = STATE_SHAPE[sp]
        n = good = seen = toward = 0
        for idx in range(len(table.q)):
            o = decode(sp, idx)
            d, dist = (o[4], o[5]) if kind == "flee" else (o[2], o[3])
            if not d or dist != 1:                   # '가까움' 구간만
                continue
            if kind == "chase" and o[0] == 2:        # 배부르면 사냥하지 않으므로 제외
                continue
            n += 1
            row = table.q[idx]
            if all(v == 0.0 for v in row):
                continue
            seen += 1
            act = row.index(max(row))
            if act == (OPP[d] if kind == "flee" else d):
                good += 1
            if act == d:
                toward += 1
        out[sp] = {"states": n, "seen": seen, "good": good,
                   "rate": good / seen if seen else 0.0, "coverage": seen / n if n else 0.0,
                   "toward": toward / seen if seen else 0.0}
        del shape
    return out


def _arrow(d, cx, cy, action, color, size):
    if action == 0:
        d.ellipse((cx - size * 0.22, cy - size * 0.22, cx + size * 0.22, cy + size * 0.22),
                  outline=color, width=2)
        return
    dx, dy = ARROW[action]
    L = size * 0.38
    x0, y0, x1, y1 = cx - dx * L, cy - dy * L, cx + dx * L, cy + dy * L
    d.line((x0, y0, x1, y1), fill=color, width=3)
    hx, hy = -dy, dx
    h = size * 0.2
    d.polygon([(x1 + dx * 2, y1 + dy * 2), (x1 - dx * h + hx * h * 0.8, y1 - dy * h + hy * h * 0.8),
               (x1 - dx * h - hx * h * 0.8, y1 - dy * h - hy * h * 0.8)], fill=color)


def arrow_panel(table, sp, other, title, obs_fn, kind, size=30):
    """상대(other)를 가운데 두고, 시야 안 각 칸에 있을 때 sp가 고르는 행동을 화살표로 그린다."""
    v = config.VISION[sp]
    near = config.NEAR_DIST[sp]
    n = 2 * v + 1
    W = n * size
    img = Image.new("RGB", (W, W + 30), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((4, 4), title, fill=render.INK, font=render.font(15, True))
    top = 30
    good = bad = unk = 0
    cache = {}
    for gy in range(n):
        for gx in range(n):
            dy, dx = gy - v, gx - v
            dist = abs(dx) + abs(dy)
            x0, y0 = gx * size, top + gy * size
            if dist == 0:
                fill, edge = render.ANIMAL[other]
                pad = size * 0.15
                if other in config.CARNIVORES:
                    d.rectangle((x0 + pad, y0 + pad, x0 + size - pad, y0 + size - pad), fill=fill, outline=edge, width=2)
                else:
                    d.ellipse((x0 + pad, y0 + pad, x0 + size - pad, y0 + size - pad), fill=fill, outline=edge, width=2)
                continue
            if dist > v:
                continue
            # sp가 (dy, dx)에 있으면 상대는 (-dy, -dx) 방향
            od = direction(-dy, -dx)
            key = (od, 1 if dist <= near else 2)
            if key not in cache:
                cache[key] = _vote(table, sp, kind, *key)
            act, share = cache[key]
            ok = _good(kind, od, act)
            bg = (238, 242, 246) if dist > near else (226, 232, 240)
            d.rectangle((x0, y0, x0 + size - 1, y0 + size - 1), fill=bg)
            if act is None:
                unk += 1
                d.text((x0 + size * 0.38, y0 + size * 0.2), "?", fill=(170, 170, 170), font=render.font(13))
                continue
            color = (25, 135, 84) if ok else (214, 51, 108)
            color = render._mix((255, 255, 255), color, 0.35 + 0.65 * share)   # 연할수록 의견이 갈림
            good += ok
            bad += not ok
            _arrow(d, x0 + size / 2, y0 + size / 2, act, color, size)
    return img


def policy_arrows(ckpt_dir=CHECKPOINT_DIR, out_dir=OUT_DIR):
    eps = checkpoint_episodes(ckpt_dir)
    last = eps[-1]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    frames = []
    for e in eps:
        tables = load_checkpoint(e, ckpt_dir)
        scores[e] = policy_scores(tables)
        panels = [arrow_panel(tables[sp], sp, other, title, fn, kind)
                  for sp, other, title, fn, kind in PANELS]
        frames.append((e, panels))
    # 점수 곡선(가로축 episode)
    curve_w, curve_h = 520, 250

    def curve(upto):
        img = Image.new("RGB", (curve_w, curve_h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        left, top, right, bottom = 44, 26, 12, 30
        pw, ph = curve_w - left - right, curve_h - top - bottom
        d.text((left, 4), "'좋은 행동' 비율 (도망 / 추적, 가까운 상태 기준)", fill=render.INK, font=render.font(13, True))
        d.rectangle((left, top, left + pw, top + ph), outline=(200, 200, 200))
        for f in (0, 0.25, 0.5, 0.75, 1.0):
            y = top + ph - ph * f
            d.line((left, y, left + pw, y), fill=(236, 236, 236))
            d.text((4, y - 8), f"{int(f * 100)}%", fill=render.MUTED, font=render.font(11))
        yc = top + ph - ph * 0.2
        for xx in range(left, left + pw, 8):
            d.line((xx, yc, xx + 4, yc), fill=(150, 150, 150))
        d.text((left + pw - 70, yc - 15), "무작위 20%", fill=render.MUTED, font=render.font(10))
        for x_ep in (0, 80, 160, last):
            x = left + pw * x_ep / last
            d.line((x, top, x, top + ph), fill=(220, 220, 220))
            d.text((x - 8, top + ph + 6), str(x_ep), fill=render.MUTED, font=render.font(11))
        d.text((left + pw - 52, top + ph + 6 + 0), "", fill=render.MUTED)
        for sp, *_ in PANELS:
            pts = [(left + pw * e / last, top + ph - ph * scores[e][sp]["rate"]) for e in eps if e <= upto]
            if len(pts) > 1:
                d.line(pts, fill=render.LINE[sp], width=3)
            if pts:
                d.ellipse((pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4), fill=render.LINE[sp])
        lx = left + 6
        for sp, *_ in PANELS:
            d.line((lx, top + 10, lx + 14, top + 10), fill=render.LINE[sp], width=3)
            d.text((lx + 17, top + 2), config.SPECIES_LABEL[sp], fill=render.INK, font=render.font(11))
            lx += 50
        return img

    gif_frames = []
    for e, panels in frames:
        pw = sum(p.width for p in panels) + 10 * (len(panels) + 1)
        ph = max(p.height for p in panels)
        frame = Image.new("RGB", (pw, 70 + ph + 10 + curve_h + 10), render.BG)
        d = ImageDraw.Draw(frame)
        d.text((10, 6), f"학습된 행동 지도 — episode {e} / {last}  ({_phase_label(e, last)})",
               fill=render.INK, font=render.font(22, True))
        d.text((10, 38), "가운데 = 상대 동물, 화살표 = 그 칸에 있을 때 가장 많이 고르는 행동(학습된 모든 상태의 다수결, "
                         "연할수록 갈림)   초록 = 도망/추적  분홍 = 그 밖  ? = 학습 안 됨  ○ = 정지",
               fill=render.MUTED, font=render.font(13))
        x = 10
        for p in panels:
            frame.paste(p, (x, 70))
            x += p.width + 10
        c = curve(e)
        frame.paste(c, (10, 70 + ph + 10))
        # 오른쪽: 이 시점 점수 표
        tx = 10 + curve_w + 30
        ty = 70 + ph + 20
        d.text((tx, ty), f"episode {e} 점수", fill=render.INK, font=render.font(15, True))
        for i, (sp, *_rest) in enumerate(PANELS):
            sc = scores[e][sp]
            d.text((tx, ty + 28 + i * 26),
                   f"{config.SPECIES_LABEL[sp]}: " + (
                       f"반대쪽으로 도망 {sc['rate'] * 100:4.1f}%  포식자 쪽으로 {sc['toward'] * 100:4.1f}%"
                       if sp in config.HERBIVORES else f"먹이 쪽으로 추적 {sc['rate'] * 100:4.1f}%")
                   + f"  (학습된 상태 {sc['seen']}/{sc['states']})",
                   fill=render.LINE[sp], font=render.font(14))
        gif_frames.append(frame)
    hold = [gif_frames[-1]] * 6
    paths = [render.save_gif(gif_frames + hold, out / "policy_arrows.gif", fps=3, max_width=1400)]
    # 정지 그림: 학습 전 / 초식 학습 끝 / 최종
    picks = [e for e in (0, 80, last) if e in eps]
    rows = [gif_frames[eps.index(e)] for e in picks]
    grid = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), render.BG)
    y = 0
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height
    grid.save(out / "policy_arrows_grid.png")
    gif_frames[-1].save(out / "policy_arrows_final.png")
    paths.append(out / "policy_arrows_grid.png")
    # 점수 곡선만 matplotlib로 깔끔하게
    paths.append(_plot_scores(scores, eps, out))
    return paths, scores


def _plot_scores(scores, eps, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import _setup_style
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for sp, *_ in PANELS:
        c = "#%02x%02x%02x" % render.LINE[sp]
        axes[0].plot(eps, [scores[e][sp]["rate"] * 100 for e in eps], color=c, lw=2.2,
                     label=config.SPECIES_LABEL[sp])
        axes[1].plot(eps, [scores[e][sp]["coverage"] * 100 for e in eps], color=c, lw=2.2,
                     label=config.SPECIES_LABEL[sp])
    axes[0].axhline(20, color="#868e96", lw=1, ls=":")
    axes[0].text(2, 21.5, "무작위로 고를 때 20%", color="#868e96", fontsize=9)
    for ax in axes:
        for x, lab in ((80, "초식 학습 끝"), (160, "육식 학습 끝")):
            ax.axvline(x, color="#adb5bd", lw=1, ls="--")
            ax.text(x + 2, 3, lab, color="#868e96", fontsize=9)
        ax.set_xlabel("episode")
        ax.set_ylim(0, 102)
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_title("가까운 상대를 봤을 때 '좋은 행동'을 고른 비율\n(초식 = 반대쪽으로 도망, 육식 = 그쪽으로 추적)")
    axes[0].set_ylabel("%")
    axes[1].set_title("그 상태들 중 한 번이라도 학습된 비율(경험 범위)")
    fig.tight_layout()
    p = out / "policy_scores.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def make_all(ckpt_dir=CHECKPOINT_DIR, out_dir=OUT_DIR, quick=False, out=print):
    if not checkpoint_episodes(ckpt_dir):
        raise FileNotFoundError(f"체크포인트가 없습니다: {ckpt_dir} "
                                "(먼저 python -m food_chain --train-checkpoints 실행)")
    paths, scores = policy_arrows(ckpt_dir, out_dir)
    for e in (0, 80, 160, checkpoint_episodes(ckpt_dir)[-1]):
        if e in scores:
            out(f"episode {e:>3}: " + ", ".join(
                f"{config.SPECIES_LABEL[s]} {v['rate'] * 100:.0f}%({v['seen']}/{v['states']})"
                for s, v in scores[e].items()))
    p2, survive = learning_stages(ckpt_dir, out_dir, steps=600 if quick else 1500)
    paths += p2
    for e, ex in survive.items():
        out(f"episode {e:>3} 정책: 멸종 step " + ", ".join(
            f"{config.SPECIES_LABEL[s]} {'-' if v is None else v}" for s, v in ex.items()))
    paths += policy_compare(out_dir, steps=1000 if quick else 4000)
    for p in paths:
        out(p)
    return paths
