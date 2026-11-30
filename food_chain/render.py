"""격자 세계를 그림(PIL Image)으로 그리고, 그림 여러 장을 GIF · MP4로 저장한다.

뷰어(tkinter)는 화면에 실시간으로 보여 주기만 하므로, 발표 자료에 넣을 영상 · 이미지는 이 모듈로 만든다.
학습 과정 영상(learning_viz.py)과 재해 · 변수 영상(scenarios.py)이 함께 쓴다.
필요한 패키지: Pillow(그림), ffmpeg(MP4, 없으면 GIF만 만든다).
"""
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import config

# 색(뷰어와 같은 계열)
SOIL = (224, 207, 163)
GRASS = (34, 120, 52)
BROWSE_LOW = (196, 190, 168)
BROWSE = (122, 112, 28)
BARE = (156, 147, 137)
WATER = (47, 116, 208)
BURROW = (94, 60, 153)
ROAD = (52, 58, 64)
CORRIDOR = (32, 201, 151)
DRIED = (200, 169, 126)
RUBBLE = (111, 78, 55)
ASH = (70, 66, 62)           # 불탄 자리(재)
FIRE = (255, 92, 20)         # 지금 타는 칸
ACID_TINT = (182, 196, 60)   # 산성비가 내리는 동안 식물 색을 누렇게
ANIMAL = {
    "rabbit": ((255, 255, 255), (61, 61, 61)),
    "deer": ((243, 217, 164), (90, 52, 16)),
    "fox": ((255, 122, 26), (92, 37, 0)),
    "wolf": ((147, 54, 31), (43, 13, 6)),
}
LINE = {"rabbit": (42, 120, 214), "deer": (112, 72, 200), "fox": (235, 104, 52),
        "wolf": (163, 36, 47)}
INK = (34, 34, 34)
MUTED = (107, 107, 107)
BG = (248, 249, 250)

_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
)
_fonts = {}


def font(size, bold=False):
    """한글 글꼴(없으면 PIL 기본 글꼴)."""
    key = (size, bold)
    if key not in _fonts:
        cands = list(_FONT_CANDIDATES)
        if bold:
            cands = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                     "C:/Windows/Fonts/malgunbd.ttf"] + cands
        f = None
        for p in cands:
            if Path(p).exists():
                try:
                    f = ImageFont.truetype(p, size, index=1 if p.endswith(".ttc") else 0)
                    break
                except OSError:
                    continue
        _fonts[key] = f or ImageFont.load_default()
    return _fonts[key]


def _mix(a, b, t):
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def terrain_colors(w):
    """칸마다 지형 색 목록(행 우선)."""
    n = w.rows * w.cols
    out = [BARE] * n
    t = w.turn
    burning = getattr(w, "burning", {})
    burnt = getattr(w, "burnt", None)
    acid = getattr(w, "acid_active", lambda: False)()
    for k in range(n):
        if w.water[k]:
            out[k] = WATER
        elif w.road[k]:
            out[k] = ROAD
        elif w.rubble[k]:
            out[k] = RUBBLE
        elif w.burrow[k]:
            out[k] = BURROW
        elif w.corridor[k]:
            out[k] = CORRIDOR
        elif w.meadow[k]:
            lvl = (t - w.eaten[k]) / w.regrow
            out[k] = _mix(SOIL, GRASS, lvl)
        elif w.browse[k]:
            lvl = (t - w.browse_eaten[k]) / w.browse_regrow
            out[k] = _mix(BROWSE_LOW, BROWSE, lvl)
        elif w.dried[k]:
            out[k] = DRIED
        if acid and (w.meadow[k] or w.browse[k]):
            out[k] = _mix(out[k], ACID_TINT, 0.45)
        if burnt is not None and burnt[k] and not w.water[k]:
            # 불탄 지 얼마 안 된 칸은 재 색, 시간이 지나면 원래 색으로 돌아온다
            age = t - burnt[k]
            if age < config.FIRE_ASH_STEPS:
                out[k] = _mix(ASH, out[k], age / config.FIRE_ASH_STEPS)
        if k in burning:
            out[k] = FIRE
    return out


def render_map(w, cell=6, show_animals=True):
    """세계 한 장면. 초식 = 동그라미, 육식 = 네모(색은 뷰어와 같다)."""
    R, C = w.rows, w.cols
    small = Image.new("RGB", (C, R))
    small.putdata(terrain_colors(w))
    img = small.resize((C * cell, R * cell), Image.NEAREST)
    if not show_animals:
        return img
    d = ImageDraw.Draw(img)
    pad = max(0, cell // 8)
    for a in w.animals:
        if not a.alive:
            continue
        x0, y0 = a.col * cell + pad, a.row * cell + pad
        x1, y1 = (a.col + 1) * cell - 1 - pad, (a.row + 1) * cell - 1 - pad
        fill, edge = ANIMAL.get(a.species, ((200, 200, 200), INK))
        if getattr(a, "trait", 1.0) != 1.0 and getattr(w, "mutation", False):
            # 돌연변이 실험: 형질이 클수록(빠를수록) 진하게
            fill = _mix((255, 255, 255), fill, min(1.0, 0.35 + 0.65 * (a.trait - 0.5) / 1.0))
        if a.carnivore:
            d.rectangle((x0, y0, x1, y1), fill=fill, outline=edge)
        else:
            d.ellipse((x0, y0, x1, y1), fill=fill, outline=edge)
    return img


def line_chart(series, size, species=None, t_max=None, y_max=None, title=None,
               events=(), logy=False):
    """간단한 개체수 선 그래프. series = {종: [값, ...]}(같은 길이)."""
    W, H = size
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    species = species or list(series)
    left, right, top, bottom = 34, 8, 18 if title else 6, 16
    if title:
        d.text((left, 1), title, fill=INK, font=font(12))
    n = max((len(series[s]) for s in species if s in series), default=0)
    t_max = max(t_max or n, 2)
    vals = [v for s in species if s in series for v in series[s]]
    y_max = y_max or max(1.0, max(vals) if vals else 1.0)
    pw, ph = W - left - right, H - top - bottom
    d.rectangle((left, top, left + pw, top + ph), outline=(210, 210, 210))
    for frac in (0.5, 1.0):
        y = top + ph - ph * frac
        d.line((left, y, left + pw, y), fill=(235, 235, 235))
        d.text((2, y - 7), f"{y_max * frac:.0f}", fill=MUTED, font=font(10))
    for t, _name in events:
        x = left + pw * t / (t_max - 1)
        d.line((x, top, x, top + ph), fill=(200, 30, 30), width=1)
    for s in species:
        ys = series.get(s)
        if not ys or len(ys) < 2:
            continue
        pts = [(left + pw * i / (t_max - 1), top + ph - ph * min(1.0, v / y_max))
               for i, v in enumerate(ys)]
        d.line(pts, fill=LINE.get(s, INK), width=2)
    return img


def legend(size, items, font_size=13):
    """(이름, 색, 모양) 목록 → 가로 범례 그림. 모양 = 'circle' | 'square' | 'line'."""
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    x = 6
    f = font(font_size)
    h = size[1]
    for name, color, shape in items:
        cy = h // 2
        if shape == "circle":
            d.ellipse((x, cy - 6, x + 12, cy + 6), fill=color, outline=INK)
        elif shape == "square":
            d.rectangle((x, cy - 6, x + 12, cy + 6), fill=color, outline=INK)
        else:
            d.line((x, cy, x + 16, cy), fill=color, width=3)
        x += 18
        d.text((x, cy - font_size // 2 - 2), name, fill=INK, font=f)
        x += int(d.textlength(name, font=f)) + 16
    return img


def species_legend(size=(620, 24)):
    lab = config.SPECIES_LABEL
    return legend(size, [(lab[s], ANIMAL[s][0], "square" if s in config.CARNIVORES else "circle")
                         for s in config.SPECIES])


# ── 저장 ────────────────────────────────────────────────────────────────
def save_gif(frames, path, fps=12, max_width=None, colors=64):
    """frames(같은 크기의 RGB 그림 목록) → GIF. max_width를 주면 그 너비로 줄인다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if max_width and frames[0].width > max_width:
        h = round(frames[0].height * max_width / frames[0].width)
        frames = [f.resize((max_width, h), Image.LANCZOS) for f in frames]
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=colors) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0,
                optimize=True, disposal=1)
    return path


def save_mp4(frames, path, fps=24, crf=30):
    """frames → H.264 MP4(ffmpeg 필요). ffmpeg가 없으면 None."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    w2, h2 = w - w % 2, h - h % 2                       # H.264는 짝수 크기만
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w2}x{h2}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", str(crf), "-tune", "animation", "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        if f.size != (w2, h2):
            f = f.crop((0, 0, w2, h2))
        proc.stdin.write(f.convert("RGB").tobytes())
    proc.stdin.close()
    proc.wait()
    return path if proc.returncode == 0 else None


# ── 고화질(발표용) 렌더링 ───────────────────────────────────────────────────
# 종별 아이콘(뷰어와 같은 색 · 모양 계열)을 SS배로 크게 그린 뒤 줄여서 가장자리를 부드럽게 만든다.
SS = 3                               # 슈퍼샘플링 배율
DANGER_EDGE = (227, 0, 27)           # 배고픔 · 목마름 위험(energy 또는 hydration < 35)
SHELTER_FILL = (199, 179, 238)       # 굴 안에 숨은 토끼
SPRITE_SCALE = {"rabbit": 0.86, "deer": 1.0, "fox": 0.92, "wolf": 1.0}
HQ_BG = (246, 247, 249)
HQ_INK = (33, 37, 41)
HQ_MUTED = (110, 117, 128)
HQ_GRID = (233, 236, 239)


def _sprite(d, sp, x, y, s, danger=False, hidden=False):
    """(x, y) = 칸 왼쪽 위, s = 칸 크기(픽셀). 종마다 모양이 다르다."""
    fill, edge = ANIMAL.get(sp, ((200, 200, 200), HQ_INK))
    if hidden:
        fill = SHELTER_FILL
    k = SPRITE_SCALE.get(sp, 1.0)
    pad = s * (1 - k) / 2
    x0, y0, w = x + pad, y + pad, s * k
    lw = max(1, round(s * (0.09 if danger else 0.06)))
    ec = DANGER_EDGE if danger else edge
    P = lambda a, b: (x0 + a * w, y0 + b * w)
    if sp == "rabbit":                     # 동그란 몸 + 긴 귀 두 개
        for ex in (0.22, 0.56):
            d.ellipse([P(ex, 0.0), P(ex + 0.2, 0.52)], fill=fill, outline=ec, width=lw)
        d.ellipse([P(0.1, 0.32), P(0.9, 1.0)], fill=fill, outline=ec, width=lw)
        d.ellipse([P(0.32, 0.55), P(0.42, 0.65)], fill=(34, 34, 34))
        d.ellipse([P(0.58, 0.55), P(0.68, 0.65)], fill=(34, 34, 34))
    elif sp == "deer":                     # 몸 + 가지 친 뿔
        horn = (122, 74, 28)
        hw = max(1, round(s * 0.08))
        for sx in (1, -1):
            cx = 0.5 + sx * 0.16
            d.line([P(cx, 0.36), P(cx + sx * 0.12, 0.04)], fill=horn, width=hw)
            d.line([P(cx + sx * 0.06, 0.2), P(cx + sx * 0.24, 0.14)], fill=horn, width=hw)
        d.ellipse([P(0.12, 0.3), P(0.88, 1.0)], fill=fill, outline=ec, width=lw)
        d.ellipse([P(0.33, 0.52), P(0.43, 0.62)], fill=(34, 34, 34))
        d.ellipse([P(0.57, 0.52), P(0.67, 0.62)], fill=(34, 34, 34))
    elif sp == "fox":                      # 뾰족한 귀 + 역삼각형 얼굴 + 흰 턱
        d.polygon([P(0.06, 0.0), P(0.36, 0.3), P(0.12, 0.42)], fill=fill, outline=ec)
        d.polygon([P(0.94, 0.0), P(0.64, 0.3), P(0.88, 0.42)], fill=fill, outline=ec)
        d.polygon([P(0.04, 0.24), P(0.96, 0.24), P(0.5, 1.0)], fill=fill, outline=ec, width=lw)
        d.polygon([P(0.32, 0.66), P(0.68, 0.66), P(0.5, 0.98)], fill=(255, 245, 235))
        d.ellipse([P(0.3, 0.4), P(0.4, 0.5)], fill=(34, 34, 34))
        d.ellipse([P(0.6, 0.4), P(0.7, 0.5)], fill=(34, 34, 34))
    else:                                  # 늑대: 각진 머리 + 귀 + 노란 눈
        d.polygon([P(0.1, 0.02), P(0.34, 0.26), P(0.08, 0.34)], fill=fill, outline=ec)
        d.polygon([P(0.9, 0.02), P(0.66, 0.26), P(0.92, 0.34)], fill=fill, outline=ec)
        d.rounded_rectangle([P(0.06, 0.2), P(0.94, 1.0)], radius=w * 0.2, fill=fill, outline=ec, width=lw)
        d.polygon([P(0.36, 0.66), P(0.64, 0.66), P(0.5, 0.92)], fill=(216, 195, 176))
        d.ellipse([P(0.24, 0.42), P(0.38, 0.54)], fill=(255, 212, 59))
        d.ellipse([P(0.62, 0.42), P(0.76, 0.54)], fill=(255, 212, 59))


def render_map_hq(w, size):
    """세계 한 장면을 size=(너비, 높이) 픽셀로. 지형은 칸 경계가 또렷하게, 동물은 아이콘으로 부드럽게."""
    W, H = size
    R, C = w.rows, w.cols
    small = Image.new("RGB", (C, R))
    small.putdata(terrain_colors(w))
    big = small.resize((W * SS, H * SS), Image.NEAREST)
    d = ImageDraw.Draw(big)
    cw, ch = W * SS / C, H * SS / R
    s = min(cw, ch)
    burrow, C_ = w.burrow, w.cols
    for a in w.animals:
        if not a.alive:
            continue
        danger = a.energy < 35 or a.hydration < 35
        hidden = a.burrower and burrow[a.row * C_ + a.col]
        _sprite(d, a.species, a.col * cw + (cw - s) / 2, a.row * ch + (ch - s) / 2, s, danger, hidden)
    return big.resize((W, H), Image.LANCZOS)


def pop_chart(hist, size, t_max, events=(), herb_max=None, carn_max=None, title=None, compact=False):
    """개체수 그래프: 초식(왼쪽 눈금) · 육식(오른쪽 눈금)을 따로 두어 수가 적은 육식도 잘 보이게.

    hist = {종: [개체수, ...]}. compact=False면 범례에 지금 값을 함께 쓴다(compact는 범례 · 중간 눈금 없음).
    """
    W, H = size
    img = Image.new("RGB", (W * 2, H * 2), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_s, f_b = font(20), font(22, True)
    if compact:
        left, right, top, bottom = 64, 56, 12, 14
    else:
        left, right, top, bottom = 76, 76, 52, 40
    pw, ph = W * 2 - left - right, H * 2 - top - bottom
    herb = [s for s in config.HERBIVORES if s in hist]
    carn = [s for s in config.CARNIVORES if s in hist]

    def nice(v):
        k = 1.0
        while k * 10 < v:
            k *= 10
        for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
            if m * k >= v:
                return m * k
        return v
    hm = herb_max or nice(max([1] + [max(hist[s]) for s in herb]))
    cm = carn_max or max(10, nice(max([1] + [max(hist[s]) for s in carn])))
    hm, cm = nice(hm), nice(cm)
    d.rectangle([left, top, left + pw, top + ph], outline=(206, 212, 218), width=2)
    ticks = (0, 2, 4) if compact else range(5)
    for i in range(1, 4):
        y = top + ph * i / 4
        d.line([left, y, left + pw, y], fill=HQ_GRID, width=2)
    for i in ticks:
        y = top + ph - ph * i / 4
        d.text((left - 8, y), f"{hm * i / 4:.0f}", fill=(42, 120, 214), font=f_s, anchor="rm")
        d.text((left + pw + 8, y), f"{cm * i / 4:.0f}", fill=(200, 80, 40), font=f_s, anchor="lm")
    if not compact:
        d.text((left - 10, top - 26), "초식", fill=(42, 120, 214), font=f_s, anchor="rm")
        d.text((left + pw + 10, top - 26), "육식", fill=(200, 80, 40), font=f_s, anchor="lm")
    tm = max(t_max - 1, 1)
    for t, _name in events:
        x = left + pw * t / tm
        d.line([x, top, x, top + ph], fill=(201, 42, 42), width=3)
    for s in herb + carn:
        ys = hist[s]
        if len(ys) < 2:
            continue
        mx = hm if s in herb else cm
        step = max(1, len(ys) // (pw // 2))
        pts = [(left + pw * i / tm, top + ph - ph * min(1.0, v / mx)) for i, v in enumerate(ys)][::step]
        pts.append((left + pw * (len(ys) - 1) / tm, top + ph - ph * min(1.0, ys[-1] / mx)))
        d.line(pts, fill=LINE[s], width=5 if s in carn else 4, joint="curve")
    if not compact:
        x = left
        for s in herb + carn:
            d.rounded_rectangle([x, 14, x + 26, 32], radius=4, fill=LINE[s])
            txt = f"{config.SPECIES_LABEL[s]} {hist[s][-1]}"
            d.text((x + 34, 23), txt, fill=HQ_INK, font=f_b, anchor="lm")
            x += 54 + int(d.textlength(txt, font=f_b))
        d.text((left + pw, top + ph + 24), "step", fill=HQ_MUTED, font=f_s, anchor="rm")
        if title:
            d.text((left + pw, 23), title, fill=HQ_MUTED, font=f_s, anchor="rm")
    return img.resize((W, H), Image.LANCZOS)


def map_legend_hq(width, height=40):
    """동물 아이콘 + 지형 색 범례(한 줄)."""
    img = Image.new("RGB", (width * 2, height * 2), HQ_BG)
    d = ImageDraw.Draw(img)
    f = font(24)
    x, y, s = 10, 14, 52
    for sp in config.SPECIES:
        _sprite(d, sp, x, y, s)
        x += s + 10
        d.text((x, height), config.SPECIES_LABEL[sp], fill=HQ_INK, font=f, anchor="lm")
        x += int(d.textlength(config.SPECIES_LABEL[sp], font=f)) + 26
    _sprite(d, "rabbit", x, y, s, danger=True)
    x += s + 10
    d.text((x, height), "빨간 테두리 = 배고픔·목마름 위험", fill=HQ_INK, font=f, anchor="lm")
    x += int(d.textlength("빨간 테두리 = 배고픔·목마름 위험", font=f)) + 26
    for name, col in (("풀", GRASS), ("관목", BROWSE), ("물", WATER), ("굴", BURROW)):
        d.rounded_rectangle([x, height - 16, x + 32, height + 16], radius=5, fill=col)
        x += 40
        d.text((x, height), name, fill=HQ_INK, font=f, anchor="lm")
        x += int(d.textlength(name, font=f)) + 22
    return img.resize((width, height), Image.LANCZOS)


def panel_hq(w, hist, title, sub, size, t_max, events=(), title_color=None, chart_h=150, herb_max=None,
             carn_max=None, compact=False):
    """패널 = 제목 줄(+ 종별 지금 개체수) + 지도 + 개체수 그래프. size = (너비, 지도 높이)."""
    W, MH = size
    head_h = 56 if compact else 46
    out = Image.new("RGB", (W, head_h + MH + chart_h + 4), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((10, 5), title, fill=title_color or HQ_INK, font=font(20, True))
    tw = d.textlength(title, font=font(20, True))
    d.text((18 + tw, 10), sub, fill=HQ_MUTED, font=font(14))
    if compact:                                  # 종별 지금 개체수
        x = 10
        for sp in config.SPECIES:
            d.rounded_rectangle([x, 35, x + 12, 47], radius=3, fill=LINE[sp])
            txt = f"{config.SPECIES_LABEL[sp]} {w.n_alive[sp]}"
            d.text((x + 17, 41), txt, fill=HQ_INK, font=font(15, True), anchor="lm")
            x += 30 + int(d.textlength(txt, font=font(15, True)))
    out.paste(render_map_hq(w, (W, MH)), (0, head_h))
    out.paste(pop_chart(hist, (W, chart_h), t_max, events, herb_max=herb_max, carn_max=carn_max,
                        compact=compact), (0, head_h + MH + 4))
    return out


def grid_frame(panels, cols, title, subtitle, size=(1920, 1080), top=100):
    """패널들을 16:9 화면 가운데에 배치하고 제목 · 범례를 붙인다."""
    Wf, Hf = size
    frame = Image.new("RGB", size, HQ_BG)
    d = ImageDraw.Draw(frame)
    d.text((40, 16), title, fill=HQ_INK, font=font(32, True))
    d.text((40, 62), subtitle, fill=HQ_MUTED, font=font(19))
    leg = map_legend_hq(1000, 36)
    frame.paste(leg, (Wf - leg.width - 30, 58))
    pw, ph = panels[0].size
    rows = (len(panels) + cols - 1) // cols
    gap = 12
    total_w = cols * pw + (cols - 1) * gap
    x0 = (Wf - total_w) // 2
    y0 = top + max(0, (Hf - top - rows * ph - (rows - 1) * gap) // 2)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        frame.paste(p, (x0 + c * (pw + gap), y0 + r * (ph + gap)))
    return frame
