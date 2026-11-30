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
