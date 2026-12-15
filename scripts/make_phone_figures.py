"""把手机截图整理成周报用插图：统一裁掉状态栏、缩放到统一宽度、拼成多图网格。

输入为 _kaggle_out/phone_*.png（真机 screencap 原图 1280x2772），
输出写入 report/figures/，供 docs/周报/第三周周报.md 引用。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "_kaggle_out"
OUT = ROOT / "report" / "figures"

# 状态栏与底部手势区，裁掉后只看内容
TOP_CROP = 120
BOTTOM_KEEP = 130
TARGET_W = 640


def load(name: str, bottom: int = BOTTOM_KEEP) -> Image.Image:
    path = SRC / name
    if not path.exists():
        raise SystemExit(f"缺少截图：{path}")
    img = Image.open(path).convert("RGB")
    w, h = img.size
    return img.crop((0, TOP_CROP, w, h - bottom))


def scale(img: Image.Image, width: int = TARGET_W) -> Image.Image:
    w, h = img.size
    return img.resize((width, round(h * width / w)), Image.LANCZOS)


def grid(images: list[Image.Image], cols: int, gap: int, bg: str = "#f2f2f2") -> Image.Image:
    images = [scale(i) for i in images]
    rows = (len(images) + cols - 1) // cols
    cw = max(i.width for i in images)
    rh = [max(images[r * cols + c].height for c in range(cols) if r * cols + c < len(images))
          for r in range(rows)]
    W = cols * cw + (cols + 1) * gap
    H = sum(rh) + (rows + 1) * gap
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)
    y = gap
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if idx >= len(images):
                continue
            im = images[idx]
            x = gap + c * (cw + gap) + (cw - im.width) // 2
            yy = y + (rh[r] - im.height) // 2
            canvas.paste(im, (x, yy))
            draw.rectangle([x - 1, yy - 1, x + im.width, yy + im.height], outline="#c8c8c8", width=2)
        y += rh[r] + gap
    return canvas


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # 单页：结果页（最关键的一张，单独放大；底部不裁，保留推理耗时与端到端两行）
    result = scale(load("phone_result_01.png", bottom=0), width=760)
    result.save(OUT / "app_week3_result.png", optimize=True)
    print(f"app_week3_result.png  {result.size}")

    # 四 Tab / 关键页拼图：首页、图鉴、记录、我的
    tabs = grid(
        [load("phone_shot_install.png"), load("phone_tab_atlas.png"),
         load("phone_tab_records.png"), load("phone_tab_mine.png")],
        cols=4, gap=24,
    )
    tabs.save(OUT / "app_week3_tabs.png", optimize=True)
    print(f"app_week3_tabs.png  {tabs.size}")

    # 流程两页：确认照片 -> 识别结果（结果页已在上面单独出，这里用预览页配一页说明）
    flow = grid([load("phone_shot_result.png"), load("phone_about.png")], cols=2, gap=24)
    flow.save(OUT / "app_week3_flow.png", optimize=True)
    print(f"app_week3_flow.png  {flow.size}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
