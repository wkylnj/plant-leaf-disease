"""Qwen3-VL-2B 作为「是不是叶子」门禁的可行性实测。

目的：回答一个问题——用 2B 端侧 VLM 在 ResNet18 之前做一道开放集门禁，
能不能拦住非叶片图片，同时不误杀真实病叶。

设计：
- 正样本：PlantDoc test 集全部 252 张（27 类真实田间叶片，含病斑、杂乱背景）
- 负样本：imagenette 10 类通用物体，每类抽 15 张共 150 张（狗/鱼/卡车/教堂等）
- 每张图问两个版本的提示词（英文 / 中文），比较指令遵循与语言能力
- 输出：拦截率、误杀率、混淆矩阵、逐张原始回答、单张延迟

判据：
- 负样本上回答 no 的比例 = 拦截率（越高越好）
- 正样本上回答 yes 的比例 = 通过率（越高越好，1 - 误杀率）
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)

INPUT = Path("/kaggle/input")

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"

PROMPTS = {
    "en": "Is there a plant leaf in this image? Answer with only yes or no.",
    "zh": "这张图片里有植物的叶子吗？只回答“有”或“没有”。",
}

NEG_PER_CLASS = 15
SEED = 42


def log(msg: str) -> None:
    print(f"[*] {msg}", flush=True)


# ---------------------------------------------------------------- 数据准备
def find_plantdoc_test() -> Path:
    """Kaggle 的挂载目录名不一定等于数据集 slug，按内容特征找。"""
    candidates = sorted(INPUT.rglob("test"))
    # 只认「test 下面直接是类别文件夹、且文件夹里有图」的那一个
    for cand in candidates:
        if not cand.is_dir():
            continue
        subdirs = [d for d in cand.iterdir() if d.is_dir()]
        if len(subdirs) >= 10 and any(d.rglob("*.jpg") for d in subdirs):
            return cand
    raise FileNotFoundError(f"在 {INPUT} 下没找到 PlantDoc 的 test 目录，实际内容: "
                            f"{[p.name for p in INPUT.iterdir()]}")


def collect_positives() -> list[Path]:
    test_dir = find_plantdoc_test()
    files = sorted(
        p for p in test_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    log(f"正样本 {len(files)} 张，来自 {test_dir}")
    if not files:
        raise FileNotFoundError(f"{test_dir} 下没有图片")
    return files


def find_imagenette_tgz() -> Path:
    hits = sorted(INPUT.rglob("imagenette*.tgz")) + sorted(INPUT.rglob("imagenette*.tar.gz"))
    if not hits:
        raise FileNotFoundError(f"没找到 imagenette 压缩包，实际内容: "
                                f"{[p.name for p in INPUT.iterdir()]}")
    return hits[0]


def collect_negatives() -> list[Path]:
    extract_dir = WORK / "imagenette"
    if not extract_dir.exists():
        tgz = find_imagenette_tgz()
        log(f"解压 {tgz}")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as tf:
            tf.extractall(extract_dir)

    by_class: dict[str, list[Path]] = {}
    for p in extract_dir.rglob("*"):
        if p.suffix.lower() in {".jpeg", ".jpg", ".png"}:
            by_class.setdefault(p.parent.name, []).append(p)

    log(f"imagenette 类别数 {len(by_class)}: {sorted(by_class)}")

    rng = random.Random(SEED)
    picked: list[Path] = []
    for cls in sorted(by_class):
        files = sorted(by_class[cls])
        rng.shuffle(files)
        picked.extend(files[:NEG_PER_CLASS])

    log(f"负样本 {len(picked)} 张（{NEG_PER_CLASS} 张/类）")
    return picked


# ---------------------------------------------------------------- 模型
def load_model():
    log("安装/升级 transformers")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57", "accelerate"],
        check=True,
    )

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    log(f"加载 {MODEL_ID}")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()
    log(f"模型就绪，耗时 {time.time() - t0:.1f}s")
    return processor, model


def parse_answer(text: str) -> str | None:
    t = text.strip().lower()
    if re.search(r"\byes\b", t) or "有" in text:
        if re.search(r"\bno\b", t) or "没有" in text:
            # 两个都出现时看谁在前
            return "yes" if t.find("yes") < t.find("no") else "no"
        return "yes"
    if re.search(r"\bno\b", t) or "没有" in text:
        return "no"
    return None


def infer(processor, model, image, prompt: str) -> tuple[str, float]:
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    chat = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[chat], images=[image], return_tensors="pt").to("cuda")

    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    elapsed = time.time() - t0

    generated = out[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    return text.strip(), elapsed


# ---------------------------------------------------------------- 主流程
def main() -> int:
    from PIL import Image

    positives = collect_positives()
    negatives = collect_negatives()

    processor, model = load_model()

    rows: list[dict] = []

    def run_group(paths: list[Path], label: str, group: str) -> None:
        for i, path in enumerate(paths):
            try:
                image = Image.open(path).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                log(f"跳过损坏图片 {path}: {exc}")
                continue

            for lang, prompt in PROMPTS.items():
                try:
                    raw, elapsed = infer(processor, model, image, prompt)
                    verdict = parse_answer(raw)
                except Exception as exc:  # noqa: BLE001
                    log(f"推理失败 {path} ({lang}): {exc}")
                    raw, elapsed, verdict = f"ERROR: {exc}", 0.0, None

                rows.append(
                    {
                        "group": group,
                        "label": label,
                        "path": str(path),
                        "lang": lang,
                        "raw": raw,
                        "verdict": verdict,
                        "elapsed_s": round(elapsed, 3),
                    }
                )

            if (i + 1) % 25 == 0:
                log(f"{group} 进度 {i + 1}/{len(paths)}")

    log("开始跑正样本")
    run_group(positives, "leaf", "positive")
    log("开始跑负样本")
    run_group(negatives, "non_leaf", "negative")

    # ------------------------------------------------------------ 统计
    summary: dict = {"model": MODEL_ID, "n_positive": len(positives), "n_negative": len(negatives)}
    by_lang: dict = {}

    for lang in PROMPTS:
        pos = [r for r in rows if r["lang"] == lang and r["group"] == "positive"]
        neg = [r for r in rows if r["lang"] == lang and r["group"] == "negative"]

        pos_yes = sum(1 for r in pos if r["verdict"] == "yes")
        neg_yes = sum(1 for r in neg if r["verdict"] == "yes")
        unparsed = sum(1 for r in pos + neg if r["verdict"] is None)
        lat = [r["elapsed_s"] for r in pos + neg if r["elapsed_s"] > 0]

        by_lang[lang] = {
            "pass_rate_positive": round(pos_yes / len(pos), 4) if pos else None,
            "false_accept_rate_negative": round(neg_yes / len(neg), 4) if neg else None,
            "block_rate_negative": round(1 - neg_yes / len(neg), 4) if neg else None,
            "unparsed": unparsed,
            "latency_mean_s": round(sum(lat) / len(lat), 3) if lat else None,
            "latency_p90_s": round(sorted(lat)[int(len(lat) * 0.9)], 3) if lat else None,
        }

    summary["by_lang"] = by_lang

    (OUT / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    import csv

    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    log("=== 结果 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
