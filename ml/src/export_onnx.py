"""严格导出与真实图像 CPU 部署验收入口（不训练）。

与 scripts/verify_model_deployment.py 共用实现。验证使用真实图片，
缺依赖、未验证和门槛未达标均非 0 退出，输出目录必须是新目录。
保留 --run-dir/--ckpt/--img-size/--opset/--no-dynamic；必须另给
--data-root 和 --output-dir。img-size 仅断言 checkpoint 输入尺寸。

仓库根目录示例::

    python ml/src/export_onnx.py --run-dir ml/runs/resnet18_224_15ep \
        --data-root ml/data/processed/plantvillage \
        --output-dir ml/artifacts/deployment_r18 --no-dynamic \
        --eval-per-class 2 --calibration-per-class 3 --threads 1

目标 checkpoint 自动验证 training 绑定的 membership。
完整 CLI 见 --help；只读复验使用 --verify-report REPORT_JSON。
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from verify_model_deployment import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
