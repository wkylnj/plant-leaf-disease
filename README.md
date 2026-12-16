# 植物叶片病害图像识别分析系统

> 《软件工程原理与实践》课程大作业 · 神经网络方向
> 团队：王楷宇 等 3 人

## 这个项目在做什么

一个面向种植户/农技人员的**叶片病害辅助初筛**系统：手机拍一张叶子，App 返回最可能的病害类别与置信度，并明确提示"仅供参考，不构成诊断"。

**当前状态（2026-12-16）：项目收尾。** 模型、后端、安卓端均已交付；端侧识别为真实本机推理，并加了离线叶片门禁。收尾口径、验证结论与遗留问题见 **[docs/项目收尾总览.md](docs/项目收尾总览.md)**。

端侧最终模型为 **ResNet18 融合静态 INT8**（2026-12-05 起随包，取代早期单模型 10.8 MB 版本）：

| 项目 | 值 |
|---|---|
| 模型 ID | `resnet18-pv-plantdoc-fused-int8-v1` |
| 结构 | 源域 ResNet18（PlantVillage）× ResNet18（PlantDoc 微调）按 0.4 / 0.6 加权融合，静态 INT8 |
| 输入 | 224 × 224，BICUBIC |
| 类别 | 38 类 / 14 作物 |
| 体积 | **22.6 MB**（22,639,156 字节，旧单模型 10.8 MB） |
| 图鉴 38 张（清晰实验室图） | **100%**（top-3 100%） |
| PlantVillage test 76 张 | 94.74%（top-3 100%，微调后略降） |
| PlantDoc 第 0 折留出 589 张（实拍） | **70.46%**（原单模型 27.16%；top-3 88.29%） |
| 手机实拍 9 张（同一批对比） | 融合 5/9 正确（单模型版本 1/9） |

以上为桌面实测口径；有监督微调使用了 PlantDoc 标签，不是零样本泛化。手机耗时只在真机上冒烟过一次（12-05 版推理 45 ms），目标机 5 秒指标尚未测。融合验收报告在 `ml/artifacts/deployment_resnet18_fused_v1/deployment_report.json`。

早期单模型选型中，MobileNetV3-Large 因 **INT8 量化后 argmax 一致率仅 0.2895** 被否决；ResNet18 静态 INT8 单模型验收 5/5 通过，其文件仍作为对照保留在 `server/models/model.onnx`（服务端后端使用）。

**离线叶片门禁**：安卓端识别前先用本机 Qwen3-VL-2B（llama.cpp `mtmd`，CPU-only）判断图中是否有叶片；非叶片不分类、不写历史。两份 GGUF 共约 1.55 GB，**不随 APK**，需首次从手机本地导入并校验 SHA-256，详见 [docs/Android端侧VLM门禁.md](docs/Android端侧VLM门禁.md)。因此单独装 APK 时门禁不可用，需配合权重套件使用。

### 能力边界（必须说明）

模型在 PlantVillage 源域（实验室摆拍、单叶居中、均匀光照）上精度 99%+，但在真实田间照片上**零样本只有 20~28%**。跨域问题经过七条路线验证均未能低成本解决，唯一有效手段是提高分辨率（Swin-T 多分辨率平均 37.50%）；改用 PlantDoc 有监督微调后留出精度可达 70.46%，但换域（如 PlantWild）仍不可假定成立。详见 [模型侧工作总报告](docs/模型侧工作总报告.md)。因此产品定位是**辅助初筛**，不是诊断工具。

## 目录结构

```
.
├── ml/                     机器学习部分
│   ├── src/
│   │   ├── prepare_data.py    parquet → ImageFolder，分层切分
│   │   ├── data.py            数据增强与 DataLoader
│   │   ├── models.py          六模型工厂（统一接口 + 分类头替换）
│   │   ├── train.py           训练循环（分层 lr + warmup + cosine）
│   │   └── bench_cpu.py       CPU 推理速度基准
│   ├── data/               数据集（.gitignore 排除，需本地生成）
│   └── artifacts/          数据体检报告、图表
├── server/                 后端服务（FastAPI + ONNX Runtime + SQLite）
├── app/                    安卓客户端（Kotlin + Jetpack Compose）
├── report/                 课程报告与图表
│   ├── figures/            截图、曲线、混淆矩阵、Grad-CAM 等配图
│   └── apk-audit-2026-12-13.zip   APK 审计证据包（52 成员）
├── docs/                   项目文档
│   ├── 项目收尾总览.md         ★ 交付物、验证结论与遗留问题（先读这篇）
│   ├── 进度分工面板.md       ★ 任务认领与进度
│   ├── 进度表.md             每周进度记录（公开）
│   ├── 实验指导手册.md       111 个任务的详细做法
│   ├── 需求规格说明.md       需求规格 v2.1（含田间可用性 FR-42～46，标「建议新增」）
│   ├── 需求调研/             问卷、访谈提纲、记录模板、结论（正式回收未完成）
│   ├── Android端侧模型接入.md  融合模型契约、验证与手机侧情况
│   ├── Android端侧VLM门禁.md   离线 Qwen3-VL-2B 门禁权重与导入说明
│   ├── Android-APK代码审计-2026-12-13.md   15 项问题与证据边界
│   ├── 模型侧工作总报告.md    模型阶段一～四完整记录（含失败/取消路线）
│   ├── 前端设计方案.md / 前端迭代路线图.md / 信息架构归档在 archive/
│   ├── 方案.md / 计划.md / 实验指导手册.md
│   ├── 周报/                 第 1～4 周周报（含大白话版、PDF）
│   └── 讲解/                 知识点讲解（团队内部补课用）
├── 例会记录/                团队会议记录（目前仅 2026-11-18 第 1 次）
├── scripts/                辅助脚本
└── web/                    单页 Web UI（xd 设计系统）
```

## 团队协作从这里开始

新成员先读 **[docs/进度分工面板.md](docs/进度分工面板.md)**：找到自己那一节，认领任务，勾选完成。遇到不会做的，去 [docs/实验指导手册.md](docs/实验指导手册.md) 查对应编号的详细步骤。

**当前阶段重心：安卓端。** 模型侧已封版，不再开启新训练。

## 下一步计划

> 2026-12-16 收尾后不再开新功能；下方为交接建议，详见 [项目收尾总览 §8](docs/项目收尾总览.md)。

1. **确定交付口径**：单包放不下 1.55 GB 门禁权重。二选一——把 FR-01/NFR-07/AT-01 修订为「APK + 离线权重套件」，或接受约 1.6 GB 安装包。当前状态：单独装 APK 可演示，但门禁需先导入权重。
2. **修 Android Lint 3 错误**（`ResourceType` / `NewApi` / 疑似误报的 `ProduceStateDoesNotAssignValue`）并复跑 `:app:lintDebug`。
3. **目标手机验收**：冷启动与首次加载耗时、稳定推理延迟、内存峰值、真实相机/相册与 EXIF 方向、取消后再识别、API 26/27 兼容、真实非叶片样本误放率——目前只有一次示例识别冒烟，5 秒指标无实测。
4. **修审计中 A03–A08 六项较高优先级问题**（计时口径、取消后原生仍占 CPU、门禁失败无修复入口、保存失败丢草稿、图鉴 24 类配图、历史索引恢复）。
5. **回收需求调研**：FR-42～46 依据仅 n=1 内部试填，标「建议新增」；正式问卷/访谈回收后再决定是否纳入基线。
6. **课程报告合稿与答辩材料**：各章素材已具备（模型总报告、SRS、审计、周报），尚未合成统一终稿；答辩 PPT 未做。

## 收尾状态（2026-12-16）

- 已提交并推送至 `origin/main`（收尾前曾领先 6 个提交）。
- 未验证项不是「做完了没说」，是确实没测；引用本仓库数字时请附上口径（数据集/是否微调/桌面还是手机）。
- 大文件约定不变：数据、权重、APK 不入库；`summary.json`、`history.csv`、`config.json`、部署报告入库。

## 数据从哪来

**PlantVillage** — 公开学术数据集，38 类、约 5.4 万张叶片图像。

学术引用最多的版本来自 Mohanty, Hughes & Salathé (2016), *Using Deep Learning for Image-Based Plant Disease Detection*, Frontiers in Plant Science。

本项目实际使用 HuggingFace 镜像 [`GVJahnavi/PlantVillage_dataset`](https://huggingface.co/datasets/GVJahnavi/PlantVillage_dataset)，转换后：

| split | 数量 |
|---|---|
| train | 39170 |
| val | 4333（从 train 分层切出 10%，seed=42） |
| test | 10878 |

**跨域测试集**：PlantDoc，用于检验模型在真实拍摄条件下的表现。

> ⚠️ 数据集本身有已知局限：全部是实验室摆拍（单一背景、固定光照、单叶居中），模型容易学到背景而不是病斑。这是本项目的核心实验对象，不是要回避的问题。

## 快速开始

### 1. 环境

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install pyarrow pandas pillow numpy scikit-learn tqdm matplotlib
```

### 2. 准备数据

从 HuggingFace 下载三个 parquet 到 `ml/data/raw/plantvillage/`，然后：

```bash
cd ml
python src/prepare_data.py --raw-dir data/raw/plantvillage --out-dir data/processed/plantvillage
```

产出 `data/processed/plantvillage/{train,val,test}/<类别>/<图片>.jpg` 和 `classes.json`。

### 3. 训练

```bash
cd ml
python src/train.py --model resnet18 --data-root data/processed/plantvillage --epochs 15
```

产物在 `ml/runs/<run_name>/`：`config.json`、`history.csv`、`best.pt`、`summary.json`、`test_predictions.npz`。

本地 CPU 太慢，正式训练在 Kaggle GPU 上跑（早期用 Colab，后转 Kaggle）。

### 4. 导出与量化（部署用）

```bash
python scripts/verify_model_deployment.py \
    --checkpoint ml/runs/resnet18_224_15ep/best.pt \
    --data-root ml/data/processed/plantvillage \
    --output-dir ml/artifacts/deployment_resnet18_source_cpu_v3 \
    --quantization static_int8 --threads 1
```

产出 FP32 / INT8 两个 ONNX、真实图片评估报告、逐项验收结果。把 `model.int8.onnx` 复制为 `server/models/model.onnx` 即可上线。

### 5. 启动后端

```bash
cd server
uvicorn main:app --host 127.0.0.1 --port 8000
```

验证：`GET /health` 应返回 `{"status":"ok","model":"onnx","architecture":"resnet18","classes":38,"img_size":224}`。

### 6. 冒烟测试（验证管线是否通）

```bash
cd ml
python src/train.py --model resnet18 --data-root data/smoke \
    --epochs 1 --limit-batches 3 --batch-size 16 --num-workers 0
```

## 实验设计

### 已完成

| 编号 | 内容 | 结果 |
|---|---|---|
| E1 | 源域模型对比（ResNet18 / Swin-T / MobileNetV3-L） | ResNet18 99.41%、Swin-T 99.62%、MobileNetV3 99.48% |
| E2 | 跨域泛化：PlantVillage → PlantDoc / PlantWild | PlantDoc 28.18%（Swin 34.93%）、PlantWild 20.06%（Swin 25.75%） |
| E3 | 效率实测：参数量 / CPU 延迟 / INT8 体积 | ResNet18 INT8 10.8MB / 9.98ms |
| E7 | Grad-CAM 与背景因果分解 | Grad-CAM 与干预实验结论矛盾，以因果实验为准 |
| E-02 | 手写特征消融（颜色 / GLCM / Gabor） | 颜色单独 79.41%，跨域仅 13.01% |
| E-03 | 线性探针：分类头是否有责任 | 无责任，同域跨域均与端到端持平 |
| E-06 | 置信度校准 | 同域欠自信（T=0.5）、跨域过度自信（T=1.4），方向反转 |
| — | 七条跨域提升路线 | **全部证伪**（详见下表） |
| — | 部署验收：ONNX 真图 + INT8 | 五项检查全过，见 `ml/artifacts/deployment_resnet18_source_cpu_v3/` |

### 七条失败的跨域路线

| 路线 | 动权重 | 跨域 top-1 | 相对基线 |
|---|---|---|---|
| 域适应增强 da_aug | 是 | 23.60% | −2.22pp |
| 测试时适配（BN/TENT/伪标签） | 否 | 均低于基线 | 负 |
| 颜色对齐 | 否 | 31.35% | 0 |
| 叶片裁剪推理 | 否 | 30.16% | −3.57pp |
| 局部裁剪训练 | 是 | 22.40% | −5.79pp |
| 多模型集成 | 否 | 29.11% | +0.93pp |
| **FBR 背景重组训练** | 是 | 24.21% | **−9.52pp** |

唯一有效的免费手段是提分辨率：Swin-T @224 34.93% → @352 37.09% → 多分辨率平均 **37.50%**。

### 已取消

原计划的完整实验套件（六模型矩阵、学习率×分辨率网格、三种子误差棒、预训练贡献对照、PlantWild ResNet18 两臂、近重复分组重训、目标域全量 refit）**已全部取消**。冻结定义保留在 `ml/experiments/model_completion_v1.json`（`status: cancelled`，`runs_executed: 0 / planned_runs: 32`），取消理由：这些实验只增加论证严谨性，不产出任何交付物，而项目目标是一个能跑的端侧应用。

数据审计与分组方案（PlantWild 208 条候选边 / 7,004 组 / 5 折协议）已完成并冻结，作为方法学记录保留，未用于训练。

**这些取消留下了四个未回答的问题**，写在这里以免被当成已解决：

1. 模型选型的公平性未验证——ResNet18 被选为部署模型，但六个架构从未在同一拆分、同一预算下重跑比较。
2. PlantWild 75.38% 的数据可信度未验证——审计出 208 条候选重复边（其中 51 条跨折、33 条跨类），分组敏感性的训练实验取消了，所以这个数字是否被泄漏抬高没有证据。
3. 迁移增益的归因不完整——Swin 有 PV 初始化 75.38% vs scratch 13.87% 的对照，ResNet18 没有。
4. 全项目最好的两个跨域数字（77.06% / 75.38%）**没有对应权重**。原因是五折训练脚本最初不保存 checkpoint。PlantDoc ResNet18 的 69.73% 已在 12-01 补训出权重并通过复算验证（`ml/runs/resnet18_224_15ep/plantdoc_ft_weights/`），另外两个需要重新占用 GPU 配额，未做。

## 重要约定

- **不提交数据和大文件**：`ml/data/`（2.37GB）、`*.pt`、`*.onnx` 全部在 `.gitignore` 里。新人 clone 后需按上面步骤自行生成数据。
- **提交实验记录**：`ml/runs/*/summary.json`、`history.csv`、`config.json` 要提交——报告里的每个数字都必须能追溯到某次具体运行。
- **模型必须写明是微调**：全部实验基于 ImageNet 预训练权重。报告里不能含糊成"我们训练的模型"。

## 许可与致谢

- PlantVillage 数据集版权归原作者所有，本项目仅用于课程学习。
- 网络结构与预训练权重来自 [torchvision](https://github.com/pytorch/vision)。
