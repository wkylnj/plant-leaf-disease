# 植物叶片病害图像识别分析系统

> 《软件工程原理与实践》课程大作业 · 神经网络方向
> 团队：王楷宇 等 3 人

## 这个项目在做什么

一个面向种植户/农技人员的**叶片病害辅助初筛**系统：手机拍一张叶子，App 返回最可能的病害类别与置信度，并明确提示"仅供参考，不构成诊断"。

**当前阶段：模型侧已封版，重心在安卓端交付。**

端侧模型最终确定为 ResNet18 静态 INT8：

| 项目 | 值 |
|---|---|
| 架构 | ResNet18（11.20M 参数） |
| 输入 | 224 × 224，BICUBIC |
| 类别 | 38 |
| 体积 | **10.8 MB**（FP32 42.7 MB，压缩至 0.253×） |
| CPU 单线程延迟 | **9.98 ms/张** |
| 真图 FP32 vs INT8 argmax 一致率 | 1.000（76 张） |
| test 精度 | 99.41%（FP32）/ 抽样 99.00%（INT8，1500 张） |

选型过程中 MobileNetV3-Large 因 **INT8 量化后 argmax 一致率仅 0.2895** 被否决——参数量最小不等于适合端侧，量化友好度是独立且优先级更高的约束。

模型文件在 `server/models/model.onnx`，来源与验收报告记录在 `server/models/onnx_meta.json`。

### 能力边界（必须说明）

模型在 PlantVillage 源域（实验室摆拍、单叶居中、均匀光照）上精度 99%+，但在真实田间照片上**零样本只有 20~28%**。跨域问题经过七条路线验证均未能低成本解决，详见 [docs/跨域实验总览](docs/)。因此产品定位是**辅助初筛**，不是诊断工具。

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
├── docs/                   项目文档
│   ├── 进度分工面板.md       ★ 任务认领与进度（从这里开始）
│   ├── 实验指导手册.md       111 个任务的详细做法
│   ├── 需求调研/             问卷、访谈提纲、记录模板（调研过程可追溯）
│   ├── 需求规格说明.md       用户画像、14 条用户故事、MoSCoW、需求追踪矩阵
│   ├── 信息架构与页面设计.md  导航决策、4 页 + 2 弹层的线框与四态、设计 token
│   ├── 方案.md               技术方案与实验设计
│   ├── 计划.md               施工步骤 S0-S9、分工、风险
│   ├── 进度表.md             每周进度记录（课程要求公开）
│   └── 讲解/                 知识点讲解（团队内部补课用）
├── scripts/                辅助脚本
└── 例会记录/                团队会议记录（课程要求公开）
```

## 团队协作从这里开始

新成员先读 **[docs/进度分工面板.md](docs/进度分工面板.md)**：找到自己那一节，认领任务，勾选完成。遇到不会做的，去 [docs/实验指导手册.md](docs/实验指导手册.md) 查对应编号的详细步骤。

**当前阶段重心：安卓端。** 模型侧已封版，不再开启新训练。

## 下一步计划

1. **安卓端交互完善** — 拍摄引导、结果呈现、失败提示。重点是缩小「用户拍的照片」与「模型期望的输入」之间的差距（训练集是干净居中单叶，用户会拍整株、多叶、逆光）。
2. **置信度分级提示** — 校准分析显示跨域置信度不可迁移，不能简单用固定阈值拦截。倾向「不拦截、分级提示」。
3. **能力边界说明** — 应用内必须说明模型适用场景（清晰单叶、均匀光照），不能让用户以为 99% 是通用精度。
4. **真机联调** — 当前在模拟器验证，需上真机。
5. **课程报告与答辩材料**。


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
