# M-11：预训练权重贡献多少？——微调 vs 从零对照

> 状态：正式实验完成（2026-11-30），两臂产物均通过独立验证器 9/9 项检查。
> 本文只回答「PlantVillage 预训练贡献了多少」，**不是**零样本泛化实验，数值不可与 `plantwild.md` 混用。

## 一句话结论

同样的数据、同样的划分、同样的 4 轮训练，**唯一区别是初始化**：用 PlantVillage 权重初始化，OOF top-1 是 **75.38%**；随机初始化只有 **13.87%**。预训练贡献 **+61.51pp**，五折全部如此（5/5）。

这填上了 `plantdoc_finetune.md` 里点出的那个缺口：原文写「未与『从零在 PlantDoc 上训练』对照，因此无法分离『预训练权重的贡献』与『目标域数据的贡献』」。

## 1. 为什么必须做这个对照

`plantwild_finetune_cv.md` 报告微调后 top-1 从 25.01% 升到 75.38%，涨了 50pp。但这个数字有两种完全不同的解读：

- **预训练有用**：PV 学到的通用叶片特征被迁移过来，目标域标签只做了「对齐」；
- **只是标签的功劳**：换任何初始化，给 32 类标注数据训 4 轮都能到这个水平。

这两种解读对项目的意义完全不同。如果是后者，那 75.38% 不能用来论证「跨域瓶颈在域偏移而非模型容量」——因为随机初始化也能做到。

**只有把初始化换成随机的，其余全部固定，才能把两者的贡献拆开。**

## 2. 实验设置

两臂共用同一个脚本 `ml/src/finetune_plantwild.py`，仅 `--init` 取值不同。

| 项 | PV 臂（主实验） | Scratch 臂（对照） |
|---|---|---|
| 初始化 | `runs/swin_t_224_15ep/best.pt`（epoch 11，PV val 0.9954） | torchvision 默认随机初始化 |
| 源域权重 | 固定 SHA256 校验 | 无（`source_checkpoint.dataset = "none"`） |
| 零样本基线 | 有 | **无**（随机初始化没有先验，测零样本无意义） |
| 目标域 | PlantWild v1 映射子集 | 同左 |
| 划分 | 5 折，OOF 全样本 | 同左（同一份 `folds.csv`） |
| 每折轮数 | 4（固定，不用验证集选 epoch） | 同左 |
| 优化 | AdamW 骨干 1e-4 / 头 1e-3，cosine，wd 1e-4，ls 0.1 | 同左 |
| 批大小 / 输入 | 64 / 224×224 | 同左 |
| 随机种子 | 折 0–4 = 42,43,44,45,46 | 同左 |

**关键设计**：两臂的 `folds.csv`、`classes.json`、`data_audit.json` 哈希完全一致，对照脚本逐行核对 `sample_id` / `relative_path` / `fold` / `true_index`，确保是**配对比较**而非两次独立实验的粗略对比。

`--init` 被刻意排除在「标准配置」判定之外（代码注释：`# --init is an experimental arm, not a protocol deviation`），所以 scratch 臂不是冒烟结果，按正式实验对待。

## 3. 主结果

### 3.1 OOF 总体（n = 7182，32 个有样本的类）

| 指标 | PV 初始化 | 随机初始化 | 差 |
|---|---|---|---|
| top-1 | **0.7538** | 0.1387 | **+61.51pp** |
| top-3 | 0.9323 | 0.3292 | +60.32pp |
| macro-F1 | 0.7505 | 0.0986 | +0.6520 |
| 平均置信度 | 0.7200 | 0.1177 | — |

### 3.2 逐折（top-1）

| 折 | n | PV | Scratch | 差 |
|---|---|---|---|---|
| 0 | 1435 | 0.7561 | 0.1303 | +62.58pp |
| 1 | 1437 | 0.7383 | 0.1364 | +60.19pp |
| 2 | 1434 | 0.7608 | 0.1437 | +61.72pp |
| 3 | 1438 | 0.7399 | 0.1439 | +59.60pp |
| 4 | 1438 | 0.7740 | 0.1391 | +63.49pp |
| **折均值** | | **0.7538 ± 0.0149** | **0.1387 ± 0.0057** | **+61.52 ± 1.62pp** |

PV 臂在 **5/5** 折全部更好。折间标准差 1.62pp 远小于 61.5pp 的差距，这个结论不依赖某一折的运气。

### 3.3 健康 / 病害分组

| 分组 | n | PV | Scratch | 差 |
|---|---|---|---|---|
| 健康 | 2832 | 0.8065 | 0.1483 | **+65.82pp** |
| 病害 | 4350 | 0.7195 | 0.1324 | +58.71pp |

## 4. 结果怎么读

### 4.1 可以说的

1. **在本协议下，预训练贡献约 +61.5pp，占微调后总准确率的 82%（61.5 / 75.4）。** 随机初始化 4 轮只学到 13.9%，说明 4 轮、每折约 5700 张的训练量远不足以从零学出 32 类细粒度病害判别。
2. **预训练不是「可选项」。** 如果不用 PV 权重，按同样的算力预算（4 轮）根本达不到可用精度，必须成倍增加轮数或数据量才能逼近。
3. **健康类受益略大（+65.8pp vs +58.7pp）。** 与 `plantwild_finetune_cv.md` 观察到的「微调后健康类反超病害类」一致：健康叶片外观更统一、跨域更易对齐，一旦有目标域标签就能被快速学会。

### 4.2 不能说的

1. **不能说「预训练贡献就是 61.5pp」作为普适结论。** 这是**特定协议下**（4 轮、224 输入、AdamW 1e-4/1e-3、无数据增强调优）的测量值。scratch 臂严重欠拟合——训练 loss 从 3.51 只降到 3.19，几乎没降。若给 scratch 臂更多轮数，差距必然收窄，61.5pp 是**下界意义上的「4 轮预算下的差距」**，不是「预训练的内在价值」。
2. **不能说随机初始化「学不会」。** 13.87% 对应 32 类，随机猜是 3.1%，说明它确实学到了东西（约 4.5 倍随机），只是远不够用。本文没有做「scratch 臂训练到收敛」的对照，因此无法给出「预训练省了多少轮」的定量答案。
3. **不能把 top-3 32.9% 与零样本 top-3 41.8% 比较。** 那是两个不同问题（随机初始化 vs PV 权重直接跨域推理）。

### 4.3 一个诚实的局限

scratch 臂的 macro-F1 只有 0.0986，低于 top-1 0.1387，说明预测严重集中在少数类上——典型的欠拟合加类别不平衡表现（`weighted_sampling` 未开启）。这不是 bug，是「4 轮从零训练」的真实状态。

## 5. 产物与验证

| 文件 | 说明 |
|---|---|
| `_kaggle_out/plantwild_scratch_v1/plantwild_swin_scratch_cv/` | scratch 臂完整产物（同 PV 臂结构） |
| `_kaggle_out/plantwild_scratch_v1/m11_comparison.json` | 对照结果（配对统计） |
| `_kaggle_out/plantwild_scratch_v1/scratch_verification.json` | 验证器报告，9/9 通过 |
| `scripts/compare_plantwild_init.py` | 对照脚本 |
| `kaggle/plantwild_scratch/` | Kaggle 内核（`--init scratch`） |

验证器 `scripts/verify_plantwild_cv.py` 已扩展支持 scratch 臂：检查 `experiment == "scratch_control"`、`source_checkpoint.sha256 is None`、不含 `zs_probs`、无 `zeroshot`/`paired_delta` 字段，并独立重算全部指标。PV 臂的严格校验（脚本哈希、checkpoint 哈希）不受影响。

## 6. 复现

```bash
# scratch 臂：Kaggle T4，约 24 分钟
kaggle kernels push -p kaggle/plantwild_scratch
kaggle kernels output wangkaiyu66/plant-leaf-plantwild-swin-scratch -p _kaggle_out/plantwild_scratch_v1

# 独立验证
python -B scripts/verify_plantwild_cv.py \
  _kaggle_out/plantwild_scratch_v1/plantwild_swin_scratch_cv \
  --out _kaggle_out/plantwild_scratch_v1/scratch_verification.json

# 两臂对照
python -B scripts/compare_plantwild_init.py \
  _kaggle_out/plantwild_cv_v1/plantwild_swin_cv \
  _kaggle_out/plantwild_scratch_v1/plantwild_swin_scratch_cv \
  --out _kaggle_out/plantwild_scratch_v1/m11_comparison.json
```

## 7. 对项目的意义

M-11 完成后，`plantwild_finetune_cv.md` 的结论链条补全了：

- 零样本 25.01% → 微调 75.38%，说明**瓶颈在域偏移**；
- 微调 75.38% → 从零 13.87%，说明**预训练是达成这个结果的前提条件**，不是可有可无的加速项。

两条合起来，才能支撑「项目选 ImageNet+PlantVillage 预训练 + 少量目标域标注微调」这个技术路线，而不是「直接拿标注数据从零训」。

同时它也划出了项目的真实边界：**没有预训练权重、只有几轮训练预算时，这个系统不可能工作。** 这是部署时必须讲清楚的前提，也是 `plantwild_finetune_cv.md` 第 6 节「健康类增益需要目标域标签」之外的第二个硬约束。
