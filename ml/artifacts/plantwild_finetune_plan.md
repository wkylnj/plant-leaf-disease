# PlantWild 五折有监督微调：运行前固定协议

本实验由 PlantVillage 上训练的同一份 Swin-T 权重初始化，检验目标域有监督微调在 PlantWild 上是否仍有收益。训练折使用 PlantWild 标签，验证折不参与训练；这不是“PlantDoc 微调模型直接泛化到 PlantWild”，也不是零样本实验。

## 数据与审计

- 冻结本地已下载的 PlantWild v1 映射子集：原始 7453 张、32 类，12 个健康类 2860 张、20 个病害类 4593 张。远端下载必须逐文件匹配 `plantwild_cv_protocol/expected_manifest.json` 的路径和 SHA256；不补入历史下载失败的另两张图。
- 精确文件 SHA256：7304 个唯一值、143 个重复组，其中 120 个组跨类别。沿用旧脚本的 seed=42 分层随机划分，会有 236 张验证图片在训练折中出现同字节副本，因此不能直接迁移旧划分。
- 解码 RGB 像素 SHA256：7303 个唯一值、144 个重复组，其中 121 个组跨类别。跨类别组的全部 248 张图排除；同类别组保留相对路径排序第一张、排除 23 个副本。预计保留 **7182 张**；最终数量以运行时 `data_audit.json` 为准。
- 像素哈希定义：`sha256(b"RGB\0" + struct.pack("<II", width, height) + rgb.tobytes())`，`rgb = PIL.Image.open(path).convert("RGB")`，不做 EXIF 旋转。
- 保守扫描本地 PlantVillage 的 train/val/test 全部 **54381 张**，没有与目标子集像素完全相同的图片。因为原 checkpoint 的远端训练/验证划分与本地略有差别，此检查覆盖全部源数据集，不仅是本地 train。
- 以上仅排除精确文件/解码像素重复；不能据此声称已排除裁剪、缩放、重拍或同一叶片的近重复。保留原始 7453 张的历史评估，不用新口径覆盖旧文件。

## 训练与验证协议

| 项目 | 固定设置 |
|---|---|
| 源模型 | PlantVillage Swin-T，epoch 8 的 best.pt |
| 权重 SHA256 | 4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59 |
| 输出类别 | 原 checkpoint 的 38 类及其原始顺序，不裁成 32 类 |
| 划分 | 去重/排冲突后，按目标类别分层，五折，seed 42 |
| 每折初始化 | 独立重新载入同一份 PV 权重；不继承上一折 |
| 训练 | 固定 4 轮，使用末轮；不早停、不按验证成绩选轮次 |
| 输入与 batch | 224px，64 |
| 优化 | AdamW，backbone lr=1e-4，head lr=1e-3，weight decay=1e-4 |
| 调度与损失 | 每轮 cosine，eta_min=1e-6，交叉熵 label smoothing=0.1 |
| 训练增强 | 复用 data.build_transforms(train=True, strong=False)，随机裁剪与翻转 |
| 验证 | 确定性缩放/中心裁剪；每张保留图恰好验证一次 |
| 随机性 | 每折 seed=42+fold，启用确定性算法并记录库/GPU版本；不保证跨硬件逐比特相同 |

源 checkpoint 的标签顺序必须来自 `ck["classes"]`。每折先在同一验证折上预测零样本基线，再做微调；所有差值都是在同一批验证图片上的配对比较。

## 必须导出的结果

- `summary.json`：五折均值、样本标准差（ddof=1）、逐折数据、汇总 OOF 指标及配对提升。
- `data_audit.json`、`folds.csv`、`classes.json`：剔除理由、哈希、每图折号和类别顺序。
- `oof.csv` 与逐折 CSV：每张验证图的真实类、零样本/微调预测、置信度、Top-3、健康/病害分组。
- `probabilities.npz` 与逐折 NPZ：38 类概率，用于离线重算指标；权重和数据图片不混入 Kaggle 输出。
- 每折训练历史与运行日志。只保存有意义的正式结果；smoke 输出使用独立目录且 `is_smoke=true`。

同时报告 top-1、top-3、作物级、macro-F1、健康类/病害类。macro-F1 只在真实出现的目标类别上取均值；预测仍允许全部 38 类。OOF 汇总准确率按全部验证样本加权，另外列出五折等权均值，两者不混用。

## 解释边界

PlantDoc 的 77.06% 是原先合并 train/test 后五折的有监督实验；PlantWild 本轮采用更严格的精确去重口径。可以比较“两个数据集上是否都观察到微调收益”，不能把二者绝对差值解释成纯粹的数据难度或架构因果效应。仅凭相近的提升幅度不能证明数据上限，也不能排除分类头的作用。

历史 Swin-T PlantDoc Top-3 应按五折原始结果重算，约为 **95.00%**，不是上一轮回复中的 95.30%。不预设 PlantWild 会达到或超过 77%。

## 运行位置

本地 `ml/src/finetune_plantwild.py` 做数据审计和受限冒烟；正式通过 `kaggle/plantwild_finetune/` 提交。源代码与清单固定到审核后的 Git commit，挂载 `wangkaiyu66/plant-leaf-swin-t` 获取且校验源权重。训练/下载临时文件放工作输出目录之外。
