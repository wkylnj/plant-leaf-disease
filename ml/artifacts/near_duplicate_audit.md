# 近重复审计技术记录（独立、无模型）

本记录审计 PlantWild7182 主协议及 PlantDoc2920 历史协议的近重复候选，保留原始折号和历史 CV 指标；另预先冻结独立的 PlantWild group-aware 敏感性划分，不删样本、不覆盖原协议。本次只做本地 CPU 审计、分组与数据约束测试，没有训练或按预测准确率挑边/选模型。源图和联系表只留在本地，不应加入公开仓库。

## 数据协议与可追溯性

- PlantWild 实际目录：[plantwild_subset](../data/raw/plantwild_subset/)。输入为归档 [folds.csv](../../_kaggle_out/plantwild_cv_v1/plantwild_swin_cv/folds.csv) 与 [data_audit.json](../../_kaggle_out/plantwild_cv_v1/plantwild_swin_cv/data_audit.json)。7,453 张映射样本按文件 SHA256 或 decoded RGB SHA256 并集去重；跨类组整组排除 248 张，同类组保留字典序首项、排除 23 张，剩余 **7,182 张 / 32 类**。本审计仅扫描这 7,182 张，逐张重新验证当前文件/RGB 哈希与原折号，不能把原先排除的精确重复重新纳入。
- PlantDoc 实际目录：[plantdoc](../data/raw/plantdoc/)，使用 train 后 test、原类目录和 `*.jpg` 字典序、检查点类序。仅从现有源码 AST 提取映射常量和纯 `make_stratified_folds` 函数，重建 seed42 的历史折号；不导入模型库。与 [精确重复审计](plantdoc_cv_duplicate_audit.json) 校验 2,920 张、5 折大小及全部 8 个精确重复组的折号。历史没有完整逐项字节/折归档，因此这只是当前文件的可复现重建；原有 8 对 RGB 精确重复单列，不冒充新增近重复。
- 精确 RGB 哈希沿用 `sha256(b'RGB\0' + struct.pack('<II', width, height) + PIL_RGB.tobytes())`，不做 EXIF transpose。新 JSON 保存每张图完整仓库相对路径、原类名、fold、file SHA256、RGB SHA256、宽高、pHash64 与 dHash64；路径不截断、不只保存 basename。运行时记录脚本及协议源文件 SHA256、Python/Pillow/numpy 版本。稳定 manifest 哈希排除耗时。

## 预先固定的方法与判定

实现：[audit_near_duplicates.py](../../scripts/audit_near_duplicates.py)。pHash 为 Pillow `L`、LANCZOS 32×32、正交 DCT-II、左上 8×8（含 DC）相对全部 64 系数中位数取 `>`，按行 MSB 编码为 64bit；dHash 为 `L`、LANCZOS 9×8，右像素 `>` 左像素。交叉核对采用未对齐的全画面 RGB LANCZOS 64×64 缩略图，数值归一化到 [0,1]。

**候选检索完整覆盖同一数据集所有类别混合后的 `pHash Hamming ≤ 8 OR dHash Hamming ≤ 4` 配对**，只遍历上三角，每块 256×256，逐字节查表 popcount。不进行候选 top-k 截断或类内检索。时间 O(N²)，图像特征储存 O(N×64×64×3)，距离临时内存 O(B²)，边储存 O(C)；禁止分配 N×N 全矩阵。7,182 张 RGB uint8 缩略图约 84.2 MiB，另有 Python 对象、工作线程原图解码和小块临时数组。候选超过 200,000 对则明确报错，不能把截断结果描述成完整审计。未扫描 PlantVillage54,381，也未检索跨数据集配对。

在候选中，文件或 RGB 哈希相等标记 `exact_rgb_or_file`。非精确的 **`strong_candidate` 必须同时满足**：pHash≤6、dHash≤6、RGB RMSE≤0.035、RGB MAE≤0.025、灰度 Pearson 相关性≥0.995、RGB 三通道均值向量 L2 差≤0.025、`abs(log(aspect_a/aspect_b))≤0.02`、双方灰度标准差最小值≥0.04。其余均为 `review_candidate`；低 pHash 本身不能证明同图、同叶或同株。健康叶的形状、背景和颜色趋同，尤其需要多证据及人工复查。强候选也只是更值得复查的边。

`proposed_groups` 为精确边及强候选边的连通分量，含稳定 group_id、全路径、跨折/跨类标志，**状态明确为 proposed_only_requires_review_before_CV**，并未应用到训练折。连通传递可能放大单条误报，使用前必须审查桥接边。

## 执行与结果

2026-12-01 审计已完成，以下数字直接核对两套 `summary.json`、`audit.json` 和 `pairs.csv`，不是人工确认重复数。PlantWild 检查 **25,786,971** 个无序图对、用时 **100.23 s**；PlantDoc 检查 **4,261,740** 个无序图对、用时 **69.12 s**（含特征与自检；机器相关）。

| 数据集 / 自动层级 | 候选边 | 跨原折 | 跨标签 | 同时跨原折与标签 | 涉及唯一图像 | 双方健康边 |
|---|---:|---:|---:|---:|---:|---:|
| PlantWild / exact_rgb_or_file | 0 | 0 | 0 | 0 | 0 | 0 |
| PlantWild / strong_candidate | 63 | 51 | 33 | 25 | 120 | 18 |
| PlantWild / review_candidate | 145 | 119 | 55 | 49 | 223 | 15 |
| PlantDoc / exact_rgb_or_file | 8 | 7 | 5 | 4 | 16 | 1 |
| PlantDoc / strong_candidate | 28 | 20 | 10 | 8 | 53 | 3 |
| PlantDoc / review_candidate | 35 | 29 | 8 | 7 | 70 | 7 |

- **PlantWild 总计 208 条候选、170 条跨原折、88 条跨标签，涉及 328 张唯一图像**；其中 strong+exact 的旧 `proposed_groups` 为 59 组（57 个二元组、2 个三元组），不是全候选连通组。原折计数 `[1435,1437,1434,1438,1438]` 未变。
- **PlantDoc 总计 71 条候选、56 条跨原折、23 条跨标签，涉及 139 张唯一图像**；旧 strong+exact `proposed_groups` 为 34 组（33 个二元组、1 个三元组）。原折计数 `[589,581,581,582,587]`。8 条精确边就是历史精确审计中的 8 对，不计作新发现；非精确候选为 63 条。
- 各层“涉及唯一图像”存在重叠，不能直接相加。跨折候选只是图像相似风险证据，不能据其数量推算准确率偏高多少，也不能证明模型已经利用泄漏。

### 复核联系表的实际状态

[PlantWild review_all_manifest](../../_kaggle_out/near_duplicate_audit/plantwild_review_all_manifest.json) 共 8 张联系表、63 个唯一 pair ID，集合恰好等于全部 63 条 strong；[PlantDoc review_all_manifest](../../_kaggle_out/near_duplicate_audit/plantdoc_review_all_manifest.json) 共 4 张、28 个唯一 pair ID，恰好等于其全部 28 条 strong。文件名中的 `all` 指 **strong 候选制图覆盖**，不是全部 208/71 条候选均获人工结论。这两个 manifest 只有联系表路径和 pair ID，没有逐边判定、复核者或裁决字段；本次未产生逐边人工标签，**不能称 strong 候选已经人工确认**。另有 diagnostic/healthy-controls/tail 联系表，只是辅助检查材料，不构成人工确证。

### 输入身份

| 固定输入 | SHA256 |
|---|---|
| 原始 7,453 条 expected_manifest 实际字节（本地 CRLF） | `33b13d898c087ddc117a60f4096a9ec1818b47d2c58961587dce5bfe66903404` |
| 同一 expected_manifest 规范 JSON 语义哈希 | `5a1f0d191262aff50d225580161b419b0c4c83402958648490af54e4e01e17b5` |
| 历史 retained folds.csv | `0026d7e4a7ebb69418e885c99a04dc627885e87239945c81b659485bef23ba65` |
| 历史 data_audit.json | `82c12e9488482d9543d9dbb3aa5cd4d003043231c5254a7a7f86fa687a2a9b29` |
| PlantWild 审计稳定 manifest（含特征和原折，非文件字节哈希） | `1bc91d350d6596002674583f48bd3f50d1af0131a2beac590ccb27dde6167c3a` |
| PlantDoc 审计稳定 manifest | `7e6a71e5c1ad83c9851287447a26a61d501f489bec3b90eae638d571b9e3aa81` |

完整输入文件字节哈希另随敏感性 JSON 的 `inputs` 保存，包括 audit、summary、pairs CSV 和 review manifest。原始 expected_manifest 因 CRLF/LF 可能有不同字节哈希；规范语义哈希用于核对同一历史内容，训练 join 仍以本次 `base_manifest_sha256` 的实际输入字节为准。[既有 source_overlap_hashes](plantwild_cv_protocol/source_overlap_hashes.json) 的 provenance 明确 `intersection_only=true`：文件保存的是精确 RGB 哈希**交集**，不是完整 PV 哈希表。对应 [overlap_audit](plantwild_cv_protocol/overlap_audit.json) 记录 PV 全部 **54,381** 张（train/val/test 为 39,170/4,333/10,878）与原始 PlantWild **7,453** 张的交集为 **0 个唯一哈希、0 张目标图像**；空数组不能解释成没有执行检查。本次分组生成器未独立重扫 PV，不新增或扩展这项既有证据；跨数据集近重复仍不在本次分组覆盖内。

## 最小自检与局限

每个数据集取有序前 8 张，分别做 0.6 倍 LANCZOS resize 与 JPEG quality90 重压缩，断言 16/16 都进入候选；同时报告通过强候选条件的数量。固定随机种子 20261201 生成 20 张独立随机颜色网格并上采样，190 个不同图配对断言无强候选。另以跨多个小块的随机哈希及阈值边界样本，对比检索器与直接双循环的候选集合完全相等。自检验证实现与有限变换，不给出真实数据上的误报率或召回率。

本方法未做裁剪匹配、局部特征匹配、翻转旋转、尺度对齐或摄影元数据关联；不保证排除同株、同叶连拍、局部裁剪、背景相同但位置改变或强光照变化。pHash/dHash 阈值之外的图对没有复查，64×64 缩略图可能遮蔽细节差异。联系表用于呈现部分候选，不等于逐边人工裁定；`review_all` 仅全覆盖 strong 候选，不能代表全部候选均经人工认定。候选跨折只代表图像相似证据，不能证明模型利用了泄漏，更不能从既有准确率直接减去候选数。

## 已冻结的 group-aware CV 敏感性协议（尚未训练）

实现为 [prepare_grouped_plantwild.py](../../scripts/prepare_grouped_plantwild.py)，冻结产物为 [plantwild_group_sensitivity_v1.json](../experiments/plantwild_group_sensitivity_v1.json)，结构定义见 [JSON Schema](../experiments/plantwild_group_sensitivity_v1.schema.json)，数据约束测试见 [test_prepare_grouped_plantwild.py](../../scripts/test_prepare_grouped_plantwild.py)。这是一项独立于历史 **75.38%** 的泄漏敏感性分析，不重写原始折号或历史结果。

### 固定分组与划分

1. 仅使用原精确去重后的 **7,182 张 / 32 类**，原始 248 张跨标签精确重复与 23 张同类精确重复继续按历史规则排除，不重新纳入。
2. 对**全部已检索的 208 条候选边**构建无向连通分量，不按 strong/review、标签、旧折或准确率筛边。全部 **88 条跨标签边照常合并**，原标签与全部 retained 样本均保留；单例独立成组。此默认比只用 strong 边更保守，但也会合并相似却不同的图像，连通传递可能放大误报。它不是“人工确证去重”，也不保证所得精度一定是下界。
3. 固定 **5 折、seed42**，使用无第三方训练依赖的确定性类直方图贪心分配，版本 `all_candidate_cc_histogram_greedy_v1`，不是 sklearn `StratifiedGroupKFold` 的复现。按 `sum_c(group_count_c/total_count_c)^2` 降序、组大小降序、seed42 SHA256 次序处理组；一次性分配到令 `mean_c sum_f(n_fc/N_c-1/5)^2 + sum_f(n_f/N-1/5)^2` 增量最小的折，同分用包含组 ID/折号的 seed42 SHA256 决定。不做多次划分择优，不接收预测、test/OOF 精度或模型名来决定边和折。
4. 全候选产生 **7,004 组**：**150 个非单例组 / 328 张图像**、**6,854 个单例组**；**64 个跨标签组**，最大组 **5 张**。每样本恰好一个 fold、同组不跨折、208 条候选边全部不跨折，每折均覆盖 32 类。

| fold | 验证样本 | 训练样本 | 验证组数 | 验证类数 |
|---|---:|---:|---:|---:|
| 0 | 1437 | 5745 | 1401 | 32 |
| 1 | 1436 | 5746 | 1401 | 32 |
| 2 | 1436 | 5746 | 1401 | 32 |
| 3 | 1438 | 5744 | 1403 | 32 |
| 4 | 1435 | 5747 | 1398 | 32 |

逐样本 assignment 规范 JSON SHA256：`a9e12c5983372a15a74b96a40dfadd7dc53edb5066c540e4e46bbdf71ea591a5`。该值不包含说明性元数据；完整协议字节哈希由生成器输出。所有候选以外的近重复仍可能跨折，不能称为“全部近重复隔离”。

### 精确身份与训练消费接口

生成器核对原始 expected_manifest 的全部 **7,453** 条路径/file/RGB 哈希，与历史 data_audit、folds CSV、near-audit retained 的 **7,182** 条身份完全一致，并现读全部 retained 图像重验 file/RGB 双 SHA256；原始 fold 和检查点类序同时核对。它还核对 pairs CSV 与 audit JSON 的全部边字段、端点路径/双哈希、候选特征距离、summary 与输入来源哈希。

协议顶层包含 `protocol`、`name`、`base_manifest_sha256`（expected_manifest **实际字节**）、语义哈希、`inputs`、`algorithm.version`、`groups`、`folds`、`assignment_sha256` 和固定 `training`。`folds` 每项含 `path`/`relative_path`、`label`/`true_index`、`true_class`、`file_sha256`、`sample_id`、`pixel_sha256`、`healthy`、原 `base_fold`、新 `group/fold`。路径是**相对 `ml/data/raw/plantwild_subset` 的 POSIX 路径**，精确对应 `finetune_plantwild.prepare_data` 的 `relative_path`；不是审计中的仓库相对路径，不允许 basename 猜测。`label` 保留原 38 维检查点索引，不能重映射成连续 32 类。消费端必须用路径与双哈希、标签精确 join retained rows，再以 `fold==k` 验证、其余训练；禁止按当前扫描顺序直接 zip。

锁定 **Swin-T、PV 初始化**，同一源检查点 SHA256 `4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59`，每折重置；继承既有协议：**固定 4 epoch、weakAug `strong=False`、224、batch64、AdamW（backbone1e-4/head1e-3/wd1e-4）、逐 epoch cosine、label smoothing0.1、折种子42–46、38维头**，只评估最终第4轮。不按验证/test/OOF 选模型、epoch、边、阈值、折或训练预算。未来仅单独在 Kaggle 跑全部五折，输出逐折和 combined OOF、均值/样本标准差(ddof=1)、每折类覆盖与组数以及独立验证；本任务没有执行训练。PlantDoc 本次仅收尾审计，未生成其 group-aware 训练划分，更不改写历史 **77.06%**。

### 本次真实执行验证

```bash
python -B scripts/prepare_grouped_plantwild.py
python -B -m unittest discover -s scripts -p test_prepare_grouped_plantwild.py -v
# 需要重验当前图像时；只读比较，不能覆盖不同的冻结协议：
python -B scripts/prepare_grouped_plantwild.py --check
```

实际生成成功并现读核验 **7,182 张 file/RGB 双哈希**。独立 unittest 于 2026-12-01 执行 **11 项，10 通过、1 跳过**（4.711 s，退出码0）；跳过项仅因本地未装可选 `jsonschema`，不冒称完成第三方 Schema 引擎验证，也未新增依赖。已通过的实质约束包括：独立标量穷举 **25,786,971** 对并重现恰好 **208** 条候选；全部边/跨标签边不跨组或跨折；7,182 唯一样本、32类全折覆盖；输入字节哈希与原始身份一致；输入顺序扰动后分配完全相同；路径、标签、file/RGB hash、原折篡改、重复路径和拆组跨折均被拒绝；无训练模块导入。上面 `--check` 为可复验命令，不将列出命令本身作为已运行证据。最后仅纠正源域交集说明并同步生成器哈希；以首次完整验证的身份缓存检查纯元数据渲染，产物逐字段一致，`folds`、`groups`、训练设置和 assignment 哈希均完全不变，未再次解码图像或重复全对枚举。最终协议文件字节 SHA256 为 `69a9104022424a0983c335608b51794b7bddb957e1f7ab6e8821b1b594cf6687`。
