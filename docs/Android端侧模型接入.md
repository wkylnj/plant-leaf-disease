# Android 端侧模型接入记录

记录日期：2026-12-04；2026-12-05 将随包模型更换为融合模型。当前入口为 `PreviewApp`，识别在 Android 本机执行，沿用黑色四 Tab 界面和本地历史。本文记录实现和构建证据。

> 本文保留原 ONNX 分类阶段的实现和测量。新版识别先运行 [离线叶片门禁](<Android端侧VLM门禁.md>)，病害分类仍使用这里的模型，之前的性能数据不含 VLM。

## 1. 随包模型与类别契约

| 项目 | 当前值 |
| --- | --- |
| 模型 | 两个 ResNet18 静态 INT8 子图合并为一张 ONNX：PlantVillage 源域模型 + PlantDoc 微调模型（第 0 折），概率加权后输出对数 |
| 模型 ID | `resnet18-pv-plantdoc-fused-int8-v1` |
| 源域模型 | `ml/artifacts/deployment_resnet18_source_cpu_v3/model.int8.onnx`，SHA-256 `c5e960d0a645aa8ff52a0f6ee27c29320252d0d16db596edbfeb4efcae7e939e` |
| 微调权重 | `ml/runs/resnet18_224_15ep/plantdoc_ft_weights/fold_0_final.pt`，来自 `ml/artifacts/plantdoc_finetune.md` 的 E-14 有监督域适应，本轮没有重新训练 |
| 构建产物 | `ml/artifacts/deployment_resnet18_fused_v1/`，含 `deployment_report.json`、微调子图和合并模型 |
| Android 资源 | `app/app/src/main/assets/models/resnet18_fused.int8.onnx` |
| 模型大小 | 22,639,156 字节（原单模型 11,319,575 字节） |
| 模型 SHA-256 | `037b64a64adb5e4fc06b088a3bd9eb790d21b01d48401b649def4ddc172c8489` |
| 类别资源 | `app/app/src/main/assets/models/classes.properties`，UTF-8、LF |
| 类别 SHA-256 | `5855bfb692825c5d6e2227e4275ccf852a8dd1c61eadc4c1823ac965855f80a7` |
| 类别范围 | 14 种作物、38 类，与 `server/models/classes.json` 及 `SupportCatalog` 顺序逐项核对 |
| ONNX 规格 | IR 8、opset 17；输入 float32 `[1,3,224,224]`；输出 float32 `[1,38]`，值为 `ln(0.4 × 源域概率 + 0.6 × 微调概率)` |
| Android 运行库 | `com.microsoft.onnxruntime:onnxruntime-android:1.23.2` |
| 桌面数值验证运行库 | `com.microsoft.onnxruntime:onnxruntime:1.23.2` |
| EXIF 方向支持 | `androidx.exifinterface:exifinterface:1.3.7` |

### 为什么更换

原单模型在干净背景的图鉴照片上 38/38 正确，在实拍照片上明显偏低：PlantDoc 测试集 252 张的首位正确率为 0.3214，与项目早期跨域结果（0.2818）同量级。演示需要实拍照片也有足够的正确率，因此改用两网络融合。

`scripts/prepare_android_fused_model.py` 完成导出、量化和合并，不训练。它先校验源模型哈希和微调权重的出处，再导出微调网络为 FP32，按与源模型相同的静态量化设置生成 INT8 子图，最后把两个子图放进一张图：各自 softmax，按 0.4 和 0.6 加权，相加后取对数。应用对输出再做一次稳定 softmax，得到的就是融合概率。

量化校准集共 195 张：源模型原有的 114 张 PlantVillage 校准图，加 PlantDoc 每类 3 张共 81 张，后者只取第 1–4 折，第 0 折的验证图不参与校准，只用于评估。

| 评估集 | 原单模型 INT8 | 微调 INT8 | 融合 INT8（随包） |
| --- | --- | --- | --- |
| 图鉴照片 38 张（干净背景） | 1.0000 | 0.7368 | 1.0000 |
| PlantVillage 测试 76 张 | 1.0000 | 0.7500 | 0.9474 |
| PlantDoc 第 0 折留出 589 张（实拍） | 0.2716 | 0.7029 | 0.7046 |

- 融合后干净背景没有损失，实拍从 0.27 提高到 0.70，代价是两个网络都要运行。
- 留出 589 张是唯一干净的实拍估计：微调网络没有用它们训练。PlantDoc 测试 252 张与微调训练数据有重叠，融合后在该集合上为 0.7024，不作为结论。
- 微调网络单独使用会在干净背景上明显退化（0.7368），因此没有直接替换，而是加权融合。
- 权重的选择依据五折交叉验证：每张实拍图由没有训练过它的那一折模型打分。微调权重 0.5、0.6、0.7、1.0 对应的首位正确率为 0.6394、0.6784、0.6908、0.6973；0.6 是实拍提升与干净背景保持之间的折中。随包的第 0 折模型对其他折的图没有交叉验证结论。
- 融合 INT8 与 FP32 融合参考的首位一致率在三组上分别为 1.0000、1.0000、0.9643，概率平均差不超过 0.0012。
- 桌面 CPU 两个线程的单张延迟中位数：原单模型 6.34 ms，融合 12.12 ms。

推送到测试手机的 14 张图（5 张干净背景、9 张实拍或公开实拍数据集）用随包图实测：干净背景前后都是 5/5；9 张实拍由 1/9 提高到 5/9。剩余错误多数落在低把握区间，但仍有 3 张错误分数高于 0.40。

## 2. 实际识别流程

1. 应用异步初始化模型，校验模型及类别文件哈希，再核对输入输出形状、类型和类别契约。
2. 用户拍照、选择相册或使用随包示例，先进入预览。图片可读取且模型就绪时才能开始识别；加载失败给出真实错误和重试入口。
3. 本机读取图片、按 EXIF 校正方向、预处理，调用 ONNX Runtime CPU 一次运行两个子图，对输出做稳定 softmax，取前三个类别。
4. 结果包含模型分类分数、前三候选、模型版本及两项耗时。最高分低于 0.40 时标为低把握，提示复核；该阈值不构成经过验证的拒识或概率校准。
5. 结果和照片通过原有本地事务保存。反馈、历史搜索和筛选、删除和清空继续使用本机存储。

低把握阈值由 0.60 改为 0.40：融合后的分数整体偏低（图鉴平均 0.91 降到 0.67），沿用 0.60 会把 38 张正确识别的图鉴图中的 16 张误标为低把握。按五折交叉验证统计，阈值 0.40 时 62.3% 的实拍图在阈值以上，这部分首位正确率 0.825，以下为 0.437；图鉴 38 张中 2 张低于阈值且没有错误，PlantVillage 76 张中 5 张低于阈值、其中 1 张错误。阈值以上仍然可能出错。

模型未加载、图片损坏、运行库异常或内存不足均进入失败状态。没有固定结果作为失败替代，也没有网络请求路径。取消识别时，图片读取和预处理滤波循环调用当前协程的 `ensureActive`，generation 检查同时防止迟到结果写入；ONNX 原生调用本身可能先运行到结束。会话关闭与推理使用同一互斥锁，关闭异常写入日志，避免异步清理异常成为未捕获异常。

推理会话串行使用，CPU 线程设置为 intra-op 2、inter-op 1。模型在 APK 中保持未压缩，通过只读文件映射加载。映射使用复制的文件描述符管理关闭，读取位置采用模型在 APK 内的原始偏移。

## 3. 图片预处理与计时口径

数值基准采用 `ml/src/data.py` 中的验证变换：RGB → 短边 256、长边向下取整 → PIL bicubic 抗锯齿缩放 → 224 中心裁剪（half-to-even）→ float32 `/255` → ImageNet mean/std → NCHW。两个子网在训练时使用同一套变换。没有直接照搬旧服务端中不同的取整规则。

`LeafPreprocessor.kt` 实现 Pillow bicubic 的定点系数、两次滤波和逐次 8 位量化，并按训练规则取整。8 组固定 RGB 输入在本轮逐元素对照中完全一致；这个结论限定于已验证的输入。

Android 解码会校正 EXIF 的 8 种方向；编码文件上限为 32 MiB，大图使用二次幂采样将解码规模控制到约 4 MP。超限尺寸或极端比例会明确失败。JPEG 解码器、EXIF 和大图采样需要 Android 设备验证，不能由固定 RGB 数值对照代替。

平台解码前增加 JPEG 扫描及结束标记检查、PNG 块边界及 CRC 校验，拒绝已覆盖的截断或损坏文件；完整 JPEG 后附加手机动态照片视频数据仍可通过。其他 Android 支持的格式交由平台解码器处理。这些检查不判断照片内容是不是叶片，也不构成非叶片拒识。

- **推理耗时**：`OrtSession.run` 调用时段，包含运行库返回输出的时间；不含张量创建和 Java 输出拷贝。
- **端到端耗时**：图片读取、解码、方向处理、预处理、推理及分数计算；不含首次加载模型和保存历史。

## 4. 随包示例叶片

旧示例图是一张马铃薯早疫病实拍图的中心裁剪，融合模型把它判为苹果健康（0.402）。示例叶片应当稳定识别，因此换成 `ml/data/raw/plantdoc/train/Tomato_leaf_late_blight/train_Tomato leaf late blight_41.jpg` 的原始字节：680×440，无 EXIF，属于第 0 折留出集。随包融合模型输出番茄晚疫病 0.917，其后是马铃薯晚疫病 0.026、马铃薯早疫病 0.009。

这张图是按数值盲选的，替换时没有查看图片内容，仅用缩略图统计排除明显异常。使用前建议肉眼确认画面合适。

## 5. 历史兼容与界面

本地 `records.properties` 仍为 version 1，新记录增加可选 `inference.*` 元数据，包含模型 ID、名称、SHA-256、最高分类索引与目录、推理和端到端耗时。模型更换后没有修改存储格式。

- 有完整推理证据的记录显示「本机模型结果」与「模型分类分数」，详情里显示该记录自己的模型版本。
- 更换前保存的记录保留原模型 ID 和哈希，不会被标成融合模型。
- 旧演示记录保留原内容，显示「旧演示记录」，不补写模型或耗时证据。
- 出现部分推理字段但信息不完整时明确报错，不静默转换为旧记录。
- 反馈单独保存，不改写原始预测。删除和清空只处理应用私有数据。

预览页没有演示场景选择。首页、结果、历史、详情、帮助和关于均按真实本机识别更新说明。结果图片中的类别示例供对照，不表示输入图中的病斑位置；模型不输出病斑定位、严重程度或诊疗处方。关于和帮助页说明模型「在实验室图像上训练，并用一部分实拍图像微调」。

## 6. 已执行验证

本轮最终构建命令如下，`--init-script` 指向 `app/app/build/verification/inspect-tests.gradle`，用于导出直接执行 JUnit 所需的类路径：

```powershell
gradle -p app --offline --console=plain --init-script app/app/build/verification/inspect-tests.gradle :app:assembleDebug :app:assembleDebugAndroidTest :app:compileDebugUnitTestKotlin :app:processDebugUnitTestJavaRes :app:dumpPreviewTestClasspath
```

实际使用项目的 Gradle 8.9、JDK 17、Android SDK。更换模型后的构建用时 34 秒，`BUILD SUCCESSFUL`；应用、单元测试代码和设备测试包均已编译。

| 检查 | 结果与范围 |
| --- | --- |
| 原有规则、存储、缓存、筛选、图鉴、导航 | 47 项通过 |
| 预处理与模型契约测试 | 7 项通过 |
| 协程取消与 JPEG/PNG 完整性 | 4 项通过：滤波循环在取消后于下一个检查点抛出取消，且不改线程中断位；基线与渐进 JPEG 通过，JPEG 之后附加其他数据仍通过；截断 JPEG、含缩略图结束标记的截断 JPEG、缺块或 CRC 损坏的 PNG 被拒绝 |
| 合计 | 直接执行 JUnitCore：`OK (58 tests)`，用时 1.157 秒 |
| Kotlin 预处理对 Python 训练变换 | 8 组输入，最大绝对误差均为 0 |
| 随包融合 INT8 模型对 Python ONNX 输出 | 8 组输入，输出值和前三分数误差均为 0，前三类别一致 |
| 类别清单 | 38 个索引、目录和中文名称顺序匹配；模型与类别哈希通过 |
| 新旧历史与反馈 | 重启恢复、来源区分、反馈保留原预测、半截推理元数据拒绝均通过 |
| APK 内容 | 模型 ZIP_STORED、哈希一致；类别和部署元数据一致；4 种 ABI 的 ONNX 原生库齐全；新示例照片已打入 |
| 设备冒烟 | 见第 8 节，已在测试手机上完成一次识别 |
| 设备测试包 | 构建成功，尚未在 Android 上执行 |

第一次回归有 1 项失败：历史与反馈测试里用一个固定分数 0.5 表示「低把握」，阈值改为 0.40 后它不再低于阈值。该测试已改为按 `LeafModelSpec.LOW_SCORE` 上下浮动取分数，与阈值解耦；重新编译后 58 项全部通过。应用代码没有因此改动。

8 组输入覆盖纯色、渐变、小图、奇数宽高、横图、竖图、下采样及真实叶片。基准由 `scripts/verify_android_preprocess.py` 调用实际训练变换和 Python ONNX Runtime 生成；脚本从 `deployment.json` 读取随包模型文件名和哈希，不再写死。它们用于数值一致性检查，不是准确率评估集。

测试由 JUnitCore 直接执行。此工作区曾出现标准 Gradle `testDebugUnitTest` 的 `ClassNotFoundException`；本轮没有声称修复该入口。实际运行时按 UTF-8 读取 `app/app/build/verification/junit-classpath.txt`，在类路径前加入 `debugUnitTest` 和 `debug` 的 Kotlin 类目录，执行以下九类：

```text
com.wkylnj.plantdoctor.preview.DemoRulesTest
com.wkylnj.plantdoctor.preview.PreviewLocalStoreTest
com.wkylnj.plantdoctor.preview.PreviewStorageUsageTest
com.wkylnj.plantdoctor.preview.PreviewHistoryFilterTest
com.wkylnj.plantdoctor.preview.AtlasCatalogTest
com.wkylnj.plantdoctor.preview.PreviewNavTest
com.wkylnj.plantdoctor.inference.LeafPreprocessorTest
com.wkylnj.plantdoctor.inference.LeafModelTest
com.wkylnj.plantdoctor.inference.LeafEncodedImageTest
```

当前构建日志与数值输出位于 `app/app/build/verification/fused-apk-build.log`、`fused-junit.log`，模型构建的完整指标位于 `ml/artifacts/deployment_resnet18_fused_v1/deployment_report.json`。构建目录文件不是版本化的长期实验记录。

此前独立只读复核提出的图片读取取消、会话关闭异常、截断 JPEG 和大图采样四个问题均已修复并有回归覆盖。历史索引遇到单行损坏时是否跳过该行：未采纳。读取保持整体失败并保留原文件，避免跳过坏记录后下一次写入覆盖原索引；数据恢复不在本轮范围。

## 7. 本轮产物

| 项目 | 内容 |
| --- | --- |
| 应用 APK | `app/app/build/outputs/apk/debug/app-debug.apk` |
| APK 大小 | 131,540,571 字节，约 125.45 MiB（融合前 109,282,436 字节） |
| APK SHA-256 | `62703895d762902d7e21bf37be8c50df536a9ef91834ac6578079c110eca70e5`，生成于 2026-12-05 01:39:31 |
| 设备测试 APK | `app/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk` |
| 测试 APK | 1,162,732 字节，SHA-256 `7a502b7433b13298038349f1cd8e67516267bfad89231ea3e1311459f0f84a03`，生成于 2026-12-05 01:39:32 |
| CPU 架构 | arm64-v8a、armeabi-v7a、x86、x86_64 |

这是包含四架构 ONNX Runtime 的通用调试包，体积增加主要来自原生运行库和两个 INT8 子网。该大小不代表按设备架构拆分后的发布体积。

## 8. 手机侧情况

应用已于 2026-12-05 01:43:12 以保留数据的方式覆盖安装到测试手机（Redmi Turbo 3，序列号 1170daaf，SoC 骁龙 8s Gen 3）。

连接说明：在这台 Windows 电脑上，ADB 默认的 USB 后端没有列出该手机；设置环境变量 `ADB_LIBUSB=1` 重启 ADB 服务后可以识别。执行设备测试时沿用此设置。

已做的设备冒烟（通过 ADB 读取无障碍树并点击，未查看截图）：启动应用 → 首页点「示例」→「开始识别」。结果页显示「疑似病害 / 晚疫病 / 作物：番茄」，模型分数 92%，候选为番茄晚疫病 92%、马铃薯晚疫病 3%、马铃薯早疫病 1%，与桌面结果一致；识别信息显示「ResNet18 融合 INT8」「resnet18-pv-plantdoc-fused-int8-v1」，推理耗时 45 ms，端到端 224 ms。该记录已写入本机历史，模型 ID 和哈希与随包模型一致。

更换前的单模型版本已由用户在同一手机上试用：保存的 11 条记录均带原模型哈希，推理耗时 12–30 ms，端到端 65–147 ms，一张 5.4 MB 的大图为 311 ms。融合后单次推理耗时约为原来的 2 倍，仍在百毫秒以内；端到端 224 ms 是该设备上的首次识别，包含预热，稳定值待补充。

尚未完成的设备侧项目：

- 设备测试包 `LeafOfflineInferenceTest` 没有执行：安装测试包被手机拒绝（`INSTALL_FAILED_USER_RESTRICTED`），需要在手机上允许 USB 安装。
- 实测相机与相册、EXIF 方向、大图、取消后再识别，以及新旧历史和反馈的完整流程。
- 首次启动后断网或飞行模式识别，确认首次识别也不需要下载。
- 分别记录冷加载、稳定推理、端到端耗时和内存。

桌面数值一致、构建成功和一次设备冒烟不能替代这些结论。实拍照片上约三成仍会判错，演示照片与训练数据差异越大，结果越不可靠。
