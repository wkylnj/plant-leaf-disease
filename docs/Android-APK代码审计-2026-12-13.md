# 叶片医生 Android APK 代码审计

2026-12-13 · `com.wkylnj.plantdoctor` · `0.1.0`（版本号 1）· Debug · [交付 APK](<../app/app/build/outputs/apk/debug/plantdoctor-vlm-debug.apk>) · [测试与构建证据包](<../report/apk-audit-2026-12-13.zip>)

## 交付判断

**可用于提前备好模型的离线演示。按现行需求书，暂不建议签署正式验收。** 全新安装只拿到 APK 时，连随包示例也停在“模型未就绪”。从设备导入两份配套权重后，真实门禁、分类、保存、纠错、重启回看和单条删除均有成功记录。另有 3 项错误使 Android Lint 任务失败。目标手机的 5 秒指标尚无本版实测依据。

| 评审问题 | 本轮结论 | 证据边界 |
|---|---|---|
| 当前源码与交付包是否对应 | 对应。隔离重建后 7 个 DEX 内容全部一致，两份门禁原生库只差构建标识 | 使用包含未提交文件的工作树，两个 APK 整包哈希不同 |
| 单个 APK 能否首次断网识别 | **未通过**。两份必需的 GGUF 未随包 | 与 FR-01、NFR-07、AT-01 的单包要求冲突 |
| 事先备好权重能否全程断网运行 | **通过本轮冒烟**。导入时和识别时均关闭模拟器 Wi-Fi 与移动数据 | 只验证本机文件导入、示例和有限测试图片 |
| 构建及自动化检查 | Debug 和测试 APK 构建通过，JVM 76/76、Android 3/3 通过。**Lint 有 3 个错误、34 个警告** | Android 用例含 2 个分类器测试和 1 个真实门禁测试，未计入手动界面走查 |
| 普通单张能否在 5 秒内展示结果 | **目标机待测**。模拟器两次界面显示的内部耗时为 37.103 秒、52.227 秒 | 内部计时少算了排队、界面展示等时间，不等同于点击至可见 |

以下 15 项按本轮审计建议排序。A01–A02 为验收条件，A03–A08 建议优先修复，A09–A15 为后续改进。每项区分了实测、源码推断和未验证情形。编号与需求书中的产品优先级相互独立。

## 一、影响验收的两项条件

### A01　单包交付缺少首次识别必需的权重｜实测与需求对照

**复现。** 在全新安装的调试包选择“示例”，确认页显示“导入离线模型”和“模型未就绪”。通过系统文件选择器同时选中语言权重和视觉投影，复制校验过程中仍不能识别，完成后才出现“开始识别”。证据包内依次见 `ui/first-preview.xml`、`ui/model-copy.xml`、`ui/imported.xml`。

[预览按钮与导入卡片](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewCaptureScreen.kt#L152-L215>)要求分类器、门禁均就绪，[识别入口](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L404-L424>)再次校验。APK 包含 22,639,156 字节的融合 ONNX 和两种 ABI 的运行库。[两份门禁权重](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/LeafGatePackSpec.kt#L3-L15>)共 1,552,463,168 字节，约 1.45 GiB，需要单独提供。

[需求书的门禁补充](<需求规格说明.md#L100>)已写明首次导入，但 [FR-01](<需求规格说明.md#L181>)、[UC-01](<需求规格说明.md#L278-L289>)、[NFR-01 与 NFR-07](<需求规格说明.md#L350-L357>)、[AT-01](<需求规格说明.md#L484>)仍按资源全部随包验收。NFR-07 中的 125.45 MiB、四种 ABI 和 11.3 MB 模型也不适用于本次交付。

**验收建议。** 保持现有门禁判定为必要步骤，明确选择一种交付口径。

| 交付口径 | 复验通过条件 |
|---|---|
| 沿用单包要求 | 清空测试环境，全程断网，仅安装交付 APK，无额外文件、下载或手工导入即可完成示例和相册识别 |
| 改为离线套件 | 先确认需求变更，同步修订上述条款。交付 APK、两份固定版本权重、校验清单与[导入说明](<Android端侧VLM门禁.md#L3-L20>)。从空环境全程断网完成导入、识别、重启复用，并验证漏选、错选、空间不足和重试 |

### A02　Android Lint 检查失败｜工具实测

隔离环境第一次离线检查缺少 `lint-gradle:31.7.3`。使用项目配置的仓库补齐后，`:app:lintDebug` 报出下表三项错误，以退出码 1 结束。Debug 包构建成功，API 35 模拟器上的示例识别与相册预览均正常。API 26 的主题兼容性仍需实测。

| 规则及位置 | 本轮复核 | 处理与回归 |
|---|---|---|
| `ResourceType` · [AndroidLeafClassifier.kt:140](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/AndroidLeafClassifier.kt#L139-L142>) | `openRawResource` 收到 `R.drawable.demo_leaf`。API 35 上示例已成功解码并分类 | 给需要原始字节的读取路径使用类型匹配的资源。保持展示与识别使用同一份样例，复测图片摘要与分类输出 |
| `NewApi` · [themes.xml:9](<../app/app/src/main/res/values/themes.xml#L3-L11>) | `windowLightNavigationBar` 要求 API 27，当前最低为 26。本轮未在 API 26 运行 | 将属性放入 `values-v27` 的样式覆盖，或确认冗余后移除。检查 API 26、27 及新系统导航栏可读性 |
| `ProduceStateDoesNotAssignValue` · [PreviewImage.kt:58–73](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewImage.kt#L50-L75>) | 空值、示例及 URI 分支均有 `value` 赋值，独立相册 JPEG 预览和历史缩略图均成功。**疑似规则误报** | 将逻辑整理为显式的单次最终赋值，保留加载态。先测空输入、换图和失败，再决定是否需要有证据的局部抑制 |

34 个警告中，未用资源 19、依赖版本提醒 5、Compose 参数顺序 2、冗余 SDK 判断或目录 2。其余各 1 项为目标 API、重复标签、矢量尺寸、可分配空间、动画偏移和单色图标。逐条位置见证据包 `lint/issues.json` 和 `lint/lint-results-debug.txt`。建议复验时保留完整检查，确认错误数为 0，并逐项记录保留警告的理由。

## 二、优先修复的六项问题

### A03　耗时说明与实际计时范围不一致｜实测与源码

两次成功识别中，界面分别显示“推理耗时 33 ms”和“90 ms”，对应的“端到端”分别为 37,103 ms 和 52,227 ms。用户无法据此判断时间花在了哪里。[结果页](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewResultScreen.kt#L247-L258>)和[历史详情](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewDetailScreen.kt#L116-L128>)均说明不含首次加载模型。

- [计时起止点](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/AndroidLeafClassifier.kt#L50-L80>)位于获取分类器互斥锁并切到后台线程之后、解码之前，结束于生成候选之后。它覆盖读图、门禁、预处理、分类和后处理，排除了等待锁、界面渲染和保存。分类器通常已在启动时初始化。
- [门禁首次打开](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/AndroidLeafGate.kt#L47-L79>)发生在上述区间内。单列的 `inferenceMs` 只量了 ONNX `run`。两个数字相减还包括读图等开销，不能直接算成纯 VLM 耗时。
- [历史证据结构](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewDomain.kt#L46-L72>)保存了分类器 ID 与哈希，未记录门禁版本和耗时。结果信息卡展示分类器名称、ID 与时间，未显示哈希。与 [NFR-11](<需求规格说明.md#L365>) 的展示描述有差异。

**回归。** 界面将现有指标明确命名为“分类耗时”和“图片处理与识别耗时”，标出首次加载。分别采集排队、门禁加载、门禁判断、分类和点击至结果首帧的耗时。历史新增可选门禁版本与时间字段，旧记录显示未知。按 [AT-13](<需求规格说明.md#L496>) 在目标 ARM 手机上固定输入集，分别报告冷、热启动逐次值和分位数。

### A04　返回预览后原生运算仍占用 CPU｜实测与源码

热模型识别开始约 6.8 秒时按返回，预览已经恢复“开始识别”。返回前进程 CPU 的三个采样值为 238%、237%、235%，返回后五个采样值为 200%、199%、199%、198%、200%。最后一轮采样距开始约 17.5 秒。稍后降至 0%，未增加历史。另一次较早返回后 CPU 已为 0%，现象取决于取消发生的阶段。

[ViewModel 取消逻辑](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L511-L516>)用代次和协程取消阻止旧结果发布。[Kotlin 门禁](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/AndroidLeafGate.kt#L76-L80>)只在同步 JNI 调用前后检查取消。[视觉编码与生成循环](<../app/app/src/main/cpp/leaf_gate.cpp#L59-L112>)没有接收取消信号。旧请求仍占用互斥锁，立即重试需要等待，且排队时间未计入页面数字。

**回归。** 将取消信号传到运行库支持中断的计算阶段，不能立即停止的阶段显示“正在停止”并限制重复启动。保持旧结果不发布。分别在初次加载、图片处理、生成中返回并快速重试，记录退出时间、CPU 回落、新请求实际开始时间和历史条数。证据见 `ui/warm-processing.xml`、`ui/warm-after-cancel.xml`、`android/observations.json`。

### A05　已安装的门禁加载失败后缺少修复入口｜源码推断，空间占用已实测

[导入流程](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/LeafGateModelPack.kt#L21-L99>)首次复制会核验两个文件的长度和 SHA-256。之后 `installed()` 只看文件是否存在及大小，满足时 `install()` 直接返回。[初始化与导入状态](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L113-L147>)据此将门禁设为 `Ready` 并拒绝再次导入。[推理异常](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L454-L468>)只更新识别结果。若文件长度正确但一直无法加载，重试很可能重复原错误。未人为损坏设备上的权重。

[设置页](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewSettingsScreen.kt#L48-L73>)实测仅列历史与照片 1.7 kB、临时照片 0 B。门禁目录另占 1,516,112 KiB，未单列。导入空间检查要求 1,619,572,032 字节，约 1.62 GB，但提示约 1.5 GB。若源文件和副本同时放在手机上，[安装说明](<Android端侧VLM门禁.md#L5-L8>)建议另备至少 3.3 GB 及安装空间。

**回归。** 区分文件已安装、原生加载成功和加载失败。在“我的”提供查看占用、重新校验、替换及移除模型的独立入口，保留历史。用同一字节阈值向上取整显示所需空间。覆盖加载失败、低空间、导入中断和重新导入，确认失败期间不会跳过门禁。

### A06　保存失败后切换页面可能丢失重试机会｜导航已复现，失败组合按源码推断

实测从“识别结果 → 如何阅读结果 → 查看支持范围”进入图鉴，按系统返回后到识别首页，原结果页已退出。已保存的记录仍在。见 `ui/help-result.xml`、`ui/help-support.xml`、`ui/help-atlas.xml`、`ui/help-after-back.xml`。

[帮助页与结果页回调](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewApp.kt#L291-L326>)分别调用 `openSupport()`、`openHistory()`。[两者都会切换 Tab 并调用 `resetFlow()`](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L295-L317>)，清空 `pendingRecord`、`pendingPhoto` 和当前图片，还会清理拍照缓存。保存失败时[重试按钮](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewResultScreen.kt#L299-L339>)仍依赖这份草稿。切 Tab 重建根页符合 FR-39，风险在于未保存状态没有离开确认。本轮未在设备上制造磁盘写满。

**回归。** 从帮助查看支持范围时保留来源栈。对未保存结果提供“重试保存、继续查看、放弃”选择，或持有草稿至用户明确放弃。模拟一次保存失败，走历史和帮助两条路径后返回，以原 ID 重试，只生成一条记录。对应 [DF-04](<需求规格说明.md#L206>)。

### A07　图鉴搜索有 24 个类别使用了其他类别的示例图｜逐类资源核对

[搜索行](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewAtlasScreen.kt#L78-L88>)在作物层调用一次 `coverFor`，再把同一封面传给该作物所有命中类别。[封面选择规则](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewAtlasPhotos.kt#L48-L63>)优先取第一个病害。搜索“番茄晚疫病”这一类别时，可用关键词“晚疫病”复现，番茄行取到第 29 张细菌性斑点病图，预期为第 31 张。苹果“健康”行显示苹果黑星病封面。

按 [14 种作物与 38 个类别](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewDomain.kt#L238-L285>)逐项比较实际选图规则和类别图摘要，9 种作物受影响。番茄 9 项，苹果、玉米、葡萄各 3 项，马铃薯 2 项，樱桃、桃、甜椒、草莓各 1 项。完整对照见 `ui/atlas-mapping.json`。此数字只描述搜索行的资源映射。[图鉴详情](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewAtlasScreen.kt#L205-L215>)和[识别结果](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewResultScreen.kt#L170-L195>)已按具体类别取图，分类输出索引也不受此问题影响。

**回归。** 作物目录可保留封面，搜索行改用 `AtlasPhotos.forClass(match.crop.name, label)`。对每个类别断言搜索行、详情和结果卡选中相同图片，重点检查“健康”“晚疫病”和整作物查询。

### A08　历史索引损坏会阻断读写与清空｜源码与已有单测

[读取与保存](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewLocalStore.kt#L26-L45>)一次解码整个索引，任一必填字段损坏都可能使读取失败。[反馈、单删和清空](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewLocalStore.kt#L87-L130>)均先调用 `read()`。读取错误时[记录页](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewHistoryScreen.kt#L100-L152>)只提供重新读取。“我的”仍有删除入口，底层同样依赖旧索引。

[原索引保护测试](<../app/app/src/test/java/com/wkylnj/plantdoctor/preview/PreviewLocalStoreTest.kt#L139-L147>)验证了坏索引不会被静默覆盖。这层保护应保留。另一个情形是索引已经提交、照片清理失败，此时[现有测试](<../app/app/src/test/java/com/wkylnj/plantdoctor/preview/PreviewLocalStoreTest.kt#L160-L192>)覆盖了清理重试。

**回归。** 提供独立恢复流程。先备份损坏索引，尽量保留可读记录，列出不可恢复条数。用户确认后才允许重建或重置，单独处理无关联的照片。验证单条损坏、未知版本、重建中断和恢复后再次保存，原始数据不得被自动覆盖。

## 三、交互、兼容性与维护问题

### A09　示例提示盖住识别进度｜已复现

选择“示例”后直接点“开始识别”，预览中的行内提示“已载入随包示例叶片，无需相机”变成模态弹窗，需再点“知道了”。后台仍会识别。见证据包 `ui/imported.xml` 和 `ui/processing-overlay.xml`。

[选择示例及开始识别](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L398-L410>)共用 `_hint`，切到结果页前没有消费它。[全局提示](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewApp.kt#L353-L361>)会接管这条消息。[自动播报](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewApp.kt#L188-L195>)还要求 `hint == null`，残留提示可能延后播报。模拟器未安装离线中文语音，播报影响仅按源码判断。

**回归。** 将预览提示限定在来源页面，或在开始识别时只清除已过期的提示。覆盖示例、取消换图后继续识别、模型故障三条路径，确认正常识别无额外弹窗，错误信息仍可见。

### A10　纠错选类时系统返回键关闭整个弹层｜已复现

打开反馈，选择“知道正确类别，去选择 → 苹果”，进入“选择正确类别”。按一次系统返回键，直接回到识别结果，下次打开需重新选择。见 `ui/fb-crop.xml`、`ui/fb-class.xml` 和 `ui/fb-back.xml`。另一次提交“仅报告识别有误”成功，应用进程重启后原预测和反馈都保留。

[反馈弹层](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewFeedbackSheet.kt#L34-L80>)把逐级返回处理放在 `ModalBottomSheet` 外部，弹层关闭回调直接退出。页内“返回”会将步骤减一。作物与步骤只通过 `remember` 保存。

**回归。** 让弹层内的系统返回和页内返回共用逐步回退逻辑，明确保存期间的返回行为。逐次检查“类别 → 作物 → 初始反馈 → 关闭”，退回不提交，旋转后保留未提交选择。

### A11　预览、推理和保存可能使用不同的图片状态｜源码推断，正常路径已验证

[预览解码](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewImage.kt#L77-L105>)在 API 26–27 使用 `BitmapFactory`，该分支没有显式应用 EXIF 旋转或镜像。[推理解码](<../app/app/src/main/java/com/wkylnj/plantdoctor/inference/AndroidLeafClassifier.kt#L139-L201>)会应用 EXIF。门禁与分类共享同一份方向校正后的位图，但[归档操作](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L475-L506>)又打开一次来源 URI。若相册提供方返回的内容变化或读取权限失效，可能导致归档照片与预测不匹配，或无法保存。

API 35 上普通 JPEG 的识别、重启回看和归档摘要均验证成功。没有在 API 26–27 或可变数据源上复现上述风险。

**回归。** 为本次选图保留一份受大小限制的临时快照，统一方向校正，预览、识别和归档引用同一来源。按取消、拒识、保存成功和保存重试分别处理临时副本。覆盖 EXIF 八种方向、读取中断和来源变化，验证方向及归档摘要。

### A12　进程重建只恢复部分任务状态｜源码推断

[ViewModel 状态声明](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L73-L115>)通过 `SavedStateHandle` 恢复待返回的相机 URI，导航栈、当前照片、待存结果和识别任务依赖内存。新实例启动时会读取已保存历史并安排[清理拍照缓存](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L177-L200>)。进程在预览、识别或保存失败期间被系统回收后，可能回到首页并丢失未提交进度。

本轮重启验证的是已保存记录跨应用进程保留。系统回收后恢复原任务、手机重启、旋转与真实相机回调仍需分开验收，对应 [NFR-09](<需求规格说明.md#L363>)。

**回归。** 明确各阶段允许恢复到哪一步。保存可恢复的草稿标识及状态，恢复时先核对照片是否仍可读，再启动清理。分别在外部相机、预览、导入、识别中和保存失败阶段模拟进程重建，确认有明确恢复提示且不会重复落盘。

### A13　田间辅助的实际能力与界面承诺有差距｜界面与源码

| 功能 | 证据与影响 | 建议复验 |
|---|---|---|
| 摇一摇 | [设置页](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewSettingsScreen.kt#L74-L102>)写“晃一下手机即可拍照，无需点屏幕”。[手势判定](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewAssist.kt#L65-L114>)要求 900 ms 内 3 次独立越过阈值。[实际回调](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewApp.kt#L147-L176>)请求权限或打开系统相机，快门由相机控制 | 改为“快速摇动手机打开相机”。分别测权限首次请求、后台、单次颠簸、重复摇动及震动反馈 |
| 中文播报 | 模拟器显示“本机没有已安装的离线中文语音”。[语音探测](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewAssistRuntime.kt#L39-L80>)在同一实例中缓存探测结果，安装语音包返回后可能仍显示不可用。关闭播报时进入设置仍会探测服务 | 提供重新检测，验证离线安装语音包前后、手动停止、退后台、再次进入及关闭开关 |
| 放大触控 | [公共按钮](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewComponents.kt#L152-L159>)使用放大尺寸，但[返回按钮](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewComponents.kt#L248-L263>)和[历史删除按钮](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewHistoryScreen.kt#L230-L268>)仍为 48 dp。[反馈选项](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewFeedbackSheet.kt#L122-L167>)仍以 48 dp 为最小高度，长列表仍依赖滚动 | 按主要操作清单测量实际触控区域，核验放大后 72 dp 下限。用长历史验证点击浏览替代路径 |

[前台常亮逻辑](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewApp.kt#L179-L186>)仅在预览与结果页生效，暂停时清除标志。本轮未测实际息屏行为。[AT-45 至 AT-48](<需求规格说明.md#L565-L568>)仍需目标设备走查。

### A14　旧版联网界面和当前离线流程同时进入调试包｜源码与包内核对

[唯一 Activity](<../app/app/src/main/java/com/wkylnj/plantdoctor/MainActivity.kt#L12-L32>)实际打开 `PreviewApp`，注释还写着“不运行模型”。[当前识别流程](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewViewModel.kt#L424-L454>)调用本地门禁和分类器。旧网络版的 6 个 UI 文件与 3 个数据层文件仍在生产源码目录。DEX 中能找到 [MainViewModel](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/MainViewModel.kt#L25-L27>)、[ApiClient](<../app/app/src/main/java/com/wkylnj/plantdoctor/data/ApiClient.kt#L22-L46>) 和旧首页的类型描述符。[构建配置](<../app/app/build.gradle.kts#L42-L68>)仍生成旧后端地址，两个变体均关闭代码缩减。

当前启动与识别路径未发现对旧客户端的调用，且断网运行成功。单凭 DEX 中存在这些类无法判定发生了网络传输。[关于页](<../app/app/src/main/java/com/wkylnj/plantdoctor/ui/preview/PreviewAboutScreen.kt#L30-L88>)仅说明随包分类器，未交代门禁版本、额外导入与移除方式。

**回归。** 将仍需保留的旧版功能移到独立构建变体，清理过期注释和未用资源，补齐关于页的两阶段模型说明。按当前离线流程重建并复核首次导入、识别、旧历史读取和错误提示。

### A15　当前提交不足以复现交付，默认测试可能跳过真实门禁｜构建与测试核对

隔离副本与本轮登记的 151 个工程输入逐文件一致。审计时 `app/` 中有 12 个已跟踪文件带改动，另有 12 个未跟踪文件，涉及 JNI、门禁安装与规则、田间辅助及对应测试。仅检出当前 Git 提交无法取得完整交付源码。完整路径和摘要收录在证据包 `build/git-status.txt`、`build/project-inputs.json` 中。

[分类器设备测试](<../app/app/src/androidTest/java/com/wkylnj/plantdoctor/inference/LeafOfflineInferenceTest.kt#L12-L58>)调用 `predict` 直接测 ONNX。[真实门禁测试](<../app/app/src/androidTest/java/com/wkylnj/plantdoctor/inference/LeafGateOfflineTest.kt#L16-L45>)需要预先导入权重并显式传入 `leafGateWeights=true`，否则 `assumeTrue` 会跳过。该用例断言示例产生三个候选、纯色图被判为非叶片，未操作历史页面。

**回归。** 交付前固定完整源码版本和外置模型校验清单，在干净目录重建。把分类器测试、真实门禁测试和 UI 流程回归分开计数，明确检查跳过数。新增“拒识与错误不写历史”“取消后快速重试”“保存失败后导航”“反馈逐步返回”“搜索配图”自动化用例。

## 四、实测记录与复查方法

### 范围与构建基线

审计对象为 2026-12-09 交付的 VLM 调试包和 2026-12-13 工作树，Git 基点为 `c6f965a5fe73e1978cd688c1d554468a94aa624c`。生产代码共 44 个 Kotlin 文件，包含 1 个入口、8 个推理文件、26 个当前界面与业务文件、9 个旧版界面与数据文件。另核对了自研 C++、CMake、Gradle、清单、模型契约与图鉴资源，以及 11 个 JVM 测试文件和 2 个 Android 测试文件。第三方依赖按版本、集成入口及实际行为核对。范围不含第三方库逐行审计、服务端、模型训练和安全测试。

| 核验项 | 交付包 | 隔离重建包 |
|---|---|---|
| 大小 | 110,850,617 B，105.72 MiB | 101,372,821 B，96.68 MiB |
| SHA-256 | `5e3a05c3149e01db69f833ea299698e2c5902f4dd6f4e42a6eb3f3dee95f6a77` | `d67595aebb21e27f4f24f18ce113e7156721a2c1d6ae5044da5b6e650b67ec9e` |
| 压缩后条目内容合计 | 101,299,698 B | 101,299,698 B |
| ZIP 条目间空隙 | 9,469,176 B | 0 B |
| ZIP CRC、v2 签名、16 KiB 对齐检查 | 通过 | 通过 |

两包均含 167 个条目，解压后 165 个逐字节一致，包括全部 7 个 DEX 和融合 ONNX。其余两项分别为 `arm64-v8a` 和 `x86_64` 的门禁库，每份仅 `.note.gnu.build-id` 中 20 字节不同，`.text` 完全一致。包体相差 9,477,796 B，主要来自条目间空隙。ZIP 对齐通过只能证明相应的打包检查通过，16 KiB 页设备的实际运行仍待验证。

在英文路径的工程副本中，用 JDK 17.0.20.1、Gradle 8.9、AGP 8.7.3、Kotlin 2.0.21、Android SDK 35、NDK 27.2.12479018 和 CMake 3.22.1 构建。最低 API 26，目标 API 35。[Android 构建配置](<../app/app/build.gradle.kts#L10-L40>)默认包含上述两种 ABI。[原生构建](<../app/app/src/main/cpp/CMakeLists.txt#L22-L38>)锁定 llama.cpp v1.1.1，本轮指定已准备的本地源码目录。ONNX Runtime 为 1.23.2。

下列命令在依赖已缓存、`gradle` 指向 8.9 的环境中运行。`$project` 为包含 Android 根构建文件的英文路径副本，`$runtime` 为已解压的 llama.cpp 源码目录。Lint 首轮需要获取缺失依赖，模拟器的断网状态独立于构建主机。

```powershell
gradle -p $project --offline --no-build-cache --max-workers=4 "-PleafVlmSourceDir=$runtime" :app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest
gradle -p $project --max-workers=4 "-PleafVlmSourceDir=$runtime" :app:lintDebug
```

### 测试结果

构建与 JVM 测试用时 2 分 48 秒，75 个 Gradle 任务实际执行。11 个测试类共 76 项，失败、错误、跳过均为 0。图像完整性 3 项、门禁规则 4 项、分类模型 5 项、预处理 3 项、图鉴 7 项、演示兼容及规则 8 项、田间辅助 14 项、历史筛选 7 项、存储 14 项、导航 7 项、空间统计 4 项。[模型对照测试](<../app/app/src/test/java/com/wkylnj/plantdoctor/inference/LeafModelTest.kt#L99-L135>)运行了 8 组参考输入。以上为用例数量，未采集行或分支覆盖率。

Android 验证使用原交付包与隔离重建的测试包。环境为 Android API 35、`x86_64`、4 GiB 内存、1080 × 2400、420 dpi 的独立模拟器。Wi-Fi 和移动数据均关闭。设备端共执行 3 项自动化测试。表中最后两行是另做的界面走查。

| 路径 | 输入及结果 | 计时 | 证据包内记录 |
|---|---|---|---|
| 分类器设备测试，2 项 | 无损参考图的前三个类别和分数符合容差，空文件按预期失败 | 两项合计 0.929 s | `android/observations.json`，由命令回显摘录 |
| 真实门禁设备测试，1 项中的正例 | 随包叶片放行并得到三个候选 | 内部总计 32.696 s，ONNX 48 ms | `android/instrumented.log`、`android/smoke.log` |
| 同一门禁测试中的负例 | 320 × 320 浅灰图返回非叶片 | 调用总计 26.825 s，未分类 | `android/smoke.log` |
| 界面走查，随包示例 | 番茄晚疫病，分数 92%，保存后提交“仅报告识别有误”，重启后原预测与反馈均保留 | 内部总计 37.103 s，ONNX 33 ms | `ui/result-complete.xml`、`ui/result-evidence.xml`、`ui/reopen-feedback.xml` |
| 界面走查，相册 JPEG | 将图鉴第 31 张样图放入相册，识别为番茄晚疫病，分数 61%，保存并重启回看成功 | 内部总计 52.227 s，ONNX 90 ms | `ui/gallery-final.xml`、`ui/gallery-evidence.xml`、`ui/gallery-history.xml` |

相册样图为 16,972 字节，原图与应用私有副本 SHA-256 均为 `ffb297b7e3a21f80bd9aff79359cc3e5464f244a0d27343c828fe6cc93dc66d4`。删除该条测试记录后，私有照片目录为空，系统相册原图摘要不变，示例记录与已反馈标记仍在。见 `ui/gallery-deleted.xml` 和 `android/observations.json`。

热模型取消后的进程 PSS 一次采样为 1,913,831 KiB，稍后空闲时为 1,755,455 KiB。PSS 含按比例分摊的共享内存，这两个时点无法代表峰值堆内存。真实门禁用例总时长 60.363 秒，需按[设备测试说明](<Android端侧VLM门禁.md#L22-L36>)显式启用。两张叶片图和一张纯色图仅用于验证处理流程，无法估计田间识别准确率或非叶片误放率。门禁仅询问图中是否存在植物叶片，支持范围外的叶片仍可能进入 38 类分类器。

### 证据包与剩余验证

[证据包](<../report/apk-audit-2026-12-13.zip>)共 52 个成员，SHA-256 为 `d5c5737232385e93bdaae29d81fc040ce9993ba3a76ac2f57bd3aafb85aa5feb`。其中校验清单覆盖其余 51 个成员。包含 27 份界面层级 XML、11 份 JVM 测试 XML、Lint 明细、构建与权重测试日志、工程摘要、逐项包体和图鉴对照。设备采样摘录已单独标记。压缩包未包含 APK、模型权重或原始照片。

复验时建议先确认首次安装口径并修复 Lint，再核对计时、取消、模型修复、保存失败和图鉴配图。目标 ARM 手机还需完成冷启动与连续识别、内存峰值、真实相机、中文语音、摇动、息屏及触控测试。低版本 Android 兼容性、异常中断恢复、真实非叶片样本误放率和 Release 构建仍待独立验证。本轮保留了应用源码、既有工作区改动和原交付 APK。
