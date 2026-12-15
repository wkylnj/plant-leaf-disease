# Android 离线叶片门禁（Qwen3-VL-2B）

## 安装并使用

1. 安装新版调试 APK。支持 Android 8.0 及以上的 `arm64-v8a`，也构建 `x86_64` 供模拟器验证。
2. 将下表两份 GGUF 保存到同一个本机目录（例如「下载」下的 `LeafGate`）。总计 1,552,463,168 字节，约 1.55 GB。若两个源文件也放在手机上，导入时需同时容纳源文件和应用私有副本，建议预留至少 3.3 GB，另留 APK 安装空间。
3. 拍照、选图或使用随包示例进入「确认照片」，点「导入离线模型」，**长按选择其一，再点选另一个，确认同时导入**。如果「下载」快捷入口不显示手动拷入的文件，从选择器侧栏进入「内部存储（或设备名）→ Download → LeafGate」。App 会复制并校验大小和 SHA-256，完成后可以删除下载目录里的原文件。首次加载仍可能比后续识别慢。
4. 导入后可断网使用。判为有叶片才运行原 ResNet18 INT8 分类并保存；判为非叶片时提示换图、不生成病害结果、不写历史。模型缺失、无法读取或答复不明确时也不跳过门禁，但分别说明问题，不标成非叶片。

## 资源与版本

| 用途 | 官方固定版下载 | 字节 | SHA-256 |
| --- | --- | ---: | --- |
| Qwen3-VL-2B-Instruct 语言权重（Q4_K_M） | [Qwen3VL-2B-Instruct-Q4_K_M.gguf](https://www.modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/1d49f1a70c0c1ea52f82fd46ea44b388183aa16c/Qwen3VL-2B-Instruct-Q4_K_M.gguf) | 1,107,409,952 | `089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae` |
| 配套视觉投影（Q8_0） | [mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf](https://www.modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/1d49f1a70c0c1ea52f82fd46ea44b388183aa16c/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf) | 445,053,216 | `f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82` |

- [Qwen 官方 GGUF 模型仓库](https://www.modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct-GGUF)，固定 revision `1d49f1a70c0c1ea52f82fd46ea44b388183aa16c`。两份权重不放进 Git 或 APK。
- [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/tree/v1.1.1) + `mtmd`，CPU-only、无网络请求。CMake 锁定源码归档 SHA-256 `fc070bab744397dba8bff7caf1b14346ff6305418da6a456ac5b74e293e4ed7b`。
- 应用只解码一次图片，做 EXIF 校正后，将最长边不超过 448 的 RGB 副本交给 VLM。固定问句 `Is there a plant leaf in this image? Answer with only yes or no.`，贪心解码、不超过 8 个新 token，只接收完整的 `yes` 或 `no`（允许前后空白、大小写和末尾句点）。VLM 的判定不是病害诊断，也不能保证拦住所有非叶片。
- 病害分类器沿用 14 作物/38 类和原历史格式。新的「端到端耗时」包含门禁（首次识别包含 Qwen 载入）；单独的「推理耗时」仍是 ONNX 分类调用。Kaggle 的 FP16 指标不是本量化版或手机性能的验证结果。

## 本地重建与验收

需要 JDK 17、Gradle 8.9、Android SDK 35、NDK `27.2.12479018`、SDK CMake `3.22.1`。默认从固定地址取源码；已下载并校验归档时可指定 `-PleafVlmSourceDir=<解压后的 llama.cpp 源目录>`。默认编两种 ABI；只编目标设备时可用 `-PleafVlmAbi=arm64-v8a` 或 `-PleafVlmAbi=x86_64`。

```powershell
gradle -p app :app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest
```

本机 Windows 的 JDK 17 worker 对中文项目路径中的响应文件存在编码问题；验证时使用英文临时路径副本。在可用的 Android 设备上先通过 App 导入两份真实权重，再安装应用测试包、执行：

```powershell
adb shell am instrument -w -e leafGateWeights true -e class com.wkylnj.plantdoctor.inference.LeafGateOfflineTest com.wkylnj.plantdoctor.test/androidx.test.runner.AndroidJUnitRunner
```

该设备端测试使用真实权重运行一张示例叶片和一张纯色非叶片图。未传 `leafGateWeights=true` 时跳过，不把仅编译或桌面单测当作 Android 实际推理。

### 2026-12-09 验证记录

- Gradle 原生单测 11 类、76 项全部通过；构建产物含 `arm64-v8a` 和 `x86_64` 原生库，文件约 106 MiB。
- Android 35、4 GiB 内存、`x86_64` CPU 模拟器关闭 Wi-Fi 与移动数据。从未导入状态打开系统文件选择器，真实导入、校验两份权重后才允许识别。旧工程清单保留 `INTERNET` 声明，识别实际链路不依赖它。
- `LeafGateOfflineTest` 通过：一个示例叶片放行并返回原分类器前三候选，端到端 65.625 s（首次权重载入，ONNX 部分 169 ms）；纯色图被门禁拒绝，未进入分类器，单次 36.507 s。两张图只用于冒烟，不用于估计误判率。
- 从 App 界面选择随包叶片，实际结果为「番茄 · 晚疫病」，写入本地历史；之后从相册选择纯色图，界面提示「未识别到叶片」，`no_backup/leaf-history/records.properties` 前后 SHA-256 同为 `cdcc236bfdf81aa1315bc155e0a04f4c46483e2e41fc7b73814c5b219a3949ee`。
- 验收用 [调试 APK](<../app/app/build/outputs/apk/debug/plantdoctor-vlm-debug.apk>) 110,850,617 字节，SHA-256 `5E3A05C3149E01DB69F833EA299698E2C5902F4DD6F4E42A6EB3F3DEE95F6A77`。
- 模拟器耗时不是手机性能；目标机首次加载、稳定延迟、内存占用和非叶片误判率仍待验证，不能承诺 3–5 秒。
