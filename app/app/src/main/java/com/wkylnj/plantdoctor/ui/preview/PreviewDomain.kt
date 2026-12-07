package com.wkylnj.plantdoctor.ui.preview

import com.wkylnj.plantdoctor.inference.LeafModelSpec
import com.wkylnj.plantdoctor.inference.LeafPrediction

/**
 * 纯 Kotlin 演示域模型。
 *
 * 这一层不依赖 Android / Compose，便于用纯 JVM 单测覆盖导航与历史规则。
 * DemoRules 仅保留旧演示数据兼容；新识别结果携带真实推理元数据。
 */

enum class DemoScenario(val label: String, val description: String) {
    NORMAL("正常结果", "健康叶片，高把握"),
    LOW_CONFIDENCE("低把握结果", "疑似病害，保留候选并提示复核"),
    RECOGNITION_FAILED("识别失败", "没有结果，可重试"),
    SAVE_FAILED("保存失败", "有结果，但写入历史失败可重试"),
}

enum class ResultStatus(val label: String) {
    HEALTHY("健康"),
    SUSPECTED("疑似病害"),
    LOW_CONFIDENCE("低把握"),
}

data class Candidate(val name: String, val confidence: Double)

data class DemoResult(
    val id: String,
    val scenario: DemoScenario,
    val status: ResultStatus,
    val crop: String,
    val disease: String,
    val confidence: Double,
    val candidates: List<Candidate>,
    val symptomTitle: String,
    val symptoms: String,
    val advice: String,
    val inference: InferenceEvidence? = null,
) {
    val isModelResult: Boolean get() = inference != null
    val sourceLabel: String get() = if (isModelResult) "本机模型结果" else "旧演示记录"
    val scoreCaption: String get() = if (isModelResult) "模型分数" else "示例分数"
}

data class InferenceEvidence(
    val modelId: String,
    val modelName: String,
    val modelSha256: String,
    val classIndex: Int,
    val classFolder: String,
    val inferenceMs: Long,
    val elapsedMs: Long,
)

fun LeafPrediction.toResult(id: String): DemoResult {
    val top = candidates.first()
    return DemoResult(
        id = id, scenario = DemoScenario.NORMAL,
        status = when {
            top.score < LeafModelSpec.LOW_SCORE -> ResultStatus.LOW_CONFIDENCE
            top.label.healthy -> ResultStatus.HEALTHY
            else -> ResultStatus.SUSPECTED
        },
        crop = top.label.crop, disease = top.label.disease, confidence = top.score,
        candidates = candidates.map { Candidate(it.label.displayName, it.score) },
        symptomTitle = "分类结果的使用范围",
        symptoms = "模型只在支持的 38 个类别中进行分类，不标记病斑、不判断严重程度，也不检测是否为叶片。类别范围以外的图片仍可能得到高分，不能据此认定健康或确诊病害。",
        advice = "请结合实际叶片与拍摄环境核对；分数偏低或症状持续扩大时，补拍清晰照片并请农技人员确认。",
        inference = InferenceEvidence(LeafModelSpec.ID, LeafModelSpec.NAME, LeafModelSpec.SHA256,
            top.label.index, top.label.folder, inferenceMs, elapsedMs),
    )
}

data class RecordFeedback(
    val correctedCrop: String? = null,
    val correctedDisease: String? = null,
    val createdAt: Long,
) {
    init {
        require((correctedCrop == null) == (correctedDisease == null))
        require(correctedCrop == null || SupportCatalog.crops.any {
            it.name == correctedCrop && correctedDisease in it.classes
        }) { "反馈类别不在支持清单内" }
    }
}

data class DemoRecord(
    val id: String,
    val result: DemoResult,
    val photoKey: String,
    val photoUri: String? = null,
    val createdAt: Long,
    val feedback: RecordFeedback? = null,
)

object DemoRules {

    /** 递增编号，重试保存时沿用同一 id，避免重复记录。 */
    fun nextRecordId(seq: Int): String = "demo_" + seq.toString().padStart(4, '0')

    /** 识别失败场景没有结果；其余场景返回固定结果。 */
    fun resultFor(scenario: DemoScenario, id: String): DemoResult? = when (scenario) {
        DemoScenario.RECOGNITION_FAILED -> null
        DemoScenario.NORMAL, DemoScenario.SAVE_FAILED -> DemoResult(
            id = id,
            scenario = scenario,
            status = ResultStatus.HEALTHY,
            crop = "番茄",
            disease = "番茄健康",
            confidence = 0.93,
            candidates = listOf(
                Candidate("番茄 健康", 0.93),
                Candidate("番茄 细菌性斑点病", 0.04),
                Candidate("番茄 早疫病", 0.02),
            ),
            symptomTitle = "健康叶片参考特征",
            symptoms = "叶色均匀、无扩大的轮纹病斑，叶脉清晰，边缘无明显焦枯。此段为固定科普示例文本，不随照片变化。",
            advice = "保持通风与适度光照，定期观察叶背与嫩梢。",
        )
        DemoScenario.LOW_CONFIDENCE -> DemoResult(
            id = id,
            scenario = scenario,
            status = ResultStatus.LOW_CONFIDENCE,
            crop = "番茄",
            disease = "疑似番茄早疫病",
            confidence = 0.58,
            candidates = listOf(
                Candidate("番茄 早疫病", 0.58),
                Candidate("番茄 斑枯病", 0.21),
                Candidate("番茄 轮纹病", 0.12),
            ),
            symptomTitle = "早疫病典型症状（示例）",
            symptoms = "叶片出现同心轮纹状褐色病斑，边缘常有黄晕，严重时多个病斑融合。此段为固定科普示例文本，不随照片变化。",
            advice = "把握偏低：建议补拍清晰叶片正反面，或请农技人员现场确认后再采取措施。",
        )
    }

    /** 只有识别成功且保存未被模拟失败时才写内存历史。 */
    fun writesHistory(scenario: DemoScenario): Boolean =
        scenario == DemoScenario.NORMAL || scenario == DemoScenario.LOW_CONFIDENCE

    /** 按 id 去重；新记录放最前。 */
    fun upsert(records: List<DemoRecord>, record: DemoRecord): List<DemoRecord> =
        if (records.any { it.id == record.id }) records else listOf(record) + records

    fun recent(records: List<DemoRecord>, limit: Int): List<DemoRecord> =
        if (limit <= 0) emptyList() else records.take(limit)

    fun find(records: List<DemoRecord>, id: String): DemoRecord? = records.firstOrNull { it.id == id }

    fun delete(records: List<DemoRecord>, id: String): List<DemoRecord> =
        records.filterNot { it.id == id }
}

/** 四个 Tab 根 + 二级页；二级页叠加时隐藏底栏。 */
sealed interface PreviewRoute {
    data object Home : PreviewRoute
    data object Preview : PreviewRoute
    data object Result : PreviewRoute
    data object History : PreviewRoute
    data object Support : PreviewRoute
    data object About : PreviewRoute
    data object Settings : PreviewRoute
    data class Help(val topic: PreviewHelpTopic) : PreviewRoute
    data class Detail(val recordId: String, val from: DetailOrigin) : PreviewRoute
    data class CropDetail(val cropName: String) : PreviewRoute
}

enum class PreviewHelpTopic { SHOOTING, PHOTO_INPUT, RESULTS, PERMISSIONS, STORAGE }
enum class DetailOrigin { HOME, RESULT, HISTORY }

/** 底部四 Tab 的展示信息。设计系统默认无底栏，本版经确认以常驻底栏覆盖。 */
enum class PreviewTab(val label: String) {
    RECOGNIZE("识别"),
    ATLAS("图鉴"),
    RECORDS("记录"),
    MINE("我的"),
}

fun PreviewTab.rootRoute(): PreviewRoute = when (this) {
    PreviewTab.RECOGNIZE -> PreviewRoute.Home
    PreviewTab.ATLAS -> PreviewRoute.Support
    PreviewTab.RECORDS -> PreviewRoute.History
    PreviewTab.MINE -> PreviewRoute.Settings
}

fun PreviewRoute.asTab(): PreviewTab? = when (this) {
    PreviewRoute.Home -> PreviewTab.RECOGNIZE
    PreviewRoute.Support -> PreviewTab.ATLAS
    PreviewRoute.History -> PreviewTab.RECORDS
    PreviewRoute.Settings -> PreviewTab.MINE
    else -> null
}

data class NavStack(val entries: List<PreviewRoute> = listOf(PreviewRoute.Home)) {

    val current: PreviewRoute get() = entries.last()

    /** 栈底始终是四个 Tab 根之一，二级页只叠加其上。 */
    val root: PreviewRoute get() = entries.first()
    val isRoot: Boolean get() = entries.size == 1
    val tab: PreviewTab get() = root.asTab() ?: PreviewTab.RECOGNIZE

    fun push(route: PreviewRoute): NavStack =
        if (current == route) this else copy(entries = entries + route)

    fun pop(): NavStack =
        if (entries.size <= 1) this else copy(entries = entries.dropLast(1))

    fun replaceTop(route: PreviewRoute): NavStack =
        if (current == route) this else copy(entries = entries.dropLast(1) + route)

    fun popTo(route: PreviewRoute): NavStack {
        val index = entries.lastIndexOf(route)
        return if (index < 0) NavStack() else copy(entries = entries.take(index + 1))
    }

    /** 切换 Tab 重建单根，不保留旧二级页，避免重复堆叠根页面。 */
    fun switchTab(tab: PreviewTab): NavStack = NavStack(listOf(tab.rootRoute()))

    /** 来源页可能已被删除时回识别根，避免失效导航。 */
    fun popToOrHome(route: PreviewRoute): NavStack {
        val index = entries.lastIndexOf(route)
        return if (index < 0) NavStack() else copy(entries = entries.take(index + 1))
    }

    /** 系统返回：二级页逐层退；非识别 Tab 先回识别；识别根返回 null 表示退出应用。 */
    fun backOrExit(): NavStack? = when {
        !isRoot -> pop()
        tab != PreviewTab.RECOGNIZE -> NavStack(listOf(PreviewRoute.Home))
        else -> null
    }
}

data class SupportedCrop(val name: String, val classes: List<String>)

/** 对应 server/models/classes.json 的 38 个类别（中文静态清单，顺序与本机模型一致）。 */
object SupportCatalog {
    val crops: List<SupportedCrop> = listOf(
        SupportedCrop("苹果", listOf("苹果黑星病", "苹果黑腐病", "雪松苹果锈病", "健康")),
        SupportedCrop("蓝莓", listOf("健康")),
        SupportedCrop("樱桃", listOf("白粉病", "健康")),
        SupportedCrop("玉米", listOf("灰斑病", "普通锈病", "大斑病", "健康")),
        SupportedCrop("葡萄", listOf("黑腐病", "埃斯卡病", "叶斑病", "健康")),
        SupportedCrop("柑橘", listOf("黄龙病")),
        SupportedCrop("桃", listOf("细菌性斑点病", "健康")),
        SupportedCrop("甜椒", listOf("细菌性斑点病", "健康")),
        SupportedCrop("马铃薯", listOf("早疫病", "晚疫病", "健康")),
        SupportedCrop("树莓", listOf("健康")),
        SupportedCrop("大豆", listOf("健康")),
        SupportedCrop("南瓜", listOf("白粉病")),
        SupportedCrop("草莓", listOf("叶焦病", "健康")),
        SupportedCrop(
            "番茄",
            listOf(
                "细菌性斑点病", "早疫病", "晚疫病", "叶霉病", "斑枯病",
                "红蜘蛛", "轮纹病", "黄化曲叶病毒病", "花叶病毒病", "健康",
            ),
        ),
    )

    val totalClasses: Int get() = crops.sumOf { it.classes.size }
}

data class AtlasMatch(val crop: SupportedCrop, val matchedClasses: List<String>)

/** 纯本地静态清单检索：同时按作物名和类别名匹配，不生成清单之外的说明。 */
object AtlasCatalog {
    fun find(name: String): SupportedCrop? = SupportCatalog.crops.firstOrNull { it.name == name }

    fun search(query: String): List<AtlasMatch> {
        val term = query.trim()
        if (term.isEmpty()) return SupportCatalog.crops.map { AtlasMatch(it, it.classes) }
        return SupportCatalog.crops.mapNotNull { crop ->
            val byCrop = crop.name.contains(term, ignoreCase = true)
            val byClass = crop.classes.filter { it.contains(term, ignoreCase = true) }
            when {
                byCrop -> AtlasMatch(crop, crop.classes)
                byClass.isNotEmpty() -> AtlasMatch(crop, byClass)
                else -> null
            }
        }
    }
}
