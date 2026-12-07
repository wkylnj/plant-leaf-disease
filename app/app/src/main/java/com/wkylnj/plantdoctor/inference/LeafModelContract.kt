package com.wkylnj.plantdoctor.inference

import java.io.InputStream
import java.util.Properties
import kotlin.math.exp

/**
 * Immutable deployment contract. The source checkpoint, the PlantDoc fine-tune and the calibration
 * manifest stay in ml/artifacts (see scripts/prepare_android_fused_model.py).
 *
 * The packaged graph is ONE model that fuses two ResNet18 networks with the same 38-class head:
 * the PlantVillage model (accurate on clean photos) and its PlantDoc field-photo fine-tune. Its
 * output is the log of the fused probability, so [LeafModelContract.topThree] needs no change.
 * [LOW_SCORE] was lowered from 0.60 together with the fusion: clean photos keep their high scores
 * while correct field photos often score between 0.40 and 0.60 (5-fold CV, see the deployment report).
 */
object LeafModelSpec {
    const val ID = "resnet18-pv-plantdoc-fused-int8-v1"
    const val NAME = "ResNet18 融合 INT8"
    const val ASSET = "models/resnet18_fused.int8.onnx"
    const val LABELS_ASSET = "models/classes.properties"
    const val SHA256 = "037b64a64adb5e4fc06b088a3bd9eb790d21b01d48401b649def4ddc172c8489"
    const val LABELS_SHA256 = "5855bfb692825c5d6e2227e4275ccf852a8dd1c61eadc4c1823ac965855f80a7"
    const val CLASS_COUNT = 38
    const val PREPROCESS = "torchvision-pil-bicubic-256-centercrop224-imagenet-v1"
    const val LOW_SCORE = 0.40
}

sealed interface LeafModelState {
    data object Loading : LeafModelState
    data class Ready(val modelName: String = LeafModelSpec.NAME) : LeafModelState
    data class Failed(val message: String) : LeafModelState
}

data class LeafClass(val index: Int, val folder: String, val crop: String, val disease: String) {
    val displayName: String get() = if (disease.startsWith(crop)) disease else "$crop $disease"
    val healthy: Boolean get() = folder.endsWith("_healthy")
}

data class LeafCandidate(val label: LeafClass, val score: Double)
data class LeafPrediction(val candidates: List<LeafCandidate>, val inferenceMs: Long, val elapsedMs: Long)

/** No Android or native dependency: label validation and stable softmax are JVM-testable. */
object LeafModelContract {
    fun labels(input: InputStream): List<LeafClass> {
        val props = Properties().apply { input.reader(Charsets.UTF_8).use { load(it) } }
        require(props.getProperty("model.id") == LeafModelSpec.ID) { "模型版本与类别文件不匹配" }
        require(props.getProperty("model.sha256") == LeafModelSpec.SHA256) { "模型校验信息不匹配" }
        require(props.getProperty("preprocess") == LeafModelSpec.PREPROCESS) { "预处理版本不匹配" }
        require(props.getProperty("classes.count")?.toIntOrNull() == LeafModelSpec.CLASS_COUNT) { "模型类别数不正确" }
        fun field(i: Int, key: String) = requireNotNull(props.getProperty("class.$i.$key")) { "类别字段缺失" }
            .also { require(it.isNotBlank() && it.length <= 256) { "类别字段无效" } }
        return List(LeafModelSpec.CLASS_COUNT) { i ->
            val folder = field(i, "folder")
            require(folder.startsWith("%02d_".format(java.util.Locale.ROOT, i))) { "类别顺序不匹配" }
            LeafClass(i, folder, field(i, "crop"), field(i, "disease"))
        }.also { require(it.map(LeafClass::folder).distinct().size == it.size) { "模型类别重复" } }
    }

    fun topThree(logits: FloatArray, labels: List<LeafClass>): List<LeafCandidate> {
        require(logits.size == LeafModelSpec.CLASS_COUNT && labels.size == logits.size) { "模型输出维度不正确" }
        require(labels.indices.all { labels[it].index == it }) { "类别索引不连续" }
        require(logits.all { it.isFinite() }) { "模型输出包含无效数值" }
        val max = logits.max().toDouble()
        val probabilities = DoubleArray(logits.size) { exp(logits[it].toDouble() - max) }
        val sum = probabilities.sum()
        require(sum.isFinite() && sum > 0) { "模型分数计算失败" }
        return logits.indices.sortedWith(compareByDescending<Int> { probabilities[it] }.thenBy { it })
            .take(3).map { LeafCandidate(labels[it], probabilities[it] / sum) }
    }
}
