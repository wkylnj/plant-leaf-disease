package com.wkylnj.plantdoctor.ui.preview

import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * 田间可用性相关的纯逻辑：偏好、摇一摇判定、播报文案。
 *
 * 这一层不依赖 Android / Compose，便于用纯 JVM 单测覆盖边界条件；
 * 传感器与语音引擎的接入放在 PreviewAssistRuntime.kt。
 */

/** 三个辅助功能开关。默认值来自 2026-12-09 试填结论（见 SRS §4.6、D27—D29）。 */
data class AssistPreferences(
    val shakeToCapture: Boolean = DEFAULT_SHAKE,
    val speakResult: Boolean = DEFAULT_SPEAK,
    val largeTouch: Boolean = DEFAULT_LARGE_TOUCH,
) {
    companion object {
        /** 摇一摇默认开启：试填「很想用」，是免点击的主要路径。 */
        const val DEFAULT_SHAKE = true

        /** 播报默认关闭：试填「不希望，旁边有人或者太吵」。 */
        const val DEFAULT_SPEAK = false

        /** 放大触控默认关闭：会牺牲一屏信息量，由用户按需开启。 */
        const val DEFAULT_LARGE_TOUCH = false

        const val KEY_SHAKE = "assist-shake-capture"
        const val KEY_SPEAK = "assist-speak-result"
        const val KEY_LARGE_TOUCH = "assist-large-touch"
    }
}

/** 运行时能力探测结果。无可用能力时开关置灰并说明原因，不崩溃、不阻断识别。 */
data class AssistAvailability(
    val hasAccelerometer: Boolean = false,
    val hasChineseSpeech: Boolean? = null, // null：尚未完成本机语音探测。
)

/** 外观模式：默认跟随系统，也可在「我的 → 外观」里固定为浅色或深色。 */
enum class AppearanceMode {
    SYSTEM, LIGHT, DARK;

    /** 按系统当前深浅色状态解析出最终外观。 */
    fun resolve(systemDark: Boolean): Boolean = when (this) {
        SYSTEM -> systemDark
        LIGHT -> false
        DARK -> true
    }

    companion object {
        const val KEY = "appearance-mode"
        const val DEFAULT = "SYSTEM"

        /** 读取失败或被写入未知值时回落到跟随系统，不抛异常。 */
        fun fromStorage(raw: String?): AppearanceMode =
            entries.firstOrNull { it.name == raw } ?: SYSTEM
    }
}

internal fun isShakeCaptureArmed(
    preferences: AssistPreferences,
    nav: NavStack,
    outcome: DemoOutcome,
    launchBlocked: Boolean,
): Boolean = preferences.shakeToCapture && nav.isRoot && nav.current == PreviewRoute.Home &&
    outcome !is DemoOutcome.Processing && !launchBlocked

/** 在同一个识别会话里，保存状态变化、暂停恢复或手动停止均不会重新自动朗读。 */
internal class ResultSpeechOnce {
    private var lastResultId: String? = null

    fun take(resultId: String): Boolean {
        if (lastResultId == resultId) return false
        lastResultId = resultId
        return true
    }
}

/**
 * 三轴合加速度与重力的差值越过阈值时计一次；回落到复位区间后才能计下一次。
 * 多次独立摆动须在同一个时间窗内完成，一次持续冲击不会重复计数。
 */
class ShakeDetector(
    private val threshold: Float = DEFAULT_THRESHOLD,
    private val requiredSwings: Int = DEFAULT_REQUIRED_SWINGS,
    private val windowMs: Long = DEFAULT_WINDOW_MS,
    private val cooldownMs: Long = DEFAULT_COOLDOWN_MS,
) {
    private var aboveThreshold = false
    private var swings = 0
    private var firstSwingAt: Long? = null
    private var lastTriggerAt: Long? = null

    /** 返回 true 表示这一次采样构成了完整的摇一摇，调用方应触发一次动作。 */
    fun onSample(x: Float, y: Float, z: Float, nowMs: Long): Boolean {
        val deviation = abs(sqrt(x * x + y * y + z * z) - GRAVITY)
        if (!deviation.isFinite()) return false
        if (deviation <= threshold * RELEASE_RATIO) {
            aboveThreshold = false
            return false
        }
        if (deviation < threshold || aboveThreshold) return false
        aboveThreshold = true
        if (lastTriggerAt?.let { nowMs - it < cooldownMs } == true) return false
        if (firstSwingAt?.let { nowMs - it <= windowMs } != true) {
            swings = 0
            firstSwingAt = nowMs
        }
        swings += 1
        if (swings < requiredSwings) return false
        swings = 0
        firstSwingAt = null
        lastTriggerAt = nowMs
        return true
    }

    /** 暂停监听时丢弃未完成的手势，但保留冷却，避免从相机返回时立即重开。 */
    fun reset() {
        aboveThreshold = false
        swings = 0
        firstSwingAt = null
    }

    companion object {
        /** 地球重力加速度，避免为纯逻辑引入 Android 依赖。 */
        const val GRAVITY = 9.81f
        const val DEFAULT_THRESHOLD = 2.7f
        const val DEFAULT_REQUIRED_SWINGS = 3
        const val DEFAULT_WINDOW_MS = 900L
        const val DEFAULT_COOLDOWN_MS = 1500L
        private const val RELEASE_RATIO = 0.6f
    }
}

/** 结果播报文案。只读识别结果本身，不补任何症状、严重度或用药建议。 */
object ResultSpeechScript {

    fun build(result: DemoResult): String {
        val head = "识别结果，${result.crop}"
        val middle = when (result.status) {
            ResultStatus.HEALTHY -> "，${result.disease}"
            ResultStatus.SUSPECTED -> "，疑似${result.disease}"
            ResultStatus.LOW_CONFIDENCE -> "，疑似${result.disease}，把握较低，建议核对"
        }
        val score = "，把握 ${(result.confidence * 100).roundToInt()}%"
        return head + middle + score + "。结果仅供参考。"
    }
}
