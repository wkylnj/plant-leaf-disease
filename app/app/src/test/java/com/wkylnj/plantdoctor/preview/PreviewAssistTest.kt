package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.AssistPreferences
import com.wkylnj.plantdoctor.ui.preview.Candidate
import com.wkylnj.plantdoctor.ui.preview.DemoOutcome
import com.wkylnj.plantdoctor.ui.preview.DemoResult
import com.wkylnj.plantdoctor.ui.preview.DemoScenario
import com.wkylnj.plantdoctor.ui.preview.NavStack
import com.wkylnj.plantdoctor.ui.preview.PreviewRoute
import com.wkylnj.plantdoctor.ui.preview.ResultSpeechOnce
import com.wkylnj.plantdoctor.ui.preview.ResultSpeechScript
import com.wkylnj.plantdoctor.ui.preview.ResultStatus
import com.wkylnj.plantdoctor.ui.preview.ShakeDetector
import com.wkylnj.plantdoctor.ui.preview.isShakeCaptureArmed
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** 纯 JVM 单测：不声称覆盖实体传感器、Android 生命周期或 TTS 引擎。 */
class PreviewAssistTest {

    private fun pulse(detector: ShakeDetector, at: Long): Boolean {
        detector.onSample(0f, 0f, ShakeDetector.GRAVITY, at)
        return detector.onSample(20f, 0f, 0f, at + 1)
    }

    private fun shakeAt(detector: ShakeDetector, start: Long, step: Long, times: Int): Int =
        (0 until times).count { pulse(detector, start + step * it) }

    @Test
    fun restingDeviceNeverTriggers() {
        val detector = ShakeDetector()
        repeat(50) { index -> assertFalse(detector.onSample(0f, 0f, ShakeDetector.GRAVITY, index * 20L)) }
    }

    @Test
    fun sustainedAccelerationDoesNotCountAsMultipleSwings() {
        val detector = ShakeDetector()
        repeat(100) { index -> assertFalse(detector.onSample(20f, 0f, 0f, index * 20L)) }
    }

    @Test
    fun hoveringNearThresholdDoesNotRearm() {
        val detector = ShakeDetector()
        repeat(10) { index ->
            val now = index * 40L
            assertFalse(detector.onSample(ShakeDetector.GRAVITY + 3f, 0f, 0f, now))
            assertFalse(detector.onSample(ShakeDetector.GRAVITY + 2.3f, 0f, 0f, now + 20L))
        }
    }

    @Test
    fun distinctSwingsTriggerOnceThenCooldownBlocks() {
        val detector = ShakeDetector()
        assertEquals(1, shakeAt(detector, start = 0L, step = 100L, times = 6))
    }

    @Test
    fun allSwingsMustFitOneWindowEvenIfEachGapIsShort() {
        val detector = ShakeDetector()
        assertFalse(pulse(detector, 0L))
        assertFalse(pulse(detector, 500L))
        assertFalse(pulse(detector, 1_000L))
        assertFalse(pulse(detector, 1_250L))
        assertTrue(pulse(detector, 1_500L))
    }

    @Test
    fun triggerThenCooldownThenTriggerAgain() {
        val detector = ShakeDetector()
        assertEquals(1, shakeAt(detector, start = 0L, step = 100L, times = 3))
        assertEquals(0, shakeAt(detector, start = 400L, step = 100L, times = 3))
        assertEquals(1, shakeAt(detector, start = 2_000L, step = 100L, times = 3))
    }

    @Test
    fun resetClearsAccumulatedSwings() {
        val detector = ShakeDetector()
        assertFalse(pulse(detector, 0L))
        assertFalse(pulse(detector, 100L))
        detector.reset()
        assertFalse(pulse(detector, 200L))
        assertFalse(pulse(detector, 300L))
        assertTrue(pulse(detector, 400L))
    }

    @Test
    fun resetPreservesCooldownAfterReturningFromCamera() {
        val detector = ShakeDetector()
        assertEquals(1, shakeAt(detector, start = 0L, step = 100L, times = 3))
        detector.reset()
        assertEquals(0, shakeAt(detector, start = 400L, step = 100L, times = 3))
        assertEquals(1, shakeAt(detector, start = 2_000L, step = 100L, times = 3))
    }

    @Test
    fun shakeRequiresHomeAndNoBlockedInput() {
        val preferences = AssistPreferences()
        val home = NavStack()
        val idle = DemoOutcome.Idle
        assertTrue(isShakeCaptureArmed(preferences, home, idle, launchBlocked = false))
        assertFalse(isShakeCaptureArmed(preferences, home, idle, launchBlocked = true))
        assertFalse(isShakeCaptureArmed(preferences, home.push(PreviewRoute.Preview), idle, launchBlocked = false))
        assertFalse(isShakeCaptureArmed(preferences, home, DemoOutcome.Processing, launchBlocked = false))
        assertFalse(isShakeCaptureArmed(preferences.copy(shakeToCapture = false), home, idle, launchBlocked = false))
    }

    @Test
    fun sameResultNeverAutomaticallySpeaksTwice() {
        val once = ResultSpeechOnce()
        assertTrue(once.take("result-1"))
        assertFalse(once.take("result-1"))
        assertFalse(once.take("result-1"))
        assertTrue(once.take("result-2"))
    }

    @Test
    fun defaultsMatchTrialConclusion() {
        val defaults = AssistPreferences()
        assertTrue("摇一摇默认开启", defaults.shakeToCapture)
        assertFalse("播报默认关闭", defaults.speakResult)
        assertFalse("放大触控默认关闭", defaults.largeTouch)
    }

    private fun result(status: ResultStatus, crop: String, disease: String, confidence: Double): DemoResult =
        DemoResult(
            id = "local_test", scenario = DemoScenario.NORMAL, status = status,
            crop = crop, disease = disease, confidence = confidence,
            candidates = listOf(Candidate(disease, confidence)),
            symptomTitle = "", symptoms = "", advice = "",
        )

    @Test
    fun speechScriptReadsHealthyResult() {
        val script = ResultSpeechScript.build(result(ResultStatus.HEALTHY, "番茄", "健康", 0.912))
        assertEquals("识别结果，番茄，健康，把握 91%。结果仅供参考。", script)
    }

    @Test
    fun speechScriptMarksSuspectedDisease() {
        val script = ResultSpeechScript.build(result(ResultStatus.SUSPECTED, "苹果", "黑星病", 0.876))
        assertTrue(script.contains("疑似黑星病"))
        assertTrue(script.endsWith("结果仅供参考。"))
    }

    @Test
    fun speechScriptFlagsLowConfidence() {
        val script = ResultSpeechScript.build(result(ResultStatus.LOW_CONFIDENCE, "马铃薯", "晚疫病", 0.42))
        assertTrue(script.contains("把握较低，建议核对"))
        assertTrue(script.contains("把握 42%"))
    }
}
