package com.wkylnj.plantdoctor.inference

import android.net.Uri
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.util.Properties

/** Run on a device/emulator after building. These tests are not substituted by desktop CPU parity. */
class LeafOfflineInferenceTest {
    @Test fun bundledModelRunsOnAndroidAndMatchesTheLosslessReference() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val target = instrumentation.targetContext
        val fixture = File.createTempFile("leaf-parity-", ".png", target.cacheDir)
        val classifier = AndroidLeafClassifier(target)
        try {
            instrumentation.context.assets.open("inference/leaf.png").use { input ->
                fixture.outputStream().use { input.copyTo(it) }
            }
            val expected = Properties().apply {
                instrumentation.context.assets.open("inference/expected.properties").use { load(it) }
            }
            classifier.initialize()
            val prediction = classifier.predict(Uri.fromFile(fixture))
            assertEquals(3, prediction.candidates.size)
            prediction.candidates.forEachIndexed { index, candidate ->
                assertEquals(expected.getProperty("index.$index").toInt(), candidate.label.index)
                // Android ARM kernels may differ slightly from the host CPU's FP32 kernels.
                assertEquals(expected.getProperty("score.$index").toDouble(), candidate.score, 0.001)
            }
            assertTrue(prediction.inferenceMs >= 0)
            assertTrue(prediction.elapsedMs >= prediction.inferenceMs)
        } finally {
            classifier.close()
            fixture.delete()
        }
    }

    @Test fun unreadableInputFailsInsteadOfReturningADemoPrediction() = runBlocking {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val fixture = File.createTempFile("leaf-invalid-", ".jpg", target.cacheDir)
        val classifier = AndroidLeafClassifier(target)
        try {
            classifier.initialize()
            try {
                classifier.predict(Uri.fromFile(fixture))
                fail("An empty image must not produce any result")
            } catch (_: IllegalArgumentException) {
                // Expected: no fixed prediction or history row can be made from an unreadable input.
            }
        } finally {
            classifier.close()
            fixture.delete()
        }
    }
}
