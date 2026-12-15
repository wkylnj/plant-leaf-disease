package com.wkylnj.plantdoctor.inference

import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in smoke test using the same model pair and two-stage pipeline as the app. */
class LeafGateOfflineTest {
    @Test fun realQwenGatePassesSampleLeafAndBlocksBlankImage() = runBlocking<Unit> {
        assumeTrue(InstrumentationRegistry.getArguments().getString("leafGateWeights") == "true")
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val gate = AndroidLeafGate(target)
        val classifier = AndroidLeafClassifier(target)
        val blank = File.createTempFile("leaf-gate-blank-", ".png", target.cacheDir)
        try {
            assertTrue("Import the pinned GGUF pair before running this test", gate.isInstalled())
            classifier.initialize()
            val leaf = classifier.predictGated(null, gate::checkLeaf)
            assertTrue("Demo leaf did not pass the installed Qwen gate: $leaf", leaf is LeafGatedResult.Accepted)
            val result = (leaf as LeafGatedResult.Accepted).prediction
            assertEquals(3, result.candidates.size)
            Log.i("LeafGateSmoke", "demo leaf: accepted, total=${result.elapsedMs} ms, ORT=${result.inferenceMs} ms")

            val bitmap = Bitmap.createBitmap(320, 320, Bitmap.Config.ARGB_8888)
            try {
                bitmap.eraseColor(Color.LTGRAY)
                blank.outputStream().use { assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            } finally { bitmap.recycle() }
            val start = System.nanoTime()
            val nonLeaf = classifier.predictGated(Uri.fromFile(blank), gate::checkLeaf)
            assertSame("Blank photo must not reach disease classification", LeafGatedResult.NotLeaf, nonLeaf)
            Log.i("LeafGateSmoke", "blank: rejected, total=${(System.nanoTime() - start) / 1_000_000} ms")
        } finally {
            blank.delete()
            gate.close()
            classifier.close()
        }
    }
}
