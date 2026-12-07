package com.wkylnj.plantdoctor.inference

import kotlinx.coroutines.ensureActive
import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

class LeafPreprocessorTest {
    private fun bytes(name: String): ByteArray = requireNotNull(javaClass.getResourceAsStream("/inference/$name")).use { it.readBytes() }
    private fun floats(name: String): FloatArray {
        val buffer = ByteBuffer.wrap(bytes(name)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    @Test fun productionPreprocessorMatchesActualTrainingTransform() {
        val cases = bytes("cases.txt").toString(Charsets.UTF_8).lineSequence().filter { it.isNotBlank() }.toList()
        assertTrue("Expect real and synthetic geometry cases", cases.size >= 8)
        for (case in cases) {
            val source = ByteBuffer.wrap(bytes("$case.rgb")).order(ByteOrder.LITTLE_ENDIAN)
            val width = source.int
            val height = source.int
            val pixels = IntArray(width * height) {
                val r = source.get().toInt() and 255
                val g = source.get().toInt() and 255
                val b = source.get().toInt() and 255
                (255 shl 24) or (r shl 16) or (g shl 8) or b
            }
            val expected = floats("$case.tensor.f32")
            val actual = LeafPreprocessor.tensor(pixels, width, height)
            assertEquals(3 * 224 * 224, actual.size)
            var maxError = 0f
            for (i in actual.indices) {
                assertTrue("$case: finite tensor", actual[i].isFinite())
                maxError = maxOf(maxError, abs(actual[i] - expected[i]))
            }
            println("PREPROCESS_PARITY case=$case max_abs_error=$maxError")
            assertTrue("$case: maximum tensor error $maxError", maxError <= 0.000002f)
        }
    }

    @Test fun coroutineCancellationStopsTheFilterLoopWithoutThreadInterruption() {
        val job = kotlinx.coroutines.Job()
        var checkpoints = 0
        assertThrows(kotlinx.coroutines.CancellationException::class.java) {
            LeafPreprocessor.tensor(IntArray(256 * 256), 256, 256) {
                checkpoints++
                if (checkpoints == 5) job.cancel()
                job.ensureActive()
            }
        }
        assertEquals(5, checkpoints)
        assertFalse(Thread.currentThread().isInterrupted)
    }

    @Test fun malformedDimensionsAndExtremeAspectRatioAreRejectedBeforeAllocation() {
        assertThrows(IllegalArgumentException::class.java) { LeafPreprocessor.tensor(IntArray(0), 0, 0) }
        assertThrows(IllegalArgumentException::class.java) { LeafPreprocessor.tensor(IntArray(3), 2, 2) }
        assertThrows(IllegalArgumentException::class.java) { LeafPreprocessor.tensor(IntArray(100), 1, 100) }
    }
}
