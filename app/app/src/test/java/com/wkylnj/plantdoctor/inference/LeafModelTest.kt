package com.wkylnj.plantdoctor.inference

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.wkylnj.plantdoctor.ui.preview.*
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest
import java.util.Properties
import kotlin.math.abs
import kotlin.math.exp

/** Actual packaged INT8 graph on the same ORT version as Android, not a mocked predictor. */
class LeafModelTest {
    @get:Rule val temporary = TemporaryFolder()
    private fun bytes(name: String): ByteArray = requireNotNull(javaClass.getResourceAsStream("/$name")).use { it.readBytes() }
    private fun labels() = bytes(LeafModelSpec.LABELS_ASSET).inputStream().use(LeafModelContract::labels)
    private fun floats(name: String): FloatArray {
        val buffer = ByteBuffer.wrap(bytes("inference/$name")).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(buffer.remaining()).also { buffer.get(it) }
    }

    @Test fun labelOrderBindsTheActualModelToAllChineseCatalogEntries() {
        val labels = labels()
        val labelHash = MessageDigest.getInstance("SHA-256").digest(bytes(LeafModelSpec.LABELS_ASSET))
            .joinToString("") { "%02x".format(it.toInt() and 255) }
        assertEquals(LeafModelSpec.LABELS_SHA256, labelHash)
        val catalog = SupportCatalog.crops.flatMap { crop -> crop.classes.map { crop.name to it } }
        assertEquals(38, labels.size)
        assertEquals(catalog, labels.map { it.crop to it.disease })
        assertEquals((0..37).toList(), labels.map { it.index })
        assertEquals("00_Apple_Apple_scab", labels.first().folder)
        assertEquals("37_Tomato_healthy", labels.last().folder)
        val properties = Properties().apply { bytes(LeafModelSpec.LABELS_ASSET).inputStream().reader(Charsets.UTF_8).use { load(it) } }
        properties.setProperty("class.0.folder", "01_wrong_order")
        val invalid = java.io.ByteArrayOutputStream().also { out -> properties.store(out, "invalid") }.toByteArray()
        assertThrows(IllegalArgumentException::class.java) { invalid.inputStream().use(LeafModelContract::labels) }
    }

    @Test fun stableSoftmaxRejectsMalformedOutputAndBreaksTiesByIndex() {
        val labels = labels()
        val logits = FloatArray(38) { -10000f }.apply { this[5] = 10000f; this[7] = 10000f }
        val top = LeafModelContract.topThree(logits, labels)
        assertEquals(listOf(5, 7, 0), top.map { it.label.index })
        assertEquals(0.5, top[0].score, 1e-12)
        assertThrows(IllegalArgumentException::class.java) { LeafModelContract.topThree(FloatArray(37), labels) }
        assertThrows(IllegalArgumentException::class.java) { LeafModelContract.topThree(FloatArray(38) { Float.NaN }, labels) }
        assertThrows(IllegalArgumentException::class.java) { LeafModelContract.topThree(FloatArray(38) { Float.POSITIVE_INFINITY }, labels) }
    }

    @Test fun newModelRecordsAndOldDemoRecordsRemainDistinctAfterRestartAndFeedback() {
        val folder = File(temporary.root, "history")
        val store = PreviewLocalStore(folder)
        val old = DemoRecord("old", requireNotNull(DemoRules.resultFor(DemoScenario.NORMAL, "old")), "随包示例叶片", createdAt = 1L)
        store.save(old)
        val labels = labels()
        // Scores are tied to the configured threshold, not to a fixed number, so changing the
        // low-score cut (0.60 -> 0.40 with the fused model) does not silently change this check.
        val high = LeafModelSpec.LOW_SCORE + 0.1
        val prediction = LeafPrediction(listOf(LeafCandidate(labels[3], high), LeafCandidate(labels[0], 0.2), LeafCandidate(labels[1], 0.1)), 12, 45)
        val result = prediction.toResult("local_new")
        assertEquals(ResultStatus.HEALTHY, result.status)
        assertEquals(ResultStatus.LOW_CONFIDENCE, prediction.copy(candidates = listOf(LeafCandidate(labels[3], LeafModelSpec.LOW_SCORE - 0.1))).toResult("low").status)
        val row = DemoRecord(result.id, result, "随包示例叶片", createdAt = 2L)
        store.save(row)
        val feedback = RecordFeedback("苹果", "苹果黑星病", 3L)
        store.saveFeedback(row.id, feedback)
        val restored = PreviewLocalStore(folder).read()
        assertEquals(listOf(row.copy(feedback = feedback), old), restored)
        assertTrue(restored[0].result.isModelResult)
        assertFalse(restored[1].result.isModelResult)
        assertEquals("本机模型结果", restored[0].result.sourceLabel)
        assertEquals("旧演示记录", restored[1].result.sourceLabel)
        assertEquals(LeafModelSpec.SHA256, restored[0].result.inference?.modelSha256)
        assertEquals(old.result, restored[1].result)
    }

    @Test fun partialInferenceEvidenceCannotSilentlyBecomeADemoRecord() {
        val folder = File(temporary.root, "history")
        val store = PreviewLocalStore(folder)
        val result = requireNotNull(DemoRules.resultFor(DemoScenario.NORMAL, "old"))
        store.save(DemoRecord("old", result, "随包示例叶片", createdAt = 1L))
        val index = File(folder, "records.properties")
        index.appendText("\nr.0.inference.name=damaged\n")
        val unchanged = index.readBytes()
        assertThrows(IllegalArgumentException::class.java) { store.read() }
        assertArrayEquals(unchanged, index.readBytes())
    }

    @Test fun actualPackagedInt8ModelMatchesPythonLogitsAndTopThree() {
        val model = bytes(LeafModelSpec.ASSET)
        val sha = MessageDigest.getInstance("SHA-256").digest(model).joinToString("") { "%02x".format(it.toInt() and 255) }
        assertEquals(LeafModelSpec.SHA256, sha)
        val labels = labels()
        val environment = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            val mappedLikeBuffer = ByteBuffer.allocateDirect(model.size).apply { put(model); rewind() }
            environment.createSession(mappedLikeBuffer, options).use { session ->
                val input = session.inputInfo.values.single().info as TensorInfo
                assertEquals(OnnxJavaType.FLOAT, input.type)
                assertArrayEquals(longArrayOf(1, 3, 224, 224), input.shape)
                val output = session.outputInfo.values.single().info as TensorInfo
                assertArrayEquals(longArrayOf(1, 38), output.shape)
                val cases = bytes("inference/cases.txt").toString(Charsets.UTF_8).lineSequence().filter { it.isNotBlank() }
                for (case in cases) {
                    val expected = floats("$case.logits.f32")
                    val actual = OnnxTensor.createTensor(environment, FloatBuffer.wrap(floats("$case.tensor.f32")), input.shape).use { tensor ->
                        session.run(mapOf(session.inputNames.single() to tensor)).use { outputs ->
                            ((outputs[0].value as Array<*>).single() as FloatArray).copyOf()
                        }
                    }
                    val error = actual.indices.maxOf { abs(actual[it] - expected[it]) }
                    val expectedIndices = expected.indices.sortedWith(compareByDescending<Int> { expected[it] }.thenBy { it }).take(3)
                    val top = LeafModelContract.topThree(actual, labels)
                    assertEquals("$case top3", expectedIndices, top.map { it.label.index })
                    val max = expected.max().toDouble()
                    val sum = expected.sumOf { exp(it.toDouble() - max) }
                    val scoreError = top.maxOf { abs(it.score - exp(expected[it.label.index].toDouble() - max) / sum) }
                    println("MODEL_PARITY case=$case max_logit_error=$error max_top3_score_error=$scoreError top3=${top.map { it.label.index }}")
                    assertTrue("$case logit error $error", error <= 0.001f)
                    assertTrue("$case score error $scoreError", scoreError <= 0.0001)
                }
            }
        }
    }
}
