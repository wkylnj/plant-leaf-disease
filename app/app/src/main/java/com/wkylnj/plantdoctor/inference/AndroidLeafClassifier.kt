package com.wkylnj.plantdoctor.inference

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.wkylnj.plantdoctor.R
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext

/** CPU-only, serialized, offline inference. A failed model never produces a fallback prediction. */
class AndroidLeafClassifier(context: Context) : Closeable {
    private val app = context.applicationContext
    private val mutex = Mutex()
    private val closed = AtomicBoolean(false)
    private var session: OrtSession? = null
    private var labels: List<LeafClass> = emptyList()
    private var inputName: String = ""

    suspend fun initialize() = mutex.withLock {
        withContext(Dispatchers.IO) { loadLocked(); Unit }
    }

    /** Classifier-only entry for the existing ONNX benchmark. The app uses [predictGated]. */
    suspend fun predict(uri: Uri?): LeafPrediction =
        (predictGated(uri) { LeafGateDecision.Leaf } as LeafGatedResult.Accepted).prediction

    internal suspend fun predictGated(
        uri: Uri?,
        gate: suspend (Bitmap) -> LeafGateDecision,
    ): LeafGatedResult<LeafPrediction> = mutex.withLock {
        withContext(Dispatchers.Default) {
            val activeContext = coroutineContext
            val start = System.nanoTime()
            val bitmap = decode(uri) { activeContext.ensureActive() }
            try {
                classifyAfterLeafGate(checkLeaf = { gate(bitmap) }) {
                    activeContext.ensureActive()
                    val loaded = loadLocked()
                    val pixels = IntArray(bitmap.width * bitmap.height)
                    bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                    val tensorValues = LeafPreprocessor.tensor(pixels, bitmap.width, bitmap.height) { activeContext.ensureActive() }
                    activeContext.ensureActive()
                    var inferenceNanos = 0L
                    val logits = OnnxTensor.createTensor(OrtEnvironment.getEnvironment(),
                        FloatBuffer.wrap(tensorValues), longArrayOf(1, 3, 224, 224)).use { input ->
                        val nativeStart = System.nanoTime()
                        loaded.run(mapOf(inputName to input)).use { output ->
                            inferenceNanos = System.nanoTime() - nativeStart
                            val rows = output[0].value as? Array<*> ?: error("模型输出类型不正确")
                            (rows.singleOrNull() as? FloatArray)?.copyOf() ?: error("模型输出形状不正确")
                        }
                    }
                    activeContext.ensureActive()
                    LeafPrediction(LeafModelContract.topThree(logits, labels), inferenceNanos / 1_000_000,
                        (System.nanoTime() - start) / 1_000_000)
                }
            } finally { bitmap.recycle() }
        }
    }

    private fun loadLocked(): OrtSession {
        check(!closed.get()) { "识别器已经关闭" }
        session?.let { return it }
        // Hash the packaged bytes before asking native code to parse the model.
        val digest = MessageDigest.getInstance("SHA-256")
        app.assets.open(LeafModelSpec.ASSET).use { stream ->
            val chunk = ByteArray(64 * 1024)
            while (true) {
                val count = stream.read(chunk)
                if (count < 0) break
                if (count > 0) digest.update(chunk, 0, count)
            }
        }
        val actual = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        require(actual == LeafModelSpec.SHA256) { "模型文件校验失败，请重新安装完整应用" }
        val labelBytes = app.assets.open(LeafModelSpec.LABELS_ASSET).use { it.readBytes() }
        val labelsSha = MessageDigest.getInstance("SHA-256").digest(labelBytes)
            .joinToString("") { "%02x".format(it.toInt() and 255) }
        require(labelsSha == LeafModelSpec.LABELS_SHA256) { "类别文件校验失败，请重新安装完整应用" }
        val loadedLabels = labelBytes.inputStream().use(LeafModelContract::labels)
        val environment = OrtEnvironment.getEnvironment()
        val loaded = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // noCompress("onnx") makes this a direct, read-only mapping of the APK asset.
            app.assets.openFd(LeafModelSpec.ASSET).use { descriptor ->
                // A duplicated descriptor owns its own stream and exposes the raw APK offsets.
                // Avoid AssetFileDescriptor streams whose channel offsets vary across API levels.
                ParcelFileDescriptor.AutoCloseInputStream(ParcelFileDescriptor.dup(descriptor.fileDescriptor)).use { input ->
                    val mapped = input.channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.length)
                    environment.createSession(mapped, options)
                }
            }
        }
        try {
            val inputs = loaded.inputInfo
            require(inputs.size == 1) { "模型输入数量不正确" }
            val info = inputs.values.single().info as? TensorInfo ?: error("模型输入不是张量")
            require(info.type == OnnxJavaType.FLOAT && info.shape.contentEquals(longArrayOf(1, 3, 224, 224))) {
                "模型输入规格不正确"
            }
            require(loaded.outputInfo.size == 1) { "模型输出数量不正确" }
            val out = loaded.outputInfo.values.single().info as? TensorInfo ?: error("模型输出不是张量")
            require(out.type == OnnxJavaType.FLOAT && out.shape.contentEquals(longArrayOf(1, 38))) { "模型类别输出不正确" }
            inputName = inputs.keys.single()
            labels = loadedLabels
            session = loaded
            return loaded
        } catch (failure: Throwable) {
            loaded.close()
            throw failure
        }
    }

    private fun decode(uri: Uri?, checkCancelled: () -> Unit): Bitmap {
        val source = if (uri == null) app.resources.openRawResource(R.drawable.demo_leaf)
            else app.contentResolver.openInputStream(uri) ?: error("无法读取所选照片，请重新选择")
        val bytes = source.use { input ->
            ByteArrayOutputStream().use { output ->
                val chunk = ByteArray(8192)
                var total = 0
                while (true) {
                    checkCancelled()
                    val count = input.read(chunk)
                    if (count < 0) break
                    if (count == 0) continue
                    total += count
                    require(total <= MAX_PHOTO_BYTES) { "照片超过 32 MiB，请选择较小的图片" }
                    output.write(chunk, 0, count)
                }
                require(total > 0) { "照片文件为空，请重新选择" }
                output.toByteArray()
            }
        }
        LeafEncodedImage.requireComplete(bytes, checkCancelled)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "图片格式无法读取，请重新拍摄或换一张照片" }
        require(maxOf(bounds.outWidth, bounds.outHeight).toLong() <= minOf(bounds.outWidth, bounds.outHeight).toLong() * 32) {
            "图片比例过于狭长，请选择完整叶片照片"
        }
        var sample = 1
        while (((bounds.outWidth.toLong() + sample - 1) / sample) *
            ((bounds.outHeight.toLong() + sample - 1) / sample) > MAX_DECODED_PIXELS) sample *= 2
        checkCancelled()
        val options = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        val original = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
            ?: error("照片解码失败，请选择普通 JPEG 或 PNG 图片")
        try {
            checkCancelled()
            val orientation = ByteArrayInputStream(bytes).use {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            }
            val matrix = Matrix().apply {
                when (orientation) {
                    ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> setScale(-1f, 1f)
                    ExifInterface.ORIENTATION_ROTATE_180 -> setRotate(180f)
                    ExifInterface.ORIENTATION_FLIP_VERTICAL -> setScale(1f, -1f)
                    ExifInterface.ORIENTATION_TRANSPOSE -> { setRotate(90f); postScale(-1f, 1f) }
                    ExifInterface.ORIENTATION_ROTATE_90 -> setRotate(90f)
                    ExifInterface.ORIENTATION_TRANSVERSE -> { setRotate(-90f); postScale(-1f, 1f) }
                    ExifInterface.ORIENTATION_ROTATE_270 -> setRotate(-90f)
                }
            }
            if (matrix.isIdentity) return original
            val oriented = Bitmap.createBitmap(original, 0, 0, original.width, original.height, matrix, false)
            if (oriented !== original) original.recycle()
            return oriented
        } catch (failure: Throwable) {
            original.recycle()
            throw failure
        }
    }

    /** Native inference may finish after cancellation; its result is discarded by the coroutine. */
    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        CoroutineScope(Dispatchers.IO).launch {
            mutex.withLock {
                val closing = session
                session = null
                labels = emptyList()
                try { closing?.close() }
                catch (failure: Exception) { Log.w("LeafInference", "Model session cleanup failed", failure) }
            }
        }
    }

    companion object {
        private const val MAX_PHOTO_BYTES = 32 * 1024 * 1024
        private const val MAX_DECODED_PIXELS = 4_194_304L
    }
}
