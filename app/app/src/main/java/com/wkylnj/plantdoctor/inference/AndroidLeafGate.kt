package com.wkylnj.plantdoctor.inference

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.coroutineContext
import kotlin.math.roundToInt

sealed interface LeafGateState {
    data object Checking : LeafGateState
    data object Missing : LeafGateState
    data class Importing(val percent: Int) : LeafGateState
    data object Ready : LeafGateState
    data class ImportFailed(val message: String) : LeafGateState
}

internal class LeafGateFailure(message: String, cause: Throwable? = null) : Exception(message, cause)

/** Serializes native access; a cancelled recognition can never publish a diagnosis. */
internal class AndroidLeafGate(context: Context) : Closeable {
    private val pack = LeafGateModelPack(context.applicationContext)
    private val mutex = Mutex()
    private val closed = AtomicBoolean(false)
    private var handle = 0L

    suspend fun isInstalled(): Boolean = withContext(Dispatchers.IO) { pack.installed() != null }

    suspend fun install(models: List<Uri>, progress: (Int) -> Unit) = mutex.withLock {
        withContext(Dispatchers.IO) {
            check(!closed.get())
            val caller = coroutineContext
            pack.install(models, progress) { caller.ensureActive() }
        }
    }

    suspend fun checkLeaf(bitmap: Bitmap): LeafGateDecision = mutex.withLock {
        withContext(Dispatchers.Default) {
            coroutineContext.ensureActive()
            try {
                check(!closed.get())
                val models = pack.installed() ?: throw LeafGateFailure("请回到预览页导入离线叶片门禁模型。")
                if (handle == 0L) {
                    val threads = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4)
                    handle = LeafGateNative.open(models.language.absolutePath, models.vision.absolutePath, threads)
                    check(handle != 0L) { "Empty leaf gate handle" }
                }
                coroutineContext.ensureActive()
                val scale = (MAX_IMAGE_EDGE.toDouble() / maxOf(bitmap.width, bitmap.height)).coerceAtMost(1.0)
                val width = (bitmap.width * scale).roundToInt().coerceAtLeast(32)
                val height = (bitmap.height * scale).roundToInt().coerceAtLeast(32)
                val input = Bitmap.createScaledBitmap(bitmap, width, height, true)
                val rgb = try {
                    val pixels = IntArray(width * height)
                    input.getPixels(pixels, 0, width, 0, 0, width, height)
                    ByteArray(pixels.size * 3).also { bytes ->
                        for (i in pixels.indices) {
                            bytes[i * 3] = (pixels[i] shr 16).toByte()
                            bytes[i * 3 + 1] = (pixels[i] shr 8).toByte()
                            bytes[i * 3 + 2] = pixels[i].toByte()
                        }
                    }
                } finally {
                    if (input !== bitmap) input.recycle()
                }
                coroutineContext.ensureActive()
                val answer = LeafGateNative.judge(handle, rgb, width, height)
                coroutineContext.ensureActive()
                parseLeafGateAnswer(answer)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: LeafGateFailure) {
                throw failure
            } catch (failure: LinkageError) {
                throw LeafGateFailure("这台设备无法运行离线叶片检查，请确认系统和安装包架构兼容。", failure)
            } catch (failure: OutOfMemoryError) {
                throw LeafGateFailure("叶片检查内存不足，请关闭其他应用后重试。", failure)
            } catch (failure: Exception) {
                throw LeafGateFailure("本机叶片检查未完成，未进行病害识别。请重试。", failure)
            }
        }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        CoroutineScope(Dispatchers.IO).launch {
            mutex.withLock {
                if (handle != 0L) {
                    try { LeafGateNative.close(handle) }
                    catch (failure: Exception) { Log.w("LeafGate", "Native cleanup failed", failure) }
                    finally { handle = 0L }
                }
            }
        }
    }

    companion object {
        internal const val MAX_IMAGE_EDGE = 448
    }
}

internal object LeafGateNative {
    init { System.loadLibrary("leaf_gate") }
    external fun open(language: String, vision: String, threads: Int): Long
    external fun judge(handle: Long, rgb: ByteArray, width: Int, height: Int): String
    external fun close(handle: Long)
}
