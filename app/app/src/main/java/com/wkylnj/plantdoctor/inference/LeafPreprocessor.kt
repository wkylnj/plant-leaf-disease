package com.wkylnj.plantdoctor.inference

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** PIL RGB bicubic (a=-0.5, antialiased, 22-bit coefficients) + torchvision center crop.
 * Only the 224x224 center is materialized; each separable pass rounds back to 8-bit RGB,
 * matching Pillow's image transforms rather than Android's bilinear bitmap scaler.
 */
object LeafPreprocessor {
    const val INPUT_SIZE = 224
    private const val SHORT_SIDE = 256
    private const val PRECISION = 22
    private const val ROUNDING = 1L shl (PRECISION - 1)
    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std = floatArrayOf(0.229f, 0.224f, 0.225f)
    private data class Coefficients(val start: Int, val weights: IntArray)

    fun tensor(pixels: IntArray, width: Int, height: Int): FloatArray = tensor(pixels, width, height) {
        if (Thread.currentThread().isInterrupted) throw InterruptedException("预处理已取消")
    }

    fun tensor(pixels: IntArray, width: Int, height: Int, checkCancelled: () -> Unit): FloatArray {
        checkCancelled()
        require(width > 0 && height > 0 && width.toLong() * height == pixels.size.toLong()) { "图片尺寸无效" }
        require(pixels.size <= 5_000_000 && max(width, height).toLong() <= min(width, height).toLong() * 32) {
            "图片过大或比例过于狭长，请选择完整叶片照片"
        }
        val outWidth: Int
        val outHeight: Int
        if (width <= height) {
            outWidth = SHORT_SIDE
            outHeight = (height.toLong() * SHORT_SIDE / width).toInt()
        } else {
            outHeight = SHORT_SIDE
            outWidth = (width.toLong() * SHORT_SIDE / height).toInt()
        }
        // torchvision CenterCrop uses Python round(), including half-to-even at odd margins.
        val cropX = Math.rint((outWidth - INPUT_SIZE) / 2.0).toInt()
        val cropY = Math.rint((outHeight - INPUT_SIZE) / 2.0).toInt()
        val xs = coefficients(width, outWidth, cropX, INPUT_SIZE)
        val ys = coefficients(height, outHeight, cropY, INPUT_SIZE)
        val firstRow = ys.minOf { it.start }
        val lastRow = ys.maxOf { it.start + it.weights.size }
        val horizontal = IntArray((lastRow - firstRow) * INPUT_SIZE)
        for (y in firstRow until lastRow) {
            checkCancelled()
            for (x in 0 until INPUT_SIZE) {
                val c = xs[x]
                var r = ROUNDING; var g = ROUNDING; var b = ROUNDING
                for (i in c.weights.indices) {
                    val pixel = pixels[y * width + c.start + i]
                    val weight = c.weights[i].toLong()
                    r += ((pixel ushr 16) and 255) * weight
                    g += ((pixel ushr 8) and 255) * weight
                    b += (pixel and 255) * weight
                }
                horizontal[(y - firstRow) * INPUT_SIZE + x] =
                    (byteValue(r) shl 16) or (byteValue(g) shl 8) or byteValue(b)
            }
        }
        val plane = INPUT_SIZE * INPUT_SIZE
        val result = FloatArray(3 * plane)
        for (y in 0 until INPUT_SIZE) {
            checkCancelled()
            val c = ys[y]
            for (x in 0 until INPUT_SIZE) {
                var r = ROUNDING; var g = ROUNDING; var b = ROUNDING
                for (i in c.weights.indices) {
                    val pixel = horizontal[(c.start + i - firstRow) * INPUT_SIZE + x]
                    val weight = c.weights[i].toLong()
                    r += ((pixel ushr 16) and 255) * weight
                    g += ((pixel ushr 8) and 255) * weight
                    b += (pixel and 255) * weight
                }
                val offset = y * INPUT_SIZE + x
                result[offset] = (byteValue(r) / 255f - mean[0]) / std[0]
                result[plane + offset] = (byteValue(g) / 255f - mean[1]) / std[1]
                result[2 * plane + offset] = (byteValue(b) / 255f - mean[2]) / std[2]
            }
        }
        return result
    }

    private fun byteValue(sum: Long): Int = (sum shr PRECISION).toInt().coerceIn(0, 255)
    private fun cubic(distance: Double): Double {
        val x = abs(distance)
        return when {
            x < 1.0 -> ((1.5 * x - 2.5) * x) * x + 1.0
            x < 2.0 -> (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0
            else -> 0.0
        }
    }
    private fun coefficients(inputSize: Int, outputSize: Int, offset: Int, count: Int): List<Coefficients> {
        val scale = inputSize.toDouble() / outputSize
        val filterScale = max(1.0, scale)
        val support = 2.0 * filterScale
        return List(count) { index ->
            val center = (offset + index + 0.5) * scale
            val start = max(0, (center - support + 0.5).toInt())
            val end = min(inputSize, (center + support + 0.5).toInt())
            val weights = DoubleArray(end - start) { i -> cubic((i + start - center + 0.5) / filterScale) }
            val sum = weights.sum()
            Coefficients(start, IntArray(weights.size) { i ->
                val normalized = weights[i] / sum * (1 shl PRECISION)
                (normalized + if (normalized < 0) -0.5 else 0.5).toInt()
            })
        }
    }
}
