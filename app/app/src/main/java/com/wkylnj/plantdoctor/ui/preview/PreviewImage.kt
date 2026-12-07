package com.wkylnj.plantdoctor.ui.preview

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt
import com.wkylnj.plantdoctor.R

/** 图片来源：相册/相机 Uri，或随包原创矢量示例图。 */
sealed interface PhotoSource {
    data class UriPhoto(val uri: Uri) : PhotoSource
    data object Sample : PhotoSource
}

sealed interface PhotoLoadState {
    data object Idle : PhotoLoadState
    data object Loading : PhotoLoadState
    data class BitmapReady(val bitmap: Bitmap) : PhotoLoadState
    data object SampleReady : PhotoLoadState
    data class Failed(val message: String) : PhotoLoadState
}

private const val MAX_IMAGE_EDGE = 1200
private const val DECODE_FAILED_MESSAGE = "图片载入失败，请换一张图片重试"

/** 后台解码并下采样；用 key 包裹，换图或改尺寸时立即回到初始态，避免复用旧图 ready。 */
@Composable
fun rememberDecodedPhoto(source: PhotoSource?, maxEdge: Int = MAX_IMAGE_EDGE): State<PhotoLoadState> {
    val context = LocalContext.current
    val initial = when (source) {
        null -> PhotoLoadState.Idle
        PhotoSource.Sample -> PhotoLoadState.SampleReady
        is PhotoSource.UriPhoto -> PhotoLoadState.Loading
    }
    return key(source, maxEdge) {
        produceState<PhotoLoadState>(initial, source, context) {
            when (source) {
                null -> value = PhotoLoadState.Idle
                PhotoSource.Sample -> value = PhotoLoadState.SampleReady
                is PhotoSource.UriPhoto -> {
                    value = PhotoLoadState.Loading
                    value = withContext(Dispatchers.IO) {
                        runCatching { decodeSampled(context, source.uri, maxEdge) }
                            .fold(
                                onSuccess = { PhotoLoadState.BitmapReady(it) },
                                onFailure = { PhotoLoadState.Failed(DECODE_FAILED_MESSAGE) },
                            )
                    }
                }
            }
        }
    }
}

private fun decodeSampled(context: Context, uri: Uri, maxEdge: Int): Bitmap {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        val source = android.graphics.ImageDecoder.createSource(context.contentResolver, uri)
        return android.graphics.ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            val longest = maxOf(info.size.width, info.size.height)
            if (longest > maxEdge) {
                val ratio = longest.toFloat() / maxEdge
                val w = (info.size.width / ratio).roundToInt().coerceAtLeast(1)
                val h = (info.size.height / ratio).roundToInt().coerceAtLeast(1)
                decoder.setTargetSize(w, h)
            }
            decoder.setMutableRequired(false)
        }
    }
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    val probe = context.contentResolver.openInputStream(uri) ?: error("无法读取该图片")
    probe.use { BitmapFactory.decodeStream(it, null, bounds) }
    if (bounds.outWidth <= 0 || bounds.outHeight <= 0) error("图片尺寸无效")

    var sample = 1
    while (maxOf(bounds.outWidth, bounds.outHeight) / sample > maxEdge) sample *= 2
    val options = BitmapFactory.Options().apply {
        inSampleSize = sample
        inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    return context.contentResolver.openInputStream(uri)?.use { stream ->
        BitmapFactory.decodeStream(stream, null, options)
    } ?: error("图片解码失败")
}

/** 统一渲染已解码图片或示例矢量；缩略图由调用方限定尺寸并裁剪。 */
@Composable
fun PhotoContent(
    state: PhotoLoadState,
    contentDescription: String,
    contentScale: ContentScale = ContentScale.Fit,
    modifier: Modifier = Modifier,
) {
    Box(modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        when (state) {
            is PhotoLoadState.BitmapReady -> Image(
                bitmap = state.bitmap.asImageBitmap(),
                contentDescription = contentDescription,
                contentScale = contentScale,
                modifier = Modifier.fillMaxSize(),
            )
            PhotoLoadState.SampleReady -> Image(
                painter = painterResource(R.drawable.demo_leaf),
                contentDescription = contentDescription,
                contentScale = contentScale,
                modifier = Modifier.fillMaxSize(),
            )
            else -> Unit
        }
    }
}

/** 历史记录里的缩略图；示例记录显示随包叶片，拍照记录显示已解码的本地图片。 */
@Composable
fun RecordPhoto(
    record: DemoRecord,
    modifier: Modifier = Modifier,
    contentScale: ContentScale = ContentScale.Crop,
    maxEdge: Int = 192,
) {
    val source = remember(record.photoUri) {
        record.photoUri?.let { PhotoSource.UriPhoto(Uri.parse(it)) } ?: PhotoSource.Sample
    }
    val state by rememberDecodedPhoto(source, maxEdge)
    Box(
        modifier.clip(RoundedCornerShape(PreviewTokens.Radius.sm)).background(PreviewTokens.Palette.neutralBg),
        contentAlignment = Alignment.Center,
    ) {
        when (state) {
            is PhotoLoadState.BitmapReady -> Image(
                bitmap = (state as PhotoLoadState.BitmapReady).bitmap.asImageBitmap(),
                contentDescription = "识别记录缩略图",
                contentScale = contentScale,
                modifier = Modifier.fillMaxSize(),
            )
            PhotoLoadState.SampleReady -> Image(
                painter = painterResource(R.drawable.demo_leaf),
                contentDescription = "示例叶片缩略图",
                contentScale = contentScale,
                modifier = Modifier.fillMaxSize(),
            )
            else -> LeafLineArt(Modifier.fillMaxSize(0.8f), color = PreviewTokens.Palette.brand)
        }
    }
}
