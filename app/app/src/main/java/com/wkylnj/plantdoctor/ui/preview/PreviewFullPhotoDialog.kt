package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties

internal val PhotoLoadState.canDisplayPhoto: Boolean
    get() = this is PhotoLoadState.BitmapReady || this == PhotoLoadState.SampleReady

/** 查看整个画面，沿用已解码的下采样照片，不改变预览或保存的数据。 */
@Composable
internal fun PreviewFullPhotoDialog(state: PhotoLoadState, onClose: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val radius = PreviewTokens.Radius
    Dialog(onDismissRequest = onClose, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(
            modifier = Modifier.widthIn(max = 600.dp).fillMaxWidth().padding(horizontal = s.page).fillMaxHeight(0.88f),
            shape = RoundedCornerShape(radius.lg),
            color = p.cardSolid,
            contentColor = p.ink,
            border = BorderStroke(1.dp, p.line),
        ) {
            Column(Modifier.padding(s.inner)) {
                BackHeader("完整图片", onClose, "按图片比例显示，不裁剪")
                Box(Modifier.fillMaxWidth().weight(1f).clip(RoundedCornerShape(radius.sm)).background(p.neutralBg),
                    contentAlignment = Alignment.Center) {
                    PhotoContent(state, "完整叶片照片")
                }
            }
        }
    }
}
