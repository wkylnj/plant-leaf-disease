package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.wkylnj.plantdoctor.R
import kotlin.math.roundToInt

/**
 * 识别首页：一张真实叶片照片领起第一屏，操作紧跟其下。
 *
 * 照片是现场拍摄的病叶实拍，属公开数据集，不是用户自己拍的那张，也不由本次界面分析。
 */
@Composable
fun PreviewHomeScreen(
    recent: List<DemoRecord>,
    historyLoading: Boolean,
    historyError: String?,
    showCaptureGuide: Boolean,
    onCamera: () -> Unit,
    onGallery: () -> Unit,
    onSample: () -> Unit,
    onRecords: () -> Unit,
    onReloadHistory: () -> Unit,
    onOpenDetail: (String) -> Unit,
    onHelp: () -> Unit,
    onDismissGuide: () -> Unit,
    bottomInset: Dp = 0.dp,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    BoxWithConstraints(Modifier.fillMaxSize()) {
        // 首屏照片占可见高度的 46%，余下留给标题与操作；大字或窄高屏时降为固定下限。
        val heroHeight = ((maxHeight - bottomInset) * 0.46f).coerceIn(240.dp, 460.dp)
        LeafRootPage(
            title = "叶片医生", bottomInset = bottomInset,
            actions = { shown ->
                TextButton(
                    enabled = shown, onClick = onHelp,
                    modifier = Modifier.clip(RoundedCornerShape(PreviewTokens.Radius.pill)).background(p.cardSolid),
                ) {
                    Text("拍摄帮助", style = PreviewTokens.Type.caption, color = p.ink)
                }
            },
        ) {
            item("hero-photo") {
                Box(
                    Modifier.fillMaxWidth().heightIn(min = heroHeight)
                        .clip(RoundedCornerShape(PreviewTokens.Radius.lg))
                        .background(p.neutralBg),
                ) {
                    Image(
                        painter = painterResource(R.drawable.hero_leaf),
                        contentDescription = "一片带病斑的苹果叶实拍示例",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                    // 左下角压一层渐变，保证白色文字在照片上依然可读。
                    Box(
                        Modifier.fillMaxSize().background(
                            Brush.verticalGradient(
                                0.45f to Color.Transparent,
                                1f to Color.Black.copy(alpha = 0.72f),
                            ),
                        ),
                    )
                    Column(
                        Modifier.align(Alignment.BottomStart).padding(s.page),
                        verticalArrangement = Arrangement.spacedBy(s.xs),
                    ) {
                        Text(
                            "拍一片叶子，先看清它是什么病",
                            style = PreviewTokens.Type.title, color = Color.White,
                            modifier = Modifier.semantics { heading() },
                        )
                        Text(
                            "叶片示例照片 · 公开数据集",
                            style = PreviewTokens.Type.caption, color = Color.White.copy(alpha = 0.78f),
                        )
                    }
                }
                Spacer(Modifier.size(s.lg))
            }
            item("actions") {
                Column(
                    Modifier.widthIn(max = PreviewTokens.Layout.heroActionWidth).fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(s.inner),
                ) {
                    LeafButton("拍照识别", onCamera, modifier = Modifier.fillMaxWidth(),
                        icon = Icons.Filled.PhotoCamera)
                    Row(horizontalArrangement = Arrangement.spacedBy(s.inner)) {
                        LeafButton("相册", onGallery, modifier = Modifier.weight(1f),
                            style = LeafButtonStyle.SECONDARY, icon = Icons.Filled.PhotoLibrary)
                        LeafButton("示例", onSample, modifier = Modifier.weight(1f),
                            style = LeafButtonStyle.SECONDARY)
                    }
                    Text(
                        "照片在本机处理，不需要网络，也不会上传。",
                        style = PreviewTokens.Type.caption, color = p.inkSoft,
                    )
                }
                Spacer(Modifier.size(s.section))
            }
            if (showCaptureGuide) {
                item("capture-tip") {
                    Row(
                        Modifier.fillMaxWidth().padding(bottom = s.section),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "整片叶子入镜，避免逆光，病斑拍清楚。",
                            style = PreviewTokens.Type.caption, color = p.inkSoft,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(onClick = onDismissGuide) {
                            Text("知道了", style = PreviewTokens.Type.caption, color = p.ink)
                        }
                    }
                }
            }
            item("recent-heading") {
                Row(
                    Modifier.fillMaxWidth().heightIn(min = s.touchMin),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("最近记录", style = PreviewTokens.Type.subtitle, color = p.ink,
                        modifier = Modifier.weight(1f))
                    TextButton(onClick = onRecords) {
                        Text("查看全部", style = PreviewTokens.Type.caption, color = p.inkSoft)
                    }
                }
            }
            item("recent-record") {
                when {
                    historyLoading -> Text("正在读取记录…", style = PreviewTokens.Type.body, color = p.inkSoft)
                    historyError != null -> Column(verticalArrangement = Arrangement.spacedBy(s.sm)) {
                        Text(historyError, style = PreviewTokens.Type.caption, color = p.danger)
                        TextButton(onClick = onReloadHistory) { Text("重新读取", color = p.ink) }
                    }
                    recent.isEmpty() -> Column(
                        Modifier.fillMaxWidth().padding(vertical = s.inner),
                        verticalArrangement = Arrangement.spacedBy(s.xs),
                    ) {
                        Text("暂无识别记录", style = PreviewTokens.Type.body, color = p.inkSoft)
                        Text("完成一次识别后，记录会保存在本机。",
                            style = PreviewTokens.Type.caption, color = p.inkSoft)
                    }
                    else -> DemoRules.recent(recent, 1).firstOrNull()?.let { record ->
                        RecentRecordRow(record) { onOpenDetail(record.id) }
                    }
                }
            }
        }
    }
}

@Composable
private fun RecentRecordRow(record: DemoRecord, onClick: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(PreviewTokens.Radius.md))
            .clickable(role = Role.Button, onClickLabel = "查看最近记录", onClick = onClick)
            .padding(vertical = s.inner),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        RecordPhoto(
            record,
            Modifier.size(PreviewTokens.Layout.recordThumbnail)
                .clip(RoundedCornerShape(PreviewTokens.Radius.sm)),
            ContentScale.Crop, maxEdge = 240,
        )
        Spacer(Modifier.size(s.cardGap))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
            Text(record.result.disease, style = PreviewTokens.Type.subtitle, color = p.ink)
            Text(
                "${record.result.crop}  ${formatDemoTime(record.createdAt)}",
                style = PreviewTokens.Type.caption, color = p.inkSoft,
            )
            Text(
                "${record.result.sourceLabel} · ${record.result.scoreCaption} ${(record.result.confidence * 100).roundToInt()}%",
                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true,
            )
        }
        Icon(
            Icons.Filled.ChevronRight, contentDescription = null, tint = p.inkSoft,
            modifier = Modifier.size(PreviewTokens.Layout.icon),
        )
    }
}
