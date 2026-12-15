package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.GridOn
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.PersonOutline
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** 页面背景与安全区；宽屏内容居中且限制最大宽度。 */
@Composable
fun LeafBackground(content: @Composable BoxScope.() -> Unit) {
    Box(Modifier.fillMaxSize().background(PreviewTokens.Palette.bgTop), content = content)
}

@Composable
fun LeafScaffold(
    scrollable: Boolean = true,
    bottomInset: Dp = 0.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    LeafBackground {
        Column(
            modifier = Modifier
                .widthIn(max = 600.dp)
                .fillMaxSize()
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .align(Alignment.TopCenter)
                .then(if (scrollable) Modifier.verticalScroll(rememberScrollState()) else Modifier)
                .padding(horizontal = PreviewTokens.Space.page)
                .padding(top = PreviewTokens.Space.sm, bottom = PreviewTokens.Space.lg + bottomInset),
            content = content,
        )
    }
}

/** 二级页进入：200–340ms 微位移 + 淡入，系统关闭动画时直接停在终态。 */
@Composable
fun PageEnter(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    val motionEnabled = LocalPreviewMotionEnabled.current
    var started by remember { mutableStateOf(!motionEnabled) }
    LaunchedEffect(Unit) { started = true }
    val duration = PreviewTokens.Motion.PAGE
    val alpha by animateFloatAsState(targetValue = if (started) 1f else 0f, animationSpec = tween(duration))
    val offset by animateDpAsState(targetValue = if (started) 0.dp else 10.dp, animationSpec = tween(duration))
    val appearance = if (motionEnabled) modifier.offset(y = offset).graphicsLayer(alpha = alpha) else modifier
    Box(appearance) { content() }
}

@Composable
fun GlassCard(
    modifier: Modifier = Modifier,
    radius: Dp = PreviewTokens.Radius.md,
    padding: Dp = 16.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(radius),
        color = PreviewTokens.Palette.card,
        contentColor = PreviewTokens.Palette.ink,
        border = BorderStroke(1.dp, PreviewTokens.Palette.line),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp,
    ) {
        Column(Modifier.padding(padding), content = content)
    }
}

enum class LeafButtonStyle { PRIMARY, SECONDARY, TEXT, DANGER }

@Composable
fun LeafButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    style: LeafButtonStyle = LeafButtonStyle.PRIMARY,
    icon: ImageVector? = null,
    enabled: Boolean = true,
) {
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed && enabled && LocalPreviewMotionEnabled.current) 0.97f else 1f,
        animationSpec = tween(PreviewTokens.Motion.PRESS),
    )
    val minHeight = when (style) {
        LeafButtonStyle.PRIMARY, LeafButtonStyle.SECONDARY ->
            if (LocalPreviewLargeTouch.current) PreviewTokens.Layout.largeTouchMin else PreviewTokens.Layout.primaryAction
        else -> currentTouchMin
    }
    val buttonModifier = modifier
        .heightIn(min = minHeight)
        .graphicsLayer { scaleX = scale; scaleY = scale }
    val shape = RoundedCornerShape(PreviewTokens.Radius.pill)
    val p = PreviewTokens.Palette

    when (style) {
        LeafButtonStyle.PRIMARY -> Button(
            onClick = onClick, enabled = enabled, modifier = buttonModifier, shape = shape,
            interactionSource = interaction,
            colors = ButtonDefaults.buttonColors(
                containerColor = p.primaryButton, contentColor = p.onPrimaryButton,
                disabledContainerColor = p.brandSoft, disabledContentColor = p.inkSoft,
            ),
        ) { ButtonBody(text, icon) }

        LeafButtonStyle.SECONDARY -> OutlinedButton(
            onClick = onClick, enabled = enabled, modifier = buttonModifier, shape = shape,
            interactionSource = interaction,
            border = BorderStroke(1.dp, p.line),
            colors = ButtonDefaults.outlinedButtonColors(
                containerColor = p.cardSolid, contentColor = p.ink,
                disabledContainerColor = p.neutralBg, disabledContentColor = p.inkSoft.copy(alpha = 0.6f),
            ),
        ) { ButtonBody(text, icon) }

        LeafButtonStyle.TEXT -> TextButton(
            onClick = onClick, enabled = enabled, modifier = buttonModifier,
            interactionSource = interaction,
            colors = ButtonDefaults.textButtonColors(contentColor = p.brand),
        ) { ButtonBody(text, icon) }

        LeafButtonStyle.DANGER -> TextButton(
            onClick = onClick, enabled = enabled, modifier = buttonModifier,
            interactionSource = interaction,
            colors = ButtonDefaults.textButtonColors(contentColor = p.danger),
        ) { ButtonBody(text, icon) }
    }
}

@Composable
private fun RowScope.ButtonBody(text: String, icon: ImageVector?) {
    if (icon != null) {
        Icon(icon, contentDescription = null, modifier = Modifier.size(PreviewTokens.Layout.icon))
        Spacer(Modifier.size(PreviewTokens.Space.sm))
    }
    Text(text, style = PreviewTokens.Type.body, softWrap = true, textAlign = TextAlign.Center)
}

enum class StatusTone { OK, WARN, DANGER, NEUTRAL, BRAND }

@Composable
fun StatusPill(text: String, tone: StatusTone, modifier: Modifier = Modifier) {
    val p = PreviewTokens.Palette
    val (fg, bg) = when (tone) {
        StatusTone.OK -> p.ok to p.okBg
        StatusTone.WARN -> p.warn to p.warnBg
        StatusTone.DANGER -> p.danger to p.dangerBg
        StatusTone.NEUTRAL -> p.inkSoft to p.neutralBg
        StatusTone.BRAND -> p.brand to p.brandSoft
    }
    Surface(
        modifier = modifier.heightIn(min = 28.dp),
        shape = RoundedCornerShape(PreviewTokens.Radius.pill),
        color = bg,
        contentColor = fg,
        shadowElevation = 0.dp,
    ) {
        Box(Modifier.padding(horizontal = 12.dp, vertical = 4.dp), contentAlignment = Alignment.Center) {
            Text(text, style = PreviewTokens.Type.caption, color = fg, textAlign = TextAlign.Center)
        }
    }
}

@Composable
fun SectionHeader(title: String, actionLabel: String? = null, onAction: (() -> Unit)? = null) {
    Row(
        Modifier.fillMaxWidth().padding(top = PreviewTokens.Space.sm, bottom = PreviewTokens.Space.sm),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(title, style = PreviewTokens.Type.subtitle, color = PreviewTokens.Palette.ink, modifier = Modifier.weight(1f))
        if (actionLabel != null && onAction != null) {
            TextButton(onClick = onAction, modifier = Modifier.heightIn(min = 48.dp)) {
                Text(actionLabel, style = PreviewTokens.Type.caption, color = PreviewTokens.Palette.brand)
            }
        }
    }
}

@Composable
fun BackHeader(
    title: String,
    onBack: () -> Unit,
    subtitle: String? = null,
    trailing: @Composable () -> Unit = {},
) {
    val p = PreviewTokens.Palette
    Row(Modifier.fillMaxWidth().padding(bottom = PreviewTokens.Space.inner), verticalAlignment = Alignment.CenterVertically) {
        IconButton(
            onClick = onBack,
            modifier = Modifier.size(48.dp).clip(CircleShape).background(p.cardSolid),
            colors = IconButtonDefaults.iconButtonColors(contentColor = p.brand),
        ) {
            Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "返回", modifier = Modifier.size(20.dp))
        }
        Spacer(Modifier.size(PreviewTokens.Space.inner))
        Column(Modifier.weight(1f)) {
            Text(title, style = PreviewTokens.Type.title, color = p.ink, softWrap = true)
            if (subtitle != null) {
                Text(subtitle, style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
            }
        }
        trailing()
    }
}

@Composable
fun EmptyState(
    icon: ImageVector,
    title: String,
    description: String,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
) {
    val p = PreviewTokens.Palette
    Column(
        Modifier.fillMaxWidth().padding(vertical = PreviewTokens.Space.lg),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Surface(
            modifier = Modifier.size(72.dp),
            shape = CircleShape,
            color = p.brandSoft,
            contentColor = p.brand,
            shadowElevation = 0.dp,
        ) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Icon(icon, contentDescription = null, modifier = Modifier.size(30.dp))
            }
        }
        Spacer(Modifier.size(PreviewTokens.Space.inner))
        Text(title, style = PreviewTokens.Type.subtitle, textAlign = TextAlign.Center)
        Spacer(Modifier.size(PreviewTokens.Space.xs))
        Text(description, style = PreviewTokens.Type.caption, color = p.inkSoft, textAlign = TextAlign.Center, softWrap = true)
        if (actionLabel != null && onAction != null) {
            Spacer(Modifier.size(PreviewTokens.Space.inner))
            LeafButton(actionLabel, onAction, style = LeafButtonStyle.SECONDARY)
        }
    }
}

@Composable
fun ExpandableText(text: String, collapsedMaxLines: Int = 2) {
    var expanded by remember { mutableStateOf(false) }
    val resize = if (LocalPreviewMotionEnabled.current) Modifier.animateContentSize(tween(PreviewTokens.Motion.EXPAND)) else Modifier
    Column(resize) {
        Text(
            text = text,
            style = PreviewTokens.Type.body,
            maxLines = if (expanded) Int.MAX_VALUE else collapsedMaxLines,
            overflow = TextOverflow.Ellipsis,
            softWrap = true,
        )
        TextButton(onClick = { expanded = !expanded }, modifier = Modifier.heightIn(min = 48.dp)) {
            Text(if (expanded) "收起" else "展开查看", style = PreviewTokens.Type.caption, color = PreviewTokens.Palette.brand)
        }
    }
}

@Composable
fun ConfidenceBar(value: Double, tone: StatusTone, modifier: Modifier = Modifier) {
    val p = PreviewTokens.Palette
    val color = when (tone) {
        StatusTone.OK -> p.ok
        StatusTone.WARN -> p.warn
        StatusTone.DANGER -> p.danger
        else -> p.brand
    }
    LinearProgressIndicator(
        progress = { value.coerceIn(0.0, 1.0).toFloat() },
        modifier = modifier.fillMaxWidth().heightIn(min = 6.dp).clip(RoundedCornerShape(PreviewTokens.Radius.pill)),
        color = color,
        trackColor = p.neutralBg,
    )
}

/** 自绘叶片线稿：原创路径，含主脉与侧脉，不依赖图片库或 emoji。 */
@Composable
fun LeafLineArt(modifier: Modifier = Modifier, color: Color = PreviewTokens.Palette.brand, strokeWidth: Dp = 2.5.dp) {
    Canvas(modifier) {
        val w = size.width
        val h = size.height
        val sw = strokeWidth.toPx()
        val outline = Path().apply {
            moveTo(w * 0.5f, h * 0.03f)
            cubicTo(w * 0.94f, h * 0.26f, w * 0.88f, h * 0.76f, w * 0.5f, h * 0.97f)
            cubicTo(w * 0.12f, h * 0.76f, w * 0.06f, h * 0.26f, w * 0.5f, h * 0.03f)
            close()
        }
        drawPath(outline, color, style = Stroke(width = sw, cap = StrokeCap.Round))
        drawLine(color, Offset(w * 0.5f, h * 0.07f), Offset(w * 0.5f, h * 0.93f), strokeWidth = sw * 0.8f, cap = StrokeCap.Round)
        for (i in 1..4) {
            val t = i / 5f
            val y = h * (0.14f + 0.66f * t)
            val spread = w * 0.31f * (1f - t * 0.28f)
            val lift = h * 0.13f * (1f - t * 0.35f)
            drawPath(
                Path().apply {
                    moveTo(w * 0.5f, y)
                    quadraticTo(w * 0.5f + spread * 0.55f, y - lift * 0.25f, w * 0.5f + spread, y - lift)
                },
                color, style = Stroke(width = sw * 0.5f, cap = StrokeCap.Round),
            )
            drawPath(
                Path().apply {
                    moveTo(w * 0.5f, y)
                    quadraticTo(w * 0.5f - spread * 0.55f, y - lift * 0.25f, w * 0.5f - spread, y - lift)
                },
                color, style = Stroke(width = sw * 0.5f, cap = StrokeCap.Round),
            )
        }
    }
}

/** 一行口径说明：新旧记录共用同一位置，文字由调用方按结果来源给出。 */
@Composable
fun DemoNotice(
    text: String = "结果由本机模型生成，照片不会上传 · 不能替代专业诊断",
    modifier: Modifier = Modifier,
) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        Icon(
            Icons.Filled.Info,
            contentDescription = null,
            modifier = Modifier.size(16.dp),
            tint = PreviewTokens.Palette.inkSoft,
        )
        Spacer(Modifier.size(PreviewTokens.Space.xs))
        Text(
            text,
            style = PreviewTokens.Type.caption,
            color = PreviewTokens.Palette.inkSoft,
            softWrap = true,
        )
    }
}

fun formatDemoTime(createdAt: Long): String =
    SimpleDateFormat("MM-dd HH:mm", Locale.getDefault()).format(Date(createdAt))

internal val PreviewTab.icon: ImageVector
    get() = when (this) {
        PreviewTab.RECOGNIZE -> Icons.Filled.PhotoCamera
        PreviewTab.ATLAS -> Icons.Filled.GridOn
        PreviewTab.RECORDS -> Icons.Filled.History
        PreviewTab.MINE -> Icons.Filled.PersonOutline
    }
