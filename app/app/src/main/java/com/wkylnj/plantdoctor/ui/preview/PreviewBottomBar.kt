package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsFocusedAsState
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBarDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import kotlin.math.roundToInt

/** 大字模式下增加底栏高度，页面为同一实际高度留出空间。 */
@Composable
internal fun previewTabBarHeight(): Dp {
    val labelHeight = with(LocalDensity.current) { PreviewTokens.Type.micro.lineHeight.toDp() }
    return maxOf(
        PreviewTokens.Space.tabBar,
        PreviewTokens.Layout.navTop + PreviewTokens.Layout.navIndicatorHeight +
            PreviewTokens.Space.xs + labelHeight + PreviewTokens.Layout.navBottom,
    )
}

/** 共用一个移动底片；图标与标签的布局尺寸不随选中状态改变。 */
@Composable
fun PreviewBottomBar(
    selected: PreviewTab,
    onSelect: (PreviewTab) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    val p = PreviewTokens.Palette
    val layout = PreviewTokens.Layout
    val motion = PreviewTokens.Motion
    val motionEnabled = LocalPreviewMotionEnabled.current
    val tabs = PreviewTab.entries
    val position by animateFloatAsState(
        targetValue = tabs.indexOf(selected).toFloat(),
        animationSpec = if (motionEnabled) spring(
            dampingRatio = motion.NAV_DAMPING,
            stiffness = motion.NAV_STIFFNESS,
            visibilityThreshold = motion.NAV_POSITION_THRESHOLD,
        ) else snap(),
        label = "bottom-tab-indicator",
    )
    Column(
        modifier.fillMaxWidth().background(p.bgTop)
            .windowInsetsPadding(NavigationBarDefaults.windowInsets),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        BoxWithConstraints(
            Modifier.widthIn(max = layout.readingWidth).fillMaxWidth().height(previewTabBarHeight()),
        ) {
            val itemWidth = maxWidth / tabs.size
            val indicatorWidth = minOf(layout.navIndicatorWidth, itemWidth)
            Box(
                Modifier.offset {
                    val index = if (motionEnabled) position.coerceIn(0f, tabs.lastIndex.toFloat())
                        else tabs.indexOf(selected).toFloat()
                    IntOffset(
                        ((itemWidth.toPx() * (index + 0.5f)) - indicatorWidth.toPx() / 2f).roundToInt(),
                        layout.navTop.roundToPx(),
                    )
                }.size(indicatorWidth, layout.navIndicatorHeight)
                    .clip(RoundedCornerShape(PreviewTokens.Radius.pill)).background(p.neutralBg)
                    .clearAndSetSemantics {},
            )
            Row(Modifier.fillMaxSize().selectableGroup()) {
                tabs.forEach { tab ->
                    val interaction = remember(tab) { MutableInteractionSource() }
                    val pressed by interaction.collectIsPressedAsState()
                    val focused by interaction.collectIsFocusedAsState()
                    val active = tab == selected
                    val tint by animateColorAsState(
                        targetValue = if (active) p.ink else p.inkSoft,
                        animationSpec = if (motionEnabled) tween(motion.NAV_TINT) else snap(),
                        label = "bottom-tab-tint",
                    )
                    val pressScale by animateFloatAsState(
                        targetValue = if (pressed && enabled && motionEnabled) motion.NAV_PRESS_SCALE else 1f,
                        animationSpec = if (motionEnabled) tween(motion.PRESS) else snap(),
                        label = "bottom-tab-press",
                    )
                    val itemShape = RoundedCornerShape(PreviewTokens.Radius.md)
                    Column(
                        Modifier.weight(1f).fillMaxHeight().clip(itemShape)
                            .then(if (focused) Modifier.border(BorderStroke(layout.hairline, p.inkSoft), itemShape) else Modifier)
                            .selectable(
                                selected = active,
                                enabled = enabled,
                                role = Role.Tab,
                                interactionSource = interaction,
                                indication = null,
                                onClick = { if (!active) onSelect(tab) },
                            )
                            .padding(top = layout.navTop)
                            .graphicsLayer {
                                val scale = if (motionEnabled) pressScale else 1f
                                scaleX = scale
                                scaleY = scale
                            },
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Box(Modifier.fillMaxWidth().height(layout.navIndicatorHeight), contentAlignment = Alignment.Center) {
                            Icon(tab.icon, contentDescription = null,
                                tint = if (motionEnabled) tint else if (active) p.ink else p.inkSoft,
                                modifier = Modifier.size(layout.actionIcon))
                        }
                        Spacer(Modifier.height(PreviewTokens.Space.xs))
                        Text(tab.label, style = PreviewTokens.Type.micro,
                            color = if (motionEnabled) tint else if (active) p.ink else p.inkSoft,
                            textAlign = TextAlign.Center, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.fillMaxWidth())
                    }
                }
            }
        }
    }
}
