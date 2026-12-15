package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** 四个根页面共用的排版。标题随滚动连续交接给顶栏，不给内容附加卡片。 */
@Composable
internal fun LeafRootPage(
    title: String,
    bottomInset: Dp,
    listState: LazyListState = rememberLazyListState(),
    subtitle: String? = null,
    actions: @Composable RowScope.(Boolean) -> Unit = { _ -> },
    content: LazyListScope.() -> Unit,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val motionEnabled = LocalPreviewMotionEnabled.current
    val appearance = remember {
        Animatable(if (motionEnabled) PreviewTokens.Motion.NAV_PAGE_START_ALPHA else 1f)
    }
    LaunchedEffect(motionEnabled) {
        if (motionEnabled) appearance.animateTo(1f, tween(PreviewTokens.Motion.NAV_PAGE))
        else appearance.snapTo(1f)
    }
    var headerHeight by remember { mutableIntStateOf(1) }
    val collapse by remember(listState) {
        derivedStateOf {
            if (listState.firstVisibleItemIndex > 0) 1f
            else (listState.firstVisibleItemScrollOffset / (headerHeight * 0.7f).coerceAtLeast(1f)).coerceIn(0f, 1f)
        }
    }
    LeafBackground {
        Box(
            Modifier.widthIn(max = PreviewTokens.Layout.readingWidth).fillMaxSize()
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .graphicsLayer { alpha = if (motionEnabled) appearance.value else 1f }
                .align(Alignment.TopCenter),
        ) {
            LazyColumn(
                state = listState,
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(
                    start = s.page, end = s.page,
                    top = PreviewTokens.Layout.compactBar,
                    bottom = s.section + bottomInset,
                ),
            ) {
                item(key = "page-title") {
                    Row(
                        Modifier.fillMaxWidth().padding(top = s.sm, bottom = s.section)
                            .onSizeChanged { headerHeight = it.height }
                            .graphicsLayer { alpha = 1f - collapse },
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
                            Text(title, style = PreviewTokens.Type.title, color = p.ink, modifier = Modifier.semantics { heading() })
                            if (subtitle != null) Text(subtitle, style = PreviewTokens.Type.caption, color = p.inkSoft)
                        }
                        Row(
                            modifier = if (collapse >= 1f) Modifier.clearAndSetSemantics {} else Modifier,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            actions(collapse < 1f)
                        }
                    }
                }
                content()
            }
            // 仅绘制，不拦截手势；读屏只读取内容中的标题，避免出现两次页名。
            Box(
                Modifier.fillMaxWidth().height(PreviewTokens.Layout.compactBar)
                    .graphicsLayer { alpha = collapse }
                    .background(p.bgTop.copy(alpha = 0.98f)).clearAndSetSemantics {},
                contentAlignment = Alignment.Center,
            ) {
                Text(title, style = PreviewTokens.Type.subtitle, color = p.ink)
            }
        }
    }
}

@Composable
internal fun LeafSearchField(value: String, onValueChange: (String) -> Unit, placeholder: String) {
    val p = PreviewTokens.Palette
    val focus = LocalFocusManager.current
    OutlinedTextField(
        value = value,
        onValueChange = onValueChange,
        placeholder = { Text(placeholder, style = PreviewTokens.Type.body, color = p.inkSoft) },
        modifier = Modifier.fillMaxWidth(),
        textStyle = PreviewTokens.Type.body,
        singleLine = true,
        shape = RoundedCornerShape(PreviewTokens.Radius.pill),
        trailingIcon = {
            if (value.isNotEmpty()) IconButton(onClick = { onValueChange("") }) {
                Icon(Icons.Filled.Close, contentDescription = "清除搜索", modifier = Modifier.size(PreviewTokens.Layout.icon))
            }
        },
        colors = OutlinedTextFieldDefaults.colors(
            focusedBorderColor = p.inkSoft,
            unfocusedBorderColor = p.line,
            focusedContainerColor = p.cardSolid,
            unfocusedContainerColor = p.card,
            cursorColor = p.brand,
        ),
        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
        keyboardActions = KeyboardActions(onSearch = { focus.clearFocus() }),
    )
}

/** 只用于同一组操作，行与行之间分隔；不把每个条目各装一张卡片。 */
@Composable
internal fun LeafGroupedSurface(content: @Composable ColumnScope.() -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = PreviewTokens.Palette.card,
        shape = RoundedCornerShape(PreviewTokens.Radius.lg),
        border = BorderStroke(PreviewTokens.Layout.hairline, PreviewTokens.Palette.line),
        shadowElevation = 0.dp,
        tonalElevation = 0.dp,
    ) {
        Column(content = content)
    }
}

@Composable
internal fun LeafHairline(modifier: Modifier = Modifier) {
    HorizontalDivider(modifier, thickness = PreviewTokens.Layout.hairline, color = PreviewTokens.Palette.line)
}

@Composable
internal fun LeafPreferenceRow(
    title: String,
    value: String? = null,
    description: String? = null,
    icon: ImageVector? = null,
    enabled: Boolean = true,
    danger: Boolean = false,
    onClick: (() -> Unit)? = null,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val largeTouch = LocalPreviewLargeTouch.current
    val tint = (if (danger) p.danger else p.ink).copy(alpha = if (enabled) 1f else 0.45f)
    Row(
        Modifier.fillMaxWidth()
            .then(if (onClick != null) Modifier.clickable(enabled = enabled, role = Role.Button, onClickLabel = title, onClick = onClick) else Modifier)
            .heightIn(min = if (largeTouch) PreviewTokens.Layout.preferenceRowLarge else PreviewTokens.Layout.preferenceRow)
            .padding(horizontal = s.cardGap, vertical = s.inner),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) {
            Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(PreviewTokens.Layout.icon))
            Spacer(Modifier.size(s.inner))
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
            Text(title, style = PreviewTokens.Type.body, color = tint)
            if (description != null) Text(description, style = PreviewTokens.Type.caption, color = p.inkSoft)
        }
        if (value != null) {
            Spacer(Modifier.size(s.sm))
            Text(value, style = PreviewTokens.Type.caption, color = p.inkSoft,
                modifier = Modifier.widthIn(max = PreviewTokens.Layout.preferenceValueWidth),
                maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
        if (onClick != null && !danger) {
            Spacer(Modifier.size(s.xs))
            Icon(Icons.Filled.ChevronRight, contentDescription = null, tint = p.inkSoft,
                modifier = Modifier.size(PreviewTokens.Layout.icon))
        }
    }
}

/**
 * 带开关的偏好行。整行可点，等同于点击开关本身，
 * 便于湿手或戴手套时不必精确点中小控件（FR-45）。
 * unavailableReason 非空时开关置灰并说明原因。
 */
@Composable
internal fun LeafSwitchRow(
    title: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    description: String? = null,
    unavailableReason: String? = null,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val largeTouch = LocalPreviewLargeTouch.current
    val enabled = unavailableReason == null
    val tint = p.ink.copy(alpha = if (enabled) 1f else 0.45f)
    val stateDescription = if (!enabled) "不可用" else if (checked) "已开启" else "已关闭"
    Row(
        Modifier.fillMaxWidth()
            .clickable(
                enabled = enabled,
                role = Role.Switch,
                onClickLabel = title,
                onClick = { onCheckedChange(!checked) },
            )
            .semantics { this.stateDescription = stateDescription }
            .heightIn(min = if (largeTouch) PreviewTokens.Layout.preferenceRowLarge else PreviewTokens.Layout.preferenceRow)
            .padding(horizontal = s.cardGap, vertical = s.inner),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
            Text(title, style = PreviewTokens.Type.body, color = tint)
            val note = unavailableReason ?: description
            if (note != null) Text(note, style = PreviewTokens.Type.caption, color = p.inkSoft)
        }
        Spacer(Modifier.size(s.sm))
        Switch(
            checked = checked && enabled,
            onCheckedChange = if (enabled) onCheckedChange else null,
            enabled = enabled,
            colors = SwitchDefaults.colors(
                checkedThumbColor = p.onPrimaryButton,
                checkedTrackColor = p.primaryButton,
                uncheckedThumbColor = p.inkSoft,
                uncheckedTrackColor = p.neutralBg,
                uncheckedBorderColor = p.line,
            ),
        )
    }
}
