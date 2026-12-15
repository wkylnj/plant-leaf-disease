package com.wkylnj.plantdoctor.ui.preview

import android.text.format.Formatter
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** 我的没有虚构账号；占用、清理与帮助按真实用途分组。 */
@Composable
fun PreviewSettingsScreen(
    recordCount: Int?,
    storage: PreviewStorageUsage?,
    storageLoading: Boolean,
    storageError: String?,
    busy: Boolean,
    onRefresh: () -> Unit,
    onCleanCache: () -> Unit,
    onClearHistory: () -> Unit,
    onOpenHelp: () -> Unit,
    onOpenSupport: () -> Unit,
    onOpenAbout: () -> Unit,
    assist: AssistPreferences = AssistPreferences(),
    assistAvailability: AssistAvailability = AssistAvailability(),
    onShakeChange: (Boolean) -> Unit = {},
    onSpeakChange: (Boolean) -> Unit = {},
    onLargeTouchChange: (Boolean) -> Unit = {},
    appearance: AppearanceMode = AppearanceMode.SYSTEM,
    onAppearanceChange: (AppearanceMode) -> Unit = {},
    bottomInset: Dp = 0.dp,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val context = LocalContext.current
    var confirmDelete by rememberSaveable { mutableStateOf(false) }
    val actionsEnabled = !storageLoading && !busy
    val historySize = storage?.let { Formatter.formatShortFileSize(context, it.historyBytes) }
    val captureSize = storage?.let { Formatter.formatShortFileSize(context, it.clearableCaptureBytes) }
    LeafRootPage(title = "我的", bottomInset = bottomInset) {
        if (busy || storageLoading || storageError != null) {
            item("status") {
                Column(Modifier.padding(bottom = s.cardGap), verticalArrangement = Arrangement.spacedBy(s.sm)) {
                    Text(when {
                        busy -> "正在处理本机数据…"
                        storageLoading -> "正在统计占用…"
                        else -> storageError.orEmpty()
                    }, style = PreviewTokens.Type.caption, color = if (storageError != null) p.danger else p.inkSoft)
                    if (storageError != null && !busy) TextButton(onClick = onRefresh) { Text("重新读取", color = p.brand) }
                }
            }
        }
        item("storage") {
            SettingsSection("本机数据") {
                LeafPreferenceRow("识别记录", recordCount?.let { "$it 条" } ?: "暂不可用")
                LeafHairline(Modifier.padding(horizontal = s.cardGap))
                LeafPreferenceRow("历史与照片", historySize ?: "暂不可用")
                LeafHairline(Modifier.padding(horizontal = s.cardGap))
                LeafPreferenceRow("清理临时照片", value = captureSize,
                    description = "保留历史记录和相册原图", enabled = actionsEnabled, onClick = onCleanCache)
            }
        }
        item("assist") {
            SettingsSection("田间辅助") {
                LeafSwitchRow(
                    title = "摇一摇开始识别",
                    checked = assist.shakeToCapture,
                    onCheckedChange = onShakeChange,
                    description = "在识别首页晃一下手机即可拍照，无需点屏幕",
                    unavailableReason = if (assistAvailability.hasAccelerometer) null else "这台设备没有可用的运动传感器",
                )
                LeafHairline(Modifier.padding(horizontal = s.cardGap))
                LeafSwitchRow(
                    title = "朗读识别结果",
                    checked = assist.speakResult,
                    onCheckedChange = onSpeakChange,
                    description = "识别完成后用本机语音朗读结果，默认关闭",
                    unavailableReason = when (assistAvailability.hasChineseSpeech) {
                        null -> "正在检查本机中文语音…"
                        true -> null
                        false -> "本机没有已安装的离线中文语音"
                    },
                )
                LeafHairline(Modifier.padding(horizontal = s.cardGap))
                LeafSwitchRow(
                    title = "放大触控区域",
                    checked = assist.largeTouch,
                    onCheckedChange = onLargeTouchChange,
                    description = "加大按钮与列表行的高度，便于湿手或戴手套操作",
                )
            }
        }
        item("help") {
            SettingsSection("使用与帮助") {
                LeafPreferenceRow("使用帮助", onClick = onOpenHelp)
                LeafHairline(Modifier.padding(horizontal = s.cardGap))
                LeafPreferenceRow("支持的作物与类别", onClick = onOpenSupport)
                LeafHairline(Modifier.padding(horizontal = s.cardGap))
                LeafPreferenceRow("关于叶片医生", onClick = onOpenAbout)
            }
        }
        item("appearance") {
            SettingsSection("外观") {
                LeafAppearancePicker(current = appearance, onSelect = onAppearanceChange)
            }
        }
        item("delete") {
            Spacer(Modifier.size(s.inner))
            LeafGroupedSurface {
                LeafPreferenceRow("删除所有历史", danger = true, enabled = actionsEnabled,
                    onClick = { confirmDelete = true })
            }
            Text("删除本机记录、照片副本与反馈。操作前会再次确认。",
                style = PreviewTokens.Type.caption, color = p.inkSoft,
                modifier = Modifier.fillMaxWidth().padding(horizontal = s.inner, vertical = s.sm))
        }
    }
    if (confirmDelete) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text("删除所有历史？") },
            text = { Text("会删除本机保存的识别记录、照片副本和反馈，且无法恢复。系统相册里的原图不受影响。") },
            dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("取消") } },
            confirmButton = {
                TextButton(enabled = actionsEnabled, onClick = { confirmDelete = false; onClearHistory() }) {
                    Text("删除历史", color = p.danger)
                }
            },
        )
    }
}

@Composable
private fun SettingsSection(title: String, content: @Composable androidx.compose.foundation.layout.ColumnScope.() -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Column(Modifier.fillMaxWidth().padding(bottom = s.section), verticalArrangement = Arrangement.spacedBy(s.sm)) {
        Text(title, style = PreviewTokens.Type.caption, color = p.inkSoft, modifier = Modifier.padding(start = s.inner))
        LeafGroupedSurface(content)
    }
}

/** 外观三选：跟随系统／浅色／深色。整行分段可点，湿手或戴手套时不必精确点中文字。 */
@Composable
private fun LeafAppearancePicker(current: AppearanceMode, onSelect: (AppearanceMode) -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val options = listOf(
        AppearanceMode.SYSTEM to "跟随系统",
        AppearanceMode.LIGHT to "浅色",
        AppearanceMode.DARK to "深色",
    )
    Column(Modifier.fillMaxWidth().padding(horizontal = s.cardGap, vertical = s.inner),
        verticalArrangement = Arrangement.spacedBy(s.sm)) {
        Text("深色或浅色外观", style = PreviewTokens.Type.body, color = p.ink)
        Text("默认跟随系统设置，也可在这里固定。", style = PreviewTokens.Type.caption, color = p.inkSoft)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(s.sm)) {
            options.forEach { (mode, label) ->
                val selected = mode == current
                LeafButton(
                    text = label,
                    onClick = { onSelect(mode) },
                    modifier = Modifier.weight(1f),
                    style = if (selected) LeafButtonStyle.PRIMARY else LeafButtonStyle.SECONDARY,
                )
            }
        }
    }
}
