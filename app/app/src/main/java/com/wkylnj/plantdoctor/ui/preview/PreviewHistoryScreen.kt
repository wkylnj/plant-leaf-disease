package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import java.time.LocalDate
import java.time.ZoneId
import kotlin.math.roundToInt

private enum class HistoryPicker { CROP, PERIOD }
private data class HistoryChoice(val key: String, val label: String)

/**
 * 记录 Tab 根：照片优先的日期相册列表。搜索、筛选、滚动位置和弹窗状态由外层
 * SaveableStateProvider 保留，从详情返回或切换 Tab 再回来都不重置。
 */
@Composable
fun PreviewHistoryScreen(
    records: List<DemoRecord>,
    onOpenDetail: (String) -> Unit,
    onGoHome: () -> Unit,
    onDelete: (String) -> Unit,
    loading: Boolean,
    error: String?,
    busy: Boolean,
    onRetry: () -> Unit,
    onClear: () -> Unit,
    bottomInset: Dp = 0.dp,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val listState = rememberLazyListState()
    val focus = LocalFocusManager.current
    var keyword by rememberSaveable { mutableStateOf("") }
    var crop by rememberSaveable { mutableStateOf<String?>(null) }
    var periodKey by rememberSaveable { mutableStateOf(PreviewHistoryPeriod.ALL.name) }
    var picker by remember { mutableStateOf<HistoryPicker?>(null) }
    var pendingDelete by rememberSaveable { mutableStateOf<String?>(null) }
    var pendingClear by rememberSaveable { mutableStateOf(false) }
    val period = PreviewHistoryPeriod.entries.firstOrNull { it.name == periodKey } ?: PreviewHistoryPeriod.ALL
    val filter = PreviewHistoryFilter(keyword, crop, period)
    val zone = ZoneId.systemDefault()
    val today: LocalDate = LocalDate.now(zone)
    val matching = remember(records, filter, today, zone) { filter.matching(records, today, zone) }
    val days = remember(matching, today, zone) { groupHistoryByDay(matching, today, zone) }
    val resetFilters = {
        keyword = ""
        crop = null
        periodKey = PreviewHistoryPeriod.ALL.name
        focus.clearFocus()
        listState.requestScrollToItem(0)
    }

    LeafRootPage(
        title = "记录", listState = listState, bottomInset = bottomInset,
        subtitle = when {
            loading -> "正在读取本机记录…"
            error != null -> "本机记录暂不可读"
            else -> "${records.size} 条记录，保存在本机"
        },
        actions = { shown ->
            if (!loading && error == null) {
                TextButton(enabled = shown && !busy, onClick = { focus.clearFocus(); pendingClear = true }) {
                    Text("清空", style = PreviewTokens.Type.caption, color = p.inkSoft)
                }
            }
        },
    ) {
        if (!loading && error == null && (records.isNotEmpty() || filter.active)) {
            item("filters") {
                Column(Modifier.fillMaxWidth()) {
                    LeafSearchField(keyword, { next ->
                        val limited = next.take(100)
                        val changed = !keyword.trim().equals(limited.trim(), ignoreCase = true)
                        keyword = limited
                        if (changed) listState.requestScrollToItem(0)
                    }, "搜索作物或结果")
                    Spacer(Modifier.size(s.sm))
                    val pickCrop = { focus.clearFocus(); picker = HistoryPicker.CROP }
                    val pickPeriod = { focus.clearFocus(); picker = HistoryPicker.PERIOD }
                    if (LocalDensity.current.fontScale >= 1.5f) {
                        HistoryFilterButton(crop ?: "全部作物", pickCrop, Modifier.fillMaxWidth())
                        HistoryFilterButton(period.label, pickPeriod, Modifier.fillMaxWidth())
                    } else {
                        Row(horizontalArrangement = Arrangement.spacedBy(s.sm)) {
                            HistoryFilterButton(crop ?: "全部作物", pickCrop, Modifier.weight(1f))
                            HistoryFilterButton(period.label, pickPeriod, Modifier.weight(1f))
                        }
                    }
                    if (filter.active) {
                        LeafButton("重置筛选", resetFilters, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
                    }
                    Spacer(Modifier.size(s.sm))
                    LeafHairline()
                }
            }
            if (filter.active) item("count") {
                Text("找到 ${matching.size} 条记录", style = PreviewTokens.Type.caption, color = p.inkSoft,
                    modifier = Modifier.padding(vertical = s.sm))
            }
        }

        when {
            loading -> item("loading") {
                Box(Modifier.fillMaxWidth().padding(vertical = 48.dp), contentAlignment = Alignment.Center) {
                    CircularProgressIndicator(color = p.brand)
                }
            }
            error != null -> item("error") {
                Column(Modifier.fillMaxWidth().padding(vertical = s.cardGap)) {
                    Text(error, style = PreviewTokens.Type.body, color = p.danger)
                    TextButton(onClick = onRetry) { Text("重新读取", style = PreviewTokens.Type.caption, color = p.brand) }
                }
            }
            records.isEmpty() -> item("empty") {
                Column(Modifier.fillMaxWidth().padding(vertical = s.cardGap)) {
                    Text("还没有识别记录。", style = PreviewTokens.Type.body, color = p.inkSoft)
                    TextButton(onClick = onGoHome) { Text("去识别", style = PreviewTokens.Type.caption, color = p.brand) }
                }
            }
            matching.isEmpty() -> item("no-match") {
                Column(Modifier.fillMaxWidth().padding(vertical = s.cardGap)) {
                    Text("没有匹配结果。", style = PreviewTokens.Type.body, color = p.inkSoft)
                    TextButton(onClick = resetFilters) { Text("重置筛选", style = PreviewTokens.Type.caption, color = p.brand) }
                }
            }
            else -> days.forEach { day ->
                item(key = "day-${day.key}") {
                    Row(
                        Modifier.fillMaxWidth().padding(top = s.section, bottom = s.inner),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(day.label, style = PreviewTokens.Type.subtitle, color = p.ink, modifier = Modifier.weight(1f))
                        Text("${day.records.size} 条", style = PreviewTokens.Type.caption, color = p.inkSoft)
                    }
                    LeafHairline()
                }
                items(day.records, key = { "record-${it.id}" }) { record ->
                    HistoryRow(record, busy, onOpen = {
                        focus.clearFocus()
                        onOpenDetail(record.id)
                    }, onDelete = {
                        focus.clearFocus()
                        pendingDelete = record.id
                    })
                }
            }
        }
    }

    when (picker) {
        HistoryPicker.CROP -> HistoryChoiceDialog("按作物筛选",
            listOf(HistoryChoice("", "全部作物")) + SupportCatalog.crops.map { HistoryChoice(it.name, it.name) },
            selected = crop.orEmpty(), onDismiss = { picker = null }) {
            val next = it.ifEmpty { null }
            if (crop != next) { crop = next; listState.requestScrollToItem(0) }
            picker = null
        }
        HistoryPicker.PERIOD -> HistoryChoiceDialog("按日期筛选",
            PreviewHistoryPeriod.entries.map { HistoryChoice(it.name, it.label) },
            selected = period.name, onDismiss = { picker = null }) {
            if (periodKey != it) { periodKey = it; listState.requestScrollToItem(0) }
            picker = null
        }
        null -> Unit
    }
    pendingDelete?.let { id ->
        AlertDialog(
            onDismissRequest = { pendingDelete = null },
            title = { Text("删除这条记录？") },
            text = { Text("将删除记录、反馈和保存的照片副本，系统相册原图不受影响。") },
            dismissButton = { TextButton(onClick = { pendingDelete = null }) { Text("取消") } },
            confirmButton = {
                TextButton(enabled = !busy, onClick = { pendingDelete = null; onDelete(id) }) { Text("删除", color = p.danger) }
            },
        )
    }
    if (pendingClear) {
        AlertDialog(
            onDismissRequest = { pendingClear = false },
            title = { Text("删除全部历史？") },
            text = { Text("将删除本机的全部 ${records.size} 条记录、照片副本和反馈，包括当前未显示的记录。系统相册原图不受影响。") },
            dismissButton = { TextButton(onClick = { pendingClear = false }) { Text("取消") } },
            confirmButton = {
                TextButton(enabled = !busy, onClick = { pendingClear = false; onClear() }) { Text("删除全部", color = p.danger) }
            },
        )
    }
}

@Composable
private fun HistoryFilterButton(label: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    TextButton(onClick = onClick, modifier = modifier.heightIn(min = PreviewTokens.Space.touchMin)) {
        Text(label, style = PreviewTokens.Type.body, color = PreviewTokens.Palette.inkSoft)
        Spacer(Modifier.size(PreviewTokens.Space.xs))
        Icon(Icons.Filled.ChevronRight, contentDescription = null, tint = PreviewTokens.Palette.inkSoft,
            modifier = Modifier.size(PreviewTokens.Layout.icon).rotate(90f))
    }
}

@Composable
private fun HistoryRow(record: DemoRecord, busy: Boolean, onOpen: () -> Unit, onDelete: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Column(Modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth().clickable(role = Role.Button, onClickLabel = "查看记录", onClick = onOpen)
                .padding(vertical = s.inner),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            RecordPhoto(record, Modifier.size(PreviewTokens.Layout.recordThumbnail)
                .clip(RoundedCornerShape(PreviewTokens.Radius.sm)), ContentScale.Crop, maxEdge = 240)
            Spacer(Modifier.size(s.cardGap))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
                Text(record.result.disease, style = PreviewTokens.Type.subtitle, color = p.ink, softWrap = true)
                Text(
                    "${record.result.crop}  ${record.result.scoreCaption} ${(record.result.confidence * 100).roundToInt()}%",
                    style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true,
                )
                Text(
                    "${formatDemoTime(record.createdAt).substringAfter(' ')} · ${record.result.sourceLabel}",
                    style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true,
                )
                if (record.feedback != null) Text("已反馈", style = PreviewTokens.Type.caption, color = p.brand)
            }
            IconButton(enabled = !busy, onClick = onDelete, modifier = Modifier.size(s.touchMin)) {
                Icon(Icons.Filled.DeleteOutline, contentDescription = "删除记录", tint = p.inkSoft,
                    modifier = Modifier.size(PreviewTokens.Layout.icon))
            }
        }
        LeafHairline(Modifier.padding(start = PreviewTokens.Layout.recordThumbnail + s.cardGap))
    }
}

@Composable
private fun HistoryChoiceDialog(
    title: String,
    choices: List<HistoryChoice>,
    selected: String,
    onDismiss: () -> Unit,
    onSelect: (String) -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = {
            LazyColumn(Modifier.fillMaxWidth().heightIn(max = 320.dp).selectableGroup()) {
                items(choices, key = { it.key }) { choice ->
                    val checked = selected == choice.key
                    Row(
                        Modifier.fillMaxWidth().heightIn(min = PreviewTokens.Space.touchMin)
                            .selectable(selected = checked, onClick = { onSelect(choice.key) }, role = Role.RadioButton),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(selected = checked, onClick = null)
                        Spacer(Modifier.size(PreviewTokens.Space.sm))
                        Text(choice.label, style = PreviewTokens.Type.body)
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("取消") } },
    )
}
