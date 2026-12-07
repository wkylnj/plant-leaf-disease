package com.wkylnj.plantdoctor.ui.preview

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

/**
 * 纠错反馈：只写本机记录。可仅标记识别有误，也可选择支持清单中的作物与类别。
 * 三步在同一弹层内推进，系统返回逐级退回。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PreviewFeedbackSheet(
    record: DemoRecord,
    saving: Boolean,
    error: String?,
    onDismiss: () -> Unit,
    onSubmit: (String?, String?) -> Unit,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val existing = record.feedback
    var step by remember { mutableIntStateOf(0) }
    var crop by remember { mutableStateOf(existing?.correctedCrop) }
    var disease by remember { mutableStateOf(existing?.correctedDisease) }

    BackHandler(enabled = step > 0) { step -= 1 }

    ModalBottomSheet(
        onDismissRequest = { if (!saving) onDismiss() },
        sheetState = sheetState,
        containerColor = p.cardSolid,
    ) {
        Column(
            Modifier
                .fillMaxWidth()
                .padding(horizontal = s.page)
                .padding(bottom = s.lg),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (step > 0) {
                    TextButton(onClick = { step -= 1 }, enabled = !saving, modifier = Modifier.heightIn(min = 48.dp)) {
                        Text("返回", style = PreviewTokens.Type.body)
                    }
                }
                Column(Modifier.weight(1f)) {
                    Text(
                        when (step) {
                            0 -> "这次识别结果正确吗"
                            1 -> "选择正确作物"
                            else -> "选择正确类别"
                        },
                        style = PreviewTokens.Type.subtitle,
                        color = p.ink,
                    )
                    Text(
                        "原预测：${record.result.crop} · ${record.result.disease}",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                }
            }

            Spacer(Modifier.size(s.sm))

            when (step) {
                0 -> {
                    Text(
                        "反馈只保存在这台手机，不会上传服务器，也不会自动参与模型训练。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                    Spacer(Modifier.size(s.inner))
                    LeafButton(
                        "知道正确类别，去选择",
                        onClick = { step = 1 },
                        enabled = !saving,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Spacer(Modifier.size(s.sm))
                    LeafButton(
                        if (existing?.correctedCrop == null && existing != null) "重新提交：识别有误" else "不知道类别，仅报告识别有误",
                        onClick = { crop = null; disease = null; onSubmit(null, null) },
                        style = LeafButtonStyle.SECONDARY,
                        enabled = !saving,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Spacer(Modifier.size(s.xs))
                    LeafButton("取消", onClick = onDismiss, style = LeafButtonStyle.TEXT, enabled = !saving, modifier = Modifier.fillMaxWidth())
                }

                1 -> {
                    LazyColumn(Modifier.fillMaxWidth().heightIn(max = 420.dp)) {
                        items(SupportCatalog.crops, key = { it.name }) { item ->
                            Row(
                                Modifier
                                    .fillMaxWidth()
                                    .clickable(enabled = !saving) {
                                        crop = item.name
                                        disease = null
                                        step = 2
                                    }
                                    .heightIn(min = 48.dp)
                                    .padding(vertical = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(item.name, style = PreviewTokens.Type.body, modifier = Modifier.weight(1f))
                                Text(
                                    "${item.classes.size} 类",
                                    style = PreviewTokens.Type.caption,
                                    color = p.inkSoft,
                                )
                                Icon(Icons.Filled.ChevronRight, contentDescription = null, tint = p.inkSoft, modifier = Modifier.size(20.dp))
                            }
                        }
                    }
                }

                else -> {
                    val chosen = crop
                    val classes = chosen?.let { name -> SupportCatalog.crops.firstOrNull { it.name == name }?.classes }.orEmpty()
                    if (chosen != null) {
                        LazyColumn(Modifier.fillMaxWidth().heightIn(max = 420.dp)) {
                            items(classes, key = { it }) { item ->
                                Row(
                                    Modifier
                                        .fillMaxWidth()
                                        .clickable(enabled = !saving) {
                                            disease = item
                                            onSubmit(chosen, item)
                                        }
                                        .heightIn(min = 48.dp)
                                        .padding(vertical = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(item, style = PreviewTokens.Type.body, modifier = Modifier.weight(1f))
                                    if (disease == item) {
                                        StatusPill("已选", StatusTone.BRAND)
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (saving) {
                Spacer(Modifier.size(s.inner))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp, color = p.brand)
                    Spacer(Modifier.size(s.sm))
                    Text("正在保存到本机…", style = PreviewTokens.Type.caption, color = p.inkSoft)
                }
            } else if (error != null) {
                Spacer(Modifier.size(s.inner))
                Text(error, style = PreviewTokens.Type.caption, color = p.danger, softWrap = true)
            }
        }
    }
}
