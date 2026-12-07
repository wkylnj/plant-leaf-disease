package com.wkylnj.plantdoctor.ui.preview

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

/** P05 详情：只读查看，删除确认后列表立即更新并返回来源页。 */
@Composable
fun PreviewDetailScreen(
    record: DemoRecord?,
    originLabel: String,
    onBack: () -> Unit,
    onDelete: (String) -> Unit,
    onFeedback: (String) -> Unit,
    busy: Boolean,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    var confirm by remember { mutableStateOf(false) }

    BackHandler(enabled = confirm) { confirm = false }

    LeafScaffold {
        PageEnter {
            Column(verticalArrangement = Arrangement.spacedBy(s.card)) {
                BackHeader("记录详情", onBack, "来自 $originLabel")

                if (record == null) {
                    GlassCard(radius = PreviewTokens.Radius.lg) {
                        EmptyState(
                            icon = Icons.Filled.ErrorOutline,
                            title = "记录已不存在",
                            description = "这条记录可能已被删除，请返回列表查看。",
                            actionLabel = "返回",
                            onAction = onBack,
                        )
                    }
                } else {
                    GlassCard(radius = PreviewTokens.Radius.lg, padding = 0.dp) {
                        Box(
                            Modifier.fillMaxWidth().aspectRatio(4f / 3f).background(p.neutralBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            RecordPhoto(record, Modifier.fillMaxSize(), ContentScale.Fit, maxEdge = 1200)
                        }
                    }
                    DemoNotice(
                        text = if (record.result.isModelResult)
                            "结果由本机模型生成，照片没有上传 · 不能替代专业诊断"
                        else "旧演示记录：固定示例结果，没有运行模型 · 不能替代专业诊断",
                    )

                    GlassCard(radius = PreviewTokens.Radius.lg) {
                        val tone = when (record.result.status) {
                            ResultStatus.HEALTHY -> StatusTone.OK
                            ResultStatus.LOW_CONFIDENCE -> StatusTone.WARN
                            ResultStatus.SUSPECTED -> StatusTone.DANGER
                        }
                        StatusPill(record.result.status.label, tone)
                        Spacer(Modifier.size(s.sm))
                        Text(
                            record.result.disease,
                            style = PreviewTokens.Type.display,
                            softWrap = true,
                        )
                        Spacer(Modifier.size(s.xs))
                        Text("作物：${record.result.crop}", style = PreviewTokens.Type.body, color = p.inkSoft)
                        Spacer(Modifier.size(s.inner))
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                            Text(record.result.scoreCaption, style = PreviewTokens.Type.caption, color = p.inkSoft, modifier = Modifier.weight(1f))
                            Text("${(record.result.confidence * 100).roundToInt()}%", style = PreviewTokens.Type.subtitle)
                        }
                        Spacer(Modifier.size(s.xs))
                        ConfidenceBar(record.result.confidence, tone)
                        Spacer(Modifier.size(s.inner))
                        record.result.candidates.drop(1).take(2).forEach { candidate ->
                            Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                                Text(candidate.name, style = PreviewTokens.Type.caption, modifier = Modifier.weight(1f), softWrap = true)
                                Text("${(candidate.confidence * 100).roundToInt()}%", style = PreviewTokens.Type.caption, color = p.inkSoft)
                            }
                        }
                    }

                    GlassCard(radius = PreviewTokens.Radius.md) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(s.sm)) {
                            StatusPill(record.result.sourceLabel, StatusTone.NEUTRAL)
                        }
                        Spacer(Modifier.size(s.sm))
                        Text("识别时间：${formatDemoTime(record.createdAt)}", style = PreviewTokens.Type.body)
                        Spacer(Modifier.size(s.xs))
                        Text("图片来源：${record.photoKey}", style = PreviewTokens.Type.caption, color = p.inkSoft)
                        val evidence = record.result.inference
                        Spacer(Modifier.size(s.xs))
                        if (evidence == null) {
                            Text("这条是旧演示记录：当时按选定的演示场景给出固定结果，没有运行模型，也没有这张照片的推理数据。",
                                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                        } else {
                            Text("模型：${evidence.modelName}（${evidence.modelId}）", style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                            Spacer(Modifier.size(s.xs))
                            Text("推理耗时 ${evidence.inferenceMs} ms · 端到端 ${evidence.elapsedMs} ms（含读取与预处理，不含首次加载模型与保存）",
                                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                            Spacer(Modifier.size(s.xs))
                            Text("分类模型只给出整张照片最可能的类别，不定位病斑，也不评估严重程度。",
                                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                        }
                        Spacer(Modifier.size(s.xs))
                        Text("记录保存在本机应用私有目录，不随应用数据备份。", style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                    }

                    GlassCard(radius = PreviewTokens.Radius.md) {
                        Text("你的反馈", style = PreviewTokens.Type.subtitle)
                        Spacer(Modifier.size(s.xs))
                        val feedback = record.feedback
                        if (feedback == null) {
                            Text(
                                "如果这次结果不对，可以标记错误或选择正确的作物和类别。仅保存在本机，不会上传，也不会自动参与模型训练。",
                                style = PreviewTokens.Type.caption,
                                color = p.inkSoft,
                                softWrap = true,
                            )
                        } else {
                            StatusPill(if (feedback.correctedCrop == null) "已标记识别有误" else "已提交纠正", StatusTone.BRAND)
                            Spacer(Modifier.size(s.xs))
                            Text(
                                if (feedback.correctedCrop == null) "已记录：本次识别有误，未填写正确类别。"
                                else "已记录正确类别：${feedback.correctedCrop} · ${feedback.correctedDisease}",
                                style = PreviewTokens.Type.body,
                                softWrap = true,
                            )
                            Spacer(Modifier.size(s.xs))
                            Text("提交于 ${formatDemoTime(feedback.createdAt)} · 原预测保持不变", style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                        }
                        Spacer(Modifier.size(s.inner))
                        LeafButton(
                            if (feedback == null) "反馈结果" else "修改反馈",
                            onClick = { onFeedback(record.id) },
                            style = LeafButtonStyle.SECONDARY,
                            enabled = !busy,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }

                    LeafButton(
                        "删除这条记录",
                        onClick = { confirm = true },
                        style = LeafButtonStyle.DANGER,
                        enabled = !busy,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Text(
                        "删除会同时移除本机保存的记录和照片副本，系统相册中的原图不受影响。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        modifier = Modifier.fillMaxWidth(),
                        softWrap = true,
                    )
                }
            }
        }
    }

    if (confirm && record != null) {
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text("删除这条记录？") },
            text = { Text("将删除本机保存的记录与照片副本，系统相册中的原图不受影响。") },
            confirmButton = {
                TextButton(onClick = {
                    confirm = false
                    onDelete(record.id)
                }) { Text("删除", color = p.danger) }
            },
            dismissButton = { TextButton(onClick = { confirm = false }) { Text("取消") } },
        )
    }
}
