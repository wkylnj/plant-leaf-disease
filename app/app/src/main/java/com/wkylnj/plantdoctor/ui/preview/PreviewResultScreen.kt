package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

/** 结果页：区分本机模型结果与旧演示记录，失败与保存失败各有恢复入口。 */
@Composable
fun PreviewResultScreen(
    outcome: DemoOutcome,
    photoSource: PhotoSource?,
    onBack: () -> Unit,
    onHistory: () -> Unit,
    onRetry: () -> Unit,
    onRetrySave: () -> Unit,
    onRecognizeAgain: () -> Unit,
    onChangeScenario: () -> Unit,
    record: DemoRecord?,
    onFeedback: (String) -> Unit,
    onRetake: () -> Unit,
    onHelp: (PreviewHelpTopic) -> Unit,
    isSpeaking: Boolean,
    onStopSpeaking: () -> Unit,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space

    LeafScaffold(scrollable = false) {
        PageEnter(Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState())) {
            Column(verticalArrangement = Arrangement.spacedBy(s.card)) {
                BackHeader("识别结果", onBack, "在本机运行，照片不上传", trailing = {
                    if (outcome !is DemoOutcome.Processing) {
                        TextButton(onClick = onHistory, modifier = Modifier.heightIn(min = 48.dp)) {
                            Text("历史", style = PreviewTokens.Type.body)
                        }
                    }
                })

                when (val state = outcome) {
                    DemoOutcome.Processing -> GlassCard(radius = PreviewTokens.Radius.lg) {
                        Column(Modifier.fillMaxWidth().padding(s.page), horizontalAlignment = Alignment.CenterHorizontally) {
                            CircularProgressIndicator(color = p.brand)
                            Spacer(Modifier.size(s.inner))
                            Text("正在本机识别…", style = PreviewTokens.Type.subtitle)
                            Text("先检查照片中是否有叶片，再识别病害。照片不会上传。",
                                style = PreviewTokens.Type.caption, color = p.inkSoft, textAlign = TextAlign.Center)
                        }
                    }

                    DemoOutcome.NonLeaf -> GlassCard(modifier = Modifier.fillMaxWidth()) {
                        EmptyState(Icons.Filled.Info, "未识别到叶片", "这张照片未进行病害识别，也没有保存到历史。请换一张以植物叶片为主体的照片。")
                        LeafButton("返回预览换图", onChangeScenario, modifier = Modifier.fillMaxWidth())
                    }

                    is DemoOutcome.RecognitionFailed -> GlassCard(modifier = Modifier.fillMaxWidth()) {
                        EmptyState(Icons.Filled.ErrorOutline, "识别失败", state.message)
                        LeafButton("重试识别", onRetry, icon = Icons.Filled.Refresh, modifier = Modifier.fillMaxWidth())
                        LeafButton("返回预览换一张图片", onChangeScenario, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
                        LeafButton("查看问题帮助", { onHelp(PreviewHelpTopic.RESULTS) }, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
                    }

                    DemoOutcome.Idle -> GlassCard(modifier = Modifier.fillMaxWidth()) {
                        EmptyState(Icons.Filled.ErrorOutline, "暂无待展示结果", "返回预览后再次开始识别。", "返回预览", onChangeScenario)
                    }

                    is DemoOutcome.Ready -> {
                        val result = state.result
                        ResultSummary(result)
                        if (result.status == ResultStatus.LOW_CONFIDENCE) {
                            GlassCard(modifier = Modifier.fillMaxWidth()) {
                                StatusPill("建议复核", StatusTone.WARN)
                                Spacer(Modifier.size(s.sm))
                                Text("这次的最高分类把握偏低", style = PreviewTokens.Type.subtitle)
                                Spacer(Modifier.size(s.xs))
                                Text("可以重拍一张更清楚的叶片，或请农技人员现场核对。分类模型只给出整张照片最可能的类别，不定位病斑，也不判断严重程度；不要仅凭结果决定用药。",
                                    style = PreviewTokens.Type.body, color = p.inkSoft, softWrap = true)
                                Spacer(Modifier.size(s.inner))
                                LeafButton("重新拍照", onRetake, icon = Icons.Filled.PhotoCamera, modifier = Modifier.fillMaxWidth())
                            }
                        }
                        ResultCandidates(result) { onHelp(PreviewHelpTopic.RESULTS) }
                        ResultEvidence(result)
                        ResultPhoto(photoSource)
                        ResultSaveCard(state, record, onRetrySave, onFeedback) { onHelp(PreviewHelpTopic.STORAGE) }
                        Row(horizontalArrangement = Arrangement.spacedBy(s.sm)) {
                            LeafButton("再识别一张", onRecognizeAgain, modifier = Modifier.weight(1f))
                            LeafButton("查看历史", onHistory, style = LeafButtonStyle.SECONDARY, modifier = Modifier.weight(1f))
                        }
                        LeafButton("返回预览换一张图片", onChangeScenario, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
                    }
                }
            }
        }
        if (isSpeaking) {
            Spacer(Modifier.size(s.sm))
            LeafButton("停止朗读", onStopSpeaking, style = LeafButtonStyle.SECONDARY, modifier = Modifier.fillMaxWidth())
        }
    }
}

@Composable
private fun ResultSummary(result: DemoResult) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val tone = when (result.status) {
        ResultStatus.HEALTHY -> StatusTone.OK
        ResultStatus.LOW_CONFIDENCE -> StatusTone.WARN
        ResultStatus.SUSPECTED -> StatusTone.WARN
    }
    GlassCard(modifier = Modifier.fillMaxWidth(), radius = PreviewTokens.Radius.lg, padding = s.page) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(s.sm)) {
            StatusPill(result.status.label, tone)
            StatusPill(result.sourceLabel, StatusTone.NEUTRAL)
        }
        Spacer(Modifier.size(s.sm))
        ResultClassHeader(result)
        Text("作物：${result.crop}", style = PreviewTokens.Type.body, color = p.inkSoft)
        Spacer(Modifier.size(s.inner))
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(result.scoreCaption, style = PreviewTokens.Type.body, color = p.inkSoft, modifier = Modifier.weight(1f))
            Text(scoreLabel(result.confidence), style = PreviewTokens.Type.subtitle, color = p.ink)
        }
        Spacer(Modifier.size(s.xs))
        ConfidenceBar(result.confidence, tone)
        Spacer(Modifier.size(s.sm))
        Text(
            if (result.isModelResult) "这是模型对整张照片中候选类别的相对把握，不是田间准确率，也不是确诊概率。"
            else "这条是旧演示记录，分数由当时的演示场景预设，与这张照片无关。",
            style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true,
        )
    }
}

/** 病名 + 该类别的示例照片，让「这是哪个病」有具体模样可对。 */
@Composable
private fun ResultClassHeader(result: DemoResult) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val photo = AtlasPhotos.forClass(result.crop, result.disease)
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
            Text(result.disease, style = PreviewTokens.Type.display, color = p.ink, softWrap = true)
            if (photo != null) {
                Text("右侧是该类别的公开数据集示例照片，不是这张叶子，也不代表这张叶子上的病斑位置。",
                    style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
            }
        }
        if (photo != null) {
            Spacer(Modifier.size(s.inner))
            Image(
                painter = painterResource(photo),
                contentDescription = "${result.disease} 示例照片",
                contentScale = ContentScale.Crop,
                modifier = Modifier.size(88.dp)
                    .clip(RoundedCornerShape(PreviewTokens.Radius.sm))
                    .background(p.neutralBg),
            )
        }
    }
}

@Composable
private fun ResultCandidates(result: DemoResult, onExplain: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    GlassCard(modifier = Modifier.fillMaxWidth()) {
        Text("候选类别", style = PreviewTokens.Type.subtitle)
        Spacer(Modifier.size(s.xs))
        Text(
            if (result.isModelResult) "模型输出的前三个类别及其分数，按分数从高到低排列。"
            else "旧演示记录里预设的三个候选类别。",
            style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true,
        )
        Spacer(Modifier.size(s.sm))
        result.candidates.take(3).forEachIndexed { index, candidate ->
            if (index != 0) HorizontalDivider(color = p.line)
            Row(Modifier.fillMaxWidth().padding(vertical = s.sm), verticalAlignment = Alignment.CenterVertically) {
                Text("${index + 1}. ${candidate.name}", style = PreviewTokens.Type.body,
                    modifier = Modifier.weight(1f), softWrap = true)
                Spacer(Modifier.size(s.sm))
                Text(scoreLabel(candidate.confidence), style = PreviewTokens.Type.caption, color = if (index == 0) p.brand else p.inkSoft)
            }
        }
        LeafButton("如何阅读结果", onExplain, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
    }
}

/**
 * 证据卡：模型是本机哪一份、耗时怎么算。
 *
 * 旧演示记录没有推理证据，说明文字必须留在「演示」口径里，不能变成真实识别。
 */
@Composable
private fun ResultEvidence(result: DemoResult) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val evidence = result.inference
    GlassCard(modifier = Modifier.fillMaxWidth()) {
        if (evidence == null) {
            Text("这次结果的来历", style = PreviewTokens.Type.subtitle)
            Spacer(Modifier.size(s.xs))
            Text("这条结果是旧演示记录：当时按选定的演示场景给出固定结果，没有运行模型，也没有这张照片的推理数据。",
                style = PreviewTokens.Type.body, color = p.inkSoft, softWrap = true)
            Spacer(Modifier.size(s.inner))
            Text(result.symptomTitle, style = PreviewTokens.Type.subtitle, color = p.inkSoft)
            Spacer(Modifier.size(s.xs))
            ExpandableText(result.symptoms.substringBefore("此段为固定科普示例文本"))
            Spacer(Modifier.size(s.xs))
            Text("以上为旧演示记录里的固定文本，不是对这张照片的观察。",
                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
        } else {
            Text("识别信息", style = PreviewTokens.Type.subtitle)
            Spacer(Modifier.size(s.xs))
            ValueRow("模型", evidence.modelName)
            ValueRow("模型版本", evidence.modelId)
            ValueRow("推理耗时", "${evidence.inferenceMs} ms")
            ValueRow("端到端", "${evidence.elapsedMs} ms")
            Spacer(Modifier.size(s.sm))
            Text("端到端包含读取图片、缩放预处理和推理，不含首次加载模型，也不含保存到本机的时间。以上为本机 CPU 实测值，不同机型会有差别。",
                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
            Spacer(Modifier.size(s.inner))
            Text("分类模型只给出整张照片最可能的类别：不定位病斑、不评估严重程度，也不判断剩余叶片是否健康。结果仅供参考，重要判断请找植保人员复核。",
                style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
        }
    }
}

@Composable
private fun ValueRow(label: String, value: String) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Row(Modifier.fillMaxWidth().padding(vertical = s.xs), verticalAlignment = Alignment.Top) {
        Text(label, style = PreviewTokens.Type.caption, color = p.inkSoft, modifier = Modifier.weight(1f))
        Spacer(Modifier.size(s.sm))
        Text(value, style = PreviewTokens.Type.caption, color = p.ink, softWrap = true, textAlign = TextAlign.End)
    }
}

@Composable
private fun ResultPhoto(source: PhotoSource?) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val photoState by rememberDecodedPhoto(source)
    var showFullPhoto by rememberSaveable(source) { mutableStateOf(false) }
    GlassCard(modifier = Modifier.fillMaxWidth()) {
        Text("本次选择的图片", style = PreviewTokens.Type.subtitle)
        Spacer(Modifier.size(s.xs))
        Text("只显示输入图像，未标记病斑或判断严重程度。", style = PreviewTokens.Type.caption, color = p.inkSoft)
        Spacer(Modifier.size(s.inner))
        Box(Modifier.fillMaxWidth().aspectRatio(16f / 9f).background(p.neutralBg), contentAlignment = Alignment.Center) {
            when (val state = photoState) {
                PhotoLoadState.Loading -> CircularProgressIndicator(color = p.brand, modifier = Modifier.size(24.dp))
                is PhotoLoadState.BitmapReady, PhotoLoadState.SampleReady -> PhotoContent(state, "本次选择的图片")
                else -> Text("图片暂不可查看", style = PreviewTokens.Type.body, color = p.inkSoft, textAlign = TextAlign.Center)
            }
        }
        if (photoState.canDisplayPhoto) LeafButton("查看完整图片", { showFullPhoto = true }, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
    }
    if (showFullPhoto && photoState.canDisplayPhoto) PreviewFullPhotoDialog(photoState) { showFullPhoto = false }
}

@Composable
private fun ResultSaveCard(
    state: DemoOutcome.Ready,
    record: DemoRecord?,
    onRetrySave: () -> Unit,
    onFeedback: (String) -> Unit,
    onStorageHelp: () -> Unit,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val message = when {
        state.deleted -> "已从本机历史删除"
        state.saving -> "正在保存到本机…"
        state.saved -> "已保存，可在本机历史中查看或删除"
        else -> state.saveError ?: "尚未保存到本机。"
    }
    val color = when {
        state.saved -> p.ok
        state.deleted || state.saving -> p.inkSoft
        else -> p.danger
    }
    GlassCard(modifier = Modifier.fillMaxWidth(), padding = s.inner) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (state.saving) {
                CircularProgressIndicator(Modifier.size(20.dp), color = p.brand, strokeWidth = 2.dp)
            } else {
                val icon = if (state.saved) Icons.Filled.CheckCircle else if (state.deleted) Icons.Filled.Info else Icons.Filled.ErrorOutline
                Icon(icon, contentDescription = null, modifier = Modifier.size(20.dp), tint = color)
            }
            Spacer(Modifier.size(s.sm))
            Text(message, style = PreviewTokens.Type.body, color = color, modifier = Modifier.weight(1f))
        }
        if (!state.saving && !state.saved && !state.deleted) {
            Spacer(Modifier.size(s.sm))
            LeafButton("重试保存", onRetrySave, style = LeafButtonStyle.SECONDARY, modifier = Modifier.fillMaxWidth())
            LeafButton("查看保存帮助", onStorageHelp, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
        }
        if (state.saved && record != null) {
            LeafButton(if (record.feedback == null) "反馈这次结果" else "修改反馈", { onFeedback(record.id) },
                style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
        }
    }
}

private fun scoreLabel(confidence: Double): String = "${(confidence * 100).roundToInt()}%"
