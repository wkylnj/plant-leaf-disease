package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip

private data class HelpStep(val title: String, val body: String)

private val PreviewHelpTopic.title: String
    get() = when (this) {
        PreviewHelpTopic.SHOOTING -> "怎样拍清叶片"
        PreviewHelpTopic.PHOTO_INPUT -> "图片打不开怎么办"
        PreviewHelpTopic.RESULTS -> "怎样阅读识别结果"
        PreviewHelpTopic.PERMISSIONS -> "相机与相册权限"
        PreviewHelpTopic.STORAGE -> "保存、清理与删除"
    }

private val PreviewHelpTopic.steps: List<HelpStep>
    get() = when (this) {
        PreviewHelpTopic.SHOOTING -> listOf(
            HelpStep("把一片叶子拍完整", "尽量让叶缘留在画面内，避免其他叶片遮住。背景干净一点更方便观察。"),
            HelpStep("等对焦清楚再拍", "在明亮的散射光下拍摄，避开反光。拿稳手机，确认叶脉和变色处都看得清。"),
            HelpStep("先在预览中核对", "点「查看完整图片」检查叶片是否完整。不清楚就重拍，也可以从相册换一张。"),
        )
        PreviewHelpTopic.PHOTO_INPUT -> listOf(
            HelpStep("换一张能打开的本机照片", "从相册重新选择；如果照片只存在云端，请先在相册中下载到手机。云端原图没下载时，系统选择器有时会返回一张读不了的文件。"),
            HelpStep("没选照片不会开始", "取消拍照或选择时，原来选中的照片不会被替换。打不开的图片不会进入识别。"),
            HelpStep("也可以先用示例", "没有合适的照片时，可在预览页选「使用随包示例叶片」，它会照常走本机模型。"),
        )
        PreviewHelpTopic.RESULTS -> listOf(
            HelpStep("分数不是准确率", "结果的百分比是模型对候选类别的相对把握，既不是田间准确率，也不是确诊概率。模型主要在实验室图像上训练，并用一部分实拍图像做过微调，遇到没见过的拍摄条件仍可能明显下降。"),
            HelpStep("候选和示例图用来对照", "候选只是模型给出的其他可能类别，不意味着同时患多种病害；类别旁的示例照片取自公开数据集，不是你这张叶子，也不标出病斑。"),
            HelpStep("把握较低就复核", "结果页保留候选并给出重拍入口。模型只对整张照片分类，不定位病斑、不评估严重程度；重拍后仍难判断，请农技人员现场核对，不要仅凭结果用药。"),
            HelpStep("旧记录会单独标出", "升级前生成的记录没有模型推理数据，历史里会标为「旧演示记录」，分数不代表真实识别。"),
        )
        PreviewHelpTopic.PERMISSIONS -> listOf(
            HelpStep("只在拍照时请求相机权限", "如果此前拒绝，可从权限提示进入系统设置，允许相机后再拍。无需授权也能用相册或随包示例。"),
            HelpStep("只读取你选的照片", "应用通过系统选择器读取选中的图片，不会扫描整个相册，也不会上传识别图片。"),
            HelpStep("取消后可重试", "系统相机或相册打不开时，可尝试另一种方式或改用随包示例。"),
        )
        PreviewHelpTopic.STORAGE -> listOf(
            HelpStep("识别成功后自动保存", "历史中的照片副本、结果、时间和反馈只放在本机。保存失败时可在结果页重试。"),
            HelpStep("清理临时照片不会删历史", "设置会列出可清理的废弃拍照暂存；正在拍摄、预览或保存的图片不在清理范围内。"),
            HelpStep("删除历史前要确认", "删除记录会移除该记录及应用保留的图片副本。它不会删除系统相册原图，应用内没法恢复已删除的记录。"),
        )
    }

@Composable
fun PreviewHelpScreen(topic: PreviewHelpTopic, onBack: () -> Unit, onOpenSupport: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    var selected by rememberSaveable(topic) { mutableStateOf(topic.name) }
    val current = PreviewHelpTopic.valueOf(selected)
    key(current) {
        LeafScaffold {
            PageEnter {
                Column(verticalArrangement = Arrangement.spacedBy(s.card)) {
                    BackHeader("使用帮助", onBack, "拍照、结果与本地数据")
                    GlassCard(modifier = Modifier.fillMaxWidth(), radius = PreviewTokens.Radius.lg) {
                        Text(current.title, style = PreviewTokens.Type.title, color = p.ink)
                        if (current == PreviewHelpTopic.SHOOTING) {
                            Spacer(Modifier.size(s.inner))
                            Box(
                                Modifier.fillMaxWidth().aspectRatio(2.4f)
                                    .clip(RoundedCornerShape(PreviewTokens.Radius.md)).background(p.brandSoft),
                                contentAlignment = Alignment.Center,
                            ) {
                                PhotoContent(PhotoLoadState.SampleReady, "示意：画面中有完整的叶片和清晰的叶脉", modifier = Modifier.fillMaxSize().padding(s.sm))
                            }
                            Spacer(Modifier.size(s.xs))
                            Text("拍摄示意：保留完整叶缘，让叶脉清楚可见。", style = PreviewTokens.Type.caption, color = p.inkSoft)
                        }
                        current.steps.forEachIndexed { index, step ->
                            Spacer(Modifier.size(s.inner))
                            if (index != 0) {
                                HorizontalDivider(color = p.line)
                                Spacer(Modifier.size(s.inner))
                            }
                            Text("${index + 1}. ${step.title}", style = PreviewTokens.Type.subtitle, color = p.ink)
                            Spacer(Modifier.size(s.xs))
                            Text(step.body, style = PreviewTokens.Type.body, color = p.inkSoft)
                        }
                    }
                    LeafButton("返回继续", onBack, modifier = Modifier.fillMaxWidth())
                    GlassCard(modifier = Modifier.fillMaxWidth()) {
                        Text("其他帮助", style = PreviewTokens.Type.subtitle, color = p.ink)
                        PreviewHelpTopic.entries.filterNot { it == current }.forEach { item ->
                            LeafButton(item.title, { selected = item.name }, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
                        }
                        LeafButton("查看支持范围", onOpenSupport, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())
                    }
                }
            }
        }
    }
}
