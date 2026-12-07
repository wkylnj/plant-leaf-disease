package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

/** P06 支持范围：随包模型的 38 类中文清单与识别边界。 */
@Composable
fun PreviewSupportScreen(onBack: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space

    LeafScaffold {
        PageEnter {
            Column(verticalArrangement = Arrangement.spacedBy(s.card)) {
                BackHeader("支持的作物", onBack, "随包模型的 ${SupportCatalog.totalClasses} 个类别")

                GlassCard(radius = PreviewTokens.Radius.md) {
                    Text("能识别什么", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text("随包模型覆盖 ${SupportCatalog.crops.size} 种作物、共 ${SupportCatalog.totalClasses} 个类别，含健康叶片与若干病害。", style = PreviewTokens.Type.body, softWrap = true)
                    Spacer(Modifier.size(s.sm))
                    Text("不能做什么", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text("不承诺任意作物、任意病害；超出清单的照片会被归到最接近的类别。模型只输出整张照片最可能的类别，不标病斑位置、不评估严重程度，也不针对田间拍摄给出准确率承诺。", style = PreviewTokens.Type.body, softWrap = true)
                }

                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text("按作物分组", style = PreviewTokens.Type.subtitle, modifier = Modifier.weight(1f))
                    StatusPill("${SupportCatalog.totalClasses} 类", StatusTone.BRAND)
                }

                SupportCatalog.crops.forEach { crop ->
                    GlassCard(radius = PreviewTokens.Radius.md, padding = 12.dp) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(crop.name, style = PreviewTokens.Type.subtitle, modifier = Modifier.weight(1f))
                            Text("${crop.classes.size} 类", style = PreviewTokens.Type.caption, color = p.inkSoft)
                        }
                        Spacer(Modifier.size(s.sm))
                        crop.classes.chunked(2).forEach { pair ->
                            Row(Modifier.fillMaxWidth().padding(vertical = 2.dp)) {
                                pair.forEach { label ->
                                    Text("· $label", style = PreviewTokens.Type.caption, color = p.ink, softWrap = true, modifier = Modifier.weight(1f))
                                }
                            }
                        }
                    }
                }

                GlassCard(radius = PreviewTokens.Radius.md, padding = 12.dp) {
                    Row(verticalAlignment = Alignment.Top) {
                        Icon(Icons.Filled.Info, contentDescription = null, modifier = Modifier.size(18.dp), tint = p.brand)
                        Spacer(Modifier.size(s.sm))
                        Column(Modifier.weight(1f)) {
                            Text("使用边界", style = PreviewTokens.Type.subtitle)
                            Spacer(Modifier.size(s.xs))
                            Text("仅适用于清晰叶片照片；非叶片、严重遮挡或弱光拍摄不在当前类别范围内。", style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                            Spacer(Modifier.size(s.xs))
                            Text("本清单与随包模型的类别文件一致，取自 PlantVillage 公开数据集。", style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                        }
                    }
                }
            }
        }
    }
}
