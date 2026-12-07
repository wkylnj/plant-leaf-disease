package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Info
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.wkylnj.plantdoctor.BuildConfig
import com.wkylnj.plantdoctor.inference.LeafModelSpec

/** P06 关于：说明本机模型、数据只在本机、支持范围与删除方式。 */
@Composable
fun PreviewAboutScreen(recordCount: Int, onBack: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space

    LeafScaffold {
        PageEnter {
            Column(verticalArrangement = Arrangement.spacedBy(s.card)) {
                BackHeader("关于与隐私", onBack, "叶片医生 ${BuildConfig.VERSION_NAME}")

                GlassCard(radius = PreviewTokens.Radius.lg) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("识别在这台手机上完成", style = PreviewTokens.Type.subtitle, color = p.ink)
                            Spacer(Modifier.size(s.xs))
                            Text(
                                "随应用安装的 ${LeafModelSpec.NAME} 在本机运行，照片不会上传，也不需要联网。当前版本不连接任何后端服务。",
                                style = PreviewTokens.Type.caption,
                                color = p.inkSoft,
                                softWrap = true,
                            )
                        }
                        Spacer(Modifier.size(s.sm))
                        LeafLineArt(Modifier.size(56.dp), strokeWidth = 2.dp)
                    }
                }

                GlassCard(radius = PreviewTokens.Radius.md) {
                    Text("模型与它的边界", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text(
                        "模型版本 ${LeafModelSpec.ID}，共 ${SupportCatalog.totalClasses} 个类别。结果由两个网络综合得出：一个用 PlantVillage 实验室叶片图像训练，另一个在此基础上用 PlantDoc 实拍图像微调。实拍照片的识别因此明显改善，但光照、背景和角度不同，结果仍可能出错。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                    Spacer(Modifier.size(s.xs))
                    Text(
                        "它只回答「整张照片最像哪一类」：不标注病斑位置，不评估严重程度，也不判断一块地里其他叶片的情况。结果仅供参考，重要判断请找植保人员复核。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                }

                GlassCard(radius = PreviewTokens.Radius.md) {
                    Text("数据保存在哪里", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text(
                        "拍照或从相册选择的图片会复制一份到本应用私有目录，连同识别结果、时间和反馈一起保存在这台手机。当前共保存 $recordCount 条记录。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                    Spacer(Modifier.size(s.xs))
                    Text(
                        "没有账号，不上传图片，不同步到其他设备；你填写的反馈同样只留在本机，不会上传，也不会自动参与训练。应用也不会读取系统相册里的其他照片。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                }

                GlassCard(radius = PreviewTokens.Radius.md) {
                    Text("删除与卸载", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text(
                        "在历史页可以删除单条记录或清空全部，删除只影响应用内的副本，系统相册中的原图不受影响。卸载应用会一并清除应用内的记录与照片副本。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                }

                GlassCard(radius = PreviewTokens.Radius.md) {
                    Text("支持范围", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text(
                        "清单覆盖 ${SupportCatalog.crops.size} 类作物、${SupportCatalog.totalClasses} 个类别，与随包模型一致。超出清单的植物会得到一个最接近的类别，也可能没有合适答案，所以不承诺识别任意植物。",
                        style = PreviewTokens.Type.caption,
                        color = p.inkSoft,
                        softWrap = true,
                    )
                }

                GlassCard(radius = PreviewTokens.Radius.md, padding = 12.dp) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Filled.Info, contentDescription = null, modifier = Modifier.size(18.dp), tint = p.inkSoft)
                        Spacer(Modifier.size(s.sm))
                        Text(
                            "旧版本的演示记录仍保留在历史里，会标明「旧演示记录」，与本机模型结果分开显示。",
                            style = PreviewTokens.Type.caption,
                            color = p.inkSoft,
                            softWrap = true,
                        )
                    }
                }
            }
        }
    }
}
