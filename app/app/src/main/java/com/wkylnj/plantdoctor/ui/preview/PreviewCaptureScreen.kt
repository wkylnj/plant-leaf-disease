package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.wkylnj.plantdoctor.inference.LeafGateState
import com.wkylnj.plantdoctor.inference.LeafModelSpec
import com.wkylnj.plantdoctor.inference.LeafModelState

/**
 * 预览：只在照片解码完成、且本机模型就绪后才允许开始识别。
 *
 * 输入有问题就显示问题本身，不用任何默认结果掩盖它；模型没准备好时也不允许开始。
 */
@Composable
fun PreviewCaptureScreen(
    photoSource: PhotoSource?,
    hint: String?,
    modelState: LeafModelState,
    gateState: LeafGateState,
    onImportGate: () -> Unit,
    onBack: () -> Unit,
    onCamera: () -> Unit,
    onGallery: () -> Unit,
    onSample: () -> Unit,
    onRetryModel: () -> Unit,
    onStart: () -> Unit,
    onConsumeHint: () -> Unit,
    onHelp: (PreviewHelpTopic) -> Unit,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    val photoState by rememberDecodedPhoto(photoSource)
    val ready = photoState.canDisplayPhoto
    val failed = photoState is PhotoLoadState.Failed
    val modelReady = modelState is LeafModelState.Ready && gateState == LeafGateState.Ready
    var showFullPhoto by rememberSaveable(photoSource) { mutableStateOf(false) }

    LeafScaffold {
        PageEnter {
            Column(verticalArrangement = Arrangement.spacedBy(s.card)) {
                BackHeader("确认照片", onBack, "确认叶片完整后再开始识别")

                if (hint != null) {
                    GlassCard(modifier = Modifier.fillMaxWidth(), padding = s.inner) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Filled.Info, contentDescription = null, modifier = Modifier.size(20.dp), tint = p.brand)
                            Spacer(Modifier.size(s.sm))
                            Text(hint, style = PreviewTokens.Type.caption, color = p.ink, modifier = Modifier.weight(1f))
                            IconButton(onClick = onConsumeHint, modifier = Modifier.size(48.dp)) {
                                Icon(Icons.Filled.Close, contentDescription = "关闭提示", modifier = Modifier.size(20.dp))
                            }
                        }
                    }
                }

                GlassCard(modifier = Modifier.fillMaxWidth(), radius = PreviewTokens.Radius.lg, padding = 0.dp) {
                    if (failed) {
                        Column(Modifier.fillMaxWidth().background(p.dangerBg).padding(s.page),
                            verticalArrangement = Arrangement.spacedBy(s.sm)) {
                            Icon(Icons.Filled.ErrorOutline, contentDescription = null, tint = p.danger)
                            Text("这张照片无法读取", color = p.danger, style = PreviewTokens.Type.subtitle)
                            Text("请选择一张能在相册中打开的图片，或重新拍摄。当前照片不会用于识别。",
                                style = PreviewTokens.Type.body, color = p.ink)
                        }
                    } else {
                        Box(
                            Modifier.fillMaxWidth().aspectRatio(4f / 3f).background(p.neutralBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            when (val state = photoState) {
                                PhotoLoadState.Idle -> Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    LeafLineArt(Modifier.size(72.dp), color = p.brand, strokeWidth = 2.dp)
                                    Spacer(Modifier.size(s.sm))
                                    Text("还没有选择图片", style = PreviewTokens.Type.body, color = p.inkSoft)
                                }
                                PhotoLoadState.Loading -> Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    CircularProgressIndicator(color = p.brand)
                                    Spacer(Modifier.size(s.sm))
                                    Text("正在载入图片…", style = PreviewTokens.Type.caption, color = p.inkSoft)
                                }
                                else -> PhotoContent(state, "已选择的叶片照片")
                            }
                        }
                        if (ready) {
                            LeafButton("查看完整图片", { showFullPhoto = true }, style = LeafButtonStyle.TEXT,
                                modifier = Modifier.fillMaxWidth())
                        }
                    }
                }

                when (modelState) {
                    is LeafModelState.Loading -> GlassCard(modifier = Modifier.fillMaxWidth(), padding = s.inner) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            CircularProgressIndicator(Modifier.size(20.dp), color = p.brand, strokeWidth = 2.dp)
                            Spacer(Modifier.size(s.sm))
                            Column(Modifier.weight(1f)) {
                                Text("正在加载本机模型…", style = PreviewTokens.Type.body, color = p.ink)
                                Text("${LeafModelSpec.NAME} 随应用安装，加载完成后才能开始识别。",
                                    style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                            }
                        }
                    }

                    is LeafModelState.Failed -> GlassCard(modifier = Modifier.fillMaxWidth(), padding = s.inner) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(Icons.Filled.ErrorOutline, contentDescription = null,
                                modifier = Modifier.size(20.dp), tint = p.danger)
                            Spacer(Modifier.size(s.sm))
                            Text("本机模型没能加载", style = PreviewTokens.Type.subtitle, color = p.danger,
                                modifier = Modifier.weight(1f))
                        }
                        Spacer(Modifier.size(s.xs))
                        Text(modelState.message, style = PreviewTokens.Type.body, color = p.ink, softWrap = true)
                        Spacer(Modifier.size(s.sm))
                        LeafButton("重新加载模型", onRetryModel, icon = Icons.Filled.Refresh,
                            style = LeafButtonStyle.SECONDARY, modifier = Modifier.fillMaxWidth())
                        Text("模型加载失败时不会给出任何识别结果，换照片也不能绕过。",
                            style = PreviewTokens.Type.caption, color = p.inkSoft, softWrap = true)
                    }

                    is LeafModelState.Ready -> Unit
                }

                LeafGateSetupCard(gateState, onImportGate)
                LeafButton(
                    if (modelReady) "开始识别" else "模型未就绪",
                    onStart,
                    enabled = ready && modelReady,
                    modifier = Modifier.fillMaxWidth(),
                )

                Row(horizontalArrangement = Arrangement.spacedBy(s.sm)) {
                    LeafButton(if (photoSource == null) "拍照" else "重拍", onCamera,
                        icon = Icons.Filled.PhotoCamera, style = LeafButtonStyle.SECONDARY, modifier = Modifier.weight(1f))
                    LeafButton(if (photoSource == null) "选照片" else "换图片", onGallery,
                        icon = Icons.Filled.PhotoLibrary, style = if (failed) LeafButtonStyle.PRIMARY else LeafButtonStyle.SECONDARY,
                        modifier = Modifier.weight(1f))
                }
                LeafButton("使用随包示例叶片", onSample, style = LeafButtonStyle.TEXT, modifier = Modifier.fillMaxWidth())

                GlassCard(modifier = Modifier.fillMaxWidth(), padding = s.inner) {
                    Text(if (failed) "选图遇到问题？" else "拍摄建议", style = PreviewTokens.Type.subtitle)
                    Spacer(Modifier.size(s.xs))
                    Text(if (failed) "可检查图片是否已下载到本机，或改用随包示例。"
                        else "让叶片占画面主体，尽量用均匀的光线，避免反光。",
                        style = PreviewTokens.Type.body, color = p.inkSoft)
                    LeafButton(if (failed) "查看选图帮助" else "查看拍摄示例",
                        { onHelp(if (failed) PreviewHelpTopic.PHOTO_INPUT else PreviewHelpTopic.SHOOTING) },
                        style = LeafButtonStyle.TEXT, icon = Icons.Filled.Info, modifier = Modifier.fillMaxWidth())
                }

                Text(
                    "识别在本机完成，不需要网络，照片不会上传。模型覆盖 ${SupportCatalog.crops.size} 种作物、" +
                        "${SupportCatalog.totalClasses} 个类别，田间拍摄的表现需要实测。",
                    style = PreviewTokens.Type.caption, color = p.inkSoft,
                    textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }

    if (showFullPhoto && ready) PreviewFullPhotoDialog(photoState) { showFullPhoto = false }
}

@Composable
private fun LeafGateSetupCard(state: LeafGateState, onImport: () -> Unit) {
    if (state == LeafGateState.Ready) return
    val s = PreviewTokens.Space
    val p = PreviewTokens.Palette
    GlassCard(modifier = Modifier.fillMaxWidth(), padding = s.inner) {
        Column(verticalArrangement = Arrangement.spacedBy(s.sm)) {
            Text("离线叶片检查", style = PreviewTokens.Type.subtitle)
            when (state) {
                LeafGateState.Checking -> Text("正在检查本机模型文件…", style = PreviewTokens.Type.body, color = p.inkSoft)
                is LeafGateState.Importing -> Text("正在复制并校验模型：${state.percent}%", style = PreviewTokens.Type.body, color = p.inkSoft)
                LeafGateState.Missing, is LeafGateState.ImportFailed -> {
                    Text(
                        (state as? LeafGateState.ImportFailed)?.message
                            ?: "首次使用需同时导入提供的两个 GGUF 文件。导入后无需联网，照片不会上传。",
                        style = PreviewTokens.Type.body, color = p.inkSoft,
                    )
                    LeafButton("导入离线模型", onImport, style = LeafButtonStyle.SECONDARY, modifier = Modifier.fillMaxWidth())
                }
                LeafGateState.Ready -> Unit
            }
        }
    }
}
