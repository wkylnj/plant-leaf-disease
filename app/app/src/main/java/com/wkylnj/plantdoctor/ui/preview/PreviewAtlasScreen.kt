package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * 图鉴：用随包实拍照片展示每个类别。照片取自公开数据集，不是用户拍摄的那张叶片。
 *
 * 未搜索时按作物列两列照片卡；搜索时直接列命中的具体类别行。
 */
@Composable
fun PreviewAtlasScreen(onOpenCrop: (String) -> Unit, bottomInset: Dp = 0.dp) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    var query by rememberSaveable { mutableStateOf("") }
    val matches = remember(query) { AtlasCatalog.search(query) }
    val searching = query.isNotBlank()
    val resultCount = matches.sumOf { it.matchedClasses.size }
    val listState = rememberLazyListState()
    LeafRootPage(
        title = "图鉴", subtitle = "${SupportCatalog.crops.size} 种作物，${SupportCatalog.totalClasses} 个类别",
        listState = listState, bottomInset = bottomInset,
    ) {
        item("search") {
            LeafSearchField(query, {
                query = it.take(100)
                listState.requestScrollToItem(0)
            }, "搜索作物或病害")
            Spacer(Modifier.size(s.section))
            Text(if (searching) "找到 $resultCount 个类别" else "作物目录",
                style = PreviewTokens.Type.caption, color = p.inkSoft)
            Spacer(Modifier.size(s.sm))
        }
        if (matches.isEmpty()) {
            item("empty") {
                Column(Modifier.fillMaxWidth().padding(vertical = s.section),
                    verticalArrangement = Arrangement.spacedBy(s.sm)) {
                    Text("没有找到相关类别", style = PreviewTokens.Type.body, color = p.ink)
                    Text("试试作物名，或输入「早疫」「锈病」等名称。",
                        style = PreviewTokens.Type.caption, color = p.inkSoft)
                }
            }
        } else if (searching) {
            matches.forEach { match ->
                val cover = AtlasPhotos.coverFor(match.crop)
                items(match.matchedClasses, key = { "${match.crop.name}/$it" }) { label ->
                    AtlasClassRow(
                        cropName = match.crop.name,
                        label = label,
                        onClick = { onOpenCrop(match.crop.name) },
                        cover = cover,
                    )
                }
            }
        } else {
            // 两列照片卡：每行两张，末行单独一张时占半宽，右侧留白而不是硬拉伸。
            val rows = matches.chunked(2)
            items(rows, key = { row -> row.joinToString("|") { it.crop.name } }) { row ->
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(s.cardGap)) {
                    row.forEach { match ->
                        AtlasCropCard(
                            crop = match.crop,
                            cover = AtlasPhotos.coverFor(match.crop),
                            onClick = { onOpenCrop(match.crop.name) },
                            modifier = Modifier.weight(1f),
                        )
                    }
                    if (row.size == 1) Spacer(Modifier.weight(1f))
                }
            }
        }
    }
}

/** 作物卡片：方形照片在上，名称与类别数在下，整卡可点。 */
@Composable
private fun AtlasCropCard(
    crop: SupportedCrop,
    cover: Int?,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Column(
        modifier.fillMaxWidth()
            .clickable(role = Role.Button, onClickLabel = "查看${crop.name}", onClick = onClick)
            .padding(bottom = s.cardGap),
    ) {
        Box(
            Modifier.fillMaxWidth().aspectRatio(1f)
                .clip(RoundedCornerShape(PreviewTokens.Radius.md))
                .background(p.neutralBg),
        ) {
            if (cover != null) {
                Image(
                    painter = painterResource(cover),
                    contentDescription = null,
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize(),
                )
            } else {
                LeafLineArt(Modifier.fillMaxSize(0.5f).align(Alignment.Center), color = p.inkSoft)
            }
            StatusPill(
                text = "${crop.classes.size} 类",
                tone = StatusTone.NEUTRAL,
                modifier = Modifier.align(Alignment.TopEnd).padding(s.sm),
            )
        }
        Spacer(Modifier.size(s.inner))
        Text(crop.name, style = PreviewTokens.Type.subtitle, color = p.ink)
        Spacer(Modifier.size(s.xs))
        Text(
            crop.classes.filter { it != "健康" }.joinToString("、").ifEmpty { "健康叶片" },
            style = PreviewTokens.Type.caption, color = p.inkSoft,
            maxLines = 2, overflow = TextOverflow.Ellipsis,
        )
    }
}

/** 搜索命中行：小图 + 类别名 + 所属作物。 */
@Composable
private fun AtlasClassRow(cropName: String, label: String, onClick: () -> Unit, cover: Int?) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Column {
        Row(
            Modifier.fillMaxWidth().clickable(role = Role.Button, onClickLabel = "查看$cropName", onClick = onClick)
                .heightIn(min = if (LocalPreviewLargeTouch.current) PreviewTokens.Layout.preferenceRowLarge else PreviewTokens.Layout.preferenceRow)
                .padding(vertical = s.sm),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                Modifier.size(56.dp).clip(RoundedCornerShape(PreviewTokens.Radius.sm))
                    .background(p.neutralBg),
            ) {
                if (cover != null) {
                    Image(
                        painter = painterResource(cover),
                        contentDescription = null,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize(),
                    )
                }
            }
            Spacer(Modifier.size(s.inner))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(s.xs)) {
                Text(label, style = PreviewTokens.Type.subtitle, color = p.ink)
                Text(cropName, style = PreviewTokens.Type.caption, color = p.inkSoft)
            }
            Icon(Icons.Filled.ChevronRight, contentDescription = null, tint = p.inkSoft,
                modifier = Modifier.size(PreviewTokens.Layout.icon))
        }
        LeafHairline()
    }
}

/** 作物详情：每个类别一张示例照片，并明确标注照片来源。 */
@Composable
fun PreviewCropDetailScreen(crop: SupportedCrop?, onBack: () -> Unit) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    LeafScaffold {
        PageEnter {
            Column(verticalArrangement = Arrangement.spacedBy(s.section)) {
                BackHeader(crop?.name ?: "作物详情", onBack)
                if (crop == null) {
                    Text("该作物不在随包清单中。", style = PreviewTokens.Type.body, color = p.inkSoft)
                } else {
                    Column(verticalArrangement = Arrangement.spacedBy(s.sm)) {
                        Text("收录类别", style = PreviewTokens.Type.caption, color = p.inkSoft)
                        crop.classes.forEach { label ->
                            CropClassRow(photo = AtlasPhotos.forClass(crop.name, label), label = label)
                        }
                    }
                    Text(
                        "示例照片取自公开数据集（PlantVillage），用于说明该类别长什么样，不是你拍的那张叶片。" +
                            "类别范围来自现有模型的清单，本页不作为确诊依据。",
                        style = PreviewTokens.Type.caption, color = p.inkSoft,
                    )
                }
            }
        }
    }
}

@Composable
private fun CropClassRow(photo: Int?, label: String) {
    val p = PreviewTokens.Palette
    val s = PreviewTokens.Space
    Row(
        Modifier.fillMaxWidth().padding(vertical = s.sm),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            Modifier.size(72.dp).clip(RoundedCornerShape(PreviewTokens.Radius.sm))
                .background(p.neutralBg),
        ) {
            if (photo != null) {
                Image(
                    painter = painterResource(photo),
                    contentDescription = "$label 示例照片",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize(),
                )
            } else {
                LeafLineArt(Modifier.fillMaxSize(0.6f).align(Alignment.Center), color = p.inkSoft)
            }
        }
        Spacer(Modifier.width(s.inner))
        Text(label, style = PreviewTokens.Type.body, color = p.ink, modifier = Modifier.weight(1f))
    }
}
