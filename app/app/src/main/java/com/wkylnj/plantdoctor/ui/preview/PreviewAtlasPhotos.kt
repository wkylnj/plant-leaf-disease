package com.wkylnj.plantdoctor.ui.preview

import androidx.annotation.DrawableRes
import com.wkylnj.plantdoctor.R

/**
 * 图鉴照片映射：按 [SupportCatalog] 的类别展开顺序对应随包实拍图。
 *
 * 照片取自项目自带 PlantVillage 数据集（灰底单叶、无水印），仅供界面展示类别示例，
 * 不代表本机拍摄的叶片，也不作为确诊依据。领域层保持纯 Kotlin，故映射放在 UI 层。
 */
internal object AtlasPhotos {
    /** 与 [SupportCatalog] 各类别展开顺序严格一致的 38 张图。 */
    private val ordered: List<Int> = listOf(
        R.drawable.atlas_01, R.drawable.atlas_02, R.drawable.atlas_03, R.drawable.atlas_04,
        R.drawable.atlas_05,
        R.drawable.atlas_06, R.drawable.atlas_07,
        R.drawable.atlas_08, R.drawable.atlas_09, R.drawable.atlas_10, R.drawable.atlas_11,
        R.drawable.atlas_12, R.drawable.atlas_13, R.drawable.atlas_14, R.drawable.atlas_15,
        R.drawable.atlas_16,
        R.drawable.atlas_17, R.drawable.atlas_18,
        R.drawable.atlas_19, R.drawable.atlas_20,
        R.drawable.atlas_21, R.drawable.atlas_22, R.drawable.atlas_23,
        R.drawable.atlas_24,
        R.drawable.atlas_25,
        R.drawable.atlas_26,
        R.drawable.atlas_27, R.drawable.atlas_28,
        R.drawable.atlas_29, R.drawable.atlas_30, R.drawable.atlas_31, R.drawable.atlas_32,
        R.drawable.atlas_33, R.drawable.atlas_34, R.drawable.atlas_35, R.drawable.atlas_36,
        R.drawable.atlas_37, R.drawable.atlas_38,
    )

    /** 作物名 → 该作物在展开序列中的起始下标。 */
    private val cropStart: Map<String, Int> = buildMap {
        var index = 0
        SupportCatalog.crops.forEach { crop ->
            put(crop.name, index)
            index += crop.classes.size
        }
    }

    init {
        val total = SupportCatalog.totalClasses
        require(ordered.size == total) { "图鉴照片数量 $total 与类别数不一致" }
        require(cropStart.size == SupportCatalog.crops.size)
    }

    /** 某个具体类别的示例照片；类别不在清单内时返回 null，绝不猜。 */
    @DrawableRes
    fun forClass(cropName: String, className: String): Int? {
        val start = cropStart[cropName] ?: return null
        val offset = SupportCatalog.crops.firstOrNull { it.name == cropName }
            ?.classes?.indexOf(className) ?: return null
        if (offset < 0) return null
        return ordered.getOrNull(start + offset)
    }

    /** 作物卡片的封面：优先用第一个病害类别，全是健康时用第一条。 */
    @DrawableRes
    fun coverFor(crop: SupportedCrop): Int? {
        val pick = crop.classes.firstOrNull { it != "健康" } ?: crop.classes.firstOrNull()
        return pick?.let { forClass(crop.name, it) }
    }
}
