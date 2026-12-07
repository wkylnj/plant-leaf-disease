package com.wkylnj.plantdoctor.ui.preview

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.MotionDurationScale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** 黑白主题的颜色、尺寸、字号和动效集中维护；业务页只引用语义 token。 */
object PreviewTokens {
    object Palette {
        val bgTop = Color(0xFF000000)
        val bgBottom = bgTop
        val brand = Color(0xFFF5F5F5)
        val brandSoft = Color(0xFF2F3033)
        val ink = Color(0xFFF5F5F5)
        val inkSoft = Color(0xFFA7A7AA)
        val card = Color(0xFF202123)
        val cardSolid = card
        val line = Color(0xFF343437)
        val primaryButton = Color(0xFFF4F4F4)
        val onPrimaryButton = Color(0xFF111111)
        val ok = Color(0xFFB9D8C5)
        val okBg = Color(0xFF1C2922)
        val warn = Color(0xFFE5C58F)
        val warnBg = Color(0xFF2D2619)
        val danger = Color(0xFFF1AAAA)
        val dangerBg = Color(0xFF321E1E)
        val neutralBg = Color(0xFF262629)
    }

    object Radius {
        val sm = 8.dp
        val md = 14.dp
        val lg = 20.dp
        val xl = 28.dp
        val pill = 50.dp
        val card = 24.dp
        val hero = 32.dp
    }

    object Space {
        val xs = 4.dp
        val sm = 8.dp
        val inner = 12.dp
        val card = 14.dp
        val page = 24.dp
        val section = 24.dp
        val lg = 32.dp
        val cardGap = 16.dp
        val sectionGap = 28.dp
        val touchMin = 48.dp
        val tabBar = 80.dp
    }

    object Layout {
        val readingWidth = 600.dp
        val compactBar = 36.dp
        val preferenceRow = 64.dp
        val preferenceValueWidth = 120.dp
        val hairline = 0.5.dp
        val icon = 20.dp
        val actionIcon = 24.dp
        val navIndicatorWidth = 64.dp
        val navIndicatorHeight = 32.dp
        val navTop = 12.dp
        val navBottom = 12.dp
        val cameraAction = 112.dp
        val recordThumbnail = 84.dp
        val primaryAction = 56.dp
        val heroMinHeight = 360.dp
        val heroMaxHeight = 520.dp
        val heroActionWidth = 360.dp
        const val heroViewportFraction = 0.62f
    }

    object Type {
        val display = TextStyle(fontSize = 30.sp, lineHeight = 40.sp, fontWeight = FontWeight.Medium)
        val title = TextStyle(fontSize = 22.sp, lineHeight = 30.sp, fontWeight = FontWeight.Medium)
        val subtitle = TextStyle(fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Medium)
        val body = TextStyle(fontSize = 16.sp, lineHeight = 24.sp)
        val caption = TextStyle(fontSize = 13.sp, lineHeight = 20.sp)
        val micro = TextStyle(fontSize = 11.sp, lineHeight = 16.sp, fontWeight = FontWeight.Medium)
    }

    object Motion {
        const val PRESS = 90
        const val FADE = 160
        const val EXPAND = 280
        const val PAGE = 300
        const val NAV_TINT = 160
        const val NAV_REVEAL = 160
        const val NAV_HIDE = 90
        const val NAV_PAGE = 140
        const val NAV_PAGE_START_ALPHA = 0.88f
        const val NAV_PRESS_SCALE = 0.96f
        const val NAV_DAMPING = 1f
        const val NAV_STIFFNESS = 540f
        const val NAV_POSITION_THRESHOLD = 0.001f
    }
}

internal val LocalPreviewMotionEnabled = compositionLocalOf { true }

/** 固定黑白深色外观；系统减少动画设置继续生效。 */
@Composable
fun XdLeafTheme(content: @Composable () -> Unit) {
    val c = PreviewTokens.Palette
    val motionScale = rememberCoroutineScope().coroutineContext[MotionDurationScale]?.scaleFactor ?: 1f
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = c.brand,
            onPrimary = c.onPrimaryButton,
            primaryContainer = c.brandSoft,
            onPrimaryContainer = c.ink,
            secondary = c.ink,
            onSecondary = c.onPrimaryButton,
            secondaryContainer = c.brandSoft,
            onSecondaryContainer = c.ink,
            tertiary = c.inkSoft,
            onTertiary = c.onPrimaryButton,
            tertiaryContainer = c.neutralBg,
            onTertiaryContainer = c.ink,
            background = c.bgTop,
            onBackground = c.ink,
            surface = c.cardSolid,
            onSurface = c.ink,
            surfaceVariant = c.neutralBg,
            onSurfaceVariant = c.inkSoft,
            surfaceTint = Color.Transparent,
            surfaceDim = c.bgTop,
            surfaceBright = c.neutralBg,
            surfaceContainer = c.cardSolid,
            surfaceContainerHigh = c.neutralBg,
            surfaceContainerHighest = c.brandSoft,
            surfaceContainerLow = c.cardSolid,
            surfaceContainerLowest = c.bgTop,
            inverseSurface = c.primaryButton,
            inverseOnSurface = c.onPrimaryButton,
            inversePrimary = c.onPrimaryButton,
            scrim = Color.Black,
            outline = c.line,
            outlineVariant = c.line,
            error = c.danger,
            onError = c.onPrimaryButton,
            errorContainer = c.dangerBg,
            onErrorContainer = c.danger,
        ),
        typography = Typography(
            displayLarge = PreviewTokens.Type.display,
            titleLarge = PreviewTokens.Type.title,
            titleMedium = PreviewTokens.Type.subtitle,
            bodyLarge = PreviewTokens.Type.body,
            bodyMedium = PreviewTokens.Type.body,
            labelMedium = PreviewTokens.Type.caption,
        ),
        shapes = Shapes(
            small = RoundedCornerShape(PreviewTokens.Radius.sm),
            medium = RoundedCornerShape(PreviewTokens.Radius.md),
            large = RoundedCornerShape(PreviewTokens.Radius.lg),
        ),
        content = { CompositionLocalProvider(LocalPreviewMotionEnabled provides (motionScale > 0f), content = content) },
    )
}
