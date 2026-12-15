package com.wkylnj.plantdoctor.ui.preview

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.graphics.Color as AndroidColor
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.ui.MotionDurationScale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** 一套完整的语义色。深浅两套只在这里取值，业务页不写死颜色。 */
@Immutable
data class LeafPalette(
    val bgTop: Color,
    val bgBottom: Color,
    val brand: Color,
    val brandSoft: Color,
    val ink: Color,
    val inkSoft: Color,
    val card: Color,
    val cardSolid: Color,
    val line: Color,
    val primaryButton: Color,
    val onPrimaryButton: Color,
    val ok: Color,
    val okBg: Color,
    val warn: Color,
    val warnBg: Color,
    val danger: Color,
    val dangerBg: Color,
    val neutralBg: Color,
)

/** 深色：纯黑底配浅灰墨色，保持原有外观不变。 */
internal val DarkLeafPalette = LeafPalette(
    bgTop = Color(0xFF000000),
    bgBottom = Color(0xFF000000),
    brand = Color(0xFFF5F5F5),
    brandSoft = Color(0xFF2F3033),
    ink = Color(0xFFF5F5F5),
    inkSoft = Color(0xFFA7A7AA),
    card = Color(0xFF202123),
    cardSolid = Color(0xFF202123),
    line = Color(0xFF343437),
    primaryButton = Color(0xFFF4F4F4),
    onPrimaryButton = Color(0xFF111111),
    ok = Color(0xFFB9D8C5),
    okBg = Color(0xFF1C2922),
    warn = Color(0xFFE5C58F),
    warnBg = Color(0xFF2D2619),
    danger = Color(0xFFF1AAAA),
    dangerBg = Color(0xFF321E1E),
    neutralBg = Color(0xFF262629),
)

/** 浅色：浅灰底、白卡、深墨色；状态色换成在浅底上读得清的深色。 */
internal val LightLeafPalette = LeafPalette(
    bgTop = Color(0xFFFAFAFA),
    bgBottom = Color(0xFFFAFAFA),
    brand = Color(0xFF3B3B3B),
    brandSoft = Color(0xFFF0F0F0),
    ink = Color(0xFF0A0A0A),
    inkSoft = Color(0xFF6B6B6B),
    card = Color(0xFFFFFFFF),
    cardSolid = Color(0xFFFFFFFF),
    line = Color(0xFFEBEBEB),
    primaryButton = Color(0xFF3B3B3B),
    onPrimaryButton = Color(0xFFFFFFFF),
    ok = Color(0xFF0F7B4F),
    okBg = Color(0xFFE7F6EE),
    warn = Color(0xFF9A6207),
    warnBg = Color(0xFFFDF3E0),
    danger = Color(0xFFB42318),
    dangerBg = Color(0xFFFDECEA),
    neutralBg = Color(0xFFF1F1F1),
)

/** 当前生效的一套颜色；由 XdLeafTheme 按外观模式提供。 */
internal val LocalPreviewPalette = compositionLocalOf { DarkLeafPalette }

/** 黑白主题的颜色、尺寸、字号和动效集中维护；业务页只引用语义 token。 */
object PreviewTokens {
    /**
     * 语义色入口。属性随当前主题返回深色或浅色值，
     * 因此调用点仍写作 PreviewTokens.Palette.ink，无需逐处改造。
     */
    object Palette {
        val bgTop: Color
            @Composable get() = LocalPreviewPalette.current.bgTop
        val bgBottom: Color
            @Composable get() = LocalPreviewPalette.current.bgBottom
        val brand: Color
            @Composable get() = LocalPreviewPalette.current.brand
        val brandSoft: Color
            @Composable get() = LocalPreviewPalette.current.brandSoft
        val ink: Color
            @Composable get() = LocalPreviewPalette.current.ink
        val inkSoft: Color
            @Composable get() = LocalPreviewPalette.current.inkSoft
        val card: Color
            @Composable get() = LocalPreviewPalette.current.card
        val cardSolid: Color
            @Composable get() = LocalPreviewPalette.current.cardSolid
        val line: Color
            @Composable get() = LocalPreviewPalette.current.line
        val primaryButton: Color
            @Composable get() = LocalPreviewPalette.current.primaryButton
        val onPrimaryButton: Color
            @Composable get() = LocalPreviewPalette.current.onPrimaryButton
        val ok: Color
            @Composable get() = LocalPreviewPalette.current.ok
        val okBg: Color
            @Composable get() = LocalPreviewPalette.current.okBg
        val warn: Color
            @Composable get() = LocalPreviewPalette.current.warn
        val warnBg: Color
            @Composable get() = LocalPreviewPalette.current.warnBg
        val danger: Color
            @Composable get() = LocalPreviewPalette.current.danger
        val dangerBg: Color
            @Composable get() = LocalPreviewPalette.current.dangerBg
        val neutralBg: Color
            @Composable get() = LocalPreviewPalette.current.neutralBg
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

        /** 放大触控模式（戴手套／湿手）下的最小可点高度，对应 NFR-20 的 72dp 下限。 */
        val largeTouchMin = 72.dp
        val preferenceRowLarge = 80.dp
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

/** 放大触控模式开关。开启后主要可点元素不小于 72dp（NFR-20）。 */
internal val LocalPreviewLargeTouch = compositionLocalOf { false }

/** 当前有效的最小可点高度：放大模式下取 72dp，否则沿用默认 token。 */
internal val currentTouchMin: Dp
    @Composable get() = if (LocalPreviewLargeTouch.current) PreviewTokens.Layout.largeTouchMin else PreviewTokens.Space.touchMin

private fun leafColorScheme(c: LeafPalette, dark: Boolean): ColorScheme {
    val base = if (dark) darkColorScheme() else lightColorScheme()
    return base.copy(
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
    )
}

private tailrec fun Context.findLeafActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findLeafActivity()
    else -> null
}

/**
 * 黑白外观，支持深浅两套。外观模式默认跟随系统，也可在「我的 → 外观」里固定。
 * 系统减少动画设置继续生效。
 */
@Composable
fun XdLeafTheme(mode: AppearanceMode = AppearanceMode.SYSTEM, content: @Composable () -> Unit) {
    val dark = mode.resolve(isSystemInDarkTheme())
    val c = if (dark) DarkLeafPalette else LightLeafPalette
    val motionScale = rememberCoroutineScope().coroutineContext[MotionDurationScale]?.scaleFactor ?: 1f

    // 状态栏与导航栏跟随当前外观，浅色下用深色图标。
    val view = LocalView.current
    LaunchedEffect(dark, view) {
        val activity = view.context.findLeafActivity() as? ComponentActivity ?: return@LaunchedEffect
        val style = if (dark) SystemBarStyle.dark(AndroidColor.BLACK)
            else SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
        activity.enableEdgeToEdge(statusBarStyle = style, navigationBarStyle = style)
    }

    MaterialTheme(
        colorScheme = leafColorScheme(c, dark),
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
        content = {
            CompositionLocalProvider(
                LocalPreviewPalette provides c,
                LocalPreviewMotionEnabled provides (motionScale > 0f),
                content = content,
            )
        },
    )
}
