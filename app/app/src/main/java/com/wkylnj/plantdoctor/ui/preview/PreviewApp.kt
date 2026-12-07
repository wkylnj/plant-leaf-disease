package com.wkylnj.plantdoctor.ui.preview

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel

/** 离线识别入口：四个常驻 Tab 根 + 二级页状态栈 + BackHandler，不依赖 Navigation Compose。 */
@Composable
fun PreviewApp() {
    val vm: PreviewViewModel = viewModel()
    val context = LocalContext.current
    val nav by vm.nav.collectAsStateWithLifecycle()
    val records by vm.records.collectAsStateWithLifecycle()
    val photoSource by vm.photoSource.collectAsStateWithLifecycle()
    val modelState by vm.modelState.collectAsStateWithLifecycle()
    val outcome by vm.outcome.collectAsStateWithLifecycle()
    val permissionHelp by vm.permissionHelp.collectAsStateWithLifecycle()
    val hint by vm.hint.collectAsStateWithLifecycle()
    val loading by vm.historyLoading.collectAsStateWithLifecycle()
    val storageError by vm.storageError.collectAsStateWithLifecycle()
    val busy by vm.storageBusy.collectAsStateWithLifecycle()
    val showCaptureGuide by vm.showCaptureGuide.collectAsStateWithLifecycle()
    val usage by vm.storageUsage.collectAsStateWithLifecycle()
    val usageLoading by vm.storageUsageLoading.collectAsStateWithLifecycle()
    val usageError by vm.storageUsageError.collectAsStateWithLifecycle()
    val feedbackId by vm.feedbackRecordId.collectAsStateWithLifecycle()
    val feedbackSaving by vm.feedbackSaving.collectAsStateWithLifecycle()
    val feedbackError by vm.feedbackError.collectAsStateWithLifecycle()

    val tabStateHolder = rememberSaveableStateHolder()
    val tabBarHeight = previewTabBarHeight()

    LaunchedEffect(nav.isRoot, nav.tab, busy) {
        if (nav.isRoot && nav.tab == PreviewTab.MINE && !busy) vm.refreshStorageUsage()
    }

    val cameraLauncher = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        vm.onCameraResult(ok, vm.pendingCameraUri.value)
    }
    val galleryLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        vm.onGalleryResult(uri)
    }
    val launchCamera: () -> Unit = {
        try {
            cameraLauncher.launch(vm.prepareCameraUri())
        } catch (_: RuntimeException) {
            vm.reportCaptureError("无法打开系统相机，请从相册选择照片。")
        }
    }
    val launchGallery: () -> Unit = {
        try {
            galleryLauncher.launch("image/*")
        } catch (_: RuntimeException) {
            vm.reportCaptureError("无法打开相册，请拍照或使用示例叶片。")
        }
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) launchCamera() else vm.showPermissionHelp()
    }

    val onPickCamera: () -> Unit = {
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        if (granted) launchCamera()
        else try {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        } catch (_: RuntimeException) {
            vm.showPermissionHelp()
        }
    }

    BackHandler {
        when {
            permissionHelp -> vm.dismissPermissionHelp()
            feedbackId != null -> vm.dismissFeedback()
            else -> if (!vm.systemBack()) context.findActivity()?.finish()
        }
    }

    XdLeafTheme {
        val motionEnabled = LocalPreviewMotionEnabled.current
        Box(Modifier.fillMaxSize()) {
            when (val route = nav.current) {
                PreviewRoute.Home -> tabStateHolder.SaveableStateProvider("tab-recognize") {
                    PreviewHomeScreen(
                        recent = records,
                        historyLoading = loading,
                        historyError = storageError,
                        showCaptureGuide = showCaptureGuide,
                        onCamera = onPickCamera,
                        onGallery = launchGallery,
                        onSample = { vm.useSample() },
                        onRecords = { vm.openHistory() },
                        onReloadHistory = { vm.reloadHistory() },
                        onOpenDetail = { id -> vm.openDetail(id, DetailOrigin.HOME) },
                        onHelp = {
                            if (showCaptureGuide) vm.dismissCaptureGuide()
                            vm.openHelp(PreviewHelpTopic.SHOOTING)
                        },
                        onDismissGuide = { vm.dismissCaptureGuide() },
                        bottomInset = tabBarHeight,
                    )
                }

                PreviewRoute.Support -> tabStateHolder.SaveableStateProvider("tab-atlas") {
                    PreviewAtlasScreen(
                        onOpenCrop = { name -> vm.openCropDetail(name) },
                        bottomInset = tabBarHeight,
                    )
                }

                PreviewRoute.History -> tabStateHolder.SaveableStateProvider("tab-records") {
                    PreviewHistoryScreen(
                        records = records,
                        onOpenDetail = { id -> vm.openDetail(id, DetailOrigin.HISTORY) },
                        onGoHome = vm::goHome,
                        onDelete = { id -> vm.deleteRecord(id) },
                        loading = loading, error = storageError, busy = busy,
                        onRetry = { vm.reloadHistory() }, onClear = { vm.clearHistory() },
                        bottomInset = tabBarHeight,
                    )
                }

                PreviewRoute.Settings -> tabStateHolder.SaveableStateProvider("tab-mine") {
                    PreviewSettingsScreen(
                        recordCount = records.size.takeUnless { loading || storageError != null },
                        storage = usage,
                        storageLoading = loading || usageLoading,
                        storageError = storageError ?: usageError,
                        busy = busy,
                        onRefresh = {
                            if (storageError != null) vm.reloadHistory()
                            vm.refreshStorageUsage()
                        },
                        onCleanCache = vm::clearTemporaryCaptures,
                        onClearHistory = vm::clearHistory,
                        onOpenHelp = { vm.openHelp(PreviewHelpTopic.STORAGE) },
                        onOpenSupport = vm::openSupport,
                        onOpenAbout = vm::openAbout,
                        bottomInset = tabBarHeight,
                    )
                }

                PreviewRoute.Preview -> PreviewCaptureScreen(
                    photoSource = photoSource,
                    modelState = modelState,
                    hint = hint,
                    onBack = { vm.back() },
                    onCamera = onPickCamera,
                    onGallery = launchGallery,
                    onSample = { vm.useSample() },
                    onRetryModel = vm::reloadModel,
                    onStart = { vm.startRecognition() },
                    onConsumeHint = { vm.consumeHint() },
                    onHelp = vm::openHelp,
                )

                PreviewRoute.Result -> PreviewResultScreen(
                    outcome = outcome,
                    photoSource = photoSource,
                    onBack = { vm.back() },
                    onHistory = { vm.openHistory() },
                    onRetry = { vm.retryRecognition() },
                    onRetrySave = { vm.retrySave() },
                    onRecognizeAgain = { vm.recognizeAnother() },
                    onChangeScenario = { vm.returnToPreview() },
                    record = (outcome as? DemoOutcome.Ready)?.let { state -> DemoRules.find(records, state.result.id) },
                    onFeedback = { id -> vm.openFeedback(id) },
                    onRetake = { vm.returnToPreview(); onPickCamera() },
                    onHelp = vm::openHelp,
                )

                is PreviewRoute.Detail -> PreviewDetailScreen(
                    record = DemoRules.find(records, route.recordId),
                    originLabel = when (route.from) {
                        DetailOrigin.HOME -> "识别"
                        DetailOrigin.RESULT -> "结果页"
                        DetailOrigin.HISTORY -> "记录"
                    },
                    onBack = { vm.back() },
                    onDelete = { id -> vm.deleteRecord(id) },
                    onFeedback = { id -> vm.openFeedback(id) }, busy = busy,
                )

                is PreviewRoute.CropDetail -> PreviewCropDetailScreen(
                    crop = AtlasCatalog.find(route.cropName),
                    onBack = { vm.back() },
                )

                PreviewRoute.About -> PreviewAboutScreen(recordCount = records.size, onBack = { vm.back() })
                is PreviewRoute.Help -> PreviewHelpScreen(topic = route.topic, onBack = vm::back, onOpenSupport = vm::openSupport)
            }

            // 离开根页面先禁用点击和读屏焦点，再让底栏完成短淡出。
            AnimatedVisibility(
                visible = nav.isRoot,
                modifier = Modifier.align(Alignment.BottomCenter)
                    .then(if (nav.isRoot) Modifier else Modifier.clearAndSetSemantics {}),
                enter = fadeIn(tween(if (motionEnabled) PreviewTokens.Motion.NAV_REVEAL else 0)),
                exit = fadeOut(tween(if (motionEnabled) PreviewTokens.Motion.NAV_HIDE else 0)),
            ) {
                PreviewBottomBar(
                    selected = nav.tab,
                    onSelect = { tab -> if (nav.isRoot) vm.switchTab(tab) },
                    enabled = nav.isRoot,
                )
            }
        }

        feedbackId?.let { id ->
            DemoRules.find(records, id)?.let { record ->
                PreviewFeedbackSheet(record, feedbackSaving, feedbackError,
                    onDismiss = { vm.dismissFeedback() },
                    onSubmit = { crop, disease -> vm.submitFeedback(crop, disease) })
            }
        }

        if (nav.current != PreviewRoute.Preview && nav.current !is PreviewRoute.Help &&
            feedbackId == null && hint != null && !permissionHelp) {
            AlertDialog(
                onDismissRequest = { vm.consumeHint() },
                title = { Text("提示") },
                text = { Text(hint.orEmpty()) },
                confirmButton = { TextButton(onClick = { vm.consumeHint() }) { Text("知道了") } },
            )
        }

        if (permissionHelp) {
            AlertDialog(
                onDismissRequest = { vm.dismissPermissionHelp() },
                title = { Text("需要相机权限") },
                text = {
                    Column {
                        Text("允许相机权限后才能拍照。你也可以从相册选择已有的本机照片，或使用随包示例。")
                        TextButton(onClick = {
                            vm.dismissPermissionHelp()
                            vm.openHelp(PreviewHelpTopic.PERMISSIONS)
                        }) { Text("查看权限帮助") }
                    }
                },
                confirmButton = {
                    TextButton(onClick = {
                        vm.dismissPermissionHelp()
                        try {
                            context.startActivity(
                                Intent(
                                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                    Uri.fromParts("package", context.packageName, null),
                                ),
                            )
                        } catch (_: RuntimeException) {
                            vm.reportCaptureError("无法打开设置，请从系统设置中调整相机权限。")
                        }
                    }) { Text("去设置") }
                },
                dismissButton = {
                    TextButton(onClick = {
                        vm.dismissPermissionHelp()
                        launchGallery()
                    }) { Text("从相册选择") }
                },
            )
        }
    }
}

private fun Context.findActivity(): Activity? {
    var current: Context = this
    while (current is ContextWrapper) {
        if (current is Activity) return current
        current = current.baseContext
    }
    return null
}
