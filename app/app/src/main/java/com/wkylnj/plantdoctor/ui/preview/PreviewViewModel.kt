package com.wkylnj.plantdoctor.ui.preview

import android.app.Application
import android.content.Context
import android.net.Uri
import androidx.core.content.FileProvider
import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import android.util.Log
import com.wkylnj.plantdoctor.inference.AndroidLeafClassifier
import com.wkylnj.plantdoctor.inference.AndroidLeafGate
import com.wkylnj.plantdoctor.inference.LeafGateFailure
import com.wkylnj.plantdoctor.inference.LeafGateInstallError
import com.wkylnj.plantdoctor.inference.LeafGatedResult
import com.wkylnj.plantdoctor.inference.LeafGateState
import com.wkylnj.plantdoctor.inference.LeafModelState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID

sealed interface DemoOutcome {
    data object Idle : DemoOutcome
    data object Processing : DemoOutcome
    data object NonLeaf : DemoOutcome
    data class RecognitionFailed(val message: String) : DemoOutcome
    data class Ready(
        val result: DemoResult,
        val saved: Boolean,
        val deleted: Boolean = false,
        val saving: Boolean = false,
        val saveError: String? = null,
    ) : DemoOutcome
}

/** 真实本机 ONNX 推理 + 私有目录持久化；不调用服务器。 */
class PreviewViewModel(private val app: Application, private val savedState: SavedStateHandle) : AndroidViewModel(app) {
    private val classifier = AndroidLeafClassifier(app)
    private val gate = AndroidLeafGate(app)
    private val _gateState = MutableStateFlow<LeafGateState>(LeafGateState.Checking)
    val gateState = _gateState.asStateFlow()
    private val _modelState = MutableStateFlow<LeafModelState>(LeafModelState.Loading)
    val modelState = _modelState.asStateFlow()
    private var modelLoadJob: Job? = null
    private val store = PreviewLocalStore(File(app.noBackupFilesDir, "leaf-history"))
    private val storeMutex = Mutex()
    private val captureDirectory = File(app.cacheDir, "captures")
    private val captureCache = PreviewCaptureCache(captureDirectory)
    private val captureCacheMutex = Mutex()
    private val savingPhotoUri = MutableStateFlow<Uri?>(null)
    private val uiPreferences = app.getSharedPreferences("leaf-preview", Context.MODE_PRIVATE)
    private val _showCaptureGuide = MutableStateFlow(!uiPreferences.getBoolean("capture-guide-seen", false))
    val showCaptureGuide = _showCaptureGuide.asStateFlow()
    private val _assist = MutableStateFlow(
        AssistPreferences(
            shakeToCapture = uiPreferences.getBoolean(AssistPreferences.KEY_SHAKE, AssistPreferences.DEFAULT_SHAKE),
            speakResult = uiPreferences.getBoolean(AssistPreferences.KEY_SPEAK, AssistPreferences.DEFAULT_SPEAK),
            largeTouch = uiPreferences.getBoolean(AssistPreferences.KEY_LARGE_TOUCH, AssistPreferences.DEFAULT_LARGE_TOUCH),
        ),
    )
    val assist = _assist.asStateFlow()
    private val _appearance = MutableStateFlow(
        AppearanceMode.fromStorage(uiPreferences.getString(AppearanceMode.KEY, AppearanceMode.DEFAULT)),
    )
    val appearance = _appearance.asStateFlow()
    private val autoSpeech = ResultSpeechOnce()
    private val _nav = MutableStateFlow(NavStack())
    val nav = _nav.asStateFlow()
    private val _records = MutableStateFlow<List<DemoRecord>>(emptyList())
    val records = _records.asStateFlow()
    private val _photoSource = MutableStateFlow<PhotoSource?>(null)
    val photoSource = _photoSource.asStateFlow()
    private val _scenario = MutableStateFlow(DemoScenario.NORMAL)
    val scenario = _scenario.asStateFlow()
    private val _outcome = MutableStateFlow<DemoOutcome>(DemoOutcome.Idle)
    val outcome = _outcome.asStateFlow()
    private val _pendingCameraUri = MutableStateFlow(savedState.get<String>("pendingCameraUri")?.let { Uri.parse(it) })
    val pendingCameraUri = _pendingCameraUri.asStateFlow()
    private val _permissionHelp = MutableStateFlow(false)
    val permissionHelp = _permissionHelp.asStateFlow()
    private val _hint = MutableStateFlow<String?>(null)
    val hint = _hint.asStateFlow()
    private val _historyLoading = MutableStateFlow(true)
    val historyLoading = _historyLoading.asStateFlow()
    private val _storageError = MutableStateFlow<String?>(null)
    val storageError = _storageError.asStateFlow()
    private val _storageBusy = MutableStateFlow(false)
    val storageBusy = _storageBusy.asStateFlow()
    private val _storageUsage = MutableStateFlow<PreviewStorageUsage?>(null)
    val storageUsage = _storageUsage.asStateFlow()
    private val _storageUsageLoading = MutableStateFlow(false)
    val storageUsageLoading = _storageUsageLoading.asStateFlow()
    private val _storageUsageError = MutableStateFlow<String?>(null)
    val storageUsageError = _storageUsageError.asStateFlow()
    private val _feedbackRecordId = MutableStateFlow<String?>(null)
    val feedbackRecordId = _feedbackRecordId.asStateFlow()
    private val _feedbackSaving = MutableStateFlow(false)
    val feedbackSaving = _feedbackSaving.asStateFlow()
    private val _feedbackError = MutableStateFlow<String?>(null)
    val feedbackError = _feedbackError.asStateFlow()

    private var generation = 0
    private var recognitionJob: Job? = null
    private var pendingRecord: DemoRecord? = null
    private var pendingPhoto: PhotoSource? = null

    init {
        reloadHistory()
        cleanCaptureCache()
        reloadModel()
        viewModelScope.launch {
            try {
                _gateState.value = if (gate.isInstalled()) LeafGateState.Ready else LeafGateState.Missing
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                Log.w("LeafGate", "Cannot find installed model", failure)
                _gateState.value = LeafGateState.ImportFailed("无法读取本机门禁模型，请重新导入。")
            }
        }
    }

    fun installGateModels(files: List<Uri>) {
        if (files.isEmpty() || (_gateState.value !is LeafGateState.Missing &&
                _gateState.value !is LeafGateState.ImportFailed) || _outcome.value is DemoOutcome.Processing) return
        _gateState.value = LeafGateState.Importing(0)
        viewModelScope.launch {
            try {
                gate.install(files) { _gateState.value = LeafGateState.Importing(it) }
                _gateState.value = LeafGateState.Ready
            } catch (cancelled: CancellationException) {
                _gateState.value = LeafGateState.Missing
                throw cancelled
            } catch (failure: Exception) {
                Log.w("LeafGate", "Model import failed", failure)
                _gateState.value = LeafGateState.ImportFailed(
                    (failure as? LeafGateInstallError)?.message ?: "导入未完成，请检查本机存储空间和文件是否可读。",
                )
            }
        }
    }

    fun reloadModel() {
        if (modelLoadJob?.isActive == true) return
        _modelState.value = LeafModelState.Loading
        modelLoadJob = viewModelScope.launch {
            try {
                classifier.initialize()
                _modelState.value = LeafModelState.Ready()
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                Log.e("LeafInference", "Model initialization failed", failure)
                _modelState.value = LeafModelState.Failed("本机模型未能加载，请重试。若仍失败，请重新安装完整应用。")
            } catch (failure: LinkageError) {
                Log.e("LeafInference", "Native runtime unavailable", failure)
                _modelState.value = LeafModelState.Failed("这台设备无法加载推理运行库，请确认安装包与设备架构兼容。")
            } catch (failure: OutOfMemoryError) {
                Log.e("LeafInference", "Model allocation failed", failure)
                _modelState.value = LeafModelState.Failed("加载模型时内存不足，请关闭其他应用后重试。")
            }
        }
    }

    override fun onCleared() {
        classifier.close()
        gate.close()
        super.onCleared()
    }

    private fun setPendingCameraUri(uri: Uri?) {
        savedState["pendingCameraUri"] = uri?.toString()
        _pendingCameraUri.value = uri
    }

    private fun isCaptureHeld(file: File): Boolean {
        val uri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file)
        // The callback publishes the selected photo before clearing pendingCameraUri.
        return uri == _pendingCameraUri.value ||
            uri == (_photoSource.value as? PhotoSource.UriPhoto)?.uri || uri == savingPhotoUri.value
    }

    /** Best-effort automatic cleanup uses the same boundaries as the explicit user action. */
    private fun cleanCaptureCache() {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                captureCacheMutex.withLock { captureCache.clear(::isCaptureHeld) }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                // Leave files intact on failure. Settings can report and retry the operation.
            }
        }
    }

    fun dismissCaptureGuide() {
        _showCaptureGuide.value = false
        uiPreferences.edit().putBoolean("capture-guide-seen", true).apply()
    }

    fun setShakeToCapture(enabled: Boolean) = updateAssist(AssistPreferences.KEY_SHAKE) { it.copy(shakeToCapture = enabled) }
    fun setSpeakResult(enabled: Boolean) = updateAssist(AssistPreferences.KEY_SPEAK) { it.copy(speakResult = enabled) }
    fun setLargeTouch(enabled: Boolean) = updateAssist(AssistPreferences.KEY_LARGE_TOUCH) { it.copy(largeTouch = enabled) }

    fun setAppearance(mode: AppearanceMode) {
        if (_appearance.value == mode) return
        _appearance.value = mode
        uiPreferences.edit().putString(AppearanceMode.KEY, mode.name).apply()
    }

    private inline fun updateAssist(key: String, reduce: (AssistPreferences) -> AssistPreferences) {
        val next = reduce(_assist.value)
        _assist.value = next
        uiPreferences.edit().putBoolean(key, when (key) {
            AssistPreferences.KEY_SHAKE -> next.shakeToCapture
            AssistPreferences.KEY_SPEAK -> next.speakResult
            else -> next.largeTouch
        }).apply()
    }

    /** 回调读最新状态，避免主页退出后旧采样仍能触发。前台与外部输入由界面层把关。 */
    val shakeCaptureArmed: Boolean
        get() = isShakeCaptureArmed(
            _assist.value, _nav.value, _outcome.value,
            launchBlocked = _pendingCameraUri.value != null || _permissionHelp.value ||
                _hint.value != null || _feedbackRecordId.value != null,
        )

    /** 保存、返回前台或旋转屏幕后不应重播同一条识别结果。 */
    fun claimAutoSpeech(resultId: String): Boolean =
        _assist.value.speakResult && _nav.value.current == PreviewRoute.Result &&
            (_outcome.value as? DemoOutcome.Ready)?.result?.id == resultId && autoSpeech.take(resultId)

    fun refreshStorageUsage() {
        if (_storageUsageLoading.value) return
        _storageUsageLoading.value = true
        _storageUsageError.value = null
        viewModelScope.launch {
            try {
                val historyBytes = withContext(Dispatchers.IO) { storeMutex.withLock { store.historyBytes() } }
                val captureBytes = withContext(Dispatchers.IO) {
                    captureCacheMutex.withLock { captureCache.clearableBytes(::isCaptureHeld) }
                }
                _storageUsage.value = PreviewStorageUsage(historyBytes, captureBytes)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                _storageUsage.value = null
                _storageUsageError.value = "读取本地占用失败，请重试。"
            } finally {
                _storageUsageLoading.value = false
            }
        }
    }

    fun clearTemporaryCaptures() {
        if (_storageBusy.value || _storageUsageLoading.value) return
        _storageBusy.value = true
        viewModelScope.launch {
            try {
                val result = withContext(Dispatchers.IO) {
                    captureCacheMutex.withLock { captureCache.clear(::isCaptureHeld) }
                }
                _hint.value = when {
                    result.failed > 0 -> "部分临时照片清理失败，可稍后重试。已保存的历史不受影响。"
                    result.removed == 0 -> "没有可清理的临时照片。已保存的历史不受影响。"
                    else -> "已清理 ${result.removed} 张临时照片。已保存的历史不受影响。"
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                _hint.value = "未能清理临时照片，请重试。已保存的历史不受影响。"
            } finally {
                _storageBusy.value = false
                if (_nav.value.current == PreviewRoute.Settings) refreshStorageUsage()
            }
        }
    }

    fun reloadHistory() {
        if (_storageBusy.value) return
        _historyLoading.value = true
        _storageError.value = null
        runStore(
            action = { store.read() },
            onSuccess = { _storageError.value = null },
            onFailure = { _storageError.value = "本地记录读取失败，原文件已保留。请重试，或检查手机可用空间。" },
            onFinished = { _historyLoading.value = false },
        )
    }

    fun openPreview() { _nav.update { it.push(PreviewRoute.Preview) } }
    fun openCropDetail(name: String) { _nav.update { it.push(PreviewRoute.CropDetail(name)) } }

    /** 切换 Tab 重建单根，旧二级页不入栈；返回时由 SaveableStateHolder 恢复来源 Tab 的位置。 */
    fun switchTab(tab: PreviewTab) {
        resetFlow()
        _nav.value = NavStack(listOf(tab.rootRoute()))
    }

    fun openHistory() = switchTab(PreviewTab.RECORDS)
    fun openSupport() = switchTab(PreviewTab.ATLAS)
    fun openAbout() { _nav.update { it.push(PreviewRoute.About) } }
    fun openHelp(topic: PreviewHelpTopic) { _nav.update { it.push(PreviewRoute.Help(topic)) } }
    fun openDetail(id: String, origin: DetailOrigin) { _nav.update { it.push(PreviewRoute.Detail(id, origin)) } }

    private fun resetFlow() {
        cancelRecognition()
        _outcome.value = DemoOutcome.Idle
        pendingRecord = null
        pendingPhoto = null
        _photoSource.value = null
        setPendingCameraUri(null)
        _hint.value = null
        _feedbackRecordId.value = null
        cleanCaptureCache()
    }

    private fun applyBackSideEffects(from: PreviewRoute) {
        if (from == PreviewRoute.Result) cancelRecognition()
        if (from == PreviewRoute.Preview) {
            _photoSource.value = null
            _outcome.value = DemoOutcome.Idle
            _scenario.value = DemoScenario.NORMAL
            _hint.value = null
            pendingRecord = null
            pendingPhoto = null
            cleanCaptureCache()
        }
    }

    fun back() {
        if (_feedbackRecordId.value != null) { dismissFeedback(); return }
        applyBackSideEffects(_nav.value.current)
        _nav.update { it.pop() }
    }

    /** 系统返回：弹窗已由界面优先消费；false 表示已在识别根，Activity 应退出。 */
    fun systemBack(): Boolean {
        if (_feedbackRecordId.value != null) { dismissFeedback(); return true }
        val next = _nav.value.backOrExit() ?: return false
        applyBackSideEffects(_nav.value.current)
        _nav.value = next
        return true
    }
    fun setScenario(next: DemoScenario) { _scenario.value = next; _hint.value = null }
    fun showPermissionHelp() { _permissionHelp.value = true }
    fun dismissPermissionHelp() { _permissionHelp.value = false }
    fun consumeHint() { _hint.value = null }
    fun reportCaptureError(message: String) { setPendingCameraUri(null); _hint.value = message; cleanCaptureCache() }

    fun goHome() = switchTab(PreviewTab.RECOGNIZE)
    fun recognizeAnother() {
        returnToPreview()
        _photoSource.value = null
        _scenario.value = DemoScenario.NORMAL
        _hint.value = null
        cleanCaptureCache()
    }
    fun returnToPreview() {
        cancelRecognition()
        _outcome.value = DemoOutcome.Idle
        pendingRecord = null
        pendingPhoto = null
        _nav.update { it.popTo(PreviewRoute.Preview) }
    }

    fun prepareCameraUri(): Uri {
        check(captureDirectory.isDirectory || captureDirectory.mkdirs()) { "无法创建拍照缓存目录" }
        val file = File(captureDirectory, "leaf_${UUID.randomUUID()}.jpg")
        return FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file).also {
            setPendingCameraUri(it)
        }
    }
    fun onCameraResult(ok: Boolean, uri: Uri?) {
        if (ok && uri != null) _photoSource.value = PhotoSource.UriPhoto(uri)
        setPendingCameraUri(null)
        if (!ok) {
            if (_nav.value.current == PreviewRoute.Preview) _hint.value = "已取消拍照，当前照片保持不变"
            cleanCaptureCache()
            return
        }
        if (uri == null) { _hint.value = "相机未返回图片，请重试或改从相册选择"; return }
        _hint.value = null
        openPreview()
        cleanCaptureCache()
    }
    fun onGalleryResult(uri: Uri?) {
        if (uri == null) {
            if (_nav.value.current == PreviewRoute.Preview) _hint.value = "已取消选择，当前照片保持不变"
            return
        }
        _photoSource.value = PhotoSource.UriPhoto(uri)
        _hint.value = null
        openPreview()
        cleanCaptureCache()
    }
    fun useSample() {
        _photoSource.value = PhotoSource.Sample
        _hint.value = "已载入随包示例叶片，无需相机"
        openPreview()
        cleanCaptureCache()
    }
    fun startRecognition() {
        if (_photoSource.value == null) { _hint.value = "请先拍照、选择相册图片或使用示例"; return }
        if (_modelState.value !is LeafModelState.Ready) { _hint.value = "请先在预览页加载本机模型。"; return }
        if (_gateState.value != LeafGateState.Ready) { _hint.value = "请先在预览页导入离线叶片门禁模型。"; return }
        if (_outcome.value is DemoOutcome.Processing) return
        _nav.update { it.push(PreviewRoute.Result) }
        beginRecognition()
    }
    fun retryRecognition() = beginRecognition()

    private fun beginRecognition() {
        val source = _photoSource.value ?: return
        if (_outcome.value is DemoOutcome.Processing) return
        if (_modelState.value !is LeafModelState.Ready) {
            _outcome.value = DemoOutcome.RecognitionFailed("本机模型尚未就绪，请返回预览重新加载。")
            return
        }
        if (_gateState.value != LeafGateState.Ready) {
            _outcome.value = DemoOutcome.RecognitionFailed("离线叶片门禁尚未就绪，请返回预览导入模型。")
            return
        }
        pendingPhoto = null
        pendingRecord = null
        val myGeneration = ++generation
        recognitionJob?.cancel()
        _outcome.value = DemoOutcome.Processing
        recognitionJob = viewModelScope.launch {
            try {
                val checked = classifier.predictGated((source as? PhotoSource.UriPhoto)?.uri, gate::checkLeaf)
                if (myGeneration != generation) return@launch
                val prediction = when (checked) {
                    is LeafGatedResult.Accepted -> checked.prediction
                    LeafGatedResult.NotLeaf -> {
                        _outcome.value = DemoOutcome.NonLeaf
                        return@launch
                    }
                    LeafGatedResult.Unclear -> {
                        _outcome.value = DemoOutcome.RecognitionFailed("本机模型无法确认图中有叶片，未进行病害识别。建议更换清晰的叶片照片。")
                        return@launch
                    }
                }
                val result = prediction.toResult("local_${UUID.randomUUID()}")
                pendingPhoto = source
                pendingRecord = DemoRecord(
                    id = result.id, result = result,
                    photoKey = if (source == PhotoSource.Sample) "随包示例叶片" else "相机/相册图片",
                    createdAt = System.currentTimeMillis(),
                )
                _outcome.value = DemoOutcome.Ready(result, saved = false)
                commitRecord(result.id)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                Log.e("LeafInference", "Image inference failed", failure)
                if (myGeneration == generation) _outcome.value = DemoOutcome.RecognitionFailed(
                    if (failure is LeafGateFailure || failure is IllegalArgumentException || failure is IllegalStateException)
                        failure.message ?: "照片处理失败，请换一张照片后重试。"
                    else "识别未完成。请检查照片能否在本机打开，再重新选择或重试。")
            } catch (failure: LinkageError) {
                Log.e("LeafInference", "Native inference failed", failure)
                if (myGeneration == generation) _outcome.value = DemoOutcome.RecognitionFailed("推理运行库不可用，请返回预览重新加载或安装完整应用。")
            } catch (failure: OutOfMemoryError) {
                Log.e("LeafInference", "Image allocation failed", failure)
                if (myGeneration == generation) _outcome.value = DemoOutcome.RecognitionFailed("处理照片时内存不足，请选择较小的图片。")
            }
        }
    }
    fun retrySave() {
        val ready = _outcome.value as? DemoOutcome.Ready ?: return
        if (!ready.saved && !ready.deleted && !ready.saving) commitRecord(ready.result.id)
    }
    private fun commitRecord(id: String) {
        val draft = pendingRecord?.takeIf { it.id == id } ?: return
        val source = pendingPhoto ?: return
        if (_storageBusy.value) {
            updateReady(id) { it.copy(saving = false, saveError = "本地记录正在更新，请稍后重试保存。") }
            return
        }
        updateReady(id) { it.copy(saving = true, saveError = null) }
        savingPhotoUri.value = (source as? PhotoSource.UriPhoto)?.uri
        runStore(
            action = {
                when (source) {
                    PhotoSource.Sample -> store.save(draft)
                    is PhotoSource.UriPhoto -> {
                        val input = app.contentResolver.openInputStream(source.uri) ?: error("无法读取图片")
                        input.use { store.save(draft, it) }
                    }
                }
            },
            onSuccess = {
                val saved = DemoRules.find(_records.value, id)
                if (pendingRecord?.id == id && _photoSource.value == source && saved?.photoUri != null) {
                    val storedPhoto = PhotoSource.UriPhoto(Uri.parse(saved.photoUri))
                    _photoSource.value = storedPhoto
                    pendingPhoto = storedPhoto
                }
                updateReady(id) { it.copy(saved = true, saving = false, saveError = null) }
            },
            onFailure = { updateReady(id) { it.copy(saved = false, saving = false,
                saveError = "未能保存到本机，请检查可用空间和照片访问权限后重试。") } },
            onFinished = { savingPhotoUri.value = null; cleanCaptureCache() },
        )
    }
    private fun updateReady(id: String, change: (DemoOutcome.Ready) -> DemoOutcome.Ready) {
        _outcome.update { if (it is DemoOutcome.Ready && it.result.id == id) change(it) else it }
    }
    fun cancelRecognition() {
        generation++
        recognitionJob?.cancel()
        recognitionJob = null
        if (_outcome.value is DemoOutcome.Processing) _outcome.value = DemoOutcome.Idle
    }

    fun deleteRecord(id: String) {
        if (_storageBusy.value) return
        runStore(
            action = { store.delete(id) },
            onSuccess = {
                updateReady(id) { it.copy(saved = false, deleted = true, saving = false) }
                if (_feedbackRecordId.value == id) dismissFeedback()
                val current = _nav.value.current as? PreviewRoute.Detail
                if (current?.recordId == id) {
                    val target = when (current.from) {
                        DetailOrigin.HOME -> PreviewRoute.Home
                        DetailOrigin.RESULT -> PreviewRoute.Result
                        DetailOrigin.HISTORY -> PreviewRoute.History
                    }
                    _nav.update { it.popToOrHome(target) }
                }
            },
            onFailure = { _hint.value = "删除未完成，请重试。本地原始照片不会从系统相册移除。" },
        )
    }
    fun clearHistory() {
        if (_storageBusy.value) return
        runStore(
            action = { store.clear() },
            onSuccess = {
                val ready = _outcome.value as? DemoOutcome.Ready
                if (ready != null && ready.saved) updateReady(ready.result.id) { it.copy(saved = false, deleted = true) }
                dismissFeedback()
            },
            onFailure = { _hint.value = "清空未完成，请重试，或检查手机可用空间。" },
            onFinished = { if (_nav.value.current == PreviewRoute.Settings) refreshStorageUsage() },
        )
    }
    fun openFeedback(id: String) {
        if (DemoRules.find(_records.value, id) == null) { _hint.value = "请先将结果保存到本机，再填写反馈。"; return }
        _feedbackError.value = null
        _feedbackRecordId.value = id
    }
    fun dismissFeedback() { _feedbackRecordId.value = null; _feedbackError.value = null }
    fun submitFeedback(crop: String?, disease: String?) {
        val id = _feedbackRecordId.value ?: return
        if (_storageBusy.value) { _feedbackError.value = "本地记录正在更新，请稍后重试。"; return }
        val feedback = try { RecordFeedback(crop, disease, System.currentTimeMillis()) }
            catch (_: IllegalArgumentException) { _feedbackError.value = "请选择支持清单中的作物和病害，或仅报告识别有误。"; return }
        _feedbackSaving.value = true
        _feedbackError.value = null
        runStore(
            action = { store.saveFeedback(id, feedback) },
            onSuccess = { if (_feedbackRecordId.value == id) dismissFeedback() },
            onFailure = { _feedbackError.value = "反馈未保存，请检查可用空间后重试。" },
            onFinished = { _feedbackSaving.value = false },
        )
    }

    /** 所有文件操作串行离开主线程；只有成功落盘才更新界面。 */
    private fun runStore(
        action: () -> List<DemoRecord>,
        onSuccess: () -> Unit = {},
        onFailure: () -> Unit,
        onFinished: () -> Unit = {},
    ) {
        if (_storageBusy.value) return
        _storageBusy.value = true
        viewModelScope.launch {
            try {
                val updated = storeMutex.withLock { withContext(Dispatchers.IO) { action() } }
                _records.value = updated
                onSuccess()
            } catch (partial: PreviewLocalStore.CleanupIncompleteException) {
                _records.value = partial.records
                onSuccess()
                _hint.value = partial.message
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                onFailure()
            } finally {
                _storageBusy.value = false
                onFinished()
            }
        }
    }
}
