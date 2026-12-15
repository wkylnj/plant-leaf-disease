package com.wkylnj.plantdoctor.ui.preview

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow

/** 可选的田间辅助运行时；公开方法由前台界面在主线程调用。 */
class PreviewAssistRuntime(private val context: Context) {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val accelerometer = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val detector = ShakeDetector()
    private var listener: SensorEventListener? = null

    private val main = Handler(Looper.getMainLooper())
    private var tts: TextToSpeech? = null
    private var released = false
    private var utteranceSequence = 0L
    private var activeUtterance: String? = null
    private val _hasChineseSpeech = MutableStateFlow<Boolean?>(null)
    val hasChineseSpeech = _hasChineseSpeech.asStateFlow()
    private val _isSpeaking = MutableStateFlow(false)
    val isSpeaking = _isSpeaking.asStateFlow()

    val hasAccelerometer: Boolean get() = accelerometer != null

    /** 仅选择系统引擎已安装的中文离线语音，不退回到联网语音或其他语言。 */
    fun detectChineseSpeech() {
        if (released || tts != null || _hasChineseSpeech.value != null) return
        try {
            tts = TextToSpeech(context) { status ->
                // 初始化失败时回调也可能早于构造器返回；统一在主线程下一轮读取实例。
                main.post {
                    if (!released) {
                        _hasChineseSpeech.value = status == TextToSpeech.SUCCESS && configureChineseVoice()
                    }
                }
            }
        } catch (failure: RuntimeException) {
            Log.w(TAG, "TextToSpeech unavailable", failure)
            _hasChineseSpeech.value = false
        }
    }

    private fun configureChineseVoice(): Boolean {
        val engine = tts ?: return false
        return try {
            val voice = engine.voices.orEmpty().asSequence()
                .filter {
                    it.locale.language == "zh" && !it.isNetworkConnectionRequired &&
                        it.features?.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED) != true
                }
                .sortedWith(compareByDescending { it.locale.country == "CN" || it.locale.script == "Hans" })
                .firstOrNull { engine.setVoice(it) == TextToSpeech.SUCCESS } ?: return false
            Log.d(TAG, "Installed offline Chinese voice selected: ${voice.locale}")
            engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String) = Unit
                override fun onDone(utteranceId: String) = postSpeechEnded(utteranceId)
                @Deprecated("Legacy TTS error callback")
                override fun onError(utteranceId: String) = postSpeechEnded(utteranceId)
                override fun onError(utteranceId: String, errorCode: Int) = postSpeechEnded(utteranceId)
                override fun onStop(utteranceId: String, interrupted: Boolean) = postSpeechEnded(utteranceId)
            }) == TextToSpeech.SUCCESS
        } catch (failure: RuntimeException) {
            Log.w(TAG, "Chinese voice unavailable", failure)
            false
        }
    }

    /** 调用方只在前台识别根页注册；回调再次检查最新状态，拦住已排队的旧采样。 */
    fun startShakeListen(armed: () -> Boolean, onShake: () -> Unit) {
        val manager = sensorManager ?: return
        val sensor = accelerometer ?: return
        if (released) return
        stopShakeListen()
        val shakeListener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                if (listener !== this) return
                if (!armed()) { detector.reset(); return }
                val values = event.values
                if (values.size < 3) return
                if (detector.onSample(values[0], values[1], values[2], event.timestamp / 1_000_000L)) onShake()
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }
        try {
            if (manager.registerListener(shakeListener, sensor, SensorManager.SENSOR_DELAY_GAME)) {
                listener = shakeListener
            }
        } catch (failure: RuntimeException) {
            Log.w(TAG, "Accelerometer unavailable", failure)
        }
    }

    fun stopShakeListen() {
        val previous = listener
        listener = null
        detector.reset()
        if (previous != null) sensorManager?.unregisterListener(previous)
    }

    /** 触发时的短震动反馈；失败不影响拍照入口。 */
    fun confirmHaptic() {
        val vibrator = obtainVibrator() ?: return
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createOneShot(SHAKE_FEEDBACK_MS, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                @Suppress("DEPRECATION")
                vibrator.vibrate(SHAKE_FEEDBACK_MS)
            }
        } catch (failure: RuntimeException) {
            Log.w(TAG, "Haptic feedback unavailable", failure)
        }
    }

    private fun obtainVibrator(): Vibrator? = try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        }
    } catch (failure: RuntimeException) {
        Log.w(TAG, "Vibrator unavailable", failure)
        null
    }

    fun speak(result: DemoResult) {
        val engine = tts ?: return
        if (released || _hasChineseSpeech.value != true) return
        val id = "leaf-result-${++utteranceSequence}"
        activeUtterance = id
        _isSpeaking.value = true
        try {
            if (engine.speak(ResultSpeechScript.build(result), TextToSpeech.QUEUE_FLUSH, null, id) != TextToSpeech.SUCCESS) {
                speechEnded(id)
            }
        } catch (failure: RuntimeException) {
            Log.w(TAG, "Speak failed", failure)
            speechEnded(id)
        }
    }

    private fun postSpeechEnded(utteranceId: String) {
        main.post { speechEnded(utteranceId) }
    }

    private fun speechEnded(utteranceId: String) {
        if (activeUtterance != utteranceId) return
        activeUtterance = null
        _isSpeaking.value = false
    }

    fun stopSpeaking() {
        speechEnded(activeUtterance ?: return)
        try {
            tts?.stop()
        } catch (failure: RuntimeException) {
            Log.w(TAG, "Stop speaking failed", failure)
        }
    }

    fun release() {
        released = true
        stopShakeListen()
        stopSpeaking()
        try {
            tts?.shutdown()
        } catch (failure: RuntimeException) {
            Log.w(TAG, "TTS shutdown failed", failure)
        }
        tts = null
    }

    companion object {
        private const val TAG = "LeafAssist"
        private const val SHAKE_FEEDBACK_MS = 60L
    }
}
