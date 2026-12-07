package com.wkylnj.plantdoctor

import android.os.Bundle
import android.os.Build
import android.graphics.Color as AndroidColor
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import com.wkylnj.plantdoctor.ui.preview.PreviewApp

/**
 * 唯一 Activity。
 *
 * 当前入口是纯前端演示 PreviewApp：不调用旧 MainViewModel / ApiClient，
 * 不连接后端、不运行模型、不写数据库。旧页面与数据层文件保持原样，
 * 待真实推理接入时再切换入口。
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(AndroidColor.BLACK),
            navigationBarStyle = SystemBarStyle.dark(AndroidColor.BLACK),
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        setContent {
            PreviewApp()
        }
    }
}
