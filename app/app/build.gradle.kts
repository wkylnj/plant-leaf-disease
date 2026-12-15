plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val leafVlmSourceDir = providers.gradleProperty("leafVlmSourceDir")
val leafVlmAbi = providers.gradleProperty("leafVlmAbi")
// 本机 cmake 在同时启用 C 和 CXX 时崩溃（0xC0000409），临时跳过原生层出包。
// 跳过时不含 libleaf_gate.so，叶片门禁会给出"无法运行"的提示，其余功能正常。
val leafGateSkipNative = providers.gradleProperty("leafGateSkipNative")
    .map { it.toBoolean() }.orElse(false)

android {
    namespace = "com.wkylnj.plantdoctor"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    if (!leafGateSkipNative.get()) {
        externalNativeBuild {
            cmake {
                path = file("src/main/cpp/CMakeLists.txt")
                version = "3.22.1"
            }
        }
    }

    defaultConfig {
        ndk {
            abiFilters += leafVlmAbi.orNull?.let { listOf(it) } ?: listOf("arm64-v8a", "x86_64")
        }
        if (!leafGateSkipNative.get()) {
            externalNativeBuild {
                cmake {
                    targets += "leaf_gate"
                    arguments += listOf("-DANDROID_STL=c++_static", "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON")
                    leafVlmSourceDir.orNull?.let {
                        arguments += "-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=${file(it).invariantSeparatorsPath}"
                    }
                }
            }
        }
        applicationId = "com.wkylnj.plantdoctor"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // 后端地址。10.0.2.2 是安卓模拟器访问宿主机 127.0.0.1 的固定别名，
        // 真机要改成电脑在局域网里的 IP（如 http://192.168.1.10:8000）。
        buildConfigField("String", "API_BASE", "\"http://10.0.2.2:8000\"")
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    androidResources {
        noCompress += "onnx"
    }

    sourceSets.getByName("test").resources.srcDir("src/main/assets")

    packaging {
        resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}")
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
    implementation("androidx.exifinterface:exifinterface:1.3.7")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    debugImplementation("androidx.compose.ui:ui-tooling")

    testImplementation("junit:junit:4.13.2")
    // Same native runtime version as Android, for golden CPU inference on the build host.
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.23.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.6.1")
}
