package com.wkylnj.plantdoctor.inference

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest

internal class LeafGateInstallError(message: String) : IOException(message)

internal data class LeafGateArtifact(val name: String, val bytes: Long, val sha256: String)
internal data class LeafGatePaths(val language: File, val vision: File)

/** Only complete, checksum-verified pairs are published to the native runtime. */
internal class LeafGateModelPack(private val app: Context) {
    private val root = File(app.noBackupFilesDir, "leaf-gate")
    private val target = File(root, LeafGatePackSpec.ID)

    fun installed(): LeafGatePaths? {
        val language = File(target, LeafGatePackSpec.language.name)
        val vision = File(target, LeafGatePackSpec.vision.name)
        return if (language.isFile && language.length() == LeafGatePackSpec.language.bytes &&
            vision.isFile && vision.length() == LeafGatePackSpec.vision.bytes) {
            LeafGatePaths(language, vision)
        } else null
    }

    fun install(uris: List<Uri>, onProgress: (Int) -> Unit, checkCancelled: () -> Unit) {
        if (installed() != null) return
        val resolver = app.contentResolver
        val specs = listOf(LeafGatePackSpec.language, LeafGatePackSpec.vision)
        if (uris.distinct().size != specs.size || uris.size != specs.size) missingPair()
        val chosen = mutableMapOf<LeafGateArtifact, Uri>()
        for (uri in uris) {
            checkCancelled()
            val info = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)
                ?.use { cursor ->
                    if (!cursor.moveToFirst()) return@use null
                    val name = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    val size = cursor.getColumnIndex(OpenableColumns.SIZE)
                    (if (name >= 0 && !cursor.isNull(name)) cursor.getString(name) else null) to
                        (if (size >= 0 && !cursor.isNull(size)) cursor.getLong(size).takeIf { it >= 0 } else null)
                }
            val named = specs.singleOrNull { it.name == info?.first }
            val spec = named ?: specs.singleOrNull { it.bytes == info?.second } ?: missingPair()
            val length = info?.second
            if (length != null && length != spec.bytes) {
                throw LeafGateInstallError("${spec.name} 大小不符，请重新获取完整文件。")
            }
            if (chosen.put(spec, uri) != null) missingPair()
        }

        if (!root.isDirectory && !root.mkdirs()) throw LeafGateInstallError("无法创建本机模型目录。")
        val pending = File(root, ".importing")
        if (pending.exists() && !pending.deleteRecursively()) throw LeafGateInstallError("无法清理上次导入留下的临时文件。")
        val total = specs.sumOf { it.bytes }
        if (root.usableSpace < total + 64L * 1024 * 1024) {
            throw LeafGateInstallError("设备空间不足，导入时还需至少 ${((total / 1024.0 / 1024.0 / 1024.0) * 10).toInt() / 10.0 + 0.1} GB 可用空间。")
        }
        if (!pending.mkdir()) throw LeafGateInstallError("无法创建离线模型暂存目录。")
        try {
            var copied = 0L
            var percent = -1
            val buffer = ByteArray(1024 * 1024)
            for (spec in specs) {
                val hash = MessageDigest.getInstance("SHA-256")
                val from = resolver.openInputStream(chosen.getValue(spec))
                    ?: throw LeafGateInstallError("无法读取 ${spec.name}，请确认它已经保存到本机。")
                var length = 0L
                from.use { input ->
                    FileOutputStream(File(pending, spec.name)).use { output ->
                        while (true) {
                            checkCancelled()
                            val count = input.read(buffer)
                            if (count < 0) break
                            if (count == 0) continue
                            length += count
                            if (length > spec.bytes) throw LeafGateInstallError("${spec.name} 大小不符。")
                            hash.update(buffer, 0, count)
                            output.write(buffer, 0, count)
                            copied += count
                            val next = (copied * 99L / total).toInt()
                            if (next != percent) { percent = next; onProgress(next) }
                        }
                        if (length != spec.bytes || hash.digest().toHex() != spec.sha256) {
                            throw LeafGateInstallError("${spec.name} 校验失败，请重新获取正确的模型文件。")
                        }
                        output.fd.sync()
                    }
                }
            }
            checkCancelled()
            if (target.exists() && !target.deleteRecursively()) throw LeafGateInstallError("无法替换旧的模型文件。")
            if (!pending.renameTo(target)) throw LeafGateInstallError("无法完成离线模型安装。")
            onProgress(100)
        } finally {
            if (pending.exists()) pending.deleteRecursively()
        }
    }

    private fun missingPair(): Nothing = throw LeafGateInstallError(
        "请同时选择 Qwen3-VL-2B 的两个配套 GGUF 文件（语言模型和视觉投影）。",
    )

    private fun ByteArray.toHex() = joinToString("") { "%02x".format(it.toInt() and 0xff) }
}
