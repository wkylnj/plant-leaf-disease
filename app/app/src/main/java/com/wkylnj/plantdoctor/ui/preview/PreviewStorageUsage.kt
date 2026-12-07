package com.wkylnj.plantdoctor.ui.preview

import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS

/** Sizes of app-owned history and currently disposable camera captures, not system album files. */
data class PreviewStorageUsage(val historyBytes: Long, val clearableCaptureBytes: Long)

internal data class CaptureCleanup(val removed: Int, val failed: Int)

internal class PreviewCaptureCache(private val directory: File) {
    fun clearableBytes(isHeld: (File) -> Boolean): Long =
        managedFiles(directory, CAPTURE_NAME).filterNot(isHeld).sumOf(::managedFileBytes)

    fun clear(isHeld: (File) -> Boolean): CaptureCleanup {
        var removed = 0
        var failed = 0
        for (file in managedFiles(directory, CAPTURE_NAME)) {
            // Recheck just before deleting. A camera result or save can still be in flight.
            if (isHeld(file)) continue
            try {
                if (Files.deleteIfExists(file.toPath())) removed++
            } catch (_: IOException) {
                failed++
            } catch (_: SecurityException) {
                failed++
            }
        }
        return CaptureCleanup(removed, failed)
    }

    private companion object {
        val CAPTURE_NAME = Regex("leaf_[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}\\.jpg")
    }
}

internal fun managedFiles(directory: File, pattern: Regex): List<File> {
    if (Files.notExists(directory.toPath(), NOFOLLOW_LINKS)) return emptyList()
    if (!Files.isDirectory(directory.toPath(), NOFOLLOW_LINKS)) throw IOException("本地存储目录无法访问")
    val entries = directory.listFiles() ?: throw IOException("无法列出本地文件")
    return entries.filter { pattern.matches(it.name) && Files.isRegularFile(it.toPath(), NOFOLLOW_LINKS) }
}

internal fun managedFileBytes(file: File): Long {
    if (Files.notExists(file.toPath(), NOFOLLOW_LINKS)) return 0
    if (!Files.isRegularFile(file.toPath(), NOFOLLOW_LINKS)) throw IOException("本地存储文件无法读取")
    return Files.size(file.toPath())
}
