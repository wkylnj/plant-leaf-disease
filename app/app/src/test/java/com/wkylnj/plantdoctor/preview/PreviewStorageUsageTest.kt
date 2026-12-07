package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.DemoRecord
import com.wkylnj.plantdoctor.ui.preview.DemoRules
import com.wkylnj.plantdoctor.ui.preview.DemoScenario
import com.wkylnj.plantdoctor.ui.preview.PreviewCaptureCache
import com.wkylnj.plantdoctor.ui.preview.PreviewLocalStore
import java.io.File
import java.io.IOException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class PreviewStorageUsageTest {
    @get:Rule val folder = TemporaryFolder()

    @Test fun missingCaptureDirectoryDoesNotGetCreated() {
        val path = File(folder.root, "captures")
        val cache = PreviewCaptureCache(path)
        assertEquals(0L, cache.clearableBytes { false })
        assertEquals(0, cache.clear { false }.removed)
        assertFalse(path.exists())
    }

    @Test fun cacheClearKeepsActivePicturesAndLeavesOtherDirectoriesUntouched() {
        val directory = folder.newFolder("captures")
        val disposable = capture(directory, 1, 11)
        val pendingCamera = capture(directory, 2, 21)
        val previewed = capture(directory, 3, 31)
        val copying = capture(directory, 4, 41)
        val foreign = File(directory, "user.jpg").apply { writeBytes(ByteArray(5)) }
        val historyDirectory = folder.newFolder("leaf-history")
        val store = PreviewLocalStore(historyDirectory)
        val result = checkNotNull(DemoRules.resultFor(DemoScenario.NORMAL, "r1"))
        store.save(DemoRecord(result.id, result, "相机/相册图片", createdAt = 1000), ByteArray(17).inputStream())
        val album = capture(folder.newFolder("album"), 1, 13)
        val holds = setOf(pendingCamera, previewed, copying)
        val cache = PreviewCaptureCache(directory)
        assertEquals(11L, cache.clearableBytes { it in holds })
        val cleaned = cache.clear { it in holds }
        assertEquals(1, cleaned.removed)
        assertEquals(0, cleaned.failed)
        assertFalse(disposable.exists())
        assertTrue((holds + foreign + album).all(File::isFile))
        assertEquals(result, store.read().single().result)
        assertEquals(17L, File(historyDirectory, "images/r1.img").length())
        assertEquals(0L, cache.clearableBytes { it in holds })
    }

    @Test fun invalidCaptureDirectoryDoesNotReportZeroBytesAsSuccess() {
        val path = folder.newFile("captures")
        assertThrows(IOException::class.java) { PreviewCaptureCache(path).clearableBytes { false } }
    }

    @Test fun historySizeCountsIndexAndManagedCopiesOnly() {
        val directory = folder.newFolder("leaf-history")
        val store = PreviewLocalStore(directory)
        assertEquals(0L, store.historyBytes())
        val result = checkNotNull(DemoRules.resultFor(DemoScenario.NORMAL, "r2"))
        store.save(DemoRecord(result.id, result, "相机/相册图片", createdAt = 2000), ByteArray(19).inputStream())
        File(directory, "images/unrelated.tmp").writeBytes(ByteArray(100))
        val index = File(directory, "records.properties")
        assertEquals(index.length() + 19, store.historyBytes())
        store.clear()
        assertEquals(index.length(), store.historyBytes())
    }

    private fun capture(directory: File, id: Int, bytes: Int): File =
        File(directory, "leaf_00000000-0000-0000-0000-${id.toString().padStart(12, '0')}.jpg")
            .apply { writeBytes(ByteArray(bytes)) }
}
