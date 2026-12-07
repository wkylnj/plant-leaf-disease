package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.DemoRecord
import com.wkylnj.plantdoctor.ui.preview.DemoRules
import com.wkylnj.plantdoctor.ui.preview.DemoScenario
import com.wkylnj.plantdoctor.ui.preview.PreviewLocalStore
import com.wkylnj.plantdoctor.ui.preview.RecordFeedback
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.URI

/** Exercise real files and fresh store instances, without Android or a server. */
class PreviewLocalStoreTest {
    @get:Rule val temporary = TemporaryFolder()

    private val directory get() = File(temporary.root, "history")
    private fun store() = PreviewLocalStore(directory)
    private fun record(id: String = "record_1", at: Long = 1L): DemoRecord = DemoRecord(
        id, requireNotNull(DemoRules.resultFor(DemoScenario.NORMAL, id)),
        photoKey = "随包示例叶片", createdAt = at,
    )
    private fun reject(action: () -> Unit) {
        try {
            action()
            fail("Expected operation to fail")
        } catch (_: IllegalArgumentException) {
        } catch (_: IllegalStateException) {
        } catch (_: IOException) {
        }
    }

    @Test fun newDirectoryStartsEmpty() {
        assertEquals(emptyList<DemoRecord>(), store().read())
        assertFalse(directory.exists())
    }

    @Test fun reopeningRestoresAllFieldsAndNewestFirst() {
        val first = record("first", 1L)
        val second = record("second", 2L)
        store().save(second)
        store().save(first)
        assertEquals(listOf(second, first), store().read())
    }

    @Test fun photoIsCopiedAndSurvivesSourceDeletion() {
        val source = temporary.newFile("original.jpg").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
        val row = source.inputStream().use { store().save(record(), it).single() }
        val copy = File(URI(requireNotNull(row.photoUri)))
        assertNotEquals(source.canonicalFile, copy.canonicalFile)
        assertArrayEquals(source.readBytes(), copy.readBytes())
        assertTrue(source.delete())
        assertEquals(row, store().read().single())
        assertArrayEquals(byteArrayOf(1, 2, 3, 4), copy.readBytes())
    }

    @Test fun savingSameIdPreservesPhotoAndFeedbackWithoutReadingAgain() {
        val original = byteArrayOf(7, 8, 9)
        original.inputStream().use { store().save(record(), it) }
        val feedback = RecordFeedback("番茄", "早疫病", 2L)
        val expected = store().saveFeedback("record_1", feedback)
        val unreadable = object : InputStream() {
            override fun read(): Int = throw AssertionError("Duplicate save must not read photo again")
        }
        assertEquals(expected, store().save(record(at = 9L), unreadable))
        assertArrayEquals(original, File(URI(requireNotNull(store().read().single().photoUri))).readBytes())
    }

    @Test fun feedbackPersistsAndDoesNotChangePrediction() {
        val initial = record()
        store().save(initial)
        val corrected = RecordFeedback("番茄", "早疫病", 2L)
        store().saveFeedback(initial.id, corrected)
        assertEquals(initial.copy(feedback = corrected), store().read().single())
        val unspecified = RecordFeedback(createdAt = 3L)
        store().saveFeedback(initial.id, unspecified)
        assertEquals(initial.copy(feedback = unspecified), store().read().single())
    }

    @Test fun invalidFeedbackAndMissingRecordLeaveHistoryUntouched() {
        store().save(record())
        val expected = store().read()
        reject { RecordFeedback("番茄", "不存在的类别", 2L) }
        reject { RecordFeedback("番茄", null, 2L) }
        reject { store().saveFeedback("missing", RecordFeedback(createdAt = 2L)) }
        assertEquals(expected, store().read())
    }

    @Test fun deletingRecordRemovesOnlyItsPrivatePhoto() {
        val source = temporary.newFile("source.jpg").apply { writeBytes(byteArrayOf(5, 6)) }
        val first = source.inputStream().use { store().save(record("first"), it).single() }
        val second = record("second", 2L)
        store().save(second)
        assertEquals(listOf(second), store().delete(first.id))
        assertFalse(File(URI(requireNotNull(first.photoUri))).exists())
        assertTrue(source.exists())
        assertEquals(listOf(second), store().read())
        assertEquals(listOf(second), store().delete(first.id))
    }

    @Test fun clearRemovesPrivateCopiesAndPreservesExternalOriginal() {
        val original = temporary.newFile("camera.jpg").apply { writeBytes(byteArrayOf(4, 5)) }
        original.inputStream().use { store().save(record(), it) }
        store().save(record("sample", 2L))
        val orphan = File(directory, "images/orphan.img").apply { writeBytes(byteArrayOf(9)) }
        assertEquals(emptyList<DemoRecord>(), store().clear())
        assertEquals(emptyList<DemoRecord>(), store().read())
        assertTrue(original.exists())
        assertFalse(orphan.exists())
        assertTrue(File(directory, "images").listFiles().orEmpty().isEmpty())
    }

    @Test fun failedPhotoReadLeavesExistingHistoryAndNoTemporaryCopy() {
        val existing = record("existing")
        store().save(existing)
        val broken = object : InputStream() {
            override fun read(): Int = throw IOException("Simulated source read failure")
        }
        reject { store().save(record("broken", 2L), broken) }
        assertEquals(listOf(existing), store().read())
        assertTrue(File(directory, "images").listFiles().orEmpty().isEmpty())
    }

    @Test fun indexValidationFailureRollsBackNewPhoto() {
        val existing = record("existing")
        store().save(existing)
        val pending = record("pending", 2L).let {
            it.copy(result = it.result.copy(symptoms = "x".repeat(16385)))
        }
        reject { byteArrayOf(1, 2).inputStream().use { store().save(pending, it) } }
        assertEquals(listOf(existing), store().read())
        assertTrue(File(directory, "images").listFiles().orEmpty().isEmpty())
    }

    @Test fun corruptedIndexIsPreservedAndCannotBeOverwrittenBySave() {
        store().save(record())
        val index = File(directory, "records.properties")
        index.writeText("version=999\ncount=0\n")
        val corrupted = index.readBytes()
        reject { store().read() }
        reject { store().save(record("new", 2L)) }
        assertArrayEquals(corrupted, index.readBytes())
    }

    @Test fun unsafeIdsExternalUrisAndInvalidNumbersAreRejected() {
        val original = temporary.newFile("external.jpg").apply { writeBytes(byteArrayOf(3)) }
        reject { store().save(record("../escape")) }
        reject { store().save(record().copy(photoUri = original.toURI().toString())) }
        reject { store().save(record().copy(result = record().result.copy(confidence = Double.NaN))) }
        reject { store().save(record().copy(createdAt = 0)) }
        reject { store().save(record().copy(photoKey = "相机/相册图片")) }
        assertTrue(original.exists())
        assertTrue(store().read().isEmpty())
    }

    @Test fun failedPhotoCleanupStillReportsCommittedDeletion() {
        val row = byteArrayOf(1).inputStream().use { store().save(record(), it).single() }
        val photo = File(URI(requireNotNull(row.photoUri)))
        assertTrue(photo.delete())
        assertTrue(photo.mkdir())
        File(photo, "locked-child").writeText("block directory removal")
        try {
            store().delete(row.id)
            fail("Expected cleanup warning")
        } catch (warning: PreviewLocalStore.CleanupIncompleteException) {
            assertTrue(warning.records.isEmpty())
            assertEquals(warning.records, store().read())
            assertTrue(photo.exists())
        }
    }

    @Test fun failedClearCleanupCanBeRetriedAfterIndexWasCleared() {
        val row = byteArrayOf(2).inputStream().use { store().save(record(), it).single() }
        val photo = File(URI(requireNotNull(row.photoUri)))
        assertTrue(photo.delete())
        assertTrue(photo.mkdir())
        val blocker = File(photo, "locked-child").apply { writeText("block directory removal") }
        try {
            store().clear()
            fail("Expected cleanup warning")
        } catch (warning: PreviewLocalStore.CleanupIncompleteException) {
            assertTrue(warning.records.isEmpty())
            assertEquals(warning.records, store().read())
        }
        assertTrue(blocker.delete())
        assertTrue(store().clear().isEmpty())
        assertFalse(photo.exists())
    }

}
