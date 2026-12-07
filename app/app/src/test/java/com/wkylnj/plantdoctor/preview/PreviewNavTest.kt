package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.DetailOrigin
import com.wkylnj.plantdoctor.ui.preview.NavStack
import com.wkylnj.plantdoctor.ui.preview.PreviewHelpTopic
import com.wkylnj.plantdoctor.ui.preview.PreviewRoute
import com.wkylnj.plantdoctor.ui.preview.PreviewTab
import com.wkylnj.plantdoctor.ui.preview.asTab
import com.wkylnj.plantdoctor.ui.preview.rootRoute
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** 四 Tab 导航：单根、二级页隐藏底栏、返回恢复来源 Tab、识别根才退出。 */
class PreviewNavTest {

    @Test
    fun fourTabRootsAreDistinctAndRoundTrip() {
        assertEquals(4, PreviewTab.entries.size)
        PreviewTab.entries.forEach { tab ->
            assertEquals(tab, tab.rootRoute().asTab())
            assertTrue(NavStack(listOf(tab.rootRoute())).isRoot)
        }
        assertEquals(
            setOf(PreviewRoute.Home, PreviewRoute.Support, PreviewRoute.History, PreviewRoute.Settings),
            PreviewTab.entries.map { it.rootRoute() }.toSet(),
        )
    }

    @Test
    fun switchingTabRebuildsSingleRootWithoutAccumulation() {
        val deep = NavStack()
            .push(PreviewRoute.Preview)
            .push(PreviewRoute.Result)
            .push(PreviewRoute.Detail("demo_0001", DetailOrigin.RESULT))
        assertFalse(deep.isRoot)

        val records = deep.switchTab(PreviewTab.RECORDS)
        assertEquals(1, records.entries.size)
        assertEquals(PreviewRoute.History, records.current)

        val recognize = records.switchTab(PreviewTab.RECOGNIZE)
        assertEquals(1, recognize.entries.size)
        assertEquals(PreviewRoute.Home, recognize.current)
        assertEquals(recognize, recognize.switchTab(PreviewTab.RECOGNIZE))
    }

    @Test
    fun backFromSecondaryReturnsToOriginatingTab() {
        val detail = NavStack(listOf(PreviewRoute.History))
            .push(PreviewRoute.Detail("demo_0001", DetailOrigin.HISTORY))
        assertFalse(detail.isRoot)
        assertEquals(PreviewRoute.History, detail.pop().current)
        assertTrue(detail.pop().isRoot)

        val crop = NavStack(listOf(PreviewRoute.Support)).push(PreviewRoute.CropDetail("番茄"))
        assertEquals(PreviewRoute.Support, crop.pop().current)

        val help = NavStack(listOf(PreviewRoute.Settings)).push(PreviewRoute.Help(PreviewHelpTopic.STORAGE))
        assertEquals(PreviewRoute.Settings, help.pop().current)
    }

    @Test
    fun systemBackFromSecondaryPopsOneLevel() {
        val deep = NavStack()
            .push(PreviewRoute.Preview)
            .push(PreviewRoute.Result)
            .push(PreviewRoute.Help(PreviewHelpTopic.RESULTS))
        assertEquals(PreviewRoute.Result, deep.backOrExit()?.current)
        assertEquals(PreviewRoute.Preview, deep.backOrExit()?.backOrExit()?.current)
    }

    @Test
    fun systemBackReturnsToRecognizeThenExits() {
        val mine = NavStack(listOf(PreviewRoute.Settings))
        val recognize = mine.backOrExit() ?: error("non-recognize root must not exit")
        assertEquals(PreviewRoute.Home, recognize.current)
        assertNull(recognize.backOrExit())
    }

    @Test
    fun systemBackFromRecognizeRootExitsImmediately() {
        assertNull(NavStack().backOrExit())
    }

    @Test
    fun detailDeletionFallsBackToRecordsRoot() {
        val detail = NavStack()
            .push(PreviewRoute.History)
            .push(PreviewRoute.Detail("demo_0001", DetailOrigin.HISTORY))
        assertEquals(PreviewRoute.History, detail.popToOrHome(PreviewRoute.History).current)

        val orphan = NavStack(listOf(PreviewRoute.Settings))
            .push(PreviewRoute.Detail("other", DetailOrigin.HISTORY))
        assertEquals(PreviewRoute.Home, orphan.popToOrHome(PreviewRoute.History).current)
    }
}
