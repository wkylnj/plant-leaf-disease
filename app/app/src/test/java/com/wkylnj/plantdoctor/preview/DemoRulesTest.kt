package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.DemoRecord
import com.wkylnj.plantdoctor.ui.preview.DemoResult
import com.wkylnj.plantdoctor.ui.preview.DemoRules
import com.wkylnj.plantdoctor.ui.preview.DemoScenario
import com.wkylnj.plantdoctor.ui.preview.DetailOrigin
import com.wkylnj.plantdoctor.ui.preview.NavStack
import com.wkylnj.plantdoctor.ui.preview.PreviewRoute
import com.wkylnj.plantdoctor.ui.preview.ResultStatus
import com.wkylnj.plantdoctor.ui.preview.SupportCatalog
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** 纯 JVM 单测：覆盖演示数据、历史去重与导航栈规则。 */
class DemoRulesTest {

    private fun record(id: String, at: Long): DemoRecord {
        val result: DemoResult = requireNotNull(DemoRules.resultFor(DemoScenario.NORMAL, id))
        return DemoRecord(id = id, result = result, photoKey = "随包示例叶片", createdAt = at)
    }

    @Test
    fun resultFor_scenariosProduceExpectedDemoData() {
        val normal = DemoRules.resultFor(DemoScenario.NORMAL, DemoRules.nextRecordId(1))
        assertNotNull(normal)
        assertEquals(ResultStatus.HEALTHY, normal!!.status)
        assertTrue(normal.confidence > 0.9)
        assertEquals(3, normal.candidates.size)

        val low = DemoRules.resultFor(DemoScenario.LOW_CONFIDENCE, DemoRules.nextRecordId(2))
        assertNotNull(low)
        assertEquals(ResultStatus.LOW_CONFIDENCE, low!!.status)
        assertTrue(low.confidence in 0.5..0.7)
        assertEquals(2, low.candidates.drop(1).take(2).size)

        assertNull(DemoRules.resultFor(DemoScenario.RECOGNITION_FAILED, DemoRules.nextRecordId(3)))
        assertNotNull(DemoRules.resultFor(DemoScenario.SAVE_FAILED, DemoRules.nextRecordId(4)))
    }

    @Test
    fun writesHistory_onlySuccessfulNonSaveFailScenarios() {
        assertTrue(DemoRules.writesHistory(DemoScenario.NORMAL))
        assertTrue(DemoRules.writesHistory(DemoScenario.LOW_CONFIDENCE))
        assertFalse(DemoRules.writesHistory(DemoScenario.SAVE_FAILED))
        assertFalse(DemoRules.writesHistory(DemoScenario.RECOGNITION_FAILED))
    }

    @Test
    fun upsert_isIdempotentAndNewestFirst() {
        val first = record(DemoRules.nextRecordId(1), 100L)
        val second = record(DemoRules.nextRecordId(2), 200L)
        val list = DemoRules.upsert(DemoRules.upsert(emptyList(), first), second)
        assertEquals(listOf(second.id, first.id), list.map { it.id })

        val sameIdAgain = record(second.id, 999L)
        val deduped = DemoRules.upsert(list, sameIdAgain)
        assertEquals(2, deduped.size)
        assertEquals(list, deduped)
    }

    @Test
    fun recentAndDelete_operateOnlyOnInMemoryList() {
        val records = (1..5).map { record(DemoRules.nextRecordId(it), it.toLong()) }
        assertEquals(3, DemoRules.recent(records, 3).size)
        assertEquals(records.take(3), DemoRules.recent(records, 3))
        assertEquals(0, DemoRules.recent(records, 0).size)

        val remaining = DemoRules.delete(records, DemoRules.nextRecordId(3))
        assertEquals(4, remaining.size)
        assertNull(DemoRules.find(remaining, DemoRules.nextRecordId(3)))
    }

    @Test
    fun navStack_pushPopAndDetailBack() {
        val home = NavStack()
        val stack = home
            .push(PreviewRoute.Preview)
            .push(PreviewRoute.Result)
            .push(PreviewRoute.History)
            .push(PreviewRoute.Detail("demo_0001", DetailOrigin.HISTORY))

        assertEquals(5, stack.entries.size)
        assertEquals(stack, stack.push(PreviewRoute.History).pop())

        val backToHistory = stack.pop()
        assertEquals(PreviewRoute.History, backToHistory.current)
        val backToResult = backToHistory.pop()
        assertEquals(PreviewRoute.Result, backToResult.current)
        backToResult.pop().pop().let { assertEquals(PreviewRoute.Home, it.current) }
    }

    @Test
    fun navStack_popToDeletedSourceFallsBackToHome() {
        val stack = NavStack()
            .push(PreviewRoute.Preview)
            .push(PreviewRoute.Result)
            .push(PreviewRoute.History)
            .push(PreviewRoute.Detail("demo_0001", DetailOrigin.HISTORY))

        val target = when (DetailOrigin.HISTORY) {
            DetailOrigin.HOME -> PreviewRoute.Home
            DetailOrigin.RESULT -> PreviewRoute.Result
            DetailOrigin.HISTORY -> PreviewRoute.History
        }
        assertEquals(PreviewRoute.History, stack.popToOrHome(target).current)

        // 来源不在栈中时回首页，避免删除后产生失效导航。
        val fake = PreviewRoute.Detail("other", DetailOrigin.RESULT)
        val withoutResult = NavStack().push(PreviewRoute.History).push(fake)
        assertEquals(PreviewRoute.Home, withoutResult.popToOrHome(PreviewRoute.Result).current)
    }

    @Test
    fun supportCatalog_matchesClassesJson() {
        assertEquals(14, SupportCatalog.crops.size)
        assertEquals(38, SupportCatalog.totalClasses)
        assertEquals(10, SupportCatalog.crops.first { it.name == "番茄" }.classes.size)
        assertEquals(1, SupportCatalog.crops.first { it.name == "柑橘" }.classes.size)
    }

    @Test
    fun navStack_previewReturnAndRootBackStayStable() {
        val root = NavStack()
        assertEquals(root, root.pop())
        assertEquals(root, root.push(PreviewRoute.Home))
        val preview = root.push(PreviewRoute.Preview)
        assertEquals(preview, preview.push(PreviewRoute.Preview))
        val nested = preview.push(PreviewRoute.Result).push(PreviewRoute.History)
        assertEquals(preview, nested.popTo(PreviewRoute.Preview))
    }
}
