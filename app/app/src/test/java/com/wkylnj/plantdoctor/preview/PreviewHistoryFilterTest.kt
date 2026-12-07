package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.DemoRecord
import com.wkylnj.plantdoctor.ui.preview.DemoRules
import com.wkylnj.plantdoctor.ui.preview.DemoScenario
import com.wkylnj.plantdoctor.ui.preview.PreviewHistoryFilter
import com.wkylnj.plantdoctor.ui.preview.PreviewHistoryPeriod
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PreviewHistoryFilterTest {
    private val shanghai = ZoneId.of("Asia/Shanghai")
    private val today = LocalDate.of(2026, 12, 3)

    @Test fun blankKeywordLeavesOrderUnchanged() {
        val filter = PreviewHistoryFilter("  \t")
        val records = listOf(record("b"), record("a"))
        assertFalse(filter.active)
        assertEquals(records, filter.matching(records, today, shanghai))
    }

    @Test fun keywordMatchesCropOrPrimaryResultIgnoringCaseAndWhitespace() {
        val records = listOf(record("a", "Tomato", "Early Blight"), record("b", "番茄", "健康"))
        assertEquals(listOf("a"), PreviewHistoryFilter(" TOmato ").matching(records, today, shanghai).map { it.id })
        assertEquals(listOf("a"), PreviewHistoryFilter("  early ").matching(records, today, shanghai).map { it.id })
        assertEquals(listOf("b"), PreviewHistoryFilter("番茄").matching(records, today, shanghai).map { it.id })
    }

    @Test fun keywordDoesNotMatchOnlyCandidates() {
        val sample = record("a", "苹果", "健康")
        val candidate = sample.result.candidates.drop(1).first().name
        assertTrue(PreviewHistoryFilter(candidate).matching(listOf(sample), today, shanghai).isEmpty())
    }

    @Test fun cropKeywordAndDateAreAnIntersection() {
        val records = listOf(record("a"), record("b", "苹果"), record("c", disease = "健康"),
            record("d", at = "2026-12-01T10:00:00Z"))
        val filter = PreviewHistoryFilter("早疫", "番茄", PreviewHistoryPeriod.TODAY)
        assertEquals(listOf("a"), filter.matching(records, today, shanghai).map { it.id })
    }

    @Test fun todayStartsAtLocalMidnightAndExcludesNextDay() {
        val records = listOf(
            record("before", at = "2026-12-02T15:59:59.999Z"),
            record("start", at = "2026-12-02T16:00:00Z"),
            record("end", at = "2026-12-03T15:59:59.999Z"),
            record("after", at = "2026-12-03T16:00:00Z"),
        )
        val filter = PreviewHistoryFilter(period = PreviewHistoryPeriod.TODAY)
        assertEquals(listOf("start", "end"), filter.matching(records, today, shanghai).map { it.id })
    }

    @Test fun lastSevenAndThirtyDaysIncludeToday() {
        val sameDay = record("today")
        val records = listOf(
            sameDay,
            record("seven", at = "2026-11-26T16:00:00Z"),
            record("eight", at = "2026-11-26T15:59:59.999Z"),
            record("thirty", at = "2026-11-03T16:00:00Z"),
            record("thirty-one", at = "2026-11-03T15:59:59.999Z"),
        )
        assertEquals(listOf("today", "seven"), PreviewHistoryFilter(period = PreviewHistoryPeriod.LAST_7_DAYS)
            .matching(records, today, shanghai).map { it.id })
        assertEquals(listOf("today", "seven", "eight", "thirty"), PreviewHistoryFilter(period = PreviewHistoryPeriod.LAST_30_DAYS)
            .matching(records, today, shanghai).map { it.id })
    }

    @Test fun autumnClockChangeKeepsBothRepeatedHoursAndLateEvening() {
        val records = listOf(
            record("first", at = "2026-11-01T05:30:00Z"),
            record("second", at = "2026-11-01T06:30:00Z"),
            record("late", at = "2026-11-02T04:59:59.999Z"),
            record("next", at = "2026-11-02T05:00:00Z"),
        )
        val filter = PreviewHistoryFilter(period = PreviewHistoryPeriod.TODAY)
        assertEquals(listOf("first", "second", "late"), filter.matching(records, LocalDate.of(2026, 11, 1), ZoneId.of("America/New_York")).map { it.id })
    }

    private fun record(id: String, crop: String = "番茄", disease: String = "番茄早疫病", at: String = "2026-12-03T04:00:00Z"): DemoRecord {
        val result = checkNotNull(DemoRules.resultFor(DemoScenario.LOW_CONFIDENCE, id)).copy(crop = crop, disease = disease)
        return DemoRecord(id, result, "随包示例叶片", createdAt = Instant.parse(at).toEpochMilli())
    }
}
