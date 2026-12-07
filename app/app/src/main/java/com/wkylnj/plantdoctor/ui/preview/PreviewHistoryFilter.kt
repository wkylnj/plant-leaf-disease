package com.wkylnj.plantdoctor.ui.preview

import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

internal enum class PreviewHistoryPeriod(val label: String, val days: Long?) {
    ALL("不限日期", null),
    TODAY("今天", 1),
    LAST_7_DAYS("近 7 天", 7),
    LAST_30_DAYS("近 30 天", 30),
}

internal data class PreviewHistoryFilter(
    val keyword: String = "",
    val crop: String? = null,
    val period: PreviewHistoryPeriod = PreviewHistoryPeriod.ALL,
) {
    val active: Boolean get() = keyword.isNotBlank() || crop != null || period != PreviewHistoryPeriod.ALL

    /** 日期包含今天，按设备本地日历计算；不假设每个自然日有 24 小时。 */
    fun matching(records: List<DemoRecord>, today: LocalDate, zone: ZoneId): List<DemoRecord> {
        if (!active) return records
        val term = keyword.trim()
        val days = period.days
        val lower = days?.let { today.minusDays(it - 1).atStartOfDay(zone).toInstant().toEpochMilli() }
        val upper = days?.let { today.plusDays(1).atStartOfDay(zone).toInstant().toEpochMilli() }
        return records.filter { record ->
            (crop == null || record.result.crop == crop) &&
                (term.isEmpty() || record.result.crop.contains(term, ignoreCase = true) ||
                    record.result.disease.contains(term, ignoreCase = true)) &&
                (lower == null || record.createdAt >= lower) &&
                (upper == null || record.createdAt < upper)
        }
    }
}

data class HistoryDay(val key: String, val label: String, val records: List<DemoRecord>)

/** 按设备本地日历分组；输入已按时间从新到旧，分组顺序保持一致。 */
internal fun groupHistoryByDay(
    records: List<DemoRecord>,
    today: LocalDate,
    zone: ZoneId,
): List<HistoryDay> {
    val formatter = DateTimeFormatter.ofPattern("yyyy-MM-dd", Locale.getDefault())
    val yesterday = today.minusDays(1)
    return records.groupBy { java.time.Instant.ofEpochMilli(it.createdAt).atZone(zone).toLocalDate() }.map { (date, rows) ->
        val key = date.format(formatter)
        val label = when (date) {
            today -> "今天 · $key"
            yesterday -> "昨天 · $key"
            else -> key
        }
        HistoryDay(key, label, rows)
    }
}
