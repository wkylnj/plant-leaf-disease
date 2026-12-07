package com.wkylnj.plantdoctor.preview

import com.wkylnj.plantdoctor.ui.preview.AtlasCatalog
import com.wkylnj.plantdoctor.ui.preview.SupportCatalog
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** 图鉴清单与检索：只使用随包 14/38 静态清单，不生成清单外信息。 */
class AtlasCatalogTest {

    @Test
    fun catalogHas14CropsAnd38Classes() {
        assertEquals(14, SupportCatalog.crops.size)
        assertEquals(38, SupportCatalog.totalClasses)
        assertTrue(SupportCatalog.crops.all { it.classes.isNotEmpty() })
        assertTrue(SupportCatalog.crops.all { it.classes.distinct().size == it.classes.size })
    }

    @Test
    fun blankQueryReturnsEveryCrop() {
        val matches = AtlasCatalog.search("   ")
        assertEquals(SupportCatalog.crops.size, matches.size)
        assertEquals(SupportCatalog.crops.map { it.name }, matches.map { it.crop.name })
    }

    @Test
    fun cropNameSearchKeepsItsWholeClassList() {
        val matches = AtlasCatalog.search(" 番茄 ")
        assertEquals(1, matches.size)
        assertEquals("番茄", matches.single().crop.name)
        assertEquals(matches.single().crop.classes, matches.single().matchedClasses)
    }

    @Test
    fun diseaseNameSearchMatchesEveryCropCarryingIt() {
        val matches = AtlasCatalog.search("早疫")
        assertEquals(setOf("马铃薯", "番茄"), matches.map { it.crop.name }.toSet())
        assertTrue(matches.all { match -> match.matchedClasses.all { it.contains("早疫") } })
    }

    @Test
    fun noMatchReturnsEmptyWithoutFallingBackToEverything() {
        assertTrue(AtlasCatalog.search("不存在的作物").isEmpty())
    }

    @Test
    fun findOnlyResolvesKnownCrops() {
        assertNotNull(AtlasCatalog.find("柑橘"))
        assertNull(AtlasCatalog.find("未知"))
    }

    @Test
    fun matchesNeverInventClasses() {
        val known = SupportCatalog.crops.flatMap { it.classes }.toSet()
        val all = AtlasCatalog.search("").flatMap { it.matchedClasses } +
            AtlasCatalog.search("早疫").flatMap { it.matchedClasses }
        assertTrue(all.all { it in known })
    }
}
