package com.wkylnj.plantdoctor.inference

import java.util.Locale

internal enum class LeafGateDecision { Leaf, NotLeaf, Unclear }

/** Accept only an unambiguous answer, never a substring of free-form generated text. */
internal fun parseLeafGateAnswer(text: String): LeafGateDecision =
    when (text.trim().removeSuffix(".").trim().lowercase(Locale.ROOT)) {
        "yes" -> LeafGateDecision.Leaf
        "no" -> LeafGateDecision.NotLeaf
        else -> LeafGateDecision.Unclear
    }

internal sealed interface LeafGatedResult<out T> {
    data class Accepted<T>(val prediction: T) : LeafGatedResult<T>
    data object NotLeaf : LeafGatedResult<Nothing>
    data object Unclear : LeafGatedResult<Nothing>
}

internal suspend fun <T> classifyAfterLeafGate(
    checkLeaf: suspend () -> LeafGateDecision,
    classify: suspend () -> T,
): LeafGatedResult<T> = when (checkLeaf()) {
    LeafGateDecision.Leaf -> LeafGatedResult.Accepted(classify())
    LeafGateDecision.NotLeaf -> LeafGatedResult.NotLeaf
    LeafGateDecision.Unclear -> LeafGatedResult.Unclear
}
