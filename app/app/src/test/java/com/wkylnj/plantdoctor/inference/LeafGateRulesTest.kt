package com.wkylnj.plantdoctor.inference

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.fail
import org.junit.Test

class LeafGateRulesTest {
    @Test fun parsesOnlyDefiniteAnswers() {
        assertEquals(LeafGateDecision.Leaf, parseLeafGateAnswer(" Yes.\n"))
        assertEquals(LeafGateDecision.NotLeaf, parseLeafGateAnswer("NO"))
        listOf("", "yes and no", "probably yes", "yesterday", "No?", "not sure").forEach {
            assertEquals(it, LeafGateDecision.Unclear, parseLeafGateAnswer(it))
        }
    }

    @Test fun leafRunsClassifierOnlyAfterGate() = runBlocking {
        val calls = mutableListOf<String>()
        val result = classifyAfterLeafGate(
            checkLeaf = { calls += "gate"; LeafGateDecision.Leaf },
            classify = { calls += "classifier"; 42 },
        )
        assertEquals(listOf("gate", "classifier"), calls)
        assertEquals(LeafGatedResult.Accepted(42), result)
    }

    @Test fun nonLeafAndUnclearNeverRunClassifier() = runBlocking {
        assertSame(LeafGatedResult.NotLeaf, classifyAfterLeafGate({ LeafGateDecision.NotLeaf }) {
            error("Rejected image reached classifier")
        })
        assertSame(LeafGatedResult.Unclear, classifyAfterLeafGate({ LeafGateDecision.Unclear }) {
            error("Unclear image reached classifier")
        })
    }

    @Test fun gateFailureOrCancellationNeverRunsClassifier() = runBlocking {
        for (failure in listOf(IllegalStateException("gate failure"), CancellationException("user left"))) {
            try {
                classifyAfterLeafGate({ throw failure }) { fail("Failed gate reached classifier") }
                fail("Gate error was swallowed")
            } catch (actual: Exception) {
                assertSame(failure, actual)
            }
        }
    }
}
