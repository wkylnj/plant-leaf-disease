package com.wkylnj.plantdoctor.inference

/** Qwen's GGUF distribution, ModelScope revision 1d49f1a70c0c1ea52f82fd46ea44b388183aa16c. */
internal object LeafGatePackSpec {
    const val ID = "qwen3-vl-2b-q4km-q8-v1"
    val language = LeafGateArtifact(
        name = "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        bytes = 1_107_409_952L,
        sha256 = "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
    )
    val vision = LeafGateArtifact(
        name = "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
        bytes = 445_053_216L,
        sha256 = "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
    )
}
