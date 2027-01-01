package dev.tinyvoice

/**
 * Model probe, CPU capability inspection, and lightweight ITN helpers that do not start the microphone.
 * Loading uses tinyasr_load_file, which validates packs before allocating tensors.
 */
object TinyVoiceEngine {
    init { System.loadLibrary("tinyvoice") }

    const val SIMD_NEON = 1 shl 0
    const val SIMD_DOTPROD = 1 shl 1
    const val SIMD_FP16 = 1 shl 2
    const val SIMD_I8MM = 1 shl 3
    const val SIMD_AVX2 = 1 shl 4
    const val SIMD_FMA = 1 shl 5

    external fun nativeLoad(modelPath: String, threads: Int): Long
    external fun nativeFree(handle: Long)
    external fun nativeLangCount(handle: Long): Int
    external fun nativeLang(handle: Long, index: Int): String?
    external fun nativeBackendName(): String
    external fun nativeCpuInfo(): IntArray
    external fun nativeCpuArch(): String
    external fun nativeItn(lang: String?, text: String): String?
    external fun nativePunctuate(lang: String?, text: String): String?

    data class CpuCapabilities(
        val cpuCores: Int,
        val bigCores: Int,
        val maxKhz: Int,
        val simdFlags: Int,
        val recommendedTier: Int,
        val recommendedThreads: Int,
        val recommendedBeam: Int,
        val recommendedInstantMs: Int,
        val arch: String,
        val backendName: String
    ) {
        val hasNeon: Boolean get() = (simdFlags and SIMD_NEON) != 0
        val hasDotProd: Boolean get() = (simdFlags and SIMD_DOTPROD) != 0
        val hasFp16: Boolean get() = (simdFlags and SIMD_FP16) != 0
        val hasI8mm: Boolean get() = (simdFlags and SIMD_I8MM) != 0
        val hasAvx2: Boolean get() = (simdFlags and SIMD_AVX2) != 0
    }

    data class ProbeResult(
        val ok: Boolean,
        val error: String? = null,
        val languages: List<String> = emptyList()
    )

    @Volatile private var cachedCpu: CpuCapabilities? = null

    fun cpuCapabilities(): CpuCapabilities {
        cachedCpu?.let { return it }
        val info = runCatching { nativeCpuInfo() }.getOrNull()
        val arch = runCatching { nativeCpuArch() }.getOrNull().orEmpty().ifBlank { "unknown" }
        val backend = runCatching { nativeBackendName() }.getOrNull().orEmpty().ifBlank { "scalar-c11" }
        val caps =
            if (info != null && info.size >= 8) {
                CpuCapabilities(
                    cpuCores = info[0].coerceAtLeast(1),
                    bigCores = info[1].coerceAtLeast(1),
                    maxKhz = info[2].coerceAtLeast(0),
                    simdFlags = info[3],
                    recommendedTier = info[4],
                    recommendedThreads = info[5].coerceAtLeast(1),
                    recommendedBeam = info[6].coerceAtLeast(1),
                    recommendedInstantMs = info[7].coerceAtLeast(0),
                    arch = arch,
                    backendName = backend
                )
            } else {
                val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
                CpuCapabilities(
                    cpuCores = cores,
                    bigCores = (cores / 2).coerceAtLeast(1),
                    maxKhz = 0,
                    simdFlags = 0,
                    recommendedTier = if (cores <= 4) 0 else 1,
                    recommendedThreads = if (cores <= 4) 1 else 2,
                    recommendedBeam = 1,
                    recommendedInstantMs = if (cores <= 4) 0 else 80,
                    arch = arch,
                    backendName = backend
                )
            }
        cachedCpu = caps
        return caps
    }

    fun formatItn(lang: String, text: String): String {
        if (text.isBlank()) return text
        return runCatching { nativeItn(lang, text) }.getOrNull() ?: text
    }

    fun punctuate(lang: String, text: String): String {
        if (text.isBlank()) return text
        return runCatching { nativePunctuate(lang, text) }.getOrNull() ?: text
    }

    fun probe(modelPath: String): ProbeResult {
        val handle = nativeLoad(modelPath, 1)
        if (handle == 0L) {
            return ProbeResult(ok = false, error = "Model failed validation: $modelPath")
        }
        return try {
            val n = nativeLangCount(handle)
            val langs = ArrayList<String>(n)
            for (i in 0 until n) {
                nativeLang(handle, i)?.let { langs.add(it) }
            }
            if (langs.isEmpty()) {
                ProbeResult(ok = false, error = "Model has no languages")
            } else {
                ProbeResult(ok = true, languages = langs)
            }
        } finally {
            nativeFree(handle)
        }
    }
}
