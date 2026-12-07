package com.wkylnj.plantdoctor.ui.preview

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.net.URI
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Properties

/** 手机私有目录快照。纯 JVM 实现；调用者负责在 IO 线程串行使用。 */
class PreviewLocalStore(private val directory: File) {
    /** The index was committed; apply these records even if photo cleanup needs a retry. */
    class CleanupIncompleteException(val records: List<DemoRecord>, message: String) : java.io.IOException(message)

    private val index get() = File(directory, "records.properties")
    private val images get() = File(directory, "images")
    private val validId = Regex("[A-Za-z0-9_-]{1,80}")

    @Synchronized
    fun historyBytes(): Long =
        managedFileBytes(index) + managedFiles(images, Regex("[A-Za-z0-9_-]{1,80}\\.img")).sumOf(::managedFileBytes)

    @Synchronized
    fun read(): List<DemoRecord> {
        if (!index.exists()) return emptyList()
        require(index.length() in 1..MAX_INDEX) { "本地记录大小无效" }
        val props = Properties().apply { index.inputStream().use { load(it) } }
        require(props.getProperty("version") == "1") { "不支持的本地记录版本" }
        val count = props.getProperty("count")?.toIntOrNull() ?: error("记录数量缺失")
        require(count in 0..MAX_RECORDS)
        val records = (0 until count).map { decode(props, "r.$it.") }
        require(records.map { it.id }.distinct().size == records.size) { "记录编号重复" }
        return records.sortedByDescending { it.createdAt }
    }

    @Synchronized
    fun save(record: DemoRecord, photo: InputStream? = null): List<DemoRecord> {
        validate(if (photo != null) record.copy(photoUri = null) else record)
        val current = read()
        if (current.any { it.id == record.id }) return current
        require(current.size < MAX_RECORDS) { "记录过多，请先删除部分历史" }
        var copied: File? = null
        try {
            val uri = if (photo != null) {
                check(images.isDirectory || images.mkdirs()) { "无法创建照片目录" }
                val target = imageFile(record.id)
                val temp = File.createTempFile("${record.id}.", ".tmp", images)
                try {
                    FileOutputStream(temp).use { output ->
                        val buffer = ByteArray(8192)
                        var total = 0L
                        while (true) {
                            val n = photo.read(buffer)
                            if (n < 0) break
                            if (n == 0) continue
                            total += n
                            require(total <= MAX_PHOTO) { "照片过大" }
                            output.write(buffer, 0, n)
                        }
                        require(total > 0) { "照片为空" }
                        output.fd.sync()
                    }
                    replace(temp, target)
                } finally { temp.delete() }
                copied = target
                target.toURI().toString()
            } else {
                record.photoUri?.also {
                    require(ownedPhoto(record.id, it).isFile) { "本地照片不存在" }
                } ?: run {
                    require(record.photoKey == "随包示例叶片") { "照片必须先复制到应用内" }
                    null
                }
            }
            val updated = (listOf(record.copy(photoUri = uri)) + current).sortedByDescending { it.createdAt }
            persist(updated)
            return updated
        } catch (failure: Exception) {
            copied?.delete()
            throw failure
        }
    }

    @Synchronized
    fun saveFeedback(id: String, feedback: RecordFeedback): List<DemoRecord> {
        require(validId.matches(id))
        val current = read()
        require(current.any { it.id == id }) { "记录已不存在" }
        val updated = current.map { if (it.id == id) it.copy(feedback = feedback) else it }
        persist(updated)
        return updated
    }

    @Synchronized
    fun delete(id: String): List<DemoRecord> {
        require(validId.matches(id))
        val current = read()
        val removed = current.firstOrNull { it.id == id }
        if (removed == null) {
            val orphan = imageFile(id)
            if (orphan.exists() && !orphan.delete()) {
                throw CleanupIncompleteException(current, "记录已移除，但照片副本清理失败，可重试清空历史。")
            }
            return current
        }
        val updated = current.filterNot { it.id == id }
        persist(updated)
        removed.photoUri?.let { uri ->
            val file = ownedPhoto(removed.id, uri)
            if (file.exists() && !file.delete()) {
                throw CleanupIncompleteException(updated, "记录已移除，但照片副本清理失败，可重试清空历史。")
            }
        }
        return updated
    }

    @Synchronized
    fun clear(): List<DemoRecord> {
        val current = read()
        persist(emptyList())
        var cleaned = true
        val files = current.mapNotNull { row -> row.photoUri?.let { ownedPhoto(row.id, it) } }.toMutableSet()
        images.listFiles()?.filter { it.extension == "img" && validId.matches(it.nameWithoutExtension) }
            ?.forEach { files.add(imageFile(it.nameWithoutExtension)) }
        files.forEach { file -> if (file.exists() && !file.delete()) cleaned = false }
        if (!cleaned) throw CleanupIncompleteException(emptyList(), "记录已清空，但部分照片副本清理失败，可重试清空历史。")
        return emptyList()
    }

    private fun imageFile(id: String): File {
        require(validId.matches(id))
        return File(images, "$id.img").canonicalFile
    }
    private fun ownedPhoto(id: String, value: String): File {
        val uri = URI(value)
        require(uri.scheme == "file") { "禁止持久化临时或外部 URI" }
        val file = File(uri).canonicalFile
        require(file == imageFile(id)) { "照片路径不属于该记录" }
        return file
    }
    private fun replace(temp: File, destination: File) {
        try {
            Files.move(temp.toPath(), destination.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(temp.toPath(), destination.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
    }
    private fun persist(records: List<DemoRecord>) {
        val props = Properties()
        props.setProperty("version", "1")
        props.setProperty("count", records.size.toString())
        records.forEachIndexed { i, row -> encode(props, "r.$i.", row) }
        val bytes = ByteArrayOutputStream().use { output -> props.store(output, "Leaf doctor local history v1"); output.toByteArray() }
        require(bytes.size.toLong() <= MAX_INDEX) { "记录文件过大" }
        check(directory.isDirectory || directory.mkdirs()) { "无法创建本地目录" }
        val temp = File.createTempFile("records.", ".tmp", directory)
        try {
            FileOutputStream(temp).use { it.write(bytes); it.fd.sync() }
            replace(temp, index)
        } finally { temp.delete() }
    }
    private fun validate(row: DemoRecord) {
        require(validId.matches(row.id) && row.id == row.result.id)
        require(row.createdAt > 0)
        require(row.result.confidence.isFinite() && row.result.confidence in 0.0..1.0)
        require(row.result.candidates.size in 1..10)
        require(row.result.candidates.all { it.confidence.isFinite() && it.confidence in 0.0..1.0 })
        row.result.inference?.let {
            require(it.modelId.isNotBlank() && it.modelName.isNotBlank())
            require(it.modelSha256.matches(Regex("[a-f0-9]{64}")))
            require(it.classIndex in 0 until SupportCatalog.totalClasses)
            require(it.classFolder.startsWith("%02d_".format(java.util.Locale.ROOT, it.classIndex)))
            require(it.inferenceMs >= 0 && it.elapsedMs >= it.inferenceMs)
            val expected = SupportCatalog.crops.flatMap { crop -> crop.classes.map { disease -> crop.name to disease } }[it.classIndex]
            require(row.result.crop == expected.first && row.result.disease == expected.second)
        }
        row.photoUri?.let { ownedPhoto(row.id, it) }
        row.feedback?.let { require(it.createdAt > 0) }
    }
    private fun encode(p: Properties, prefix: String, row: DemoRecord) {
        validate(row)
        fun put(key: String, value: Any) {
            val text = value.toString()
            require(text.length <= 16384) { "记录字段过长" }
            p.setProperty(prefix + key, text)
        }
        put("id", row.id); put("time", row.createdAt); put("photoKey", row.photoKey)
        row.photoUri?.let { put("photoUri", it) }
        val r = row.result
        put("scenario", r.scenario.name); put("status", r.status.name)
        put("crop", r.crop); put("disease", r.disease); put("confidence", r.confidence)
        put("symptomTitle", r.symptomTitle); put("symptoms", r.symptoms); put("advice", r.advice)
        r.inference?.let {
            put("inference.model", it.modelId); put("inference.name", it.modelName)
            put("inference.sha256", it.modelSha256); put("inference.index", it.classIndex)
            put("inference.folder", it.classFolder); put("inference.nativeMs", it.inferenceMs)
            put("inference.elapsedMs", it.elapsedMs)
        }
        put("candidates", r.candidates.size)
        r.candidates.forEachIndexed { i, c -> put("c.$i.name", c.name); put("c.$i.confidence", c.confidence) }
        row.feedback?.let {
            put("feedback.time", it.createdAt)
            it.correctedCrop?.let { crop -> put("feedback.crop", crop) }
            it.correctedDisease?.let { disease -> put("feedback.disease", disease) }
        }
    }
    private fun decode(p: Properties, prefix: String): DemoRecord {
        fun get(key: String): String = requireNotNull(p.getProperty(prefix + key)) { "记录字段缺失" }
            .also { require(it.length <= 16384) }
        fun optional(key: String) = p.getProperty(prefix + key)
        val id = get("id")
        val n = get("candidates").toInt().also { require(it in 1..10) }
        val inferenceFields = listOf("model", "name", "sha256", "index", "folder", "nativeMs", "elapsedMs")
        val hasEvidence = inferenceFields.any { p.containsKey(prefix + "inference." + it) }
        val evidence = if (!hasEvidence) null else InferenceEvidence(
            get("inference.model"), get("inference.name"), get("inference.sha256"),
            get("inference.index").toInt(), get("inference.folder"),
            get("inference.nativeMs").toLong(), get("inference.elapsedMs").toLong())
        val result = DemoResult(id, DemoScenario.valueOf(get("scenario")), ResultStatus.valueOf(get("status")),
            get("crop"), get("disease"), get("confidence").toDouble(),
            (0 until n).map { Candidate(get("c.$it.name"), get("c.$it.confidence").toDouble()) },
            get("symptomTitle"), get("symptoms"), get("advice"), evidence)
        val feedback = optional("feedback.time")?.let {
            RecordFeedback(optional("feedback.crop"), optional("feedback.disease"), it.toLong())
        }
        return DemoRecord(id, result, get("photoKey"), optional("photoUri"), get("time").toLong(), feedback).also(::validate)
    }
    companion object {
        private const val MAX_RECORDS = 5000
        private const val MAX_INDEX = 16L * 1024 * 1024
        private const val MAX_PHOTO = 32L * 1024 * 1024
    }
}
