package com.wkylnj.plantdoctor.inference

import java.util.zip.CRC32

/** Structural checks before platform decoders, which can accept incomplete JPEG/PNG data.
 * This does not decide whether a photo is a leaf or whether its subject is recognizable.
 * Other Android-supported formats are left to the platform decoder.
 */
internal object LeafEncodedImage {
    fun requireComplete(bytes: ByteArray, checkCancelled: () -> Unit = {}) {
        require(bytes.isNotEmpty()) { "照片文件为空，请重新选择" }
        checkCancelled()
        when {
            bytes.size >= 2 && u8(bytes, 0) == 0xff && u8(bytes, 1) == 0xd8 -> jpeg(bytes, checkCancelled)
            bytes.size >= 8 && PNG_SIGNATURE.indices.all { u8(bytes, it) == PNG_SIGNATURE[it] } -> png(bytes, checkCancelled)
        }
    }

    private fun jpeg(bytes: ByteArray, checkCancelled: () -> Unit) {
        var offset = 2
        var sawScan = false
        while (offset < bytes.size) {
            checkCancelled()
            require(u8(bytes, offset) == 0xff) { JPEG_ERROR }
            while (offset < bytes.size && u8(bytes, offset) == 0xff) offset++
            require(offset < bytes.size) { JPEG_ERROR }
            val marker = u8(bytes, offset++)
            when (marker) {
                0xd9 -> {
                    require(sawScan) { JPEG_ERROR }
                    // Some phone motion photos append a video after the complete JPEG.
                    return
                }
                0x01 -> continue
                0x00, 0xd8, in 0xd0..0xd7 -> throw IllegalArgumentException(JPEG_ERROR)
            }
            require(offset + 2 <= bytes.size) { JPEG_ERROR }
            val length = (u8(bytes, offset) shl 8) or u8(bytes, offset + 1)
            require(length >= 2 && offset.toLong() + length <= bytes.size) { JPEG_ERROR }
            offset += length
            if (marker == 0xda || (marker == 0xdc && sawScan)) {
                if (marker == 0xda) {
                    require(length >= 6) { JPEG_ERROR }
                    sawScan = true
                }
                offset = nextJpegMarker(bytes, offset, checkCancelled)
            }
        }
        throw IllegalArgumentException(JPEG_ERROR)
    }

    private fun nextJpegMarker(bytes: ByteArray, start: Int, checkCancelled: () -> Unit): Int {
        var offset = start
        while (offset < bytes.size) {
            if ((offset and 4095) == 0) checkCancelled()
            if (u8(bytes, offset) != 0xff) { offset++; continue }
            val markerStart = offset
            while (offset < bytes.size && u8(bytes, offset) == 0xff) offset++
            require(offset < bytes.size) { JPEG_ERROR }
            val marker = u8(bytes, offset++)
            if (marker == 0x00 || marker == 0x01 || marker in 0xd0..0xd7) continue
            return markerStart
        }
        throw IllegalArgumentException(JPEG_ERROR)
    }

    private fun png(bytes: ByteArray, checkCancelled: () -> Unit) {
        var offset = PNG_SIGNATURE.size
        var sawHeader = false
        var sawData = false
        while (offset < bytes.size) {
            checkCancelled()
            require(bytes.size - offset >= 12) { PNG_ERROR }
            val length = u32(bytes, offset)
            require(length <= bytes.size.toLong() - offset - 12) { PNG_ERROR }
            val dataLength = length.toInt()
            val type = u32(bytes, offset + 4)
            if (!sawHeader) {
                require(type == IHDR && dataLength == 13) { PNG_ERROR }
                sawHeader = true
            } else require(type != IHDR) { PNG_ERROR }
            val crc = CRC32().apply { update(bytes, offset + 4, dataLength + 4) }.value
            require(crc == u32(bytes, offset + 8 + dataLength)) { PNG_ERROR }
            if (type == IDAT) sawData = true
            if (type == IEND) {
                require(dataLength == 0 && sawData) { PNG_ERROR }
                return
            }
            offset += dataLength + 12
        }
        throw IllegalArgumentException(PNG_ERROR)
    }

    private fun u8(bytes: ByteArray, index: Int) = bytes[index].toInt() and 255
    private fun u32(bytes: ByteArray, index: Int): Long =
        (u8(bytes, index).toLong() shl 24) or (u8(bytes, index + 1).toLong() shl 16) or
            (u8(bytes, index + 2).toLong() shl 8) or u8(bytes, index + 3).toLong()

    private val PNG_SIGNATURE = intArrayOf(137, 80, 78, 71, 13, 10, 26, 10)
    private const val IHDR = 0x49484452L
    private const val IDAT = 0x49444154L
    private const val IEND = 0x49454e44L
    private const val JPEG_ERROR = "JPEG 图片不完整或已损坏，请重新拍摄或选择原图"
    private const val PNG_ERROR = "PNG 图片不完整或已损坏，请重新选择原图"
}
