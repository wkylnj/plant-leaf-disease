package com.wkylnj.plantdoctor.inference

import org.junit.Assert.assertThrows
import org.junit.Test

class LeafEncodedImageTest {
    private fun bytes(name: String) = requireNotNull(javaClass.getResourceAsStream("/inference/$name")).use { it.readBytes() }

    @Test fun completeBaselineAndProgressiveJpegsAllowAMotionPhotoTrailer() {
        LeafEncodedImage.requireComplete(bytes("image-baseline.jpg"))
        LeafEncodedImage.requireComplete(bytes("image-progressive.jpg"))
        LeafEncodedImage.requireComplete(bytes("image-baseline.jpg") + "phone motion-photo video trailer".toByteArray())
    }

    @Test fun truncatedJpegCannotUseAnExifThumbnailEndMarkerAsTheMainImageEnd() {
        val jpeg = bytes("image-baseline.jpg")
        val truncated = jpeg.copyOf(jpeg.size - 2)
        assertThrows(IllegalArgumentException::class.java) { LeafEncodedImage.requireComplete(truncated) }
        // APP1 segment contains a thumbnail EOI; it must be skipped by its declared segment length.
        val app1 = byteArrayOf(-1, -31, 0, 8, -1, -39, 1, 2, 3, 4)
        val withThumbnailMarker = jpeg.copyOfRange(0, 2) + app1 + truncated.copyOfRange(2, truncated.size)
        assertThrows(IllegalArgumentException::class.java) { LeafEncodedImage.requireComplete(withThumbnailMarker) }
        LeafEncodedImage.requireComplete(jpeg.copyOfRange(0, 2) + app1 + jpeg.copyOfRange(2, jpeg.size))
    }

    @Test fun pngRequiresCompleteChunksAndTheirOriginalCrcs() {
        val png = bytes("image.png")
        LeafEncodedImage.requireComplete(png)
        assertThrows(IllegalArgumentException::class.java) { LeafEncodedImage.requireComplete(png.copyOf(png.size - 1)) }
        assertThrows(IllegalArgumentException::class.java) { LeafEncodedImage.requireComplete(png.copyOf(png.size - 12)) }
        val damaged = png.copyOf().apply { this[16] = (this[16].toInt() xor 1).toByte() }
        assertThrows(IllegalArgumentException::class.java) { LeafEncodedImage.requireComplete(damaged) }
    }
}
