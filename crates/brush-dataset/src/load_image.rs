use brush_render::AlphaMode;
use brush_vfs::BrushVfs;
use image::{DynamicImage, GrayImage, ImageBuffer};
use std::{
    io::{self, Cursor},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::io::AsyncReadExt;

#[derive(Clone, Debug)]
pub struct LoadImage {
    vfs: Arc<BrushVfs>,
    path: PathBuf,
    mask_path: Option<PathBuf>,
    depth_path: Option<PathBuf>,
    depth_scale: f32,
    depth_offset: f32,
    depth_has_explicit_scale: bool,
    max_resolution: u32,
    alpha_mode: AlphaMode,
    invert_mask: bool,
    scale: f32,
}

impl PartialEq for LoadImage {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
            && self.mask_path == other.mask_path
            && self.depth_path == other.depth_path
            && self.depth_scale == other.depth_scale
            && self.depth_offset == other.depth_offset
            && self.depth_has_explicit_scale == other.depth_has_explicit_scale
            && self.invert_mask == other.invert_mask
            && self.max_resolution == other.max_resolution
            && self.scale == other.scale
    }
}

impl LoadImage {
    pub fn new(
        vfs: Arc<BrushVfs>,
        path: PathBuf,
        mask_path: Option<PathBuf>,
        max_resolution: u32,
        override_alpha_mode: Option<AlphaMode>,
        invert_mask: bool,
    ) -> Self {
        let alpha_mode = override_alpha_mode.unwrap_or_else(|| {
            if mask_path.is_some() {
                AlphaMode::Masked
            } else {
                AlphaMode::Transparent
            }
        });

        Self {
            vfs,
            path,
            mask_path,
            depth_path: None,
            depth_scale: 1.0,
            depth_offset: 0.0,
            depth_has_explicit_scale: false,
            max_resolution,
            alpha_mode,
            invert_mask,
            scale: 1.0,
        }
    }

    pub fn with_depth(mut self, depth_path: Option<PathBuf>, depth_scale: f32) -> Self {
        self.depth_path = depth_path;
        self.depth_scale = depth_scale;
        self.depth_offset = 0.0;
        self.depth_has_explicit_scale = false;
        self
    }

    pub fn with_depth_affine(
        mut self,
        depth_path: Option<PathBuf>,
        depth_scale: f32,
        depth_offset: f32,
        explicit_scale: bool,
    ) -> Self {
        self.depth_path = depth_path;
        self.depth_scale = depth_scale;
        self.depth_offset = depth_offset;
        self.depth_has_explicit_scale = explicit_scale;
        self
    }

    pub fn set_depth_affine(&mut self, scale: f32, offset: f32) {
        self.depth_scale = scale;
        self.depth_offset = offset;
    }

    pub fn scale_depth(&mut self, factor: f32) {
        self.depth_scale *= factor;
        self.depth_offset *= factor;
    }

    pub fn has_depth(&self) -> bool {
        self.depth_path.is_some()
    }

    pub fn depth_path(&self) -> Option<&Path> {
        self.depth_path.as_deref()
    }

    pub fn depth_scale(&self) -> f32 {
        self.depth_scale
    }

    pub fn depth_offset(&self) -> f32 {
        self.depth_offset
    }

    pub fn has_explicit_depth_scale(&self) -> bool {
        self.depth_has_explicit_scale
    }

    pub fn is_png_depth(&self) -> bool {
        self.depth_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    }

    pub async fn load(&self) -> image::ImageResult<DynamicImage> {
        let mut img_bytes = vec![];
        self.vfs
            .reader_at_path(&self.path)
            .await?
            .read_to_end(&mut img_bytes)
            .await?;
        let mut img = decode_with_cap(&img_bytes, &self.path, self.max_resolution)?;

        // Copy over mask.
        if let Some(mask_path) = &self.mask_path {
            // Add in alpha channel if needed to the image to copy the mask into.
            let mut masked_img = img.into_rgba8();
            let mut mask_bytes = vec![];
            self.vfs
                .reader_at_path(mask_path)
                .await?
                .read_to_end(&mut mask_bytes)
                .await?;
            let mask_img = image::load_from_memory(&mask_bytes)?;

            // Only one channel of the mask ever reaches the alpha channel, so
            // reduce it to 8bpp before doing any work on it. A grayscale mask
            // (the usual case) then costs no conversion at all, and the resize
            // below runs over one channel instead of three or four.
            let mut mask = if mask_img.color().has_alpha() {
                let rgba = mask_img.into_rgba8();
                let (w, h) = rgba.dimensions();
                let alpha = rgba.pixels().map(|p| p[3]).collect();
                GrayImage::from_raw(w, h, alpha).expect("one byte per pixel")
            } else {
                mask_img.into_luma8()
            };

            // Resize mask image if needed. This is allowed to squash the mask.
            if mask.dimensions() != masked_img.dimensions() {
                mask = image::imageops::resize(
                    &mask,
                    masked_img.width(),
                    masked_img.height(),
                    image::imageops::FilterType::Triangle,
                );
            }

            for (pixel, mask_pixel) in masked_img.pixels_mut().zip(mask.pixels()) {
                pixel[3] = if self.invert_mask {
                    255 - mask_pixel[0]
                } else {
                    mask_pixel[0]
                };
            }

            img = masked_img.into();
        }

        let scale = self.output_scale(img.width(), img.height());
        if scale < 1.0 {
            let new_w = (img.width() as f32 * scale).max(1.0) as u32;
            let new_h = (img.height() as f32 * scale).max(1.0) as u32;
            Ok(img.resize_exact(new_w, new_h, image::imageops::FilterType::Lanczos3))
        } else {
            Ok(img)
        }
    }

    /// Decode the raw (unscaled, unresized) depth map associated with this view, if any.
    /// Non-finite or non-positive values are normalized to `0.0` (invalid).
    pub async fn load_depth_raw(&self) -> io::Result<Option<(u32, u32, Vec<f32>)>> {
        let Some(depth_path) = &self.depth_path else {
            return Ok(None);
        };
        let mut depth_bytes = Vec::new();
        self.vfs
            .reader_at_path(depth_path)
            .await?
            .read_to_end(&mut depth_bytes)
            .await?;
        decode_depth_image(&depth_bytes, depth_path).map(Some)
    }

    /// Load the depth map resized on CPU via masked bilinear interpolation to
    /// match `(target_w, target_h)`, then apply `val * depth_scale + depth_offset`
    /// to valid (`> 0.0`) pixels while preserving invalid (`0.0`) pixels cleanly.
    pub async fn load_depth(&self, target_w: u32, target_h: u32) -> io::Result<Option<Vec<f32>>> {
        let Some((src_w, src_h, raw)) = self.load_depth_raw().await? else {
            return Ok(None);
        };
        if src_w == 0 || src_h == 0 || target_w == 0 || target_h == 0 {
            return Ok(None);
        }
        let scale = self.depth_scale;
        let offset = self.depth_offset;
        let apply_affine = |d: f32| {
            if d.is_finite() && d > 0.0 {
                sanitize_depth(d * scale + offset)
            } else {
                0.0
            }
        };

        let resized = if src_w == target_w && src_h == target_h {
            raw
        } else {
            resize_depth_bilinear_masked(
                &raw,
                src_w as usize,
                src_h as usize,
                target_w as usize,
                target_h as usize,
            )
        };
        let out = resized.into_iter().map(apply_affine).collect();
        Ok(Some(out))
    }

    /// Factor `load()` applies to a source of size `w`x`h`: the long edge is
    /// capped to `max_resolution` and multiplied by `scale`.
    fn output_scale(&self, w: u32, h: u32) -> f32 {
        let max = self.max_resolution;
        let cap = max as f32 / w.max(h).max(max) as f32;
        (cap * self.scale).min(1.0)
    }

    /// Read just the image dimensions from the file header, without decoding
    /// the pixels. Much cheaper than `load()` when only the size is needed
    /// (e.g. formats that carry intrinsics but not image dimensions).
    ///
    /// Reads the file in chunks and stops as soon as the header parses, so for
    /// typical formats only the first chunk is fetched rather than the whole
    /// (potentially many-MB) file. A truncated prefix only ever fails to parse
    /// (the dimension fields are reported once fully present), so a partial
    /// buffer can't yield wrong dimensions.
    pub async fn dimensions(&self) -> image::ImageResult<(u32, u32)> {
        let mut reader = self.vfs.reader_at_path(&self.path).await?;
        let dims = brush_vfs::read_until_parsed(&mut reader, 64 * 1024, |bytes| {
            image::ImageReader::new(Cursor::new(bytes))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.into_dimensions().ok())
        })
        .await?;
        dims.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("could not determine image dimensions for {:?}", self.path),
            )
            .into()
        })
    }

    pub fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    pub fn with_max_resolution(mut self, max_resolution: u32) -> Self {
        self.max_resolution = max_resolution;
        self
    }

    pub fn img_name(&self) -> String {
        Path::new(&self.path)
            .file_name()
            .expect("No file name for eval view.")
            .to_string_lossy()
            .to_string()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn sanitize_depth(d: f32) -> f32 {
    if d.is_finite() && d > 0.0 { d } else { 0.0 }
}

/// Bilinearly resize a depth buffer from `(src_w, src_h)` to `(target_w, target_h)`
/// while preserving invalid (`<= 0.0` or non-finite) depth masks cleanly.
///
/// Only valid (`> 0.0`) neighbor texels contribute to the interpolated depth.
/// If valid neighbor weight is `< 0.5`, the output pixel stays `0.0` (invalid)
/// so valid surfaces do not bleed into invalid holes and zero boundaries never
/// corrupt valid depth edges.
fn resize_depth_bilinear_masked(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    target_w: usize,
    target_h: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(target_w * target_h);
    let scale_x = src_w as f32 / target_w as f32;
    let scale_y = src_h as f32 / target_h as f32;
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;

    for y in 0..target_h {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        let wy0 = 1.0 - fy;
        let wy1 = fy;
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;

        for x in 0..target_w {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let wx0 = 1.0 - fx;
            let wx1 = fx;

            let samples = [
                (src[row0 + x0], wx0 * wy0),
                (src[row0 + x1], wx1 * wy0),
                (src[row1 + x0], wx0 * wy1),
                (src[row1 + x1], wx1 * wy1),
            ];

            let mut val_sum = 0.0_f32;
            let mut valid_w = 0.0_f32;
            for (d, w) in samples {
                if d.is_finite() && d > 0.0 {
                    val_sum += d * w;
                    valid_w += w;
                }
            }

            if valid_w >= 0.5 {
                out.push(val_sum / valid_w);
            } else {
                out.push(0.0);
            }
        }
    }
    out
}

fn decode_exr_depth(bytes: &[u8], path: &Path) -> io::Result<(u32, u32, Vec<f32>)> {
    #[allow(clippy::wildcard_imports)]
    use exr::prelude::*;

    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to decode EXR depth {path:?}: {e}"),
            )
        })?;

    let layer = &image.layer_data;
    let w = layer.size.0 as u32;
    let h = layer.size.1 as u32;
    let pixel_count = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "EXR dimensions overflow"))?;
    if pixel_count == 0 {
        return Ok((w, h, Vec::new()));
    }

    let channels = &layer.channel_data.list;
    let channel = ["Z", "Y", "depth", "R"]
        .iter()
        .find_map(|target| channels.iter().find(|c| c.name.eq_case_insensitive(target)))
        .or_else(|| channels.first())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("EXR depth {path:?} contains no channels"),
            )
        })?;

    let depths: Vec<f32> = match &channel.sample_data {
        FlatSamples::F16(v) => v.iter().map(|s| sanitize_depth(s.to_f32())).collect(),
        FlatSamples::F32(v) => v.iter().map(|&s| sanitize_depth(s)).collect(),
        FlatSamples::U32(v) => v.iter().map(|&s| sanitize_depth(s as f32)).collect(),
    };

    if depths.len() != pixel_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "EXR depth {path:?} has {} samples, expected {pixel_count}",
                depths.len()
            ),
        ));
    }

    Ok((w, h, depths))
}

fn decode_depth_image(bytes: &[u8], path: &Path) -> io::Result<(u32, u32, Vec<f32>)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("exr") => return decode_exr_depth(bytes, path),
        Some("tif" | "tiff") => return decode_tiff_depth(bytes, path),
        _ => {}
    }

    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    reader.no_limits();
    let img = reader
        .decode()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let (w, h) = (img.width(), img.height());
    let depths: Vec<f32> = match img {
        DynamicImage::ImageLuma16(buf) => buf
            .pixels()
            .map(|p| sanitize_depth(f32::from(p[0]) / 65535.0))
            .collect(),
        DynamicImage::ImageLumaA16(buf) => buf
            .pixels()
            .map(|p| {
                if p[1] == 0 {
                    0.0
                } else {
                    sanitize_depth(f32::from(p[0]) / 65535.0)
                }
            })
            .collect(),
        DynamicImage::ImageRgb16(buf) => buf
            .pixels()
            .map(|p| sanitize_depth(f32::from(p[0]) / 65535.0))
            .collect(),
        DynamicImage::ImageRgba16(buf) => buf
            .pixels()
            .map(|p| {
                if p[3] == 0 {
                    0.0
                } else {
                    sanitize_depth(f32::from(p[0]) / 65535.0)
                }
            })
            .collect(),
        DynamicImage::ImageLuma8(buf) => buf
            .pixels()
            .map(|p| sanitize_depth(f32::from(p[0]) / 255.0))
            .collect(),
        DynamicImage::ImageRgb32F(buf) => buf.pixels().map(|p| sanitize_depth(p[0])).collect(),
        DynamicImage::ImageRgba32F(buf) => buf.pixels().map(|p| sanitize_depth(p[0])).collect(),
        other => other
            .into_luma16()
            .pixels()
            .map(|p| sanitize_depth(f32::from(p[0]) / 65535.0))
            .collect(),
    };
    Ok((w, h, depths))
}

fn decode_tiff_depth(bytes: &[u8], path: &Path) -> io::Result<(u32, u32, Vec<f32>)> {
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(bytes))
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to open TIFF depth {path:?}: {e}"),
            )
        })?
        .with_limits(tiff::decoder::Limits::unlimited());
    let (w, h) = decoder.dimensions().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to read TIFF dimensions {path:?}: {e}"),
        )
    })?;
    let pixel_count = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "TIFF dimensions overflow"))?;
    if pixel_count == 0 {
        return Ok((w, h, Vec::new()));
    }
    let decoded = decoder.read_image().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to decode TIFF depth {path:?}: {e}"),
        )
    })?;

    let extract = |len: usize, get: &dyn Fn(usize) -> f32| -> io::Result<Vec<f32>> {
        if len < pixel_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "TIFF depth {path:?} has {len} samples, expected at least {pixel_count}"
                ),
            ));
        }
        let stride = (len / pixel_count).max(1);
        Ok((0..pixel_count)
            .map(|i| sanitize_depth(get(i * stride)))
            .collect())
    };

    let depths = match decoded {
        tiff::decoder::DecodingResult::F32(v) => extract(v.len(), &|i| v[i])?,
        tiff::decoder::DecodingResult::F64(v) => extract(v.len(), &|i| v[i] as f32)?,
        tiff::decoder::DecodingResult::U16(v) => extract(v.len(), &|i| v[i] as f32)?,
        tiff::decoder::DecodingResult::U8(v) => extract(v.len(), &|i| v[i] as f32)?,
        tiff::decoder::DecodingResult::U32(v) => extract(v.len(), &|i| v[i] as f32)?,
        tiff::decoder::DecodingResult::I16(v) => extract(v.len(), &|i| v[i] as f32)?,
        tiff::decoder::DecodingResult::I32(v) => extract(v.len(), &|i| v[i] as f32)?,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported TIFF depth sample format in {path:?}"),
            ));
        }
    };

    Ok((w, h, depths))
}

/// Decode `bytes`, hinting `jpeg-decoder`'s IDCT scaler to land at or just
/// above `max_resolution` on the long edge for JPEG inputs — that cuts decode
/// cost by ~4-16× on oversized source images. Falls back to `image` for
/// non-JPEG files and for JPEG pixel formats we don't unpack directly.
fn decode_with_cap(
    bytes: &[u8],
    path: &Path,
    max_resolution: u32,
) -> image::ImageResult<DynamicImage> {
    let is_jpeg = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
    if is_jpeg && let Some(img) = decode_jpeg_scaled(bytes, max_resolution) {
        return Ok(img);
    }
    let mut reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    reader.no_limits();
    reader.decode()
}

fn decode_jpeg_scaled(bytes: &[u8], max_resolution: u32) -> Option<DynamicImage> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    let target = max_resolution.min(u16::MAX as u32) as u16;
    decoder.scale(target, target).ok()?;
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    let w = info.width as u32;
    let h = info.height as u32;
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageRgb8)
        }
        jpeg_decoder::PixelFormat::L8 => {
            ImageBuffer::from_raw(w, h, pixels).map(DynamicImage::ImageLuma8)
        }
        // CMYK32 / L16 are rare in photogrammetry data; fall back to image crate.
        _ => None,
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::LoadImage;
    use brush_vfs::BrushVfs;
    use image::{DynamicImage, GrayImage, Rgb, RgbImage, RgbaImage};
    use std::sync::Arc;

    /// Write an image + mask pair to a temp dir and load them back.
    async fn load_with_mask(mask: DynamicImage, invert: bool) -> RgbaImage {
        let dir = tempfile::tempdir().expect("temp dir");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(dir.path().join("img.png"))
            .expect("save image");
        mask.save(dir.path().join("mask.png")).expect("save mask");

        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        LoadImage::new(
            vfs,
            "img.png".into(),
            Some("mask.png".into()),
            1920,
            None,
            invert,
        )
        .load()
        .await
        .expect("load image")
        .into_rgba8()
    }

    /// Encode a minimal uncompressed little-endian float32 grayscale baseline TIFF.
    fn encode_minimal_f32_tiff(w: u32, h: u32, pixels: &[f32]) -> Vec<u8> {
        let num_entries: u16 = 9;
        let ifd_offset: u32 = 8;
        let data_offset: u32 = ifd_offset + 2 + u32::from(num_entries) * 12 + 4;
        let strip_bytes: u32 = (pixels.len() * 4) as u32;

        let mut buf = Vec::with_capacity(data_offset as usize + strip_bytes as usize);
        // Header: little-endian ("II"), magic 42, IFD offset
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&ifd_offset.to_le_bytes());
        // IFD entry count
        buf.extend_from_slice(&num_entries.to_le_bytes());
        let push_entry = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        };
        // Tags must be sorted in ascending order:
        push_entry(&mut buf, 256, 4, 1, w); // ImageWidth (LONG)
        push_entry(&mut buf, 257, 4, 1, h); // ImageLength (LONG)
        push_entry(&mut buf, 258, 3, 1, 32); // BitsPerSample = 32 (SHORT)
        push_entry(&mut buf, 259, 3, 1, 1); // Compression = None
        push_entry(&mut buf, 262, 3, 1, 1); // PhotometricInterpretation = BlackIsZero
        push_entry(&mut buf, 273, 4, 1, data_offset); // StripOffsets
        push_entry(&mut buf, 278, 4, 1, h); // RowsPerStrip
        push_entry(&mut buf, 279, 4, 1, strip_bytes); // StripByteCounts
        push_entry(&mut buf, 339, 3, 1, 3); // SampleFormat = IEEEFloat (3)
        // Next IFD offset = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        for &p in pixels {
            buf.extend_from_slice(&p.to_le_bytes());
        }
        buf
    }

    #[tokio::test]
    async fn mask_becomes_alpha() {
        let mask = GrayImage::from_raw(4, 2, (0..8).map(|i| i * 30).collect()).expect("mask");
        let img = load_with_mask(mask.into(), false).await;
        let alpha: Vec<u8> = img.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, (0..8).map(|i| i * 30).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn inverted_mask_flips_alpha() {
        let mask = GrayImage::from_raw(4, 2, (0..8).map(|i| i * 30).collect()).expect("mask");
        let img = load_with_mask(mask.into(), true).await;
        let alpha: Vec<u8> = img.pixels().map(|p| p[3]).collect();
        assert_eq!(alpha, (0..8).map(|i| 255 - i * 30).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn loads_float32_tiff_depth_and_scales() {
        let dir = tempfile::tempdir().expect("temp dir");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(dir.path().join("img.png"))
            .expect("save image");
        let tiff_bytes = encode_minimal_f32_tiff(2, 1, &[1.5, f32::NAN]);
        tokio::fs::write(dir.path().join("img.tiff"), tiff_bytes)
            .await
            .expect("save depth tiff");

        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        let loader = LoadImage::new(vfs, "img.png".into(), None, 1920, None, false)
            .with_depth(Some("img.tiff".into()), 2.0);
        let depth = loader
            .load_depth(4, 1)
            .await
            .expect("load depth")
            .expect("depth present");
        assert_eq!(
            depth,
            vec![3.0, 3.0, 0.0, 0.0],
            "expected masked bilinear scaled depth with NaN boundary preserved as 0.0"
        );
    }

    #[tokio::test]
    async fn loads_float16_exr_depth_and_bilinearly_resizes_preserving_invalid_mask() {
        #[allow(clippy::wildcard_imports)]
        use exr::prelude::*;
        use std::io::Cursor;

        let dir = tempfile::tempdir().expect("temp dir");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(dir.path().join("img.png"))
            .expect("save image");

        // 2x1 float16 EXR depth: left pixel valid (2.0), right pixel valid (4.0).
        let samples: Vec<f16> = [2.0_f32, 4.0_f32].into_iter().map(f16::from_f32).collect();
        let channel = AnyChannel::new(Text::from("Y"), FlatSamples::F16(samples));
        let layer = Layer::new(
            (2usize, 1usize),
            LayerAttributes::named("depth"),
            Encoding::FAST_LOSSLESS,
            AnyChannels::sort(smallvec![channel]),
        );
        let mut cursor = Cursor::new(Vec::new());
        Image::from_layer(layer)
            .write()
            .to_buffered(&mut cursor)
            .expect("write f16 EXR");
        tokio::fs::write(dir.path().join("img.exr"), cursor.into_inner())
            .await
            .expect("save depth exr");

        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        let loader = LoadImage::new(vfs, "img.png".into(), None, 1920, None, false)
            .with_depth(Some("img.exr".into()), 1.0);
        let depth = loader
            .load_depth(4, 1)
            .await
            .expect("load exr depth")
            .expect("exr depth present");
        let expected = [2.0_f32, 2.5_f32, 3.5_f32, 4.0_f32];
        for (got, exp) in depth.iter().zip(expected) {
            assert!(
                (got - exp).abs() < 1e-2,
                "expected bilinear EXR depth {exp}, got {got}"
            );
        }
    }

    #[tokio::test]
    async fn loads_16bit_png_depth_with_scale_and_offset() {
        let dir = tempfile::tempdir().expect("temp dir");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(dir.path().join("img.png"))
            .expect("save image");

        // 2x1 16-bit grayscale PNG: 65535 (normalized 1.0) and 0 (invalid).
        let depth_png =
            image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(2, 1, vec![65535, 0])
                .expect("valid Luma16 buffer");
        depth_png
            .save(dir.path().join("depth.png"))
            .expect("save 16-bit depth png");

        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        let loader = LoadImage::new(vfs, "img.png".into(), None, 1920, None, false)
            .with_depth_affine(Some("depth.png".into()), 10.0, 0.5, true);
        let depth = loader
            .load_depth(2, 1)
            .await
            .expect("load png depth")
            .expect("png depth present");
        assert!(
            (depth[0] - 10.5).abs() < 1e-4,
            "expected val*scale+offset = 10.5, got {}",
            depth[0]
        );
        assert_eq!(
            depth[1], 0.0,
            "zero u16 pixel must remain invalid (0.0) even with non-zero offset"
        );
    }
}
