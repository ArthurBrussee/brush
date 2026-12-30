use std::io::{self};
use tokio::io::AsyncBufReadExt;
use tokio::io::AsyncReadExt;
use tokio::io::{AsyncBufRead, AsyncRead};

// TODO: Really these should each hold their respective params but bit of an annoying refactor. We just need
// basic params.
#[derive(Debug, Clone)]
pub enum ColmapCameraModel {
    SimplePinhole,
    Pinhole,
    SimpleRadial,
    Radial,
    OpenCV,
    OpenCvFishEye,
    FullOpenCV,
    Fov,
    SimpleRadialFisheye,
    RadialFisheye,
    ThinPrismFisheye,
    SimpleFisheye,
    Fisheye,
}

impl ColmapCameraModel {
    fn from_id(id: i32) -> Option<Self> {
        match id {
            0 => Some(Self::SimplePinhole),
            1 => Some(Self::Pinhole),
            2 => Some(Self::SimpleRadial),
            3 => Some(Self::Radial),
            4 => Some(Self::OpenCV),
            5 => Some(Self::OpenCvFishEye),
            6 => Some(Self::FullOpenCV),
            7 => Some(Self::Fov),
            8 => Some(Self::SimpleRadialFisheye),
            9 => Some(Self::RadialFisheye),
            10 => Some(Self::ThinPrismFisheye),
            14 => Some(Self::SimpleFisheye),
            15 => Some(Self::Fisheye),
            _ => None,
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "SIMPLE_PINHOLE" => Some(Self::SimplePinhole),
            "PINHOLE" => Some(Self::Pinhole),
            "SIMPLE_RADIAL" => Some(Self::SimpleRadial),
            "RADIAL" => Some(Self::Radial),
            "OPENCV" => Some(Self::OpenCV),
            "OPENCV_FISHEYE" => Some(Self::OpenCvFishEye),
            "FULL_OPENCV" => Some(Self::FullOpenCV),
            "FOV" => Some(Self::Fov),
            "SIMPLE_RADIAL_FISHEYE" => Some(Self::SimpleRadialFisheye),
            "RADIAL_FISHEYE" => Some(Self::RadialFisheye),
            "THIN_PRISM_FISHEYE" => Some(Self::ThinPrismFisheye),
            "SIMPLE_FISHEYE" => Some(Self::SimpleFisheye),
            "FISHEYE" => Some(Self::Fisheye),
            _ => None,
        }
    }

    fn num_params(&self) -> usize {
        match self {
            Self::SimplePinhole => 3,
            Self::Pinhole => 4,
            Self::SimpleRadial => 4,
            Self::Radial => 5,
            Self::OpenCV => 8,
            Self::OpenCvFishEye => 8,
            Self::FullOpenCV => 12,
            Self::Fov => 5,
            Self::SimpleRadialFisheye => 4,
            Self::RadialFisheye => 5,
            Self::ThinPrismFisheye => 12,
            Self::SimpleFisheye => 3,
            Self::Fisheye => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ColmapCamera {
    pub id: i32,
    pub model: ColmapCameraModel,
    pub width: u64,
    pub height: u64,
    pub params: Vec<f64>,
}

#[derive(Debug)]
pub struct Image {
    pub id: i32,
    pub tvec: glam::Vec3,
    pub quat: glam::Quat,
    pub camera_id: i32,
    pub name: String,

    pub points: Option<ImagePointData>,
}

#[derive(Debug)]
pub struct ImagePointData {
    pub xys: Vec<glam::Vec2>,
    pub point3d_ids: Vec<i64>,
}

#[derive(Debug)]
pub struct Point3D {
    pub id: i64,
    pub xyz: glam::Vec3,
    pub rgb: [u8; 3],
    pub aux: Option<Point3DAux>,
}

#[derive(Debug)]
pub struct Point3DAux {
    pub error: f64,
    pub image_ids: Vec<i32>,
    pub point2d_idxs: Vec<i32>,
}

impl ColmapCamera {
    pub fn focal(&self) -> (f64, f64) {
        let x = self.params[0];
        let y = self.params[match self.model {
            ColmapCameraModel::SimplePinhole => 0,
            ColmapCameraModel::Pinhole => 1,
            ColmapCameraModel::SimpleRadial => 0,
            ColmapCameraModel::Radial => 0,
            ColmapCameraModel::OpenCV => 1,
            ColmapCameraModel::OpenCvFishEye => 1,
            ColmapCameraModel::FullOpenCV => 1,
            ColmapCameraModel::Fov => 1,
            ColmapCameraModel::SimpleRadialFisheye => 0,
            ColmapCameraModel::RadialFisheye => 0,
            ColmapCameraModel::ThinPrismFisheye => 1,
            ColmapCameraModel::SimpleFisheye => 0,
            ColmapCameraModel::Fisheye => 1,
        }];
        (x, y)
    }

    pub fn principal_point(&self) -> glam::Vec2 {
        let x = self.params[match self.model {
            ColmapCameraModel::SimplePinhole => 1,
            ColmapCameraModel::Pinhole => 2,
            ColmapCameraModel::SimpleRadial => 1,
            ColmapCameraModel::Radial => 1,
            ColmapCameraModel::OpenCV => 2,
            ColmapCameraModel::OpenCvFishEye => 2,
            ColmapCameraModel::FullOpenCV => 2,
            ColmapCameraModel::Fov => 2,
            ColmapCameraModel::SimpleRadialFisheye => 1,
            ColmapCameraModel::RadialFisheye => 1,
            ColmapCameraModel::ThinPrismFisheye => 2,
            ColmapCameraModel::SimpleFisheye => 1,
            ColmapCameraModel::Fisheye => 2,
        }] as f32;
        let y = self.params[match self.model {
            ColmapCameraModel::SimplePinhole => 2,
            ColmapCameraModel::Pinhole => 3,
            ColmapCameraModel::SimpleRadial => 2,
            ColmapCameraModel::Radial => 2,
            ColmapCameraModel::OpenCV => 3,
            ColmapCameraModel::OpenCvFishEye => 3,
            ColmapCameraModel::FullOpenCV => 3,
            ColmapCameraModel::Fov => 3,
            ColmapCameraModel::SimpleRadialFisheye => 2,
            ColmapCameraModel::RadialFisheye => 2,
            ColmapCameraModel::ThinPrismFisheye => 3,
            ColmapCameraModel::SimpleFisheye => 2,
            ColmapCameraModel::Fisheye => 3,
        }] as f32;
        glam::vec2(x, y)
    }
}

fn parse<T: std::str::FromStr>(s: &str) -> io::Result<T>
where
    T::Err: std::fmt::Display,
{
    s.parse().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("could not parse {s:?}: {e}"),
        )
    })
}

/// Parse a float, tolerating MSVC-style NaN spellings like `-nan(ind)` /
/// `nan(snan)` that some COLMAP exporters on Windows emit.
fn parse_float(s: &str) -> io::Result<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return Ok(v);
    }
    let lower = s.to_ascii_lowercase();
    let body = lower.strip_prefix('-').unwrap_or(&lower);
    if body.starts_with("nan") {
        return Ok(f64::NAN);
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!("could not parse float {s:?}"),
    ))
}

async fn read_cameras_text<R: AsyncBufRead + Unpin>(
    mut reader: R,
) -> io::Result<Vec<ColmapCamera>> {
    let mut cameras = Vec::new();
    let mut line = String::new();
    let mut line_no = 0usize;

    while reader.read_line(&mut line).await? > 0 {
        line_no += 1;
        if line.starts_with('#') {
            line.clear();
            continue;
        }

        let parts: Vec<&str> = line.split_ascii_whitespace().collect();
        if parts.is_empty() {
            line.clear();
            continue;
        }
        if parts.len() < 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "cameras.txt line {line_no}: expected at least 4 fields (id, model, width, height), got {}",
                    parts.len()
                ),
            ));
        }

        let ctx =
            |e: io::Error| io::Error::new(e.kind(), format!("cameras.txt line {line_no}: {e}"));

        let id: i32 = parse(parts[0]).map_err(ctx)?;
        let model = ColmapCameraModel::from_name(parts[1]).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "cameras.txt line {line_no}: unknown camera model {:?}",
                    parts[1]
                ),
            )
        })?;

        let width = parse(parts[2]).map_err(ctx)?;
        let height = parse(parts[3]).map_err(ctx)?;
        let params: Vec<f64> = parts[4..]
            .iter()
            .map(|&s| parse_float(s))
            .collect::<Result<_, _>>()
            .map_err(|e: io::Error| {
                io::Error::new(
                    e.kind(),
                    format!("cameras.txt line {line_no} (camera id {id}): {e}"),
                )
            })?;

        if params.len() != model.num_params() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "cameras.txt line {line_no} (camera id {id}): got {} params, expected {} for model {:?}",
                    params.len(),
                    model.num_params(),
                    parts[1],
                ),
            ));
        }

        cameras.push(ColmapCamera {
            id,
            model,
            width,
            height,
            params,
        });
        line.clear();

        brush_async::yield_now().await;
    }

    Ok(cameras)
}

async fn read_cameras_binary<R: AsyncRead + Unpin>(mut reader: R) -> io::Result<Vec<ColmapCamera>> {
    let mut cameras = Vec::new();
    let num_cameras = reader.read_u64_le().await?;

    for _ in 0..num_cameras {
        let camera_id = reader.read_i32_le().await?;
        let model_id = reader.read_i32_le().await?;
        let width = reader.read_u64_le().await?;
        let height = reader.read_u64_le().await?;

        let model = ColmapCameraModel::from_id(model_id).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "cameras.bin (camera id {camera_id}): unsupported camera model id {model_id}"
                ),
            )
        })?;

        let num_params = model.num_params();
        let mut params = Vec::with_capacity(num_params);
        for _ in 0..num_params {
            params.push(reader.read_f64_le().await?);
        }

        cameras.push(ColmapCamera {
            id: camera_id,
            model,
            width,
            height,
            params,
        });
    }

    Ok(cameras)
}

async fn read_images_text<R: AsyncBufRead + Unpin>(
    reader: R,
    with_points: bool,
) -> io::Result<Vec<Image>> {
    let mut images: Vec<Image> = vec![];
    let mut lines = reader.lines();

    // Parse images by checking element count per line:
    // - Image lines have exactly 10 elements (id, qw, qx, qy, qz, tx, ty, tz, camera_id, name)
    // - Points lines have 3*k elements (x, y, point3d_id per point)
    // Some apps incorrectly skip the points line when there are 0 points,
    // so we can't assume strict alternation.
    while let Some(line) = lines.next_line().await? {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let elems: Vec<&str> = line.split_ascii_whitespace().collect();

        if elems.len() == 10 {
            // This is an image line
            let id: i32 = parse(elems[0])?;
            let [w, x, y, z] = [
                parse(elems[1])?,
                parse(elems[2])?,
                parse(elems[3])?,
                parse(elems[4])?,
            ];
            let quat = glam::quat(x, y, z, w);
            let tvec = glam::vec3(parse(elems[5])?, parse(elems[6])?, parse(elems[7])?);
            let camera_id: i32 = parse(elems[8])?;
            let name = elems[9].to_owned();

            images.push(Image {
                id,
                quat,
                tvec,
                camera_id,
                name,
                points: if with_points {
                    Some(ImagePointData {
                        xys: Vec::new(),
                        point3d_ids: Vec::new(),
                    })
                } else {
                    None
                },
            });
        } else if elems.len().is_multiple_of(3) {
            // This is a points line (0 or more points, each with 3 values)
            if with_points {
                let current_image = images.last_mut().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Points line found before any image",
                    )
                })?;
                let point_data = current_image.points.as_mut().unwrap();

                for chunk in elems.chunks(3) {
                    point_data
                        .xys
                        .push(glam::vec2(parse(chunk[0])?, parse(chunk[1])?));
                    point_data.point3d_ids.push(parse(chunk[2])?);
                }
            }
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid line: expected 10 elements (image) or 3*k elements (points), got {}",
                    elems.len()
                ),
            ));
        }
    }

    Ok(images)
}

async fn read_images_binary<R: AsyncBufRead + Unpin>(
    mut reader: R,
    with_points: bool,
) -> io::Result<Vec<Image>> {
    let mut images = Vec::new();
    let num_images = reader.read_u64_le().await?;

    for _ in 0..num_images {
        let image_id = reader.read_i32_le().await?;

        let [w, x, y, z] = [
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
        ];
        let quat = glam::quat(x, y, z, w);

        let tvec = glam::vec3(
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
        );
        let camera_id = reader.read_i32_le().await?;
        let mut name_bytes = Vec::new();
        reader.read_until(b'\0', &mut name_bytes).await?;

        // `read_until` only stops short of the delimiter on EOF; a truncated
        // file leaves us without the trailing '\0', so don't slice blindly.
        if name_bytes.last() != Some(&b'\0') {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "image name was not null-terminated (truncated images file?)",
            ));
        }
        let name = std::str::from_utf8(&name_bytes[..name_bytes.len() - 1])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .to_owned();

        let num_points2d = reader.read_u64_le().await?;

        let point_data = if with_points {
            // `num_points2d` comes straight from the file; don't pre-allocate
            // from it or a hostile/truncated file can trigger a huge alloc.
            let mut xys = Vec::new();
            let mut point3d_ids = Vec::new();

            for _ in 0..num_points2d {
                xys.push(glam::Vec2::new(
                    reader.read_f64_le().await? as f32,
                    reader.read_f64_le().await? as f32,
                ));
                point3d_ids.push(reader.read_i64().await?);
            }
            Some(ImagePointData { xys, point3d_ids })
        } else {
            // Advance reader correct amount.
            for _ in 0..num_points2d {
                let (_, _, _) = (
                    reader.read_f64_le().await?,
                    reader.read_f64_le().await?,
                    reader.read_i64().await?,
                );
            }
            None
        };

        images.push(Image {
            id: image_id,
            quat,
            tvec,
            camera_id,
            name,
            points: point_data,
        });
    }

    Ok(images)
}

async fn read_points3d_text<R: AsyncBufRead + Unpin>(
    reader: R,
    with_aux: bool,
) -> io::Result<Vec<Point3D>> {
    let mut points3d = Vec::new();
    let mut lines = reader.lines();

    while let Some(line) = lines.next_line().await? {
        if line.starts_with('#') {
            continue;
        }

        let mut parts = line.split_ascii_whitespace();

        let mut try_next = || {
            parts.next().ok_or(io::Error::new(
                io::ErrorKind::InvalidData,
                "Missing element",
            ))
        };

        let id: i64 = parse(try_next()?)?;
        let xyz = glam::Vec3::new(
            parse::<f32>(try_next()?)?,
            parse::<f32>(try_next()?)?,
            parse::<f32>(try_next()?)?,
        );
        let rgb = [
            parse::<u8>(try_next()?)?,
            parse::<u8>(try_next()?)?,
            parse::<u8>(try_next()?)?,
        ];

        let points_aux = if with_aux {
            let error: f64 = parse(try_next()?)?;

            let mut image_ids = Vec::new();
            let mut point2d_idxs = Vec::new();

            loop {
                let (id, idx_2d) = (try_next(), try_next());
                match (id, idx_2d) {
                    (Ok(id), Ok(idx_2d)) => {
                        image_ids.push(parse(id)?);
                        point2d_idxs.push(parse(idx_2d)?);
                    }
                    (Ok(_), Err(b)) => {
                        Err(b)?;
                    }
                    _ => break,
                }
            }

            Some(Point3DAux {
                error,
                image_ids,
                point2d_idxs,
            })
        } else {
            None
        };

        if id % 100000 == 0 {
            log::info!("Processed {id} points");
        }

        points3d.push(Point3D {
            id,
            xyz,
            rgb,
            aux: points_aux,
        });
    }

    Ok(points3d)
}

async fn read_points3d_binary<R: AsyncRead + Unpin>(
    mut reader: R,
    points_aux: bool,
) -> io::Result<Vec<Point3D>> {
    let mut points3d = Vec::new();
    let num_points = reader.read_u64_le().await?;

    for _ in 0..num_points {
        let point3d_id = reader.read_i64().await?;
        let xyz = glam::Vec3::new(
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
            reader.read_f64_le().await? as f32,
        );
        let rgb = [
            reader.read_u8().await?,
            reader.read_u8().await?,
            reader.read_u8().await?,
        ];

        let error = reader.read_f64_le().await?;
        let track_length = reader.read_u64_le().await?;

        let points_aux = if points_aux {
            let mut image_ids = Vec::new();
            let mut point2d_idxs = Vec::new();

            for _ in 0..track_length {
                image_ids.push(reader.read_i32_le().await?);
                point2d_idxs.push(reader.read_i32_le().await?);
            }

            Some(Point3DAux {
                error,
                image_ids,
                point2d_idxs,
            })
        } else {
            for _ in 0..track_length {
                let _ = reader.read_i32_le().await?;
                let _ = reader.read_i32_le().await?;
            }
            None
        };

        points3d.push(Point3D {
            id: point3d_id,
            xyz,
            rgb,
            aux: points_aux,
        });
    }

    Ok(points3d)
}

pub async fn read_cameras<R: AsyncBufRead + Unpin>(
    reader: R,
    binary: bool,
) -> io::Result<Vec<ColmapCamera>> {
    if binary {
        read_cameras_binary(reader).await
    } else {
        read_cameras_text(reader).await
    }
}

pub async fn read_images<R: AsyncBufRead + Unpin>(
    reader: R,
    binary: bool,
    with_points: bool,
) -> io::Result<Vec<Image>> {
    if binary {
        read_images_binary(reader, with_points).await
    } else {
        read_images_text(reader, with_points).await
    }
}

pub async fn read_points3d<R: AsyncBufRead + Unpin>(
    reader: R,
    binary: bool,
    points_aux: bool,
) -> io::Result<Vec<Point3D>> {
    if binary {
        read_points3d_binary(reader, points_aux).await
    } else {
        read_points3d_text(reader, points_aux).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use tokio::io::BufReader;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn test_camera_model_workflow() {
        // Test camera model parsing and parameter extraction
        let models = [
            (0, "SIMPLE_PINHOLE", 3),
            (1, "PINHOLE", 4),
            (4, "OPENCV", 8),
            (6, "FULL_OPENCV", 12),
            (14, "SIMPLE_FISHEYE", 3),
            (15, "FISHEYE", 4),
        ];

        for (id, name, expected_params) in models {
            let from_id = ColmapCameraModel::from_id(id).unwrap();
            let from_name = ColmapCameraModel::from_name(name).unwrap();
            assert_eq!(from_id.num_params(), expected_params);
            assert_eq!(from_name.num_params(), expected_params);
        }

        // Test invalid cases
        assert!(ColmapCameraModel::from_id(99).is_none());
        assert!(ColmapCameraModel::from_name("INVALID").is_none());
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_camera_intrinsics() {
        let pinhole_camera = ColmapCamera {
            id: 1,
            model: ColmapCameraModel::Pinhole,
            width: 640,
            height: 480,
            params: vec![500.0, 501.0, 320.0, 240.0],
        };

        assert_eq!(pinhole_camera.focal(), (500.0, 501.0));
        let pp = pinhole_camera.principal_point();
        assert_eq!(pp.x, 320.0);
        assert_eq!(pp.y, 240.0);

        let simple_camera = ColmapCamera {
            id: 2,
            model: ColmapCameraModel::SimplePinhole,
            width: 640,
            height: 480,
            params: vec![500.0, 320.0, 240.0],
        };
        assert_eq!(simple_camera.focal(), (500.0, 500.0));
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_camera_parsing_workflow() {
        let camera_data = "# Camera list with one line of data per camera:\n\
                          # CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n\
                          1 PINHOLE 800 600 500.0 500.0 400.0 300.0\n\
                          # Comments should be ignored\n\
                          2 OPENCV 640 480 450.0 451.0 320.0 240.0 0.1 0.2 0.3 0.4\n";

        let reader = Cursor::new(camera_data.as_bytes());
        let cameras = read_cameras_text(reader).await.unwrap();

        assert_eq!(cameras.len(), 2);
        let cam1 = &cameras[0];
        assert_eq!(cam1.params, vec![500.0, 500.0, 400.0, 300.0]);
        assert_eq!(cam1.focal(), (500.0, 500.0));

        let cam2 = &cameras[1];
        assert_eq!(cam2.params.len(), 8);
        std::assert_matches!(cam2.model, ColmapCameraModel::OpenCV);

        // Test error cases - should fail
        let invalid_model = "1 INVALID_MODEL 800 600 500.0 500.0 400.0 300.0\n";
        let reader = Cursor::new(invalid_model.as_bytes());
        let result = read_cameras_text(reader).await;
        assert!(result.is_err());

        let wrong_params = "1 PINHOLE 800 600 500.0 500.0 400.0\n"; // Missing one param
        let reader = Cursor::new(wrong_params.as_bytes());
        let result = read_cameras_text(reader).await;
        assert!(result.is_err());
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_binary_unsupported_model_names_id() {
        let mut data = 1u64.to_le_bytes().to_vec();
        data.extend(7i32.to_le_bytes()); // camera id
        data.extend(17i32.to_le_bytes()); // EQUIRECTANGULAR
        data.extend(800u64.to_le_bytes());
        data.extend(400u64.to_le_bytes());
        let err = read_cameras_binary(Cursor::new(data)).await.unwrap_err();
        assert!(err.to_string().contains("model id 17"), "{err}");
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_images_parsing_workflow() {
        let image_data = "# Image list with two lines of data per image:\n\
                         1 0.7071 0.0 0.0 0.7071 1.0 2.0 3.0 1 image1.jpg\n\
                         100.0 200.0 1 150.0 250.0 2 200.0 300.0 -1\n\
                         2 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 image2.jpg\n\
                         \n";

        let reader = Cursor::new(image_data.as_bytes());
        let images = read_images_text(reader, true).await.unwrap();

        assert_eq!(images.len(), 2);
        let img1 = &images[0];
        assert_eq!(img1.camera_id, 1);
        assert_eq!(img1.name, "image1.jpg");
        assert_eq!(img1.points.as_ref().unwrap().xys.len(), 3);
        assert_eq!(img1.points.as_ref().unwrap().point3d_ids[2], -1); // Invalid point3d id
        let img2 = &images[1];
        assert_eq!(img2.points.as_ref().unwrap().xys.len(), 0); // No 2D points
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_images_missing_points_line() {
        // Some apps incorrectly skip the points line when there are 0 points.
        // This test verifies we handle that case correctly by detecting image
        // lines (10 elements) vs points lines (3*k elements).
        let image_data = "# Image list - some apps skip empty points lines\n\
                         1 0.7071 0.0 0.0 0.7071 1.0 2.0 3.0 1 image1.jpg\n\
                         2 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 image2.jpg\n\
                         3 0.5 0.5 0.5 0.5 5.0 6.0 7.0 2 image3.jpg\n";

        let reader = Cursor::new(image_data.as_bytes());
        let images = read_images_text(reader, true).await.unwrap();

        // All 3 images should be parsed correctly even without points lines
        assert_eq!(images.len(), 3);
        assert_eq!(images[0].name, "image1.jpg");
        assert_eq!(images[0].points.as_ref().unwrap().xys.len(), 0);
        assert_eq!(images[1].name, "image2.jpg");
        assert_eq!(images[1].points.as_ref().unwrap().xys.len(), 0);
        assert_eq!(images[2].name, "image3.jpg");
        assert_eq!(images[2].camera_id, 2);
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_points3d_parsing_workflow() {
        let points_data = "# 3D point list\n\
                          1 1.5 2.5 3.5 255 128 64 0.1 1 100 2 200\n\
                          2 -1.0 0.0 1.0 0 255 0 0.05 3 50 4 75 5 125\n";

        let reader = Cursor::new(points_data.as_bytes());
        let points = read_points3d_text(reader, true).await.unwrap();

        assert_eq!(points.len(), 2);
        let pt1 = &points[0];
        assert_eq!(pt1.xyz, glam::vec3(1.5, 2.5, 3.5));
        assert_eq!(pt1.rgb, [255, 128, 64]);
        assert_eq!(pt1.aux.as_ref().unwrap().image_ids, vec![1, 2]);

        // Test error case - should fail
        let invalid_data = "1 1.5 2.5 3.5 255 128 64 0.1 1\n"; // Missing POINT2D_IDX
        let reader = Cursor::new(invalid_data.as_bytes());
        let result = read_points3d_text(reader, true).await;
        assert!(result.is_err());
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_error_handling_workflow() {
        // Test various malformed inputs - these should all fail
        let malformed_cases = [
            ("1 PINHOLE 800\n", "cameras"), // Too few fields
            ("1 PINHOLE abc 600 500.0 500.0 400.0 300.0\n", "cameras"), // Non-numeric
            ("1 1.5 2.5\n", "points3d"),    // Too few fields
        ];

        for (data, data_type) in malformed_cases {
            let reader = Cursor::new(data.as_bytes());
            let result = match data_type {
                "cameras" => read_cameras_text(reader).await.map(|_| ()),
                "points3d" => read_points3d_text(reader, false).await.map(|_| ()),
                _ => unreachable!(),
            };
            assert!(result.is_err(), "Expected error for: {data}");
        }

        // Test empty files work
        let reader = Cursor::new(b"");
        let cameras = read_cameras_text(reader).await.unwrap();
        assert_eq!(cameras.len(), 0);
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_public_api_integration() {
        let camera_data = "1 PINHOLE 800 600 500.0 500.0 400.0 300.0\n";
        let reader = Cursor::new(camera_data.as_bytes());
        let cameras = read_cameras(reader, false).await.unwrap();
        assert_eq!(cameras.len(), 1);
        let image_data = "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 test.jpg\n\n";
        let reader = BufReader::new(Cursor::new(image_data.as_bytes()));
        let images = read_images(reader, false, false).await.unwrap();
        assert_eq!(images.len(), 1);
        let points_data = "1 1.0 2.0 3.0 255 0 0 0.1\n";
        let reader = Cursor::new(points_data.as_bytes());
        let points = read_points3d(reader, false, true).await.unwrap();
        assert_eq!(points.len(), 1);
        // Verify data consistency
        let camera = &cameras[0];
        let image = &images[0];
        assert_eq!(image.camera_id, camera.id);
    }
}
