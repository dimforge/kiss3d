//! PLY Gaussian assets, from bytes on native and the web.
//!
//! Supports ASCII and binary little/big endian PLY, scalar properties in any
//! order, and skips list-valued properties/elements. Standard 3DGS exports use
//! `scale_0..2` as log standard deviations, `rot_0..3` as quaternion wxyz,
//! `opacity` as a logit and `f_dc_0..2` / `f_rest_*` as spherical harmonics.
//! Plain xyz/RGB point clouds are accepted using an explicit fallback radius.
//! No normals or proxy geometry are inferred from the appearance samples.
//!
//! Positive scale/quaternion factors use the bounded floating-point correction
//! described by [`GaussianSplat::from_scale_rotation`]: f64 construction followed
//! by at most 16 upward f32 steps on diagonal entries if rounding loses positive
//! definiteness. Thin valid Gaussians are preserved; no vertices are dropped.
//! Nonfinite or unrepresentable covariances still fail with a vertex index.

use crate::color::Color;
use crate::renderer::splats::{
    GaussianSplat, GaussianSplatCloud, GaussianSplatError, SplatColorSpace,
};
use glamx::{Quat, Vec3};
use std::collections::{HashMap, HashSet};

/// Resource limits and point-cloud fallback for PLY import.
#[derive(Clone, Copy, Debug)]
pub struct PlySplatOptions {
    /// Reject larger vertex counts before allocating their attributes.
    pub max_splats: usize,
    /// One-sigma radius used only when no scale properties exist.
    pub point_radius: f32,
    /// Encoding of stored RGB/SH radiance (standard 3DGS is usually sRGB).
    pub color_space: SplatColorSpace,
}
impl Default for PlySplatOptions {
    fn default() -> Self {
        Self {
            max_splats: 5_000_000,
            point_radius: 0.01,
            color_space: SplatColorSpace::Srgb,
        }
    }
}
fn error(message: impl Into<String>) -> GaussianSplatError {
    GaussianSplatError(message.into())
}

#[derive(Clone, Copy)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}
impl Scalar {
    fn parse(name: &str) -> Result<Self, GaussianSplatError> {
        Ok(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return Err(error(format!("unsupported PLY scalar type {name}"))),
        })
    }
    fn bytes(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
    fn integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }
}
struct Property {
    name: String,
    value: Scalar,
    list: Option<Scalar>,
}
struct Element {
    name: String,
    count: usize,
    properties: Vec<Property>,
}
#[derive(Clone, Copy)]
enum Format {
    Ascii,
    Little,
    Big,
}
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
    ascii: Option<std::str::SplitWhitespace<'a>>,
    format: Format,
}
impl<'a> Reader<'a> {
    fn scalar(&mut self, kind: Scalar) -> Result<f64, GaussianSplatError> {
        if let Some(tokens) = &mut self.ascii {
            let token = tokens
                .next()
                .ok_or_else(|| error("truncated ASCII PLY data"))?;
            let value: f64 = token
                .parse()
                .map_err(|_| error(format!("invalid PLY number {token}")))?;
            if kind.integer() && (!value.is_finite() || value.fract() != 0.0) {
                return Err(error("noninteger PLY integer property"));
            }
            let range = match kind {
                Scalar::I8 => (i8::MIN as f64, i8::MAX as f64),
                Scalar::U8 => (0.0, u8::MAX as f64),
                Scalar::I16 => (i16::MIN as f64, i16::MAX as f64),
                Scalar::U16 => (0.0, u16::MAX as f64),
                Scalar::I32 => (i32::MIN as f64, i32::MAX as f64),
                Scalar::U32 => (0.0, u32::MAX as f64),
                _ => (f64::NEG_INFINITY, f64::INFINITY),
            };
            if value < range.0 || value > range.1 {
                return Err(error("PLY integer outside its declared type's range"));
            }
            return Ok(value);
        }
        let end = self
            .offset
            .checked_add(kind.bytes())
            .ok_or_else(|| error("PLY byte offset overflow"))?;
        let data = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| error("truncated binary PLY data"))?;
        self.offset = end;
        let little = matches!(self.format, Format::Little);
        macro_rules! number {
            ($ty:ty,$n:expr) => {{
                let mut b = [0; $n];
                b.copy_from_slice(data);
                if little {
                    <$ty>::from_le_bytes(b) as f64
                } else {
                    <$ty>::from_be_bytes(b) as f64
                }
            }};
        }
        Ok(match kind {
            Scalar::I8 => data[0] as i8 as f64,
            Scalar::U8 => data[0] as f64,
            Scalar::I16 => number!(i16, 2),
            Scalar::U16 => number!(u16, 2),
            Scalar::I32 => number!(i32, 4),
            Scalar::U32 => number!(u32, 4),
            Scalar::F32 => number!(f32, 4),
            Scalar::F64 => number!(f64, 8),
        })
    }
    fn property(&mut self, p: &Property) -> Result<Option<f64>, GaussianSplatError> {
        if let Some(count) = p.list {
            let n = self.scalar(count)?;
            if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > 1_000_000.0 {
                return Err(error("invalid or excessive PLY list count"));
            }
            for _ in 0..n as usize {
                self.scalar(p.value)?;
            }
            Ok(None)
        } else {
            self.scalar(p.value).map(Some)
        }
    }
}

/// Loads a Gaussian cloud from in-memory PLY data. Suitable for embedded/fetched
/// browser assets. Malformed/nonfinite geometry is rejected with a vertex index.
pub fn load_gaussian_splats(
    bytes: &[u8],
    options: PlySplatOptions,
) -> Result<GaussianSplatCloud, GaussianSplatError> {
    if !options.point_radius.is_finite() || options.point_radius <= 0.0 {
        return Err(error("PLY fallback radius must be finite and positive"));
    }
    let mut offset = 0;
    let mut elements: Vec<Element> = Vec::new();
    let mut format = None;
    let mut first = true;
    loop {
        if offset > 1_048_576 {
            return Err(error("PLY header exceeds 1 MiB"));
        }
        let remaining = bytes
            .get(offset..)
            .ok_or_else(|| error("truncated PLY header"))?;
        let end = remaining
            .iter()
            .position(|c| *c == b'\n')
            .ok_or_else(|| error("missing PLY end_header line"))?;
        let line = std::str::from_utf8(&remaining[..end])
            .map_err(|_| error("PLY header is not UTF-8"))?
            .trim();
        offset += end + 1;
        if first {
            first = false;
            if line != "ply" {
                return Err(error("missing PLY magic"));
            }
            continue;
        }
        let words: Vec<_> = line.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        match words[0] {
            "comment" | "obj_info" => {}
            "format" => {
                if words.len() != 3 || words[2] != "1.0" || format.is_some() {
                    return Err(error("expected one PLY format ... 1.0 declaration"));
                }
                format = Some(match words[1] {
                    "ascii" => Format::Ascii,
                    "binary_little_endian" => Format::Little,
                    "binary_big_endian" => Format::Big,
                    _ => return Err(error("unsupported PLY encoding")),
                });
            }
            "element" => {
                if words.len() != 3 {
                    return Err(error("invalid PLY element"));
                }
                let count = words[2]
                    .parse()
                    .map_err(|_| error("invalid PLY element count"))?;
                if elements.len() >= 128 {
                    return Err(error("too many PLY elements"));
                }
                elements.push(Element {
                    name: words[1].into(),
                    count,
                    properties: Vec::new(),
                });
            }
            "property" => {
                let element = elements
                    .last_mut()
                    .ok_or_else(|| error("PLY property before element"))?;
                if element.properties.len() >= 256 {
                    return Err(error("too many PLY properties"));
                }
                let p = if words.len() == 3 {
                    Property {
                        name: words[2].into(),
                        value: Scalar::parse(words[1])?,
                        list: None,
                    }
                } else if words.len() == 5 && words[1] == "list" {
                    let count = Scalar::parse(words[2])?;
                    if !count.integer() {
                        return Err(error("PLY list count must have integer type"));
                    }
                    Property {
                        name: words[4].into(),
                        value: Scalar::parse(words[3])?,
                        list: Some(count),
                    }
                } else {
                    return Err(error("invalid PLY property"));
                };
                if element.properties.iter().any(|q| q.name == p.name) {
                    return Err(error("duplicate PLY property"));
                }
                element.properties.push(p);
            }
            "end_header" => break,
            _ => {
                return Err(error(format!(
                    "unsupported PLY header directive {}",
                    words[0]
                )))
            }
        }
    }
    let format = format.ok_or_else(|| error("missing PLY format"))?;
    let vertices: Vec<_> = elements.iter().filter(|e| e.name == "vertex").collect();
    if vertices.len() != 1 {
        return Err(error("expected exactly one PLY vertex element"));
    }
    let vertex = vertices[0];
    if vertex.count > options.max_splats {
        return Err(error(format!(
            "PLY has {} splats, above configured limit {}",
            vertex.count, options.max_splats
        )));
    }
    let names: HashMap<&str, usize> = vertex
        .properties
        .iter()
        .enumerate()
        .filter(|(_, p)| p.list.is_none())
        .map(|(i, p)| (p.name.as_str(), i))
        .collect();
    for coordinate in ["x", "y", "z"] {
        if !names.contains_key(coordinate) {
            return Err(error(format!("missing PLY {coordinate} coordinate")));
        }
    }
    let complete = |fields: &[&str]| -> Result<bool, GaussianSplatError> {
        let count = fields.iter().filter(|n| names.contains_key(**n)).count();
        if count != 0 && count != fields.len() {
            return Err(error(format!(
                "incomplete PLY property set: {}",
                fields.join(", ")
            )));
        }
        Ok(count > 0)
    };
    let has_scale = complete(&["scale_0", "scale_1", "scale_2"])?;
    let has_rotation = complete(&["rot_0", "rot_1", "rot_2", "rot_3"])?;
    let has_dc = complete(&["f_dc_0", "f_dc_1", "f_dc_2"])?;
    let rest: HashSet<usize> = names
        .keys()
        .filter_map(|n| n.strip_prefix("f_rest_"))
        .map(|s| s.parse().map_err(|_| error("invalid f_rest index")))
        .collect::<Result<_, _>>()?;
    let rest_count = rest.len();
    if !matches!(rest_count, 0 | 9 | 24 | 45)
        || (0..rest_count).any(|i| !rest.contains(&i))
        || (rest_count > 0 && !has_dc)
    {
        return Err(error(
            "PLY spherical harmonics must be contiguous degree 0, 1, 2 or 3",
        ));
    }
    let degree = match rest_count {
        9 => 1,
        24 => 2,
        45 => 3,
        _ => 0,
    };
    let coefficient_count = (degree as usize + 1).pow(2);
    let rest_indices: Vec<[usize; 3]> = (0..coefficient_count - 1)
        .map(|i| {
            std::array::from_fn(|channel| {
                names[format!("f_rest_{}", i + channel * (coefficient_count - 1)).as_str()]
            })
        })
        .collect();
    let body = &bytes[offset..];
    let ascii = if matches!(format, Format::Ascii) {
        Some(
            std::str::from_utf8(body)
                .map_err(|_| error("ASCII PLY body is not UTF-8"))?
                .split_whitespace(),
        )
    } else {
        None
    };
    let mut reader = Reader {
        bytes: body,
        offset: 0,
        ascii,
        format,
    };
    let mut splats = Vec::new();
    splats
        .try_reserve(vertex.count)
        .map_err(|_| error("cannot allocate PLY splats"))?;
    let mut harmonics = Vec::new();
    if has_dc {
        harmonics
            .try_reserve(
                vertex
                    .count
                    .checked_mul(coefficient_count)
                    .ok_or_else(|| error("PLY coefficient count overflow"))?,
            )
            .map_err(|_| error("cannot allocate PLY harmonics"))?;
    }
    for element in &elements {
        if element.count > options.max_splats.saturating_mul(4).max(1_000_000) {
            return Err(error("excessive PLY element count"));
        }
        let mut values = Vec::with_capacity(element.properties.len());
        for row in 0..element.count {
            values.clear();
            for p in &element.properties {
                values.push(reader.property(p)?.unwrap_or(0.0) as f32);
            }
            if element.name != "vertex" {
                continue;
            }
            let get =
                |name: &str, default: f32| names.get(name).map(|i| values[*i]).unwrap_or(default);
            let position = Vec3::new(get("x", 0.0), get("y", 0.0), get("z", 0.0));
            let sigma = if has_scale {
                Vec3::new(
                    get("scale_0", 0.0).exp(),
                    get("scale_1", 0.0).exp(),
                    get("scale_2", 0.0).exp(),
                )
            } else {
                Vec3::splat(options.point_radius)
            };
            let rotation = if has_rotation {
                Quat::from_xyzw(
                    get("rot_1", 0.0),
                    get("rot_2", 0.0),
                    get("rot_3", 0.0),
                    get("rot_0", 1.0),
                )
            } else {
                Quat::IDENTITY
            };
            let component = |long: &str, short: &str, default: f32| {
                let name = if names.contains_key(long) {
                    long
                } else {
                    short
                };
                let v = get(name, default);
                if names
                    .get(name)
                    .is_some_and(|i| matches!(vertex.properties[*i].value, Scalar::U8))
                {
                    v / 255.0
                } else {
                    v
                }
            };
            let alpha = if names.contains_key("opacity") {
                let logit = get("opacity", 0.0);
                if !logit.is_finite() {
                    return Err(error(format!("nonfinite opacity at PLY vertex {row}")));
                }
                if logit >= 0.0 {
                    1.0 / (1.0 + (-logit).exp())
                } else {
                    let e = logit.exp();
                    e / (1.0 + e)
                }
            } else {
                component("alpha", "a", 1.0)
            };
            let color = if has_dc {
                Color::new(1.0, 1.0, 1.0, alpha)
            } else {
                Color::new(
                    component("red", "r", 1.0),
                    component("green", "g", 1.0),
                    component("blue", "b", 1.0),
                    alpha,
                )
            };
            splats.push(
                GaussianSplat::from_scale_rotation(position, sigma, rotation, color)
                    .map_err(|e| error(format!("PLY vertex {row}: {e}")))?,
            );
            if has_dc {
                harmonics.push(Vec3::new(
                    get("f_dc_0", 0.0),
                    get("f_dc_1", 0.0),
                    get("f_dc_2", 0.0),
                ));
                for indices in &rest_indices {
                    harmonics.push(Vec3::new(
                        values[indices[0]],
                        values[indices[1]],
                        values[indices[2]],
                    ));
                }
            }
        }
        if element.name == "vertex" {
            break;
        }
    }
    let mut cloud = GaussianSplatCloud::new(splats);
    cloud.set_color_space(options.color_space);
    if has_dc {
        cloud.set_spherical_harmonics(degree, harmonics)?;
    }
    Ok(cloud)
}

/// Convenience file loader. Browser callers should use [`load_gaussian_splats`].
#[cfg(not(target_arch = "wasm32"))]
pub fn load_gaussian_splats_file(
    path: impl AsRef<std::path::Path>,
    options: PlySplatOptions,
) -> Result<GaussianSplatCloud, GaussianSplatError> {
    let bytes = std::fs::read(path).map_err(|e| error(e.to_string()))?;
    load_gaussian_splats(&bytes, options)
}

#[cfg(test)]
mod covariance_rounding_tests {
    use super::*;
    use glamx::{DMat3, DQuat, DVec3};

    // Binary properties preserve the exact source f32 values instead of
    // depending on a text fixture's decimal precision or property order.
    fn binary_splat(log_scales: [f32; 3], wxyz: [f32; 4]) -> Vec<u8> {
        let names = [
            "x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
            "opacity",
        ];
        let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n".to_vec();
        for name in names {
            bytes.extend_from_slice(format!("property float {name}\n").as_bytes());
        }
        bytes.extend_from_slice(b"end_header\n");
        for value in [0.29496056_f32, -0.2577085, -0.21048428]
            .iter()
            .copied()
            .chain(log_scales)
            .chain(wxyz)
            .chain([-1.8112779])
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn assert_covariance_error(log_scales: [f32; 3], wxyz: [f32; 4]) {
        let cloud =
            load_gaussian_splats(&binary_splat(log_scales, wxyz), PlySplatOptions::default())
                .unwrap();
        assert_eq!(cloud.len(), 1, "a valid thin Gaussian must not be dropped");
        let splat = &cloud.splats()[0];
        // Revalidate the actual stored f32 covariance through the strict API.
        GaussianSplat::new(splat.mean(), splat.covariance(), splat.color()).unwrap();
        let sigma = DVec3::from_array(log_scales.map(|v| v.exp() as f64));
        let r = DMat3::from_quat(
            DQuat::from_xyzw(
                wxyz[1] as f64,
                wxyz[2] as f64,
                wxyz[3] as f64,
                wxyz[0] as f64,
            )
            .normalize(),
        );
        let exact = (r * DMat3::from_diagonal(sigma * sigma) * r.transpose()).to_cols_array();
        let stored = splat.covariance().to_cols_array();
        let maximum_variance = sigma.max_element().powi(2);
        for (actual, reference) in stored.iter().zip(exact.iter()) {
            assert!(
                (*actual as f64 - reference).abs() <= 20.0 * f32::EPSILON as f64 * maximum_variance,
                "covariance error {} exceeds bounded f32 rounding budget {}",
                (*actual as f64 - reference).abs(),
                20.0 * f32::EPSILON as f64 * maximum_variance,
            );
        }
    }

    #[test]
    fn exact_flower_vertex_25_keeps_its_rotated_thin_gaussian() {
        // NVIDIA flowers_1.zip vertex 25, original PLY SHA-256:
        // 3641192d70d598894f4d6ad92e0890b4a7336b43aa6af47bd35842c3e2ee8765
        // Its principal variance ratio is ~1.46e8; direct f32 construction
        // loses positive definiteness despite valid, strictly positive scales.
        assert_covariance_error(
            [-14.303202, -4.902827, -6.2075505],
            [0.5627046, 0.16902149, -0.59743565, 0.5457709],
        );
    }

    #[test]
    fn covariance_rounding_budget_scales_with_world_units() {
        for offset in [-10.0, 0.0, 10.0] {
            assert_covariance_error(
                [-14.303202 + offset, -4.902827 + offset, -6.2075505 + offset],
                [0.5627046, 0.16902149, -0.59743565, 0.5457709],
            );
        }
        assert_covariance_error(
            [1e-12_f32.ln(), 1e-3_f32.ln(), 2e-4_f32.ln()],
            [0.5627046, 0.16902149, -0.59743565, 0.5457709],
        );
        assert_covariance_error([1e-12_f32.ln(); 3], [0.5, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn unrepresentable_ply_covariances_still_report_the_vertex() {
        for scales in [[100.0; 3], [-100.0; 3], [f32::NAN, 0.0, 0.0]] {
            let error = load_gaussian_splats(
                &binary_splat(scales, [1.0, 0.0, 0.0, 0.0]),
                PlySplatOptions::default(),
            )
            .unwrap_err();
            assert!(error.to_string().contains("PLY vertex 0"));
        }
    }

    /// Opt-in full-asset acceptance check. Place the attributed reference PLYs
    /// at `$KISS3D_SPLAT_SCENE_DIR/{flowers,fountain}/scene.ply` before running.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires the separately downloaded, attributed Gaussian scenes"]
    fn downloaded_reference_scenes_import_without_dropping_splats() {
        let root = std::env::var_os("KISS3D_SPLAT_SCENE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/splat-scenes")
            });
        for (name, expected) in [("flowers", 562_974), ("fountain", 3_000_000)] {
            let cloud = load_gaussian_splats_file(
                root.join(name).join("scene.ply"),
                PlySplatOptions::default(),
            )
            .unwrap();
            assert_eq!(cloud.len(), expected);
            assert_eq!(cloud.spherical_harmonics_degree(), Some(3));
            println!(
                "{name}: imported all {} degree-three Gaussians",
                cloud.len()
            );
        }
    }
}
