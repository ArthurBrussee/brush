//! Image-space forward and vector-Jacobian products. Only the active view's
//! parameters are bound. Color and opacity use the rasterizer's HWC stride.
//!
//! The bilateral slicing follows `BilaRF` (Yuehao Wang) and gsplat's
//! `lib_bilagrid.py`. The PPISP stages and their adjoints are adapted from
//! nv-tlabs/ppisp (`ppisp_math.cuh`, `ppisp_math_bwd.cuh`), Copyright (c)
//! 2025-2026 NVIDIA CORPORATION & AFFILIATES. Both are Apache-2.0; the full
//! credits are in the module documentation of `appearance`.
use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::frontend::{CompilationArg, IndexMutExpand};
use burn::cubecl::prelude::*;

use super::parameters::{
    CRF, CRF_GAMMA, GAIN, GRID_DEPTH, GRID_SIDE, HOMOGRAPHY, ISP_LEN, VIGNETTING,
};

const SIDE: u32 = GRID_SIDE as u32;
const LEVELS: u32 = GRID_DEPTH as u32;

pub(super) const BLOCK: u32 = 32;

/// The color the rasterizer composited behind a view with real transparency.
/// Kernels launched with one correct the foreground and keep the background
/// and the coverage; launched without, they correct the image as rendered.
#[derive(CubeLaunch, CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct Background {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

#[cube]
impl Background {
    fn channel(&self, #[comptime] c: usize) -> f32 {
        let mut value = self.r;
        if comptime![c == 1] {
            value = self.g;
        }
        if comptime![c == 2] {
            value = self.b;
        }
        value
    }
}

/// Coverage below which compositing divides by this instead.
const MIN_COVERAGE: f32 = 1e-6;

/// The straight foreground color under `color`, channel `c` of the RGBA
/// pixel at `base`, or `color` itself without a background.
// `#[comptime]` applies to statements, hence the binding.
#[allow(clippy::let_and_return)]
#[cube]
fn foreground(
    color: f32,
    image: &Tensor<f32>,
    base: usize,
    #[comptime] c: usize,
    background: ComptimeOption<Background>,
) -> f32 {
    #[comptime]
    let value = match background {
        ComptimeOption::Some(bg) => {
            let alpha = image[base + 3];
            (color - (1.0 - alpha) * bg.channel(c)) / f32::max(alpha, MIN_COVERAGE)
        }
        ComptimeOption::None => color,
    };
    value
}

/// A cotangent of the corrected foreground: weighted by coverage with a
/// background, since only that fraction of the pixel is foreground.
#[allow(clippy::let_and_return)]
#[cube]
fn covered(
    value: f32,
    image: &Tensor<f32>,
    base: usize,
    background: ComptimeOption<Background>,
) -> f32 {
    #[comptime]
    let value = match background {
        ComptimeOption::Some(_) => value * image[base + 3],
        ComptimeOption::None => value,
    };
    value
}

/// With a background, replace the corrected foreground color `y`, which the
/// kernel has written to `output`, by the render plus the coverage-weighted
/// change `y - fg`.
#[cube]
fn composite(
    image: &Tensor<f32>,
    output: &mut Tensor<f32>,
    base: usize,
    background: ComptimeOption<Background>,
) {
    #[comptime]
    if let ComptimeOption::Some(_) = background {
        let alpha = image[base + 3];
        #[unroll]
        for c in 0..3usize {
            let fg = foreground(image[base + c], image, base, c, background);
            output[base + c] = image[base + c] + alpha * (output[base + c] - fg);
        }
    }
}

/// The VJP of [`composite()`] for one color channel. `back` is the foreground's
/// cotangent minus the output's, already divided by the coverage clamp, and
/// `fitted` is `y - fg`. Returns the channel's share of the alpha gradient.
#[cube]
fn composite_backward(
    image: &Tensor<f32>,
    upstream: &Tensor<f32>,
    output: &mut Tensor<f32>,
    base: usize,
    back: f32,
    fitted: f32,
    bg: Background,
    #[comptime] c: usize,
) -> f32 {
    let alpha = image[base + 3];
    let g = upstream[base + c];
    let fg = foreground(
        image[base + c],
        image,
        base,
        c,
        ComptimeOption::new_Some(bg),
    );
    output[base + c] = g + back;
    // Below the clamp the coverage divides the foreground by a constant.
    g * fitted + back * (bg.channel(c) - select(alpha >= MIN_COVERAGE, fg, 0.0))
}

#[cube]
fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

#[cube]
fn coordinate(pixel: u32, size: u32) -> f32 {
    f32::cast_from(pixel) * f32::cast_from(SIDE - 1) / f32::cast_from(max(size - 1, 1u32))
}

/// Trilinear border sampling. Brush places the first and last image pixels
/// on the outer grid nodes. Coefficients store the residual from identity.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn grid_image(
    image: &Tensor<f32>,
    grid: &Tensor<f32>,
    upstream: &Tensor<f32>,
    output: &mut Tensor<f32>,
    h: u32,
    w: u32,
    channels: u32,
    background: ComptimeOption<Background>,
    #[comptime] backward: bool,
) {
    let pixel = ABSOLUTE_POS as u32;
    if pixel >= h * w {
        terminate!();
    }
    let base = (pixel * channels) as usize;
    let mut input = Array::<f32>::new(3usize);
    let mut result = Array::<f32>::new(3usize);
    #[unroll]
    for c in 0..3usize {
        input[c] = foreground(image[base + c], image, base, c, background);
        result[c] = if backward {
            upstream[base + c]
        } else {
            input[c]
        };
    }
    let lum = luma(input[0], input[1], input[2]);
    let x = coordinate(pixel % w, w);
    let y = coordinate(pixel / w, h);
    let z = clamp(lum, 0.0, 1.0) * f32::cast_from(LEVELS - 1);
    let x0 = min(u32::cast_from(x), SIDE - 2);
    let y0 = min(u32::cast_from(y), SIDE - 2);
    let z0 = min(u32::cast_from(z), LEVELS - 2);
    let fx = x - f32::cast_from(x0);
    let fy = y - f32::cast_from(y0);
    let fz = z - f32::cast_from(z0);
    let mut dz = 0.0f32;
    // With a background, the backward pass also needs the corrected color.
    let mut fitted: ComptimeOption<Array<f32>> = background.map(|_| zeros());
    #[unroll]
    for corner in 0..8u32 {
        let dx = corner & 1;
        let dy = (corner >> 1) & 1;
        let depth = corner >> 2;
        let xy = select(dx == 1, fx, 1.0 - fx) * select(dy == 1, fy, 1.0 - fy);
        let weight = xy * select(depth == 1, fz, 1.0 - fz);
        let node = ((((z0 + depth) * SIDE + y0 + dy) * SIDE + x0 + dx) * 12) as usize;
        #[unroll]
        for row in 0..3usize {
            let offset = node + 4 * row;
            let mut value = grid[offset + 3];
            #[unroll]
            for col in 0..3usize {
                let a = grid[offset + col];
                value += a * input[col];
                if backward {
                    result[col] += upstream[base + row] * weight * a;
                }
            }
            if backward {
                dz += upstream[base + row] * value * select(depth == 1, xy, -xy);
                #[comptime]
                if let ComptimeOption::Some(fitted) = fitted.as_mut() {
                    fitted[row] += weight * value;
                }
            } else {
                result[row] += weight * value;
            }
        }
    }
    if backward && lum > 0.0 && lum < 1.0 {
        dz *= f32::cast_from(LEVELS - 1);
        result[0] += 0.299 * dz;
        result[1] += 0.587 * dz;
        result[2] += 0.114 * dz;
    }
    #[unroll]
    for c in 0..3usize {
        output[base + c] = result[c];
    }
    if channels == 4 {
        output[base + 3] = if backward {
            upstream[base + 3]
        } else {
            image[base + 3]
        };
    }
    #[comptime]
    if let ComptimeOption::Some(bg) = background {
        if backward {
            let fitted = fitted.unwrap();
            let alpha = image[base + 3];
            let share = alpha / f32::max(alpha, MIN_COVERAGE);
            let mut d_alpha = upstream[base + 3];
            #[unroll]
            for c in 0..3usize {
                let back = share * (result[c] - upstream[base + c]);
                d_alpha +=
                    composite_backward(image, upstream, output, base, back, fitted[c], bg, c);
            }
            output[base + 3] = d_alpha;
        } else {
            composite(image, output, base, background);
        }
    }
}

#[cube]
fn zeros() -> Array<f32> {
    let mut values = Array::<f32>::new(3usize);
    #[unroll]
    for c in 0..3usize {
        values[c] = 0.0;
    }
    values
}

/// Transpose the thread-local sums through shared memory. One lane writes
/// each parameter, including on devices without float atomics or subgroups.
#[cube]
fn reduce_row(acc: &Array<f32>, out: &mut Tensor<f32>, row: u32, #[comptime] count: usize) {
    let mut shared = Shared::new_slice(BLOCK as usize * count);
    #[unroll]
    for p in 0..count {
        shared[p * BLOCK as usize + UNIT_POS_X as usize] = acc[p];
    }
    sync_cube();
    let mut p = UNIT_POS_X as usize;
    while p < count {
        let mut sum = 0.0f32;
        #[unroll]
        for lane in 0..BLOCK as usize {
            sum += shared[p * BLOCK as usize + lane];
        }
        out[row as usize * count + p] = sum;
        p += BLOCK as usize;
    }
}

/// Adjoint of the x and luma interpolation for one scanline. Gather within
/// the spatial hat's support, avoiding 96 contended atomic adds per pixel.
#[cube(launch)]
pub(super) fn grid_rows(
    image: &Tensor<f32>,
    upstream: &Tensor<f32>,
    rows: &mut Tensor<f32>,
    h: u32,
    w: u32,
    channels: u32,
    background: ComptimeOption<Background>,
) {
    let row = CUBE_POS as u32;
    let y = row / (SIDE * LEVELS);
    if y >= h {
        terminate!();
    }
    let gx = row % SIDE;
    let gz = row / SIDE % LEVELS;
    let mut acc = Array::<f32>::new(12usize);
    #[unroll]
    for i in 0..12usize {
        acc[i] = 0.0;
    }
    let first = (max(gx, 1u32) - 1) * (w - 1) / (SIDE - 1);
    let end = min(w, min(gx + 1, SIDE - 1) * (w - 1) / (SIDE - 1) + 2);
    let mut x = first + UNIT_POS_X;
    while x < end {
        let base = ((y * w + x) * channels) as usize;
        let (r, g, b) = (
            foreground(image[base], image, base, 0usize, background),
            foreground(image[base + 1], image, base, 1usize, background),
            foreground(image[base + 2], image, base, 2usize, background),
        );
        let z = clamp(luma(r, g, b), 0.0, 1.0) * f32::cast_from(LEVELS - 1);
        let weight = covered(
            f32::max(1.0 - f32::abs(z - f32::cast_from(gz)), 0.0)
                * f32::max(1.0 - f32::abs(coordinate(x, w) - f32::cast_from(gx)), 0.0),
            image,
            base,
            background,
        );
        #[unroll]
        for row in 0..3usize {
            let v = weight * upstream[base + row];
            acc[4 * row] += v * r;
            acc[4 * row + 1] += v * g;
            acc[4 * row + 2] += v * b;
            acc[4 * row + 3] += v;
        }
        x += BLOCK;
    }
    reduce_row(&acc, rows, row, 12usize);
}

#[cube(launch)]
pub(super) fn grid_columns(rows: &Tensor<f32>, grad: &mut Tensor<f32>, h: u32) {
    let p = CUBE_POS_X * BLOCK + UNIT_POS_X;
    let gx = p / 12 % SIDE;
    let gy = p / (12 * SIDE) % SIDE;
    let gz = p / (12 * SIDE * SIDE);
    let mut sum = 0.0f32;
    for y in 0..h {
        let wy = f32::max(1.0 - f32::abs(coordinate(y, h) - f32::cast_from(gy)), 0.0);
        sum += wy * rows[(((y * LEVELS + gz) * SIDE + gx) * 12 + p % 12) as usize];
    }
    grad[p as usize] = sum;
}

// PPISP toe/shoulder curve, endpoint dead zone and clamp conventions from
// nv-tlabs/ppisp's ppisp_math.cuh and ppisp_math_bwd.cuh.
#[cube]
#[allow(clippy::too_many_arguments)]
fn response(
    x_raw: f32,
    p: &Tensor<f32>,
    i: usize,
    upstream: f32,
    grad: &mut Array<f32>,
    #[comptime] backward: bool,
) -> f32 {
    let (toe, shoulder, gamma, center) = (p[i], p[i + 1], p[i + 2], p[i + 3]);
    let x = clamp(x_raw, 0.0, 1.0);
    let denom = toe + center * (shoulder - toe);
    let a = shoulder * center / denom;
    let low = x <= center;
    let extent = select(low, center, 1.0 - center);
    let base = select(low, x, 1.0 - x) / f32::max(extent, 1e-20);
    let exponent = select(low, toe, shoulder);
    let power = if base > 0.0 {
        f32::powf(base, exponent)
    } else {
        0.0f32
    };
    let amplitude = select(low, a, a - 1.0);
    let y = f32::max(select(low, 0.0f32, 1.0f32) + amplitude * power, 0.0);
    let out = if y > 0.0 { f32::powf(y, gamma) } else { 0.0f32 };
    // The reference clamps its input to [0, 1]. Here a value below zero passes
    // through unchanged, so the loss can still pull it back into range. This
    // is defensive: rendered colors are non-negative, so such a value comes
    // only from the chromaticity stage or from rounding when a transparent
    // render is un-premultiplied.
    let mut result = out + f32::min(x_raw, 0.0);
    if backward {
        let mut dy = 0.0f32;
        if y > 0.0 {
            dy = upstream * gamma * out / y;
            grad[i + 2] += upstream * out * f32::ln(y);
        }
        let da = dy * power;
        grad[i] -= da * a * (1.0 - center) / denom;
        grad[i + 1] += da * center * (1.0 - a) / denom;
        grad[i + 3] += da * toe * shoulder / (denom * denom);
        result = 0.0;
        if base > 1e-6 && extent > 0.0 {
            let de = dy * amplitude * power * f32::ln(base);
            grad[i] += select(low, de, 0.0);
            grad[i + 1] += select(low, 0.0, de);
            let dx =
                dy * amplitude * exponent * power / (base * extent) * select(low, 1.0f32, -1.0f32);
            result = dx;
            grad[i + 3] -= dx * base;
        }
        if x_raw <= 0.0 {
            result = upstream;
        }
    }
    result
}

/// Gain, radial falloff, chromaticity homography and tone curve, in the
/// parameter layout of `parameters.rs`. A channel whose gamma is zero has no
/// tone curve. The workgroup count is capped so partials have a fixed
/// maximum size even at 4K.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub(super) fn isp_image(
    image: &Tensor<f32>,
    p: &Tensor<f32>,
    upstream: &Tensor<f32>,
    output: &mut Tensor<f32>,
    partials: &mut Tensor<f32>,
    h: u32,
    w: u32,
    channels: u32,
    background: ComptimeOption<Background>,
    #[comptime] backward: bool,
) {
    let mut pg = Array::<f32>::new(ISP_LEN);
    if backward {
        #[unroll]
        for j in 0..ISP_LEN {
            pg[j] = 0.0;
        }
    }
    let mut pixel = CUBE_POS_X * BLOCK + UNIT_POS_X;
    while pixel < h * w {
        let idx = (pixel * channels) as usize;
        let scale = f32::cast_from(max(h, w));
        let u = (f32::cast_from(pixel % w) + 0.5 - 0.5 * f32::cast_from(w)) / scale;
        let v = (f32::cast_from(pixel / w) + 0.5 - 0.5 * f32::cast_from(h)) / scale;
        let mut radiance = Array::<f32>::new(3usize);
        let mut below = Array::<f32>::new(3usize);
        let mut falloff = Array::<f32>::new(3usize);
        #[unroll]
        for c in 0..3usize {
            let i = VIGNETTING + 5 * c;
            let (dx, dy) = (u - p[i], v - p[i + 1]);
            let r2 = dx * dx + dy * dy;
            falloff[c] = 1.0 + r2 * (p[i + 2] + r2 * (p[i + 3] + r2 * p[i + 4]));
            let light = foreground(image[idx + c], image, idx, c, background)
                * p[GAIN]
                * clamp(falloff[c], 0.0, 1.0);
            // The chromaticity stage divides by the channel sum, which is only
            // a brightness for non-negative colors. Brush's rasterizer keeps
            // colors non-negative; defensively, the negative part of a channel
            // (rounding can leave one when a transparent render is
            // un-premultiplied) contributes nothing to the stage and is added
            // back after it.
            radiance[c] = f32::max(light, 0.0);
            below[c] = f32::min(light, 0.0);
        }
        let intensity = radiance[0] + radiance[1] + radiance[2];
        let mut delta = Array::<f32>::new(3usize);
        #[unroll]
        for c in 0..3usize {
            let row = HOMOGRAPHY + 3 * c;
            delta[c] = p[row] * radiance[0] + p[row + 1] * radiance[1] + p[row + 2] * radiance[2];
        }
        let dz = delta[0] + delta[1] + delta[2];
        let denominator = intensity + dz + 1e-5;
        // Cancellation can leave a denominator with no useful f32 precision.
        let valid = f32::abs(denominator) > 1e-12 + 1e-6 * (f32::abs(intensity) + f32::abs(dz));
        let inv = select(valid, 1.0 / denominator, 0.0);
        let mut grad = Array::<f32>::new(3usize);
        let mut grad_norm = 0.0f32;
        let mut grad_intensity = 0.0f32;
        #[unroll]
        for c in 0..3usize {
            // Anchoring the epsilon term to the input gives exact identity
            // at neutral color and a finite derivative at black.
            let mapped = radiance[c] + (intensity * delta[c] - dz * radiance[c]) * inv;
            let mut g = 0.0f32;
            if backward {
                g = covered(upstream[idx + c], image, idx, background);
            }
            let mut value = mapped + below[c];
            if backward {
                value = g;
            }
            let crf = CRF + 4 * c;
            if p[crf + CRF_GAMMA] > 0.0 {
                value = response(mapped + below[c], p, crf, g, &mut pg, backward);
            }
            if backward {
                grad[c] = value;
                grad_norm += value * mapped * inv;
                grad_intensity += value * (radiance[c] + delta[c]) * inv;
            } else {
                output[idx + c] = value;
            }
        }
        if backward {
            let mut light_grad = Array::<f32>::new(3usize);
            #[unroll]
            for c in 0..3usize {
                let dm = intensity * inv * grad[c] - grad_norm;
                light_grad[c] = select(valid, dm + grad_intensity + 1e-5 * inv * grad[c], grad[c]);
            }
            #[unroll]
            for row in 0..3usize {
                let dm = intensity * inv * grad[row] - grad_norm;
                #[unroll]
                for col in 0..3usize {
                    pg[HOMOGRAPHY + 3 * row + col] += dm * radiance[col];
                    light_grad[col] += dm * p[HOMOGRAPHY + 3 * row + col];
                }
            }
            #[unroll]
            for c in 0..3usize {
                let i = VIGNETTING + 5 * c;
                let g = select(below[c] < 0.0, grad[c], light_grad[c]);
                let f = clamp(falloff[c], 0.0, 1.0);
                pg[GAIN] += g * foreground(image[idx + c], image, idx, c, background) * f;
                output[idx + c] = g * p[GAIN] * f;
                if falloff[c] >= 0.0 && falloff[c] <= 1.0 {
                    let (dx, dy) = (u - p[i], v - p[i + 1]);
                    let r2 = dx * dx + dy * dy;
                    let gf = g * p[GAIN] * foreground(image[idx + c], image, idx, c, background);
                    let dr2 = gf * (p[i + 2] + r2 * (2.0 * p[i + 3] + 3.0 * r2 * p[i + 4]));
                    pg[i] -= 2.0 * dx * dr2;
                    pg[i + 1] -= 2.0 * dy * dr2;
                    pg[i + 2] += gf * r2;
                    pg[i + 3] += gf * r2 * r2;
                    pg[i + 4] += gf * r2 * r2 * r2;
                }
            }
        }
        if channels == 4 {
            output[idx + 3] = if backward {
                upstream[idx + 3]
            } else {
                image[idx + 3]
            };
        }
        #[comptime]
        if let ComptimeOption::Some(bg) = background {
            if backward {
                // `output` holds the image gradient for the coverage-weighted
                // cotangent. Recompute the corrected color for the alpha term.
                let alpha = image[idx + 3];
                let mut d_alpha = upstream[idx + 3];
                #[unroll]
                for c in 0..3usize {
                    let mapped = radiance[c] + (intensity * delta[c] - dz * radiance[c]) * inv;
                    let mut value = mapped + below[c];
                    let crf = CRF + 4 * c;
                    if p[crf + CRF_GAMMA] > 0.0 {
                        value = response(mapped + below[c], p, crf, 0.0, &mut pg, false);
                    }
                    let fg = foreground(image[idx + c], image, idx, c, background);
                    let back = (output[idx + c] - alpha * upstream[idx + c])
                        / f32::max(alpha, MIN_COVERAGE);
                    d_alpha +=
                        composite_backward(image, upstream, output, idx, back, value - fg, bg, c);
                }
                output[idx + 3] = d_alpha;
            } else {
                composite(image, output, idx, background);
            }
        }
        pixel += CUBE_COUNT_X * BLOCK;
    }
    if backward {
        reduce_row(&pg, partials, CUBE_POS_X, ISP_LEN);
    }
}

#[cube(launch)]
pub(super) fn sum_partials(rows: &Tensor<f32>, out: &mut Tensor<f32>, count: u32) {
    let p = UNIT_POS_X as usize;
    let mut sum = 0.0f32;
    for row in 0..count {
        sum += rows[row as usize * ISP_LEN + p];
    }
    out[p] = sum;
}
