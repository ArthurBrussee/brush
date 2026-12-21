//! Smoke + invariant tests for the loss kernels.
//!
//! GT lives as `[H, W]` u32 packing `[r g b a]` u8. We feed deterministic u8
//! data through `image_loss` and check structural properties (`SSIM(x, x) ≈ 1`,
//! output range, backward produces finite gradients). Bit-exact reference
//! matching is covered by the integration training tests in `brush-bench-test`.

use brush_loss::{
    ImageLossConfig, TILE_SIZE, image_loss, image_loss_eval, image_loss_partials, psnr,
    psnr_from_mse,
};
use burn::tensor::{Device, Int, Tensor, TensorData};
use wasm_bindgen_test::wasm_bindgen_test;

#[cfg(target_family = "wasm")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

fn pack_rgba(bytes: &[u8]) -> Vec<u32> {
    let (pixels, _) = bytes.as_chunks::<4>();
    pixels.iter().map(|&p| u32::from_le_bytes(p)).collect()
}

/// Deterministic u8 pattern (avoids RNG so the test is reproducible across
/// machines). Returns `H*W*4` RGBA bytes.
fn make_pattern(h: usize, w: usize, scale: u32, offset: u32) -> Vec<u8> {
    (0..h * w * 4)
        .map(|i| ((i as u32 * scale + offset) % 251) as u8)
        .collect()
}

fn pred_from_bytes(bytes: &[u8], h: usize, w: usize, device: &Device) -> Tensor<3> {
    let (pixels, _) = bytes.as_chunks::<4>();
    let rgb: Vec<f32> = pixels
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]].map(|b| b as f32 / 255.0))
        .collect();
    Tensor::<1>::from_floats(rgb.as_slice(), device).reshape([h, w, 3])
}

fn gt_packed_from_bytes(bytes: &[u8], h: usize, w: usize, device: &Device) -> Tensor<2, Int> {
    // Bit-reinterpret the u32 packing as i32 so the dispatch int_from_data
    // path doesn't reject magnitudes > i32::MAX.
    let packed: Vec<i32> = pack_rgba(bytes).into_iter().map(|x| x as i32).collect();
    Tensor::from_data(TensorData::new(packed, [h, w]), device)
}

/// Read a tensor back as a flat `f32` vec.
async fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data_async()
        .await
        .expect("readback")
        .try_to_vec()
        .expect("vec")
}

fn ssim_only_cfg() -> ImageLossConfig {
    ImageLossConfig {
        l1_weight: 0.0,
        ssim_weight: 1.0,
        composite_bg: None,
        mask: false,
        mask_weight_sum: None,
        alpha_weight: 0.0,
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn ssim_identical_inputs_is_one() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (40, 56);
    let bytes = make_pattern(h, w, 11, 13);
    let pred = pred_from_bytes(&bytes, h, w, &device);
    let gt = gt_packed_from_bytes(&bytes, h, w, &device);

    let map = to_vec(image_loss_eval(pred, gt, ssim_only_cfg())).await;
    let mean: f32 = map.iter().sum::<f32>() / (h * w * 3) as f32;
    // Identical inputs SSIM saturates at 1; allow a sub-ULP roundoff.
    assert!(
        (mean - 1.0).abs() < 1e-4,
        "SSIM(x, x) should be 1, got {mean}"
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn ssim_in_clamp_range() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (40, 56);
    let bytes_a = make_pattern(h, w, 7, 19);
    let bytes_b = make_pattern(h, w, 13, 7);
    let pred = pred_from_bytes(&bytes_a, h, w, &device);
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);

    let data = to_vec(image_loss_eval(pred, gt, ssim_only_cfg())).await;
    let min = data.iter().copied().fold(f32::INFINITY, f32::min);
    let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (-1.0..=1.0).contains(&min) && (-1.0..=1.0).contains(&max),
        "SSIM out of [-1, 1]: min={min} max={max}"
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn image_loss_backward_runs() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (32, 48);
    let bytes_a = make_pattern(h, w, 5, 1);
    let bytes_b = make_pattern(h, w, 7, 11);
    let pred = pred_from_bytes(&bytes_a, h, w, &device).require_grad();
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);

    let loss = image_loss(
        pred.clone(),
        gt,
        ImageLossConfig {
            l1_weight: 0.8,
            ssim_weight: -0.2,
            composite_bg: None,
            mask: false,
            mask_weight_sum: None,
            alpha_weight: 0.0,
        },
    );
    let grads = loss.backward();
    let data = to_vec(pred.grad(&grads).expect("pred should have a gradient")).await;
    let max_abs = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        max_abs > 0.0,
        "backward should produce non-zero gradients, got all zeros"
    );
    assert!(
        data.iter().all(|v| v.is_finite()),
        "gradients should be finite"
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn alpha_match_via_4ch_pred() {
    // Feeding 4-channel `pred` makes the kernel emit `|pred.a - gt.a|`
    // into the alpha channel of the loss map.
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (16, 24);
    let bytes = make_pattern(h, w, 17, 5);
    let rgba: Vec<f32> = bytes.iter().map(|b| *b as f32 / 255.0).collect();
    let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device)
        .reshape([h, w, 4])
        .require_grad();
    let gt = gt_packed_from_bytes(&bytes, h, w, &device);

    let cfg = ImageLossConfig {
        l1_weight: 1.0,
        ssim_weight: 0.0,
        composite_bg: None,
        mask: false,
        mask_weight_sum: None,
        alpha_weight: 1.0,
    };
    let map = image_loss_eval(pred.clone(), gt.clone(), cfg);
    assert_eq!(map.dims(), [h, w, 4]);
    let partials = image_loss_partials(pred, gt, cfg);
    assert_eq!(partials.dims()[0], 4);
    let _grads = partials.sum().backward();
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn psnr_matches_known_values() {
    let device = Device::from(brush_cube::test_helpers::test_device().await);
    let scalar = async |t: Tensor<1>| t.into_scalar_async::<f32>().await.expect("readback");

    // Plain formula: MSE 0.01 -> 20 dB, MSE 1 -> 0 dB.
    let db = scalar(psnr_from_mse(Tensor::from_floats([0.01], &device))).await;
    assert!((db - 20.0).abs() < 1e-3, "got {db}");
    let db = scalar(psnr_from_mse(Tensor::from_floats([1.0], &device))).await;
    assert!(db.abs() < 1e-3, "got {db}");

    // Identical images floor at 100 dB instead of going infinite.
    let db = scalar(psnr_from_mse(Tensor::from_floats([0.0], &device))).await;
    assert!((db - 100.0).abs() < 1e-3, "got {db}");

    // Image wrapper: a constant 0.1 offset on every channel is MSE 0.01.
    let a = Tensor::<3>::zeros([4, 6, 3], &device);
    let b = Tensor::<3>::full([4, 6, 3], 0.1, &device);
    let db = scalar(psnr(a.clone(), b)).await;
    assert!((db - 20.0).abs() < 1e-3, "got {db}");
    let db = scalar(psnr(a.clone(), a)).await;
    assert!((db - 100.0).abs() < 1e-3, "got {db}");
}

/// The weighted per-tile partial sums must agree with the per-pixel map's
/// channel means.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn partials_match_map_sums() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (37, 53); // not a multiple of the 16x16 tile
    let bytes = make_pattern(h, w, 17, 5);
    let bytes_b = make_pattern(h, w, 3, 9);
    let rgba: Vec<f32> = bytes.iter().map(|b| *b as f32 / 255.0).collect();
    let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device).reshape([h, w, 4]);
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);
    let cfg = ImageLossConfig {
        l1_weight: 0.7,
        ssim_weight: 0.3,
        composite_bg: None,
        mask: false,
        mask_weight_sum: None,
        alpha_weight: 1.0,
    };
    let map = image_loss_eval(pred.clone(), gt.clone(), cfg);
    let map_sums = to_vec(map.sum_dims(&[0, 1]).reshape([4])).await;
    let partial_sums = to_vec(image_loss_partials(pred, gt, cfg).sum_dim(1).reshape([4])).await;
    let pixels = (h * w) as f32;
    for c in 0..4 {
        let weight = if c < 3 {
            1.0 / (3.0 * pixels)
        } else {
            cfg.alpha_weight / pixels
        };
        let (a, b) = (map_sums[c] * weight, partial_sums[c]);
        assert!(
            (a - b).abs() <= 1e-3 * a.abs().max(1e-3),
            "channel {c}: weighted map sum {a} vs partial sum {b}"
        );
    }
}

/// Finite-difference check of the loss gradient through the tile partials.
/// Each probe weights only its own channel, and gives every tile a slightly
/// different weight so the backward's per-tile upstream gradient path has
/// something non-uniform to pick up. Keeping it to one channel also keeps the
/// summed loss small enough for f32 finite differences to resolve (weighting
/// all four quantises them to ~0.03).
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn partials_gradient_matches_finite_difference() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (24, 40);
    let bytes = make_pattern(h, w, 5, 1);
    let bytes_b = make_pattern(h, w, 7, 11);
    let mut rgba: Vec<f32> = bytes.iter().map(|b| *b as f32 / 255.0).collect();
    // Keep pred away from exact equality with gt so the L1 sign is defined.
    for (i, v) in rgba.iter_mut().enumerate() {
        *v = (*v + 0.013 * ((i % 7) as f32 + 1.0)).min(0.97);
    }
    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);
    let cfg = ImageLossConfig {
        l1_weight: 0.6,
        ssim_weight: 0.4,
        composite_bg: None,
        mask: false,
        mask_weight_sum: None,
        alpha_weight: 1.0,
    };
    let tiles = w.div_ceil(TILE_SIZE) * h.div_ceil(TILE_SIZE);

    // A few pixels: interior, tile edges, and the alpha channel.
    let probes = [(5, 7, 0), (15, 16, 1), (16, 33, 2), (23, 39, 0), (9, 20, 3)];
    let eps = 2e-3_f32;
    let mut failed = Vec::new();
    for (y, x, c) in probes {
        let mut wts = vec![0.0f32; 4 * tiles];
        for (tile, wt) in wts[c * tiles..(c + 1) * tiles].iter_mut().enumerate() {
            *wt = 1.0 + tile as f32 / tiles as f32;
        }
        let weights = Tensor::<1>::from_floats(wts.as_slice(), &device).reshape([4, tiles]);
        let loss_of = |data: &[f32]| {
            let pred = Tensor::<1>::from_floats(data, &device).reshape([h, w, 4]);
            (image_loss_partials(pred, gt.clone(), cfg) * weights.clone()).sum()
        };

        let pred = Tensor::<1>::from_floats(rgba.as_slice(), &device)
            .reshape([h, w, 4])
            .require_grad();
        let loss = (image_loss_partials(pred.clone(), gt.clone(), cfg) * weights.clone()).sum();
        let grads = loss.backward();
        let grad = to_vec(pred.grad(&grads).expect("grad")).await;

        let i = (y * w + x) * 4 + c;
        let mut plus = rgba.clone();
        plus[i] += eps;
        let mut minus = rgba.clone();
        minus[i] -= eps;
        let lp = loss_of(&plus).into_scalar_async::<f32>().await.expect("rb");
        let lm = loss_of(&minus)
            .into_scalar_async::<f32>()
            .await
            .expect("rb");
        let numerical = (lp - lm) / (2.0 * eps);
        let analytical = grad[i];
        let tol = 5e-3 + 0.02 * numerical.abs().max(analytical.abs());
        if (numerical - analytical).abs() > tol {
            failed.push(format!(
                "pixel ({y},{x}) channel {c}: numerical {numerical:.4} vs analytical {analytical:.4}"
            ));
        }
    }
    assert!(
        failed.is_empty(),
        "loss gradient mismatches:\n  {}",
        failed.join("\n  ")
    );
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn masked_loss_normalizes_by_valid_weight_and_isolates_ssim_boundary() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (32, 48);
    let mut gt_bytes_a = make_pattern(h, w, 9, 13);
    let mut gt_bytes_b = gt_bytes_a.clone();

    // Left half valid (a = 255); right half ignored (a = 0) with completely different RGB!
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            if x < w / 2 {
                gt_bytes_a[idx + 3] = 255;
                gt_bytes_b[idx + 3] = 255;
            } else {
                gt_bytes_a[idx] = 0;
                gt_bytes_a[idx + 1] = 0;
                gt_bytes_a[idx + 2] = 0;
                gt_bytes_a[idx + 3] = 0;

                gt_bytes_b[idx] = 250;
                gt_bytes_b[idx + 1] = 10;
                gt_bytes_b[idx + 2] = 200;
                gt_bytes_b[idx + 3] = 0;
            }
        }
    }

    let mut pred_bytes = gt_bytes_a.clone();
    // Perturb prediction uniformly on valid left half, and differently on ignored right half.
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            if x < w / 2 {
                pred_bytes[idx] = pred_bytes[idx].saturating_add(25);
            } else {
                pred_bytes[idx] = 123;
            }
        }
    }
    let mut pred_bytes_b = pred_bytes.clone();
    for y in 0..h {
        for x in (w / 2)..w {
            let idx = (y * w + x) * 4;
            pred_bytes_b[idx + 1] = 222;
        }
    }

    let valid_sum = (h * (w / 2)) as f32;
    let cfg = ImageLossConfig {
        l1_weight: 0.8,
        ssim_weight: -0.2,
        composite_bg: None,
        mask: true,
        mask_weight_sum: Some(valid_sum),
        alpha_weight: 0.0,
    };

    let pred_a = pred_from_bytes(&pred_bytes, h, w, &device).require_grad();
    let gt_a = gt_packed_from_bytes(&gt_bytes_a, h, w, &device);
    let loss_a_t = image_loss(pred_a.clone(), gt_a, cfg);
    let grads_a = loss_a_t.clone().backward();
    let loss_a = loss_a_t.into_scalar_async::<f32>().await.expect("loss_a");
    let grad_a = to_vec(pred_a.grad(&grads_a).expect("grad_a")).await;

    let pred_b = pred_from_bytes(&pred_bytes_b, h, w, &device).require_grad();
    let gt_b = gt_packed_from_bytes(&gt_bytes_b, h, w, &device);
    let loss_b_t = image_loss(pred_b.clone(), gt_b, cfg);
    let grads_b = loss_b_t.clone().backward();
    let loss_b = loss_b_t.into_scalar_async::<f32>().await.expect("loss_b");
    let grad_b = to_vec(pred_b.grad(&grads_b).expect("grad_b")).await;

    // Ignored right half (both GT and pred) must have zero effect on forward loss or valid gradients.
    assert!(
        (loss_a - loss_b).abs() < 1e-6,
        "masked loss leaked ignored pixels: {loss_a} vs {loss_b}"
    );
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let i = (y * w + x) * 3 + c;
                if x < w / 2 {
                    assert!(
                        (grad_a[i] - grad_b[i]).abs() < 1e-6,
                        "valid pixel ({y},{x}) ch {c} grad leaked: {} vs {}",
                        grad_a[i],
                        grad_b[i]
                    );
                } else {
                    assert_eq!(
                        grad_a[i], 0.0,
                        "ignored pixel ({y},{x}) ch {c} must have zero gradient, got {}",
                        grad_a[i]
                    );
                }
            }
        }
    }

    // All-black mask (valid_sum == 0) must yield zero loss and zero gradients without NaN.
    let zero_gt: Vec<u8> = vec![0; h * w * 4];
    let pred_z = pred_from_bytes(&pred_bytes, h, w, &device).require_grad();
    let gt_z = gt_packed_from_bytes(&zero_gt, h, w, &device);
    let cfg_zero = ImageLossConfig {
        mask_weight_sum: Some(0.0),
        ..cfg
    };
    let loss_z_t = image_loss(pred_z.clone(), gt_z, cfg_zero);
    let grads_z = loss_z_t.clone().backward();
    let loss_z = loss_z_t.into_scalar_async::<f32>().await.expect("loss_z");
    let grad_z = to_vec(pred_z.grad(&grads_z).expect("grad_z")).await;
    assert_eq!(loss_z, 0.0);
    assert!(grad_z.iter().all(|&g| g == 0.0));
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn masked_loss_gradient_matches_finite_difference_near_boundary() {
    let device =
        burn::tensor::Device::from(brush_cube::test_helpers::test_device().await).autodiff();
    let (h, w) = (24, 40);
    let bytes = make_pattern(h, w, 5, 1);
    let mut bytes_b = make_pattern(h, w, 7, 11);
    for y in 0..h {
        for x in 0..w {
            bytes_b[(y * w + x) * 4 + 3] = if x < w / 2 { 255 } else { 0 };
        }
    }

    let mut rgb: Vec<f32> = bytes
        .chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]].map(|b| b as f32 / 255.0))
        .collect();
    for (i, v) in rgb.iter_mut().enumerate() {
        *v = (*v + 0.017 * ((i % 7) as f32 + 1.0)).min(0.95);
    }

    let gt = gt_packed_from_bytes(&bytes_b, h, w, &device);
    let cfg = ImageLossConfig {
        l1_weight: 0.6,
        ssim_weight: -0.4,
        composite_bg: None,
        mask: true,
        mask_weight_sum: Some((h * (w / 2)) as f32),
        alpha_weight: 0.0,
    };

    // Probe interior valid pixel, boundary-margin valid pixel (within 2px of mask edge), and masked-out pixel.
    let probes = [(12, 8, 0), (12, 18, 1), (12, 22, 2)];
    let eps = 2e-3_f32;
    for (y, x, c) in probes {
        let loss_of = |data: &[f32]| {
            let pred = Tensor::<1>::from_floats(data, &device).reshape([h, w, 3]);
            image_loss(pred, gt.clone(), cfg)
        };
        let pred = Tensor::<1>::from_floats(rgb.as_slice(), &device)
            .reshape([h, w, 3])
            .require_grad();
        let grads = image_loss(pred.clone(), gt.clone(), cfg).backward();
        let grad = to_vec(pred.grad(&grads).expect("grad")).await;

        let i = (y * w + x) * 3 + c;
        let mut plus = rgb.clone();
        plus[i] += eps;
        let mut minus = rgb.clone();
        minus[i] -= eps;
        let lp = loss_of(&plus).into_scalar_async::<f32>().await.expect("rb");
        let lm = loss_of(&minus).into_scalar_async::<f32>().await.expect("rb");
        let numerical = (lp - lm) / (2.0 * eps);
        let analytical = grad[i];
        let tol = 5e-3 + 0.02 * numerical.abs().max(analytical.abs());
        assert!(
            (numerical - analytical).abs() <= tol,
            "masked pixel ({y},{x}) ch {c}: numerical {numerical:.4} vs analytical {analytical:.4}"
        );
    }
}
