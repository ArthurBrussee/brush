#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use anyhow::Result;
use brush_dataset::scene::view_to_packed_data_with_weight_sum;
use brush_loss::{ImageLossConfig, image_loss_eval, psnr_from_mse};
use brush_render::camera::Camera;
use brush_render::gaussian_splats::Splats;
use brush_render::{AlphaMode, RenderAux, TextureMode, render_splats};
use burn::tensor::{Device, Int, Tensor, s};
use glam::Vec3;
use image::DynamicImage;

pub struct EvalSample {
    pub gt_img: DynamicImage,
    pub rendered: Tensor<3>,
    pub psnr: Tensor<1>,
    pub ssim: Tensor<1>,
    pub render_aux: RenderAux,
}

pub async fn eval_stats(
    splats: Splats,
    gt_cam: &Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    device: &Device,
) -> Result<EvalSample> {
    let res = glam::uvec2(gt_img.width(), gt_img.height());

    let (gt_packed_data, has_alpha, alpha_weight_sum) =
        view_to_packed_data_with_weight_sum(gt_img.clone(), alpha_mode);
    let gt_packed: Tensor<2, Int> = Tensor::from_data(gt_packed_data, device);

    // Render on reference black background.
    let (img, render_aux) =
        render_splats(splats, gt_cam, res, Vec3::ZERO, None, TextureMode::Float).await;
    let render_rgb = img.slice(s![.., .., 0..3]);

    // Simulate an 8-bit roundtrip for fair comparison.
    let render_rgb = (render_rgb * 255.0).round() / 255.0;

    let masked = alpha_mode == AlphaMode::Masked && has_alpha;
    let cfg = |l1, ssim| ImageLossConfig {
        l1_weight: l1,
        ssim_weight: ssim,
        composite_bg: None,
        mask: masked,
        mask_weight_sum: masked.then_some(alpha_weight_sum),
        alpha_weight: 0.0,
    };
    // MSE = mean(L1^2) over valid masked weights when masked.
    let l1_map = image_loss_eval(render_rgb.clone(), gt_packed.clone(), cfg(1.0, 0.0));
    let ssim_map = image_loss_eval(render_rgb.clone(), gt_packed, cfg(0.0, 1.0));
    let (mse, ssim) = if masked {
        let denom = (3.0 * alpha_weight_sum).max(1e-6);
        (
            l1_map.powi_scalar(2).sum().div_scalar(denom),
            ssim_map.sum().div_scalar(denom),
        )
    } else {
        (l1_map.powi_scalar(2).mean(), ssim_map.mean())
    };
    let psnr = psnr_from_mse(mse);

    Ok(EvalSample {
        gt_img,
        psnr,
        ssim,
        rendered: render_rgb,
        render_aux,
    })
}

impl EvalSample {
    #[cfg(not(target_family = "wasm"))]
    pub async fn save_to_disk(&self, path: &Path) -> anyhow::Result<()> {
        use image::Rgb32FImage;
        log::info!("Saving eval image to disk.");
        let img = self.rendered.clone();
        let [h, w, _] = [img.dims()[0], img.dims()[1], img.dims()[2]];
        let data = img.clone().into_data_async().await?.try_into_vec::<f32>()?;
        let img: image::DynamicImage = Rgb32FImage::from_raw(w as u32, h as u32, data)
            .expect("Failed to create image from tensor")
            .into();
        let img: image::DynamicImage = img.into_rgb8().into();
        let parent = path.parent().expect("Eval must have a filename");
        tokio::fs::create_dir_all(parent).await?;
        log::info!("Saving eval view to {path:?}");
        img.save(path)?;
        Ok(())
    }
}
