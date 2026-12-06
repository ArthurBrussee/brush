use super::{
    kernels,
    parameters::{GRID_DEPTH, GRID_LEN, GRID_SIDE, ISP_LEN},
};
use brush_cube::{CubeCount, CubeDim, CubeTensor, create_tensor};
use burn::{
    backend::{
        Autodiff, Backend, Dispatch, ExtensionType, TensorMetadata,
        autodiff::{
            checkpoint::{
                base::Checkpointer,
                strategy::{CheckpointStrategy, NoCheckpointing},
            },
            grads::Gradients,
            ops::{Backward, Ops, OpsKind},
        },
        fusion::custom::TensorSpec,
        tensor::FloatTensor,
    },
    cubecl::{calculate_cube_count_elemwise, prelude::ComptimeOptionArgs},
    tensor::{DType, Tensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous};
use glam::Vec3;

#[derive(Debug, Clone, ExtensionType)]
#[extension_type(fusion)]
pub(crate) struct AppearanceGrads<B: Backend> {
    pub image: FloatTensor<B>,
    pub params: FloatTensor<B>,
}

#[burn::backend::backend_extension(Cube, Autodiff, Fusion)]
pub(crate) trait AppearanceOps: Backend {
    #[fusion(dtype = image, shape = image)]
    fn correct(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        background: Option<Vec3>,
    ) -> FloatTensor<Self>;
}

#[burn::backend::backend_extension(Fusion)]
pub(crate) trait AppearanceBwdOps: Backend {
    // The generated `Dispatch` impl routes on the tensors alone.
    #[allow(unused_variables)]
    #[fusion(meta = bwd_metadata)]
    fn correct_backward(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        upstream: FloatTensor<Self>,
        background: Option<Vec3>,
    ) -> AppearanceGrads<Self>;
}

fn bwd_metadata(
    image: &TensorSpec,
    params: &TensorSpec,
    _upstream: &TensorSpec,
    _background: &Option<Vec3>,
) -> AppearanceGradsMetadata {
    AppearanceGradsMetadata {
        image: image.clone(),
        params: params.clone(),
    }
}

fn image_shape(image: &CubeTensor) -> [u32; 3] {
    let [h, w, c]: [usize; 3] = image
        .shape()
        .as_slice()
        .try_into()
        .expect("expected an HWC image");
    assert!(
        h > 0 && w > 0 && matches!(c, 3 | 4),
        "expected nonempty RGB or RGBA"
    );
    // Kernels use u32 element offsets. Buffer byte counts also have to
    // fit usize on wasm32.
    assert!(
        h.checked_mul(w)
            .and_then(|n| n.checked_mul(c))
            .is_some_and(|n| u32::try_from(n).is_ok() && n.checked_mul(size_of::<f32>()).is_some()),
        "image exceeds addressable storage"
    );
    [h as u32, w as u32, c as u32]
}

/// One active parameter vector and the renderer's native interleaved image.
/// The forward specializes the same indexing and color math as the VJP. A
/// background specializes both for an RGBA render composited over it.
fn launch(
    image: CubeTensor,
    params: CubeTensor,
    upstream: Option<CubeTensor>,
    background: Option<Vec3>,
) -> (CubeTensor, Option<CubeTensor>) {
    let image = into_contiguous(image);
    let params = into_contiguous(params);
    let [h, w, c] = image_shape(&image);
    assert!(
        background.is_none() || c == 4,
        "a background needs an alpha channel"
    );
    let background = || -> ComptimeOptionArgs<kernels::Background> {
        background
            .map(|bg| kernels::BackgroundLaunch::new(bg.x, bg.y, bg.z))
            .into()
    };
    let shape = [h as usize, w as usize, c as usize];
    let device = image.device.clone();
    let client = image.client.clone();
    let output = create_tensor(shape, &device, DType::F32);
    let backward = upstream.is_some();
    let incoming = upstream.map_or_else(|| image.clone(), into_contiguous);
    assert_eq!(
        incoming.shape(),
        image.shape(),
        "upstream image shape mismatch"
    );
    let dim = CubeDim::new_1d(kernels::BLOCK);
    let grad = match params.shape().as_slice() {
        [GRID_LEN] => {
            kernels::grid_image::launch(
                &client,
                calculate_cube_count_elemwise(&client, h as usize * w as usize, dim),
                dim,
                image.clone().into_tensor_arg(),
                params.into_tensor_arg(),
                incoming.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                h,
                w,
                c,
                background(),
                backward,
            );
            backward.then(|| {
                let width = GRID_SIDE * GRID_DEPTH;
                assert!(
                    (h as usize)
                        .checked_mul(width * 12)
                        .is_some_and(|n| u32::try_from(n).is_ok()
                            && n.checked_mul(size_of::<f32>()).is_some()),
                    "grid gradient rows exceed addressable storage"
                );
                let rows = create_tensor([h as usize, width, 12], &device, DType::F32);
                let count = calculate_cube_count_elemwise(
                    &client,
                    h as usize * width * kernels::BLOCK as usize,
                    dim,
                );
                kernels::grid_rows::launch(
                    &client,
                    count,
                    dim,
                    image.into_tensor_arg(),
                    incoming.into_tensor_arg(),
                    rows.clone().into_tensor_arg(),
                    h,
                    w,
                    c,
                    background(),
                );
                let grad = create_tensor([GRID_LEN], &device, DType::F32);
                kernels::grid_columns::launch(
                    &client,
                    CubeCount::Static(GRID_LEN as u32 / kernels::BLOCK, 1, 1),
                    dim,
                    rows.into_tensor_arg(),
                    grad.clone().into_tensor_arg(),
                    h,
                );
                grad
            })
        }
        [ISP_LEN] => {
            let count = (h * w).div_ceil(kernels::BLOCK).min(2048);
            let rows = create_tensor(
                [if backward {
                    count as usize * ISP_LEN
                } else {
                    1
                }],
                &device,
                DType::F32,
            );
            kernels::isp_image::launch(
                &client,
                CubeCount::Static(count, 1, 1),
                dim,
                image.into_tensor_arg(),
                params.into_tensor_arg(),
                incoming.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows.clone().into_tensor_arg(),
                h,
                w,
                c,
                background(),
                backward,
            );
            backward.then(|| {
                let grad = create_tensor([ISP_LEN], &device, DType::F32);
                kernels::sum_partials::launch(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(ISP_LEN as u32),
                    rows.into_tensor_arg(),
                    grad.clone().into_tensor_arg(),
                    count,
                );
                grad
            })
        }
        _ => panic!("invalid appearance parameter shape"),
    };
    (output, grad)
}

impl AppearanceOps for CubeBackend {
    fn correct(image: CubeTensor, params: CubeTensor, background: Option<Vec3>) -> CubeTensor {
        launch(image, params, None, background).0
    }
}

impl AppearanceBwdOps for CubeBackend {
    fn correct_backward(
        image: CubeTensor,
        params: CubeTensor,
        upstream: CubeTensor,
        background: Option<Vec3>,
    ) -> AppearanceGrads<Self> {
        let (image, params) = launch(image, params, Some(upstream), background);
        AppearanceGrads {
            image,
            params: params.expect("backward returns parameter gradients"),
        }
    }
}

#[derive(Debug)]
struct CorrectionBackward;

impl<B: Backend + AppearanceBwdOps> Backward<B, 2> for CorrectionBackward {
    type State = (FloatTensor<B>, FloatTensor<B>, Option<Vec3>);
    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _: &mut Checkpointer) {
        let upstream = grads.consume::<B>(&ops.node);
        let (image, params, background) = ops.state;
        let grad = B::correct_backward(image, params, upstream, background);
        let [image, params] = ops.parents;
        if let Some(node) = image {
            grads.register::<B>(node.id, grad.image);
        }
        if let Some(node) = params {
            grads.register::<B>(node.id, grad.params);
        }
    }
}

impl<B: Backend + AppearanceOps + AppearanceBwdOps, C: CheckpointStrategy> AppearanceOps
    for Autodiff<B, C>
{
    fn correct(
        image: FloatTensor<Self>,
        params: FloatTensor<Self>,
        background: Option<Vec3>,
    ) -> FloatTensor<Self> {
        let prep = CorrectionBackward
            .prepare::<NoCheckpointing>([image.node(), params.node()])
            .compute_bound()
            .stateful();
        let (image, params) = (image.into_primitive(), params.into_primitive());
        match prep {
            OpsKind::Tracked(prep) => {
                let out = B::correct(image.clone(), params.clone(), background);
                prep.finish((image, params, background), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::correct(image, params, background)),
        }
    }
}

pub(super) fn correct(image: Tensor<3>, params: Tensor<1>, background: Option<Vec3>) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::correct(
        image.into_dispatch(),
        params.into_dispatch(),
        background,
    ))
}
