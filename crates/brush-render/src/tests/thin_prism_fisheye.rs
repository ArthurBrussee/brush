use crate::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use crate::kernels::camera_model::pinhole::PinholeParams;
use crate::kernels::camera_model::thin_prism_fisheye::*;
use brush_cube::{
    CubeDevice, MainBackendBase, Sym2, Sym3, Vec2, Vec3A, create_tensor, create_tensor_from_slice,
};
use burn::backend::ops::FloatTensorOps;
use burn::cubecl::{self, CubeDim, calculate_cube_count_elemwise, prelude::*};
use burn::tensor::DType;
use wasm_bindgen_test::wasm_bindgen_test;

#[cube(launch)]
fn sample(
    points: &Tensor<f32>,
    result: &mut Tensor<f32>,
    count: u32,
    #[comptime] model: ThinPrismFisheyeParams,
) {
    let i = ABSOLUTE_POS;
    if i >= count as usize {
        terminate!();
    }
    let p = Vec3A::new(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
    let intr = PinholeParams {
        fx: 520.0,
        fy: 490.0,
        cx: 492.0,
        cy: 506.0,
    };
    let (u, v) = project_tpf(p, intr, model);
    let jac = calculate_project_jacobian_tpf(p, intr, model);
    let cov = Sym3 {
        c00: 0.06,
        c01: 0.011,
        c02: -0.003,
        c11: 0.04,
        c12: 0.007,
        c22: 0.09,
    };
    let adj = Sym2 {
        c00: 0.008,
        c01: -0.003,
        c11: 0.005,
    };
    let grad = calculate_projection_vjp_tpf(jac, p, cov, intr, adj, Vec2::new(0.35, -0.23), model);
    let base = i * 11;
    result[base] = u;
    result[base + 1] = v;
    result[base + 2] = jac.c0.x();
    result[base + 3] = jac.c0.y();
    result[base + 4] = jac.c1.x();
    result[base + 5] = jac.c1.y();
    result[base + 6] = jac.c2.x();
    result[base + 7] = jac.c2.y();
    result[base + 8] = grad.x();
    result[base + 9] = grad.y();
    result[base + 10] = grad.z();
}

// Independent f64 reference in COLMAP's order: normal -> fisheye -> distortion.
fn colmap([x, y, z]: [f64; 3], m: ThinPrismFisheyeParams) -> [f64; 2] {
    let (a, b) = (x / z, y / z);
    let r = a.hypot(b);
    let scale = if r == 0.0 { 1.0 } else { r.atan() / r };
    let (u, v) = (a * scale, b * scale);
    let w = u * u + v * v;
    let k = m.kb4;
    let radial = 1.0
        + f64::from(k.k1) * w
        + f64::from(k.k2) * w.powi(2)
        + f64::from(k.k3) * w.powi(3)
        + f64::from(k.k4) * w.powi(4);
    let [p1, p2, sx, sy] = [m.p1, m.p2, m.sx1, m.sy1].map(f64::from);
    [
        492.0 + 520.0 * (radial * u + 2.0 * p1 * u * v + p2 * (w + 2.0 * u * u) + sx * w),
        506.0 + 490.0 * (radial * v + 2.0 * p2 * u * v + p1 * (w + 2.0 * v * v) + sy * w),
    ]
}

fn diff<const N: usize>(
    p: [f64; 3],
    axis: usize,
    h: f64,
    f: impl Fn([f64; 3]) -> [f64; N],
) -> [f64; N] {
    let mut lo = p;
    let mut hi = p;
    lo[axis] -= h;
    hi[axis] += h;
    let (a, b) = (f(lo), f(hi));
    std::array::from_fn(|i| (b[i] - a[i]) / (2.0 * h))
}

fn reference(p: [f64; 3], m: ThinPrismFisheyeParams) -> Vec<f64> {
    let norm = p[0].hypot(p[1]).hypot(p[2]);
    let jac =
        |p| -> [[f64; 2]; 3] { std::array::from_fn(|i| diff(p, i, 1e-5 * norm, |q| colmap(q, m))) };
    let objective = |q| {
        let c = [
            [0.06, 0.011, -0.003],
            [0.011, 0.04, 0.007],
            [-0.003, 0.007, 0.09],
        ];
        let v = [[0.008, -0.003], [-0.003, 0.005]];
        let j = jac(q);
        let [x, y] = colmap(q, m);
        let mut loss = 0.35 * x - 0.23 * y;
        for i in 0..2 {
            for k in 0..2 {
                for a in 0..3 {
                    for b in 0..3 {
                        loss += v[i][k] * j[a][i] * c[a][b] * j[b][k];
                    }
                }
            }
        }
        [loss]
    };
    colmap(p, m)
        .into_iter()
        .chain(jac(p).into_iter().flatten())
        .chain((0..3).map(|i| diff(p, i, 1e-4 * norm, objective)[0]))
        .collect()
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn thin_prism_fisheye_matches_colmap_and_numerical_gradients() {
    let device = CubeDevice::Wgpu(brush_cube::test_helpers::test_device().await);
    let client = device.client();
    let points = [
        [0.0f32, 0.0, 1.0],
        [1e-6, -2e-6, 1.3],
        [0.098, 0.01, 1.0],
        [0.102, -0.01, 1.0],
        [-0.38, 1.1, 1.5],
        [2.4, -0.55, 0.015],
        [-0.5, 0.6, 0.0015],
        [7.0, -0.1, 12.0],
    ];
    let full = ThinPrismFisheyeParams {
        kb4: KannalaBrandt4Params {
            k1: 0.013,
            k2: -0.007,
            k3: 0.001,
            k4: -0.0001,
        },
        p1: -0.012,
        p2: 0.009,
        sx1: -0.008,
        sy1: 0.006,
    };
    for model in [
        full,
        ThinPrismFisheyeParams {
            kb4: full.kb4,
            ..Default::default()
        },
        ThinPrismFisheyeParams {
            kb4: Default::default(),
            ..full
        },
    ] {
        let out = create_tensor([points.len() * 11], &device, DType::F32);
        let dim = CubeDim::new_1d(32);
        sample::launch(
            &client,
            calculate_cube_count_elemwise(&client, points.len(), dim),
            dim,
            create_tensor_from_slice(points.as_flattened(), &device, DType::F32).into_tensor_arg(),
            out.clone().into_tensor_arg(),
            points.len() as u32,
            model,
        );
        let data = MainBackendBase::float_into_data(out)
            .await
            .expect("readback");
        for (p, values) in points
            .iter()
            .zip(data.as_slice::<f32>().unwrap().as_chunks::<11>().0)
        {
            for (i, (actual, expected)) in values
                .iter()
                .zip(reference(p.map(f64::from), model))
                .enumerate()
            {
                let tolerance = 0.003 + 0.00015 * expected.abs();
                assert!(
                    (f64::from(*actual) - expected).abs() <= tolerance,
                    "point {p:?}, output {i}: GPU {actual}, reference {expected}, tolerance {tolerance}"
                );
            }
        }
    }
}
