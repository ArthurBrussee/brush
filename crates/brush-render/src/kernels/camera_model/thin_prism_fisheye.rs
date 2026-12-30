use super::kannala_brandt_4::KannalaBrandt4Params;
use super::pinhole::PinholeParams;
use brush_cube::{Mat2x3, Sym2, Sym3, Vec2, Vec3A};
use burn::cubecl;
use burn::cubecl::prelude::*;
use bytemuck::{ByteHash, NoUninit};

/// COLMAP `THIN_PRISM_FISHEYE` parameters: Kannala-Brandt 4 radial distortion
/// plus Brown-Conrady tangential `(p1, p2)` plus a 2-coefficient thin-prism
/// term `(sx1, sy1)`.
///
/// Like COLMAP, all eight coefficients act on the equidistant (fisheye) plane,
/// not on the pinhole plane. With `theta = atan2(r, z)`, `r = |(x, y)|`, the
/// point first maps to `(u, v) = theta * (x, y) / r`, `w = u² + v² = theta²`,
/// and then
///
/// ```text
/// u_d = u (1 + k1 w + k2 w² + k3 w³ + k4 w⁴) + 2 p1 u v + p2 (w + 2 u²) + sx1 w
/// v_d = v (1 + k1 w + k2 w² + k3 w³ + k4 w⁴) + 2 p2 u v + p1 (w + 2 v²) + sy1 w
/// ```
///
/// before `fx, fy, cx, cy` are applied. Evaluating the tangential and
/// thin-prism terms on the pinhole plane instead makes them grow without bound
/// towards 90° and misplaces the outer part of the image by many pixels.
#[derive(CubeLaunch, CubeType, Copy, Clone, NoUninit, ByteHash, PartialEq, Debug, Default)]
#[expand(derive(Clone, Copy))]
#[repr(C)]
pub struct ThinPrismFisheyeParams {
    pub kb4: KannalaBrandt4Params,
    pub p1: f32,
    pub p2: f32,
    pub sx1: f32,
    pub sy1: f32,
}

#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
struct AngularProjection {
    point: Vec2,
    jac: Mat2x3,
    hess_x: Sym3,
    hess_y: Sym3,
}

#[cube]
fn angular_projection(point: Vec3A) -> AngularProjection {
    let x = point.x();
    let y = point.y();
    let z = point.z();
    let r2 = x * x + y * y;
    let inv_norm2 = 1.0f32 / (r2 + z * z);

    // q = (x,y) * s, s = atan2(r,z)/r. a and c are (1/r d/dr) s
    // and (1/r d/dr)^2 s. Near the axis use the atan series to avoid
    // cancellation and retain the correct limiting mixed depth derivatives.
    let radial = if z > 0.0f32 && r2 < 0.01f32 * z * z {
        let inv_z = 1.0f32 / z;
        let inv_z2 = inv_z * inv_z;
        let t = r2 * inv_z2;
        let s = inv_z
            * (1.0f32
                - t * (1.0f32 / 3.0f32
                    - t * (1.0f32 / 5.0f32 - t * (1.0f32 / 7.0f32 - t / 9.0f32))));
        let a = inv_z
            * inv_z2
            * (-2.0f32 / 3.0f32
                + t * (4.0f32 / 5.0f32 - t * (6.0f32 / 7.0f32 - t * 8.0f32 / 9.0f32)));
        let c = inv_z
            * inv_z2
            * inv_z2
            * (8.0f32 / 5.0f32 - t * (24.0f32 / 7.0f32 - t * 48.0f32 / 9.0f32));
        Vec3A::new(s, a, c)
    } else {
        let r = r2.sqrt();
        let s = r.atan2(z) / r;
        let a = (z * inv_norm2 - s) / r2;
        let c = (-2.0f32 * z * inv_norm2 * inv_norm2 - 3.0f32 * a) / r2;
        Vec3A::new(s, a, c)
    };
    let s = radial.x();
    let a = radial.y();
    let c = radial.z();
    let b = -inv_norm2;
    let d = 2.0f32 * inv_norm2 * inv_norm2;
    let e = z * d;
    let xxy = a * y + c * x * x * y;
    let xyy = a * x + c * x * y * y;
    AngularProjection {
        point: Vec2::new(s * x, s * y),
        jac: Mat2x3 {
            c0: Vec2::new(s + a * x * x, a * x * y),
            c1: Vec2::new(a * x * y, s + a * y * y),
            c2: Vec2::new(b * x, b * y),
        },
        hess_x: Sym3 {
            c00: 3.0f32 * a * x + c * x * x * x,
            c01: xxy,
            c11: xyy,
            c02: b + d * x * x,
            c12: d * x * y,
            c22: e * x,
        },
        hess_y: Sym3 {
            c00: xxy,
            c01: xyy,
            c11: 3.0f32 * a * y + c * y * y * y,
            c02: d * x * y,
            c12: b + d * y * y,
            c22: e * y,
        },
    }
}

#[derive(CubeType, Copy, Clone)]
#[expand(derive(Clone, Copy))]
struct Distortion {
    point: Vec2,
    du: Vec2,
    dv: Vec2,
    hess_u: Sym2,
    hess_v: Sym2,
}

#[cube]
fn distort(q: Vec2, #[comptime] params: ThinPrismFisheyeParams) -> Distortion {
    let x = q.x();
    let y = q.y();
    let w = q.dot(q);
    let ThinPrismFisheyeParams {
        kb4,
        p1,
        p2,
        sx1,
        sy1,
    } = params;
    let KannalaBrandt4Params { k1, k2, k3, k4 } = kb4;
    let radial = 1.0f32 + w * (k1 + w * (k2 + w * (k3 + w * k4)));
    let dr = k1 + w * (2.0f32 * k2 + w * (3.0f32 * k3 + w * 4.0f32 * k4));
    let ddr = 2.0f32 * k2 + w * (6.0f32 * k3 + w * 12.0f32 * k4);
    let xy = x * y;
    let x2 = x * x;
    let y2 = y * y;
    let xxy = 2.0f32 * y * dr + 4.0f32 * x2 * y * ddr;
    let xyy = 2.0f32 * x * dr + 4.0f32 * x * y2 * ddr;
    Distortion {
        point: Vec2::new(
            x * radial + 2.0f32 * p1 * xy + p2 * (w + 2.0f32 * x2) + sx1 * w,
            y * radial + 2.0f32 * p2 * xy + p1 * (w + 2.0f32 * y2) + sy1 * w,
        ),
        du: Vec2::new(
            radial + 2.0f32 * (x2 * dr + p1 * y + (3.0f32 * p2 + sx1) * x),
            2.0f32 * (xy * dr + p1 * x + (p2 + sx1) * y),
        ),
        dv: Vec2::new(
            2.0f32 * (xy * dr + p2 * y + (p1 + sy1) * x),
            radial + 2.0f32 * (y2 * dr + p2 * x + (3.0f32 * p1 + sy1) * y),
        ),
        hess_u: Sym2 {
            c00: 6.0f32 * x * dr + 4.0f32 * x * x2 * ddr + 6.0f32 * p2 + 2.0f32 * sx1,
            c01: xxy + 2.0f32 * p1,
            c11: xyy + 2.0f32 * (p2 + sx1),
        },
        hess_v: Sym2 {
            c00: xxy + 2.0f32 * (p1 + sy1),
            c01: xyy + 2.0f32 * p2,
            c11: 6.0f32 * y * dr + 4.0f32 * y * y2 * ddr + 6.0f32 * p1 + 2.0f32 * sy1,
        },
    }
}

#[cube]
pub fn project_tpf(
    point: Vec3A,
    p: PinholeParams,
    #[comptime] params: ThinPrismFisheyeParams,
) -> (f32, f32) {
    let image = distort(angular_projection(point).point, params).point;
    (p.fx * image.x() + p.cx, p.fy * image.y() + p.cy)
}

#[cube]
pub fn calculate_project_jacobian_tpf(
    point: Vec3A,
    p: PinholeParams,
    #[comptime] params: ThinPrismFisheyeParams,
) -> Mat2x3 {
    let q = angular_projection(point);
    let dist = distort(q.point, params);
    let du = dist.du.scale(p.fx);
    let dv = dist.dv.scale(p.fy);
    Mat2x3 {
        c0: Vec2::new(du.dot(q.jac.c0), dv.dot(q.jac.c0)),
        c1: Vec2::new(du.dot(q.jac.c1), dv.dot(q.jac.c1)),
        c2: Vec2::new(du.dot(q.jac.c2), dv.dot(q.jac.c2)),
    }
}

#[cube]
pub fn calculate_projection_vjp_tpf(
    jac: Mat2x3,
    point: Vec3A,
    cov_c: Sym3,
    p: PinholeParams,
    v_cov2d: Sym2,
    v_mean2d: Vec2,
    #[comptime] params: ThinPrismFisheyeParams,
) -> Vec3A {
    let q = angular_projection(point);
    let dist = distort(q.point, params);
    // For projected covariance J C J^T, the adjoint of J is 2 V J C.
    let tmp = v_cov2d.mul_mat2x3(jac);
    let vu = cov_c.mul_vec3(tmp.row0()).scale(2.0f32 * p.fx);
    let vv = cov_c.mul_vec3(tmp.row1()).scale(2.0f32 * p.fy);
    let mean_grad = Vec3A::new(
        jac.c0.dot(v_mean2d),
        jac.c1.dot(v_mean2d),
        jac.c2.dot(v_mean2d),
    );
    // Hessian of a composition: Jq^T Hdist Jq + sum_i Ddist_i Hq_i.
    let wu = vu.scale(dist.du.x()).add(vv.scale(dist.dv.x()));
    let wv = vu.scale(dist.du.y()).add(vv.scale(dist.dv.y()));
    let angular_grad = q.hess_x.mul_vec3(wu).add(q.hess_y.mul_vec3(wv));
    let vq = dist
        .hess_u
        .mul_vec2(q.jac.mul_vec3(vu))
        .add(dist.hess_v.mul_vec2(q.jac.mul_vec3(vv)));
    mean_grad
        .add(angular_grad)
        .add(q.jac.row0().scale(vq.x()))
        .add(q.jac.row1().scale(vq.y()))
}
