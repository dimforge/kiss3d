//! Real orthonormal harmonics through degree three, using Cartesian polynomials.
//! These are the expanded associated-Legendre recurrence with the same
//! Condon–Shortley signs and l²+l+m coefficient ordering. The recurrence remains
//! as an independent test oracle, avoiding per-splat trigonometry at runtime.
use glamx::Vec3;
pub(super) fn evaluate(degree: u8, coefficients: &[Vec3], direction: Vec3) -> Vec3 {
    let mut result = Vec3::splat(0.5) + coefficients[0] * 0.282_094_8;
    if degree == 0 {
        return result.max(Vec3::ZERO);
    }
    let d = direction.try_normalize().unwrap_or(Vec3::Z);
    let (x, y, z) = (d.x, d.y, d.z.clamp(-1.0, 1.0));
    result += coefficients[1] * (-0.488_602_52 * y)
        + coefficients[2] * (0.488_602_52 * z)
        + coefficients[3] * (-0.488_602_52 * x);
    if degree >= 2 {
        result += coefficients[4] * (1.092_548_5 * x * y)
            + coefficients[5] * (-1.092_548_5 * y * z)
            + coefficients[6] * (0.315_391_57 * (3.0 * z * z - 1.0))
            + coefficients[7] * (-1.092_548_5 * x * z)
            + coefficients[8] * (0.546_274_24 * (x * x - y * y));
    }
    if degree >= 3 {
        result += coefficients[9] * (-0.590_043_6 * y * (3.0 * x * x - y * y))
            + coefficients[10] * (2.890_611_4 * x * y * z)
            + coefficients[11] * (-0.457_045_8 * y * (5.0 * z * z - 1.0))
            + coefficients[12] * (0.373_176_34 * z * (5.0 * z * z - 3.0))
            + coefficients[13] * (-0.457_045_8 * x * (5.0 * z * z - 1.0))
            + coefficients[14] * (1.445_305_7 * z * (x * x - y * y))
            + coefficients[15] * (-0.590_043_6 * x * (x * x - 3.0 * y * y));
    }
    result.max(Vec3::ZERO)
}

#[cfg(test)]
pub(super) fn evaluate_reference(degree: u8, coefficients: &[Vec3], direction: Vec3) -> Vec3 {
    if degree == 0 {
        return (Vec3::splat(0.5) + coefficients[0] * (1.0 / (4.0 * std::f32::consts::PI)).sqrt())
            .max(Vec3::ZERO);
    }
    let d = direction.try_normalize().unwrap_or(Vec3::Z);
    let phi = d.y.atan2(d.x);
    let z = d.z.clamp(-1.0, 1.0);
    let sin_theta = (1.0 - z * z).max(0.0).sqrt();
    let mut result = Vec3::splat(0.5);
    for m in 0..=degree as usize {
        let mut pmm = 1.0;
        for k in 1..=m {
            pmm *= -((2 * k - 1) as f32) * sin_theta;
        }
        let mut previous = 0.0;
        let mut current = pmm;
        for l in m..=degree as usize {
            let p = if l == m {
                current
            } else if l == m + 1 {
                (2 * m + 1) as f32 * z * current
            } else {
                ((2 * l - 1) as f32 * z * current - (l + m - 1) as f32 * previous) / (l - m) as f32
            };
            if l > m {
                previous = current;
                current = p;
            }
            let mut factorial_ratio = 1.0;
            for k in (l - m + 1)..=(l + m) {
                factorial_ratio /= k as f32;
            }
            let normalization =
                ((2 * l + 1) as f32 / (4.0 * std::f32::consts::PI) * factorial_ratio).sqrt();
            if m == 0 {
                result += coefficients[l * l + l] * (normalization * p);
            } else {
                let amplitude = std::f32::consts::SQRT_2 * normalization * p;
                result += coefficients[l * l + l + m] * (amplitude * (m as f32 * phi).cos());
                result += coefficients[l * l + l - m] * (amplitude * (m as f32 * phi).sin());
            }
        }
    }
    result.max(Vec3::ZERO)
}
