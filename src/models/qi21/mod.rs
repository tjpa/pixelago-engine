//! Qwen-Image 2.1 (and its Turbo): its diffusion model and sampling; the text encoder is Qwen3-VL 8B (models::qwen3,
//! `Use::QwenImage21`).
pub mod dit;
pub mod sampler;

/// A conditioning: the text encoder's states, and an edit's reference latents (the model's own) with their slots, the
/// states' rows before each (none for text alone).
pub struct Cond {
    pub ctx: crate::Tensor,
    pub refs: Vec<crate::Tensor>,
    pub slots: Vec<usize>,
}

impl Cond {
    /// A conditioning of text alone.
    pub fn text(ctx: crate::Tensor) -> Cond {
        Cond {
            ctx,
            refs: vec![],
            slots: vec![],
        }
    }
}

/// The latent's per-channel mean and standard deviation (the model's latent format): the model's latent times the
/// deviation plus the mean is the VAE's.
// (-0.5236 is the published value, not pi / 6)
#[allow(clippy::approx_constant)]
pub const LATENT_MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510, 0.2732, 0.7562,
    -0.6163, -1.0277, 3.8363, 2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826,
    3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955, -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076,
    1.7376, -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729, -2.0595, 1.0960, -1.3260, -2.0211,
    -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];
pub const LATENT_STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675,
    3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719,
    3.7498, 4.2830, 3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833,
    3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
];

/// The size an edit gives a picture of `w` x `h` for `resolution` (its pixel count about
/// resolution^2, the aspect kept, each side a multiple of 32 and at least 32; Python's round, halves to even);
/// resolution 0 keeps the picture's own size rounded to multiples of 32.
pub fn edit_size(w: usize, h: usize, resolution: usize) -> (usize, usize) {
    let r32 = |v: f64| ((v / 32.0).round_ties_even() * 32.0).max(32.0) as usize;
    if resolution == 0 {
        return (r32(w as f64), r32(h as f64));
    }
    let (res, ratio) = (resolution as f64, w as f64 / h as f64);
    (r32((res * res * ratio).sqrt()), r32((res * res / ratio).sqrt()))
}

/// A picture (8-bit RGB, and its alpha if it has one) as the VAE takes it: [4, H, W] F32 in -1..1, RGBA (opaque
/// without an alpha: a picture of three channels is padded so).
pub fn picture_tensor(
    e: &crate::Engine,
    rgb: &[u8],
    alpha: Option<&[u8]>,
    w: usize,
    h: usize,
) -> crate::error::Result<crate::Tensor> {
    let hw = w * h;
    crate::error::ensure!(rgb.len() == hw * 3, "a picture of {} bytes for {w} x {h}", rgb.len());
    let mut v = vec![1f32; 4 * hw];
    for p in 0..hw {
        for c in 0..3 {
            v[c * hw + p] = rgb[p * 3 + c] as f32 / 255.0 * 2.0 - 1.0;
        }
        if let Some(a) = alpha {
            v[3 * hw + p] = a[p] as f32 / 255.0 * 2.0 - 1.0;
        }
    }
    crate::Tensor::from_f32(&e.dev, [4, h, w], &v)
}

/// A picture's reference latent as the model takes it: encoded by the VAE (its mean), then (z - mean) / deviation.
pub fn encode_picture(
    e: &crate::Engine,
    vae: &crate::models::wan::vae::Vae,
    rgb: &[u8],
    alpha: Option<&[u8]>,
    w: usize,
    h: usize,
) -> crate::error::Result<crate::Tensor> {
    let z = vae.encode_f32(e, &picture_tensor(e, rgb, alpha, w, h)?)?;
    vae.to_model_own(e, &z)
}
