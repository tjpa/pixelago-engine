# Credits

Pixelago's engine implements published models and methods in its own code. Where an implementation follows a model's
paper or its authors' reference code, the source is credited here. The licences of the code it ports are in
`licences/`.

## Tokenizers: Qwen

`tokenizers/` holds two tokenizers by the Qwen team (Alibaba Cloud; Apache-2.0), which the engine builds in: Qwen3's and
Qwen3.5's (licence: `tokenizers/LICENSE`). They are the vocabulary, merges and special tokens of the models' releases,
in the `tokenizer.json` format of Hugging Face's tokenizers library, gzipped.

## Seeded noise: PyTorch and avx_mathfun

`src/torch_rng.rs` is a port of PyTorch's CPU `torch.randn` for float32 (ATen's mt19937 generator, `uniform_real`,
`normal_fill` and its AVX2 `NormalFill16` kernel; PyTorch, BSD-3-Clause), so that a seed gives the same starting noise
as `torch.manual_seed(seed)` and `torch.randn` do. Its log, sin and cos are avx_mathfun's (Giovanni Garberoglio, after
Julien Pommier's sse_mathfun; zlib licence), whose polynomials come from the Cephes library (Stephen L. Moshier),
ported operation for operation.

## Scaling: PyTorch, Pillow and ComfyUI

`src/scale.rs` samples images and latents as PyTorch's `interpolate` does without antialiasing (nearest-exact,
bilinear, bicubic and area; PyTorch, BSD-3-Clause). `src/resize.rs` is a port of Pillow's Lanczos resampling
(`Image.resize` with `LANCZOS` on 8-bit images, libImaging/Resample.c: its weights, fixed-point arithmetic and
rounding; Pillow, by Jeffrey A. Clark and contributors after the Python Imaging Library by Secret Labs AB and
Fredrik Lundh, MIT-CMU licence), so that its bytes are Pillow's exactly. Bislerp, for latents (each cell's channels
blended spherically), follows ComfyUI's (comfyanonymous and contributors, GPL-3.0), so that Upscale latent gives the
latents a graph made there gives.

## Preserve unchanged: Ideogram and ComfyUI

`src/unchanged.rs` follows Ideogram's snapback for edits (Ideogram, github.com/ideogram-oss/ideogram4.6, Apache-2.0),
as ComfyUI's Ideogram 4.6 Snapback node writes it (comfyanonymous and contributors, GPL-3.0): the blurred difference
against a threshold, a smoothstep feather over the distance to the changed areas, and the CIELAB shift measured in the
band around them. Pixelago applies it to any edit, scaling one of the image's shape at another size back to it. The
distance transform is Pedro F. Felzenszwalb and Daniel P. Huttenlocher's, "Distance Transforms of Sampled
Functions", Theory of Computing 8, 2012.

## Samplers and schedules: k-diffusion, ComfyUI and their papers

`src/sampling/solvers.rs` and `src/sampling/schedule.rs` follow k-diffusion (Katherine Crowson, MIT) for how its
samplers step through the denoised estimate and how its schedules (`get_sigmas_*`) place the sigmas, and ComfyUI
(comfyanonymous and contributors, GPL-3.0) for the samplers and schedules a graph names there: the uni_pc, uni_pc_bh2,
er_sde, res_multistep and euler_ancestral (for flow models) samplers as it writes them, its schedules (simple, normal, ddim_uniform, beta,
linear_quadratic, kl_optimal), and Sample's denoise as its KSampler takes it, so that a graph's sampler, scheduler and
seed give the images they give there. The methods are their authors':

- Euler and Heun steps, and the Karras schedule: Tero Karras, Miika Aittala, Timo Aila, Samuli Laine, "Elucidating the
  Design Space of Diffusion-Based Generative Models", 2022.
- DPM++ 2M: Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu, "DPM-Solver++: Fast Solver for Guided
  Sampling of Diffusion Probabilistic Models", 2022.
- UniPC (bh1, bh2): Wenliang Zhao, Lujia Bai, Yongming Rao, Jie Zhou, Jiwen Lu, "UniPC: A Unified Predictor-Corrector
  Framework for Fast Sampling of Diffusion Models", 2023.
- res_multistep: Qinsheng Zhang, Jiaming Song, Yongxin Chen, "Improved Order Analysis and Design of Exponential
  Integrator for Diffusion Models Sampling", 2023.
- ER-SDE-Solver-3: Qinpeng Cui, Xinyi Zhang, Qiqi Bao, Qingmin Liao, "Elucidating the Solution Space of Extended
  Reverse-Time SDE for Diffusion Models", 2023.
- The beta schedule: Haeil Lee, Hansang Lee, Seoyeon Gye, Junmo Kim, "Beta Sampling is All You Need: Efficient Image
  Generation Strategy for Diffusion Models using Stepwise Spectral Analysis", 2024.

## SeedVR2

`src/models/seedvr2/` and the SeedVR2 VAE in `src/models/flux2/vae.rs` implement SeedVR2 (Jianyi Wang, Shanchuan Lin,
Zhijie Lin, Yuxi Ren, Meng Wei, Zongsheng Yue, Shangchen Zhou, Hao Chen, Yang Zhao, Ceyuan Yang, Xuefeng Xiao, Chen
Change Loy, Lu Jiang: "SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training", 2025), following
the authors' reference code (ByteDance-Seed/SeedVR, Apache-2.0) for what the model computes.

Its wavelet colour correction (`src/models/seedvr2/color.rs`, `wavelet`) is the method the authors' pipeline applies:
the upscale's detail, what a stack of ever wider blurs removes, laid over the input's blurred colours (the wavelet
colour fix of StableSR, Jianyi Wang, Zongsheng Yue, Shangchen Zhou, Kelvin C.K. Chan, Chen Change Loy: "Exploiting
Diffusion Prior for Real-World Image Super-Resolution", 2023). It is written independently from that description;
no code of StableSR's, whose licence (S-Lab License 1.0) is not open source, is used.

## Attention

The fused attention kernels (`src/ops/attention.rs`, `kernels/attn_kernel.cu`, `kernels/attn2_kernel.cu`,
`kernels/attn256_kernel.cu`) are written after these papers:

- Tri Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", 2023.
- The int8 products: Jintao Zhang, Jia Wei, Haofeng Huang, Pengle Zhang, Jun Zhu, Jianfei Chen, "SageAttention: Accurate
  8-Bit Attention for Plug-and-play Inference Acceleration", 2025.

## The image models



Each model's implementation follows its authors' description and reference code for what the model computes, so that
it matches the model's weights.

- FLUX.2 Klein and the FLUX.2 VAE (`src/models/flux2/`): Black Forest Labs (github.com/black-forest-labs/flux2,
  Apache-2.0).
- The FLUX.1 VAE (`src/models/flux2/vae.rs`, for Z-Image's latents): Black Forest Labs
  (github.com/black-forest-labs/flux, Apache-2.0).
- Z-Image (`src/models/zimage/`): Tongyi-MAI, Z-Image Team, "Z-Image: An Efficient Image Generation Foundation Model
  with Single-Stream Diffusion Transformer", 2025 (github.com/Tongyi-MAI/Z-Image, Apache-2.0).
- Krea 2 (`src/models/krea2/`): Krea (Sangwu Lee, Erwann Millon, Le Zhuo, Matthew Newton, Andrei Filatov, Abhinay
  Devarinti, Dazhi Zhong, Avram Djordjevic, Gabriel Menezes, Will Beddow, Titus Ebbecke, Mihai Petrescu, Owen Fahey,
  Gian Saß, Felix Gil, Victor Perez), the Krea 2 technical report (github.com/krea-ai/krea-2, Apache-2.0).
- Qwen-Image 2.1 and its Turbo (`src/models/qi21/`): Qwen, Alibaba (github.com/QwenLM/Qwen-Image-2.1, Qwen Research
  License Agreement), whose system turn for the text encoder `src/models/qwen3/te.rs` uses. Krea 2's system turns
  there (for a prompt, and for a prompt with images) are Qwen-Image's and Qwen-Image Edit's (Chenfei Wu, Jiahao Li,
  Jingren Zhou, Junyang Lin et al., "Qwen-Image Technical Report", 2025).
- Ideogram 4.6 (`src/models/ideogram/`, `kernels/ideogram.cu`): Ideogram (github.com/ideogram-oss/ideogram4.6,
  Apache-2.0): its diffusion model, its reference images' tokens and positions, its text encoder's taps and template
  (`src/models/qwen3/te.rs`), its logit-normal schedule and its latent statistics. Its magic prompt (`src/models/ideogram/magic.rs`, generation in
  `src/models/qwen3/generate.rs`) follows the authors' description of the magic-prompt LoRA: the turns it is asked,
  its sampling, the shrinking of reference images and the shape of its answers. Its three system prompts
  (`src/models/ideogram/magic_prompts.json`) are Ideogram's, as released with the LoRA (Apache-2.0, whose text is in
  `tokenizers/LICENSE`). The schedule's normal quantile is
  Michael J. Wichura's "Algorithm AS 241: The Percentage Points of the Normal Distribution", Applied Statistics 37,
  1988.
- MOSS-Image (`src/models/moss/`): OpenMOSS (project leads Zhe Xu, Donghua Yu, Qinyuan Cheng, Zhaoye Fei; advisors Xie
  Chen, Xipeng Qiu), "MOSS-Image Technical Report", 2026 (github.com/OpenMOSS/MOSS-Image, Apache-2.0).
- MiniMax-H3-Image and its ViT VAE (`src/models/minimax/`), and its prompt expander (run by `src/models/qwen35/`): MiniMax
  (github.com/MiniMax-AI/MiniMax-H3-Image, MiniMax-H3-Image Community License Agreement).
- MiniMax-H3's video model, with its video VAE and audio VAE (`src/models/minimax/video.rs`, `video_vae.rs`,
  `audio_vae.rs`, `audio_encoder.rs`, `frame_encoder.rs`, `kernels/h3v.cu`): MiniMax. The audio VAE's decoder is of BigVGAN's design: Sang-gil Lee, Wei Ping,
  Boris Ginsburg, Bryan Catanzaro, Sungroh Yoon, "BigVGAN: A Universal Neural Vocoder with Large-Scale Training", 2023
  (github.com/NVIDIA/BigVGAN, MIT). Its encoder's convolutions are of the Descript Audio Codec's design: Rithesh Kumar et
  al., "High-Fidelity Audio Compression with Improved RVQGAN", 2023 (github.com/descriptinc/descript-audio-codec, MIT).
  How the sound is carried on the video's noise schedule, so that one sampler takes
  both, and how the first and last frames are fitted to the video and held in it, were learnt from ComfyUI (GPL-3.0).
- MiniMax-H3's latent upscaler (`src/models/minimax/latent_upscaler.rs`): LBH-123-AI
  (huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler, Apache-2.0).
- The Wan 2.1 VAE (`src/models/wan/`, Krea 2's latents and, in its RGBA form at /16, Qwen-Image 2.1's): Team Wan,
  Alibaba, "Wan: Open and Advanced Large-Scale Video Generative Models", 2025 (github.com/Wan-Video/Wan2.1,
  Apache-2.0).
- LTX-2.5 (`src/models/ltx/`): Lightricks (github.com/Lightricks/LTX-2, code Apache-2.0; weights LTX-2.x Community
  License Agreement). Its text encoder is a Gemma 4 12B (Google; `kernels/gemma4.cu`), whose layers follow the
  published configuration and ComfyUI's implementation of them. What its diffusion model (`kernels/ltx.cu`) and
  its video VAE and latent upscaler (`kernels/ltx_vae.cu`) compute follows the authors' code. The VAE's window attention is neighborhood
  attention: Ali Hassani, Steven Walton, Jiachen Li, Shen Li, Humphrey Shi, "Neighborhood Attention Transformer", 2023
  (github.com/SHI-Labs/NATTEN), whose rule for windows at the edges it keeps.
  Its sound VAE's two vocoders are of BigVGAN's design (above); both models run it from `src/models/sound.rs` and
  `kernels/sound.cu`.

## The language models

- Qwen3 (`src/models/qwen3/`, the text encoder of FLUX.2 Klein and Z-Image): Qwen Team, An Yang, Anfeng Li, Baosong Yang, Beichen Zhang,
  Binyuan Hui et al., "Qwen3 Technical Report", 2025 (github.com/QwenLM/Qwen3).
- Qwen3-VL (`src/models/qwen3/`, the text encoder of Krea 2, Qwen-Image 2.1, Ideogram 4.6 and MiniMax-H3-Image): Qwen Team, Shuai
  Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen et al., "Qwen3-VL Technical Report", 2025
  (github.com/QwenLM/Qwen3-VL, Apache-2.0).
- Qwen3.5 (`src/models/qwen35/`, MOSS-Image's text encoder and the prompt expanders): Qwen Team, "Qwen3.5: Towards
  Native Multimodal Agents", 2026. Its chat format (`chat.rs`: the turns, thinking, tool calls and reasoning effort)
  follows the chat template released with its weights. Its linear-attention layers are Gated DeltaNet: Songlin Yang,
  Jan Kautz, Ali Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", 2024.

## Video files

- `src/video/nvenc.rs` calls the video encoder in NVIDIA's driver by the structures' layouts, identifiers and values in
  NVIDIA's nvEncodeAPI.h (Video Codec SDK 13.0; its licence: `licences/nvEncodeAPI.txt`).
- `src/video/nvdec.rs` calls the video decoder in NVIDIA's driver in the same way, after NVIDIA's nvcuvid.h and
  cuviddec.h (under the same licence).
- Sound is encoded by the `oxideav-aac` crate (Karpelès Lab, MIT).
- MP3, FLAC, Ogg Vorbis and AAC files are read by the `symphonia` crates (Philip Deljanov and contributors, MPL-2.0;
  github.com/pdeljanov/Symphonia).
- The app plays videos with the `oxideav-h264` crate (Karpelès Lab, MIT), and their sound with `symphonia`'s AAC decoder
  and `cpal` (the RustAudio developers, Apache-2.0).

## Compatibility with ComfyUI

So that a graph, a LoRA or a quantised file made for ComfyUI (comfyanonymous and contributors, GPL-3.0) gives the same
result here, the engine follows it for:

- the latent preview's RGB factors for the FLUX.2 (`kernels/moss.cu`), FLUX.1 (`kernels/zimage.cu`), Wan 2.1
  (`kernels/krea2.cu`), Qwen-Image 2.1 (`kernels/qi21.cu`) and MiniMax-H3-Image (`src/models/minimax/sampler.rs`)
  latents;
- merging a LoRA into a quantised layer (`src/models/lora.rs`: dequantized, merged, and requantized or kept in bf16);
- the quantised formats' tags and settings (`src/models/linear.rs`, `src/formats.rs`: `comfy_quant`, and
  `attn.comfy_attention.config` in `src/models/qi21/dit.rs`), and the formats of comfy-kitchen (Comfy-Org, Apache-2.0)
  that those files hold, int8 convrot among them, read and computed as it computes them;
- scaling an image to a number of megapixels (`src/resize.rs`, `megapixel_size`, `scale_to_megapixels`);
- Krea 2's reference images and its circular padding of odd-sided latents (`src/models/krea2/dit.rs`, and the same
  padding in `src/models/zimage/dit.rs` and `src/models/tiles.rs`);
- inpainting (`src/mask.rs`: the masked pixels greyed out and the mask grown before encoding, and the latent kept
  outside the mask while sampling);
- a control's start and end over the steps (`src/models/moss/sampler.rs`);
- MOSS-Image's edit references (`src/models/moss/dit.rs`, `reference_kv`: at timestep 0, attending only to each other,
  their keys and values computed once for every block);
- SeedVR2's lab colour correction (`src/models/seedvr2/color.rs`: the wavelet correction, then the CIELAB a and b
  matched by histogram and the lightness mixed 0.8 to 0.2), and its attention windows run in groups of equal length
  (`src/models/seedvr2/dit.rs`);
- the images Qwen3-VL sees (`src/models/qwen3/vision.rs`: shrunk by area to about 384 x 384, then scaled bilinearly
  to multiples of 32);
- FLUX.2's query and key norms' epsilon (`src/models/flux2/dit.rs`, `QK_EPS`: bf16's machine epsilon).
