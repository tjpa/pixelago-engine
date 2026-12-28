//! The model files Pixelago knows where to get: for each loader input that names a file, the files the engine runs, each
//! pinned to a revision of its Hugging Face repository, with its size and SHA-256 (the repository's own LFS checksum),
//! so a fetched file is known to be the one the engine was checked with. Every file the built-in templates name is here.
//!
//! Pixelago fetches them itself, but for those of a gated repository (`Download::gated`): Hugging Face gives these only
//! to a person who signed in and accepted the model's licence there, so the app links the repository's page and the file instead.
//!
//! A file not listed here can still be used: put in the models folder by hand, the engine reads its header and runs
//! it when its format is one it knows.

/// A Hugging Face repository, at the commit its files are pinned to.
struct Repo {
    name: &'static str,
    rev: &'static str,
    /// Its files need a sign-in there, and its licence accepted.
    gated: bool,
}

/// A file to fetch.
#[derive(Debug, PartialEq, Eq)]
pub struct Download {
    /// Its path inside the models folder, as nodes name it ("vae/flux2-vae_small.safetensors").
    pub file: &'static str,
    /// What sets it apart from the other files for the same input ("base", "small").
    pub label: &'static str,
    pub repo: &'static str,
    /// The repository's commit the file is pinned to.
    pub rev: &'static str,
    /// Its path inside the repository, which may keep its files in other folders than the models folder does.
    pub path: &'static str,
    /// Hugging Face gives it only to a person signed in who accepted its licence: Pixelago cannot fetch it.
    pub gated: bool,
    pub size: u64,
    pub sha256: &'static str,
}

impl Download {
    /// Where it is fetched from (a gated one: by a browser signed in to Hugging Face).
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.rev, self.path
        )
    }

    /// Its repository's page (with its licence, and where a gated one is accepted).
    pub fn page(&self) -> String {
        format!("https://huggingface.co/{}", self.repo)
    }

    /// Its file name, without the folder.
    pub fn name(&self) -> &'static str {
        self.file.rsplit('/').next().unwrap_or(self.file)
    }
}

const MOSS: Repo = Repo {
    name: "Comfy-Org/MOSS-Image",
    rev: "2929efe3cdd506c0a430bcfca70a9a8d805cc095",
    gated: false,
};
const MINIMAX: Repo = Repo {
    name: "Comfy-Org/MiniMax-H3-Image",
    rev: "89c635085f539d03ad35485ed542c5a286e3c6d6",
    gated: false,
};
const MINIMAX_VIDEO: Repo = Repo {
    name: "Comfy-Org/MiniMax-H3",
    rev: "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
    gated: false,
};
const QWEN35: Repo = Repo {
    name: "Comfy-Org/Qwen3.5",
    rev: "a3f61d217d07c6936174625ce5d06e6079e9393e",
    gated: false,
};
const ZIMAGE: Repo = Repo {
    name: "Comfy-Org/Z-Image-Turbo",
    rev: "6fc90a3b1b653e935a0d175e260736de25b84df5",
    gated: false,
};
const KLEIN4: Repo = Repo {
    name: "black-forest-labs/FLUX.2-klein-4b-fp8",
    rev: "5b4408e59397a4a37ccb46afe426d8ed86379441",
    gated: false,
};
const KLEIN9: Repo = Repo {
    name: "black-forest-labs/FLUX.2-klein-9b-fp8",
    rev: "4d7225e69b516f7dc74779d1f6602abbe6ab4647",
    gated: true,
};
const KLEIN9_TEXT: Repo = Repo {
    name: "Comfy-Org/Flux-2-Klein-9B",
    rev: "1138ce884c8e977cdacacbe779784fec4426bb3f",
    gated: false,
};
const KREA2: Repo = Repo {
    name: "Comfy-Org/Krea-2",
    rev: "588feaf955b08b9ac4723eeb751752ab045dba71",
    gated: false,
};
const QWEN_IMAGE: Repo = Repo {
    name: "Comfy-Org/Qwen-Image-2.1",
    rev: "aacf31a6d48e707f352ecba714cee0680da3479b",
    gated: false,
};
const IDEOGRAM: Repo = Repo {
    name: "ideogram-ai/Ideogram-4.6-dev-Comfy",
    rev: "d93b2476272e07ca999f8931ed950b7d8691c2ac",
    gated: true,
};
const IDEOGRAM_GPTQ: Repo = Repo {
    name: "tjpa/Ideogram-4.6-dev-int8-GPTQ",
    rev: "c4eeb412bf1e7dda55599e761bfc96f63371f13c",
    gated: false,
};
const SEEDVR2: Repo = Repo {
    name: "Comfy-Org/SeedVR2",
    rev: "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce",
    gated: false,
};

// (its listing hides its checksums: they are of the files as downloaded, whose sizes are the listing's)
const LTX: Repo = Repo {
    name: "Lightricks/LTX-2.5",
    rev: "69ecadd4932572caf956135d41cbcdbd697aa442",
    gated: true,
};

/// The file of `repo` at `path`, which goes at `file` in the models folder.
const fn at(
    repo: Repo,
    path: &'static str,
    file: &'static str,
    label: &'static str,
    size: u64,
    sha256: &'static str,
) -> Download {
    Download {
        file,
        label,
        repo: repo.name,
        rev: repo.rev,
        path,
        gated: repo.gated,
        size,
        sha256,
    }
}

/// The file of `repo` at the same path as in the models folder.
const fn same(repo: Repo, file: &'static str, label: &'static str, size: u64, sha256: &'static str) -> Download {
    at(repo, file, file, label, size, sha256)
}

/// (node type, model family as the engine reads it from the files, files that can stand in for one another there: the
/// one to start with first). A type and family has an entry for each use: a prompt writer's file is no choice in place
/// of another's, though both are of one family.
pub const FILES: &[(&str, &str, &[Download])] = &[
    (
        "LoadTextEncoder",
        "MOSS-Image|Qwen3.5",
        &[same(
            MOSS,
            "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
            "Qwen3.5 9B, int8",
            9_748_121_532,
            "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a",
        )],
    ),
    (
        "LoadDiffusionModel",
        "MOSS-Image",
        &[
            same(
                MOSS,
                "diffusion_models/moss_image_base_int8_convrot.safetensors",
                "base, int8",
                5_413_698_958,
                "f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f",
            ),
            same(
                MOSS,
                "diffusion_models/moss_image_sft_int8_convrot.safetensors",
                "SFT, int8",
                5_413_698_958,
                "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f",
            ),
        ],
    ),
    (
        "LoadVAE",
        "FLUX.2",
        &[
            same(
                MOSS,
                "vae/flux2-vae_small.safetensors",
                "small decoder",
                249_521_340,
                "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b",
            ),
            same(
                MOSS,
                "vae/flux2-vae.safetensors",
                "full decoder",
                336_211_292,
                "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
            ),
        ],
    ),
    (
        "Lora",
        "MOSS-Image",
        &[
            same(
                MOSS,
                "loras/moss_image_color_depth_control.safetensors",
                "colour/depth control",
                313_063_368,
                "e5c0c3efd05e4269207a39de6005798f14c90c6687c89c54eaffe4b76c43a763",
            ),
            same(
                MOSS,
                "loras/moss_image_edit_lora_rank_64_bf16.safetensors",
                "editing",
                297_382_216,
                "17a48b8c605dcffdedb92a2b887d18cf316505be90802717669fb6556098dcdf",
            ),
        ],
    ),
    (
        "LoadTextEncoder",
        "MiniMax-H3",
        &[same(
            MINIMAX,
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "Qwen3-VL 32B, int8",
            27_141_342_152,
            "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
        )],
    ),
    (
        "LoadDiffusionModel",
        "MiniMax-H3",
        &[same(
            MINIMAX,
            "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
            "pruned, int8",
            20_979_314_802,
            "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622",
        )],
    ),
    (
        "LoadVAE",
        "MiniMax-H3",
        &[same(
            MINIMAX,
            "vae/minimax_h3_image_vae_fp16.safetensors",
            "fp16",
            1_168_505_312,
            "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af",
        )],
    ),
    (
        "LoadDiffusionModel",
        "MiniMax-H3 Video",
        &[
            same(
                MINIMAX_VIDEO,
                "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "from a prompt or frames, pruned, int8",
                20_970_379_616,
                "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
            ),
            same(
                MINIMAX_VIDEO,
                "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "from reference images, pruned, int8",
                20_970_379_616,
                "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
            ),
        ],
    ),
    (
        "Lora",
        "MiniMax-H3 Video",
        &[same(
            MINIMAX_VIDEO,
            "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "turbo, 4 to 8 steps",
            1_956_193_000,
            "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e",
        )],
    ),
    (
        "LoadVAE",
        "MiniMax-H3 Video",
        &[
            same(
                MINIMAX_VIDEO,
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                "int8",
                2_811_065_184,
                "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
            ),
            same(
                MINIMAX_VIDEO,
                "vae/minimax_h3_video_vae_fp16.safetensors",
                "fp16",
                5_207_808_496,
                "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
            ),
        ],
    ),
    (
        "LoadVAE",
        "MiniMax-H3 Audio",
        &[same(
            MINIMAX_VIDEO,
            "vae/minimax_h3_audio_vae_fp32.safetensors",
            "fp32",
            605_254_808,
            "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        )],
    ),
    (
        "LoadTextEncoder",
        "Qwen3.5",
        &[same(
            MINIMAX,
            "text_encoders/qwen3.8_27b_minimax_h3_image_pe_w4a8_gptq.safetensors",
            "MiniMax-H3's prompt expander, 27B, w4a8",
            17_286_101_484,
            "296e29695661323009f220a52eef0f58e981400b4c324fc8e8a19f46cdbf0fac",
        )],
    ),
    (
        "LoadTextEncoder",
        "Qwen3.5",
        &[same(
            QWEN35,
            "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
            "Qwen3.5 9B, w4a8",
            7_343_591_088,
            "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c",
        )],
    ),
    (
        "LoadTextEncoder",
        "Qwen3 4B",
        &[at(
            ZIMAGE,
            "split_files/text_encoders/qwen_3_4b.safetensors",
            "text_encoders/qwen_3_4b.safetensors",
            "Qwen3 4B, bf16",
            8_044_982_048,
            "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a",
        )],
    ),
    (
        "LoadDiffusionModel",
        "Z-Image",
        &[at(
            ZIMAGE,
            "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
            "diffusion_models/z_image_turbo_int8_convrot.safetensors",
            "Turbo, int8",
            6_201_001_296,
            "be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635",
        )],
    ),
    (
        "LoadVAE",
        "FLUX.1",
        &[at(
            ZIMAGE,
            "split_files/vae/ae.safetensors",
            "vae/ae.safetensors",
            "full precision",
            335_304_388,
            "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
        )],
    ),
    (
        "LoadDiffusionModel",
        "FLUX.2 Klein 4B",
        &[at(
            KLEIN4,
            "flux-2-klein-4b-fp8.safetensors",
            "diffusion_models/flux-2-klein-4b-fp8.safetensors",
            "4B, fp8",
            4_070_624_520,
            "97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6",
        )],
    ),
    (
        "LoadDiffusionModel",
        "FLUX.2 Klein",
        &[at(
            KLEIN9,
            "flux-2-klein-9b-fp8.safetensors",
            "diffusion_models/flux-2-klein-9b-fp8.safetensors",
            "9B, fp8",
            9_433_061_528,
            "865ba09f5b4c3cbd3468a4bd3acb9fcb2f8740c54317482f0bcd4ed1d3655cee",
        )],
    ),
    (
        "LoadTextEncoder",
        "FLUX.2 Klein",
        &[at(
            KLEIN9_TEXT,
            "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
            "text_encoders/qwen_3_8b_fp8mixed.safetensors",
            "Qwen3 8B, fp8",
            8_664_848_742,
            "abad16806e0cbabc54e0325d6565847443fe396d5f0be38bb3cd3fe75a1201d6",
        )],
    ),
    (
        "LoadTextEncoder",
        "Krea 2",
        &[same(
            KREA2,
            "text_encoders/qwen3vl_4b_bf16.safetensors",
            "Qwen3-VL 4B, bf16",
            8_875_719_384,
            "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34",
        )],
    ),
    (
        "LoadDiffusionModel",
        "Krea 2",
        &[same(
            KREA2,
            "diffusion_models/krea2_turbo_int8_convrot.safetensors",
            "Turbo, int8",
            13_492_686_496,
            "8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1",
        )],
    ),
    (
        "LoadVAE",
        "Wan 2.1",
        &[same(
            KREA2,
            "vae/qwen_image_vae.safetensors",
            "full precision",
            253_806_246,
            "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
        )],
    ),
    (
        "Lora",
        "Krea 2",
        &[same(
            KREA2,
            "loras/krea2_style_reference.safetensors",
            "style reference",
            457_111_760,
            "f50df5a9e62e4be8aa926a63dd5bb1a64770c4004f763c1208007ae13daa82b8",
        )],
    ),
    (
        "LoadTextEncoder",
        "Qwen-Image 2.1|Ideogram 4.6",
        &[same(
            QWEN_IMAGE,
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            "Qwen3-VL 8B, int8",
            9_350_798_360,
            "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
        )],
    ),
    (
        "LoadDiffusionModel",
        "Qwen-Image 2.1",
        &[same(
            QWEN_IMAGE,
            "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
            "Turbo, int8",
            7_256_787_829,
            "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c",
        )],
    ),
    (
        "LoadDiffusionModel",
        "Qwen-Image 2.1",
        &[same(
            QWEN_IMAGE,
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
            "full model, int8",
            7_256_783_064,
            "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d",
        )],
    ),
    (
        "LoadVAE",
        "Qwen-Image 2.1",
        &[same(
            QWEN_IMAGE,
            "vae/qwen_image_2.1_vae_bf16.safetensors",
            "bf16",
            675_509_688,
            "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
        )],
    ),
    (
        "LoadTextEncoder",
        "MOSS-Image|Qwen3.5",
        &[same(
            QWEN_IMAGE,
            "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors",
            "Qwen-Image's prompt expander, int8",
            9_471_072_252,
            "9182abae56fe05459840a86d22abd21f972061c92fce032630af680c8c5178d3",
        )],
    ),
    (
        "LoadTextEncoder",
        "MOSS-Image|Qwen3.5",
        &[same(
            QWEN_IMAGE,
            "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors",
            "Qwen-Image's instruction expander, int8",
            9_471_072_252,
            "32707d01b427e488af252b95c551989aad59f9fec611a694f5db6bde7f0f1f6c",
        )],
    ),
    (
        "LoadDiffusionModel",
        "Ideogram 4.6",
        &[
            at(
                IDEOGRAM_GPTQ,
                "ideogram_4.6_int8_convrot_gptq.safetensors",
                "diffusion_models/ideogram_4.6_int8_convrot_gptq.safetensors",
                "int8, GPTQ",
                9_906_560_424,
                "b49557581e13858ef0ec0ca3901d9857351234b68b1809dc829862564cb3b52e",
            ),
            same(
                IDEOGRAM,
                "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
                "Ideogram's int8",
                9_588_217_306,
                "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af",
            ),
        ],
    ),
    (
        "Lora",
        "Ideogram 4.6",
        &[same(
            IDEOGRAM,
            "loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
            "magic prompt",
            840_052_936,
            "6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0",
        )],
    ),
    (
        "LoadDiffusionModel",
        "SeedVR2",
        &[same(
            SEEDVR2,
            "diffusion_models/seedvr2_7b_int8_convrot.safetensors",
            "7B, int8",
            8_334_897_976,
            "5aa0d25fc9d35e449b659d0c9a5dcb22e2a4fa04032101b95a39da42b32c1be6",
        )],
    ),
    (
        "LoadVAE",
        "SeedVR2",
        &[same(
            SEEDVR2,
            "vae/seedvr2_ema_vae_fp16.safetensors",
            "fp16",
            501_324_814,
            "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
        )],
    ),
    (
        "LoadTextEncoder",
        "LTX-2.5",
        &[same(
            LTX,
            "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
            "Gemma 4 12B, int8",
            15_372_969_374,
            "6ce688a0aa98a5fa36a9f1e6c3f42152a498cc2b53ee8c15674c64244f91487f",
        )],
    ),
    (
        "LoadDiffusionModel",
        "LTX-2.5",
        &[same(
            LTX,
            "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
            "distilled, int8",
            21_504_034_224,
            "c4279eeff115cbeaca494bd2183e7d768c38fe85a184dc6afbb7159157c44334",
        )],
    ),
    (
        "LoadVAE",
        "LTX-2.5",
        &[same(
            LTX,
            "vae/ltx-2.5-video-vae-bf16.safetensors",
            "bf16",
            1_472_223_346,
            "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3",
        )],
    ),
    (
        "LoadVAE",
        "LTX-2.5 Audio",
        &[same(
            LTX,
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "bf16",
            364_866_540,
            "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
        )],
    ),
    (
        "LoadLatentUpscaler",
        "MiniMax-H3 Video",
        &[same(
            MINIMAX_VIDEO,
            "latent_upscale_models/minimax_h3_latent_upscaler_3d_v1_bf16.safetensors",
            "any size, bf16",
            690_592_992,
            "4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6",
        )],
    ),
    (
        "LoadLatentUpscaler",
        "LTX-2.5",
        &[same(
            LTX,
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "twice the size, bf16",
            995_778_752,
            "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
        )],
    ),
    (
        "SuggestLength",
        "LTX-2.5",
        &[same(
            LTX,
            "model_patches/ltx-2.5-duration-head-bf16.safetensors",
            "duration, bf16",
            3_843_690,
            "2ec71e4206ed365d015f00c05a48caccfb0ee862986809d06ae376c09f5d9190",
        )],
    ),
];

/// The files that can stand in for the listed file at `file`, itself among them (none: not a listed file).
pub fn alternatives(file: &str) -> &'static [Download] {
    FILES
        .iter()
        .find(|(_, _, fs)| fs.iter().any(|d| d.file == file))
        .map_or(&[], |(_, _, fs)| fs)
}

/// The node type and model family a listed file is for.
pub fn listed_for(file: &str) -> Option<(&'static str, &'static str)> {
    FILES
        .iter()
        .find(|(_, _, fs)| fs.iter().any(|d| d.file == file))
        .map(|(k, f, _)| (*k, *f))
}

/// The listed file at `file` (a path inside the models folder), if any.
pub fn known(file: &str) -> Option<&'static Download> {
    FILES.iter().flat_map(|(_, _, f)| f.iter()).find(|d| d.file == file)
}

/// The listed file at `file`, if Pixelago can fetch it itself (it is not gated).
pub fn fetchable(file: &str) -> Option<&'static Download> {
    known(file).filter(|d| !d.gated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_file_is_whole_and_in_its_folder() {
        let mut seen = std::collections::HashSet::new();
        for (kind, family, files) in FILES {
            assert!(!files.is_empty(), "{kind} {family}");
            let folder = match *kind {
                "LoadTextEncoder" => "text_encoders/",
                "LoadDiffusionModel" => "diffusion_models/",
                "LoadVAE" => "vae/",
                "Lora" => "loras/",
                "LoadLatentUpscaler" => "latent_upscale_models/",
                "SuggestLength" => "model_patches/",
                k => panic!("{k} loads no file"),
            };
            for d in *files {
                assert!(crate::plain_name(d.file) && d.file.starts_with(folder), "{}", d.file);
                assert!(seen.insert(d.file), "{} is listed twice", d.file);
                // (a browser saves it under its name in the repository, which must be the one nodes give it)
                assert_eq!(d.path.rsplit('/').next(), Some(d.name()), "{}", d.file);
                assert_eq!(d.rev.len(), 40, "{}", d.file);
                assert_eq!(d.sha256.len(), 64, "{}", d.file);
                assert!(d.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{}", d.file);
                assert!(d.size > 0);
                assert_eq!(known(d.file), Some(d));
                assert_eq!(alternatives(d.file), *files);
                assert_eq!(listed_for(d.file), Some((*kind, *family)));
            }
        }
        assert!(known("vae/none.safetensors").is_none());
        assert!(alternatives("vae/none.safetensors").is_empty());
    }

    #[test]
    fn a_file_comes_from_its_place_in_the_repository() {
        let url = |f: &str| known(f).unwrap().url();
        assert_eq!(
            url("vae/flux2-vae_small.safetensors"),
            "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/2929efe3cdd506c0a430bcfca70a9a8d805cc095/vae/flux2-vae_small.safetensors"
        );
        assert_eq!(
            url("vae/ae.safetensors"),
            "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/6fc90a3b1b653e935a0d175e260736de25b84df5/split_files/vae/ae.safetensors"
        );
        assert_eq!(
            url("diffusion_models/flux-2-klein-4b-fp8.safetensors"),
            "https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/5b4408e59397a4a37ccb46afe426d8ed86379441/flux-2-klein-4b-fp8.safetensors"
        );
    }

    #[test]
    fn a_gated_file_is_known_but_not_fetched() {
        let f = "diffusion_models/flux-2-klein-9b-fp8.safetensors";
        assert!(fetchable(f).is_none());
        assert_eq!(
            known(f).unwrap().page(),
            "https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8"
        );
        assert!(fetchable("text_encoders/qwen_3_8b_fp8mixed.safetensors").is_some());
    }

    #[test]
    fn files_for_different_uses_are_no_choice_for_one_another() {
        let one = |f: &str| assert_eq!(alternatives(f).len(), 1, "{f}");
        one("text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors");
        one("diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors");
        assert_eq!(alternatives("vae/flux2-vae.safetensors").len(), 2);
    }
}
