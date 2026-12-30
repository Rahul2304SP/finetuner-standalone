// TASK-271: the family table (one data table, easy to extend) and the "is this a part, not a model" rules.
// A family says what a model is, which recipe trains it (null = none in v1) and, when there is no recipe, which trainer it would use.
//   recipe  : a recipe id from recipes.mjs, or null
//   trainer : the name shown when there is no recipe ("needs-trainer"); also the trainer NAME of a recipe-less family
//   why     : set when the family can never be trained here ("not-supported" with this reason)
//   moe     : a mixture-of-experts chat model (the v1 text recipe is for dense models)
// info (built by the registry from the headers): { format: "gguf"|"safetensors"|"folder", arch, name, rel, dir, keys, shapes, paramsB, hint, dominant, configType }
// name = lower-case file (or folder) name, rel = lower-case path under its root with forward slashes.

export const TEXT_RECIPE = "llm-lora";

// ---- chat models: by GGUF general.architecture, or by a folder's config.json model_type ----
export const CHAT_FAMILIES = [
  { id: "qwen35", label: "Qwen3.5 / 3.6 / 3.8 (dense)", gguf: ["qwen35"], hf: ["qwen3_5", "qwen3_5_text"], recipe: TEXT_RECIPE, vision: true },
  { id: "qwen35moe", label: "Qwen3.5 / 3.6 (mixture of experts)", gguf: ["qwen35moe"], hf: ["qwen3_5_moe"], recipe: null, moe: true, trainer: "an MoE-capable LLM trainer (Unsloth MoE), not installed", vision: true },
  { id: "qwen3moe", label: "Qwen3 (mixture of experts)", gguf: ["qwen3moe"], hf: ["qwen3_moe"], recipe: null, moe: true, trainer: "an MoE-capable LLM trainer (Unsloth MoE), not installed" },
  { id: "qwen3next", label: "Qwen3-Next (80B mixture of experts)", gguf: ["qwen3next"], hf: ["qwen3_next"], recipe: null, moe: true, why: "too big to train on a 32 GB card" },
  { id: "qwen3vl", label: "Qwen3-VL", gguf: ["qwen3vl", "qwen3vlmoe"], hf: ["qwen3_vl", "qwen3_vl_moe"], recipe: TEXT_RECIPE, vision: true },
  { id: "gemma3", label: "Gemma 3", gguf: ["gemma3"], hf: ["gemma3", "gemma3_text"], recipe: TEXT_RECIPE, vision: true },
  { id: "gemma4", label: "Gemma 4", gguf: ["gemma4", "gemma3n"], hf: ["gemma4", "gemma4_text", "gemma3n"], recipe: TEXT_RECIPE, vision: true },
  { id: "deepseek2", label: "GLM-4.7 Flash (DeepSeek-2 style, mixture of experts)", gguf: ["deepseek2", "glm4moe", "glm4_moe"], hf: ["deepseek_v2", "glm4_moe"], recipe: null, moe: true, trainer: "an MoE-capable LLM trainer (Unsloth MoE), not installed" },
  { id: "gpt-oss", label: "gpt-oss (mixture of experts)", gguf: ["gpt-oss", "gptoss"], hf: ["gpt_oss"], recipe: null, moe: true, trainer: "an MoE-capable LLM trainer (Unsloth MoE), not installed" },
  { id: "seed_oss", label: "Seed-OSS", gguf: ["seed_oss"], hf: ["seed_oss"], recipe: TEXT_RECIPE },
  { id: "nemotron_h_moe", label: "Nemotron-H (mixture of experts)", gguf: ["nemotron_h_moe", "nemotron_h"], hf: ["nemotron_h"], recipe: null, moe: true, trainer: "an MoE-capable LLM trainer (Unsloth MoE), not installed" },
  { id: "muse-glimmer", label: "Muse-Glimmer", gguf: ["muse-glimmer", "muse_glimmer"], hf: ["muse_glimmer"], recipe: null, trainer: "a trainer for the Muse-Glimmer architecture (none tested)" },
  { id: "qwen3", label: "Qwen3 / Qwen2.5 (dense)", gguf: ["qwen3", "qwen2"], hf: ["qwen3", "qwen2"], recipe: TEXT_RECIPE },
  { id: "llama", label: "Llama / Mistral (dense)", gguf: ["llama", "mistral3", "mistral"], hf: ["llama", "mistral", "mistral3"], recipe: TEXT_RECIPE },
];

// GGUF architectures that are not chat models
export const GGUF_NON_CHAT = new Set(["clip", "audiocpp", "flux", "qwen_image21", "qwen_image", "t5encoder", "bert", "nomic-bert"]);
// folder config.json model types that are helper models, not training targets
export const HF_HELPER_TYPES = new Set(["bert", "xlm-roberta", "roberta", "wav2vec2", "clap", "clip", "siglip", "whisper", "mulan", "muq", "t5", "umt5"]);

export const chatFamilyOf = (info) => {
  if (info.format === "gguf") return CHAT_FAMILIES.find((f) => f.gguf.includes(String(info.arch || "").toLowerCase())) || null;
  const t = String(info.configType || "").toLowerCase();
  return CHAT_FAMILIES.find((f) => f.hf.includes(t)) || null;
};

// ---- image / video / audio models (by tensor names, then file names) ----
const hasKey = (info, re) => Array.isArray(info.keys) && info.keys.some((k) => re.test(k));
const shapeOf = (info, re) => { for (const [k, v] of Object.entries(info.shapes || {})) if (re.test(k)) return v; return null; };

// Order matters: the first row whose test passes wins.
export const MEDIA_FAMILIES = [
  { id: "sdxl", label: "Stable Diffusion XL", kind: "image", recipe: "sdxl-lora", test: (i) => hasKey(i, /^conditioner\.embedders\.1\./) || hasKey(i, /(^|\.)label_emb\./) || /(^|[^a-z])sdxl|realvis|lustifysdxl/.test(i.name) },
  { id: "krea2", label: "Krea 2", kind: "image", recipe: "krea2-lora", test: (i) => hasKey(i, /(^|\.)txtfusion\.refiner_blocks\./) || /krea.?2/.test(i.name) },
  { id: "flux1-kontext", label: "FLUX.1 Kontext", kind: "image", recipe: null, trainer: "ai-toolkit or musubi-tuner (FLUX Kontext), not installed", test: (i) => /kontext/.test(i.name) },
  { id: "flux2", label: "FLUX.2", kind: "image", recipe: null, trainer: "OneTrainer (it ships a FLUX.2 LoRA preset; v1 has no recipe for it yet)", test: (i) => /flux.?2/.test(i.name) || (hasKey(i, /^double_blocks\./) && (shapeOf(i, /img_in\.weight$/) || [])[0] === 6144) },
  { id: "qwen-image", label: "Qwen-Image", kind: "image", recipe: null, trainer: "OneTrainer (it ships a Qwen LoRA preset; v1 has no recipe for it yet)", test: (i) => /qwen.?image/.test(i.name) || i.arch === "qwen_image21" || i.arch === "qwen_image" },
  // video: Wan 2.2 first by file name (the variants share tensor names), then by the patch embedding's shape
  { id: "wan22-i2v-14b", label: "Wan 2.2 Image-to-Video 14B", kind: "video", recipe: "wan22-i2v-lora", pair: true, test: (i) => /wan2\.2_i2v_(high|low)_noise_14b/.test(i.name) },
  { id: "wan22-ti2v-5b", label: "Wan 2.2 Text/Image-to-Video 5B", kind: "video", recipe: null, trainer: "musubi-tuner (Wan 2.2 5B task; v1 has no recipe for it yet)", test: (i) => /wan2\.2_ti2v_5b/.test(i.name) },
  { id: "wan22-fun-5b", label: "Wan 2.2 Fun Control 5B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", test: (i) => /wan2\.2_fun_control_5b/.test(i.name) },
  { id: "wan22-fun-control", label: "Wan 2.2 Fun Control 14B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", pair: true, test: (i) => /wan2\.2_fun_control_(high|low)_noise_14b/.test(i.name) },
  { id: "wan22-fun-camera", label: "Wan 2.2 Fun Camera 14B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", pair: true, test: (i) => /wan2\.2_fun_camera/.test(i.name) },
  { id: "wan22-vace", label: "Wan 2.2 Fun VACE 14B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", pair: true, test: (i) => /wan2\.2_fun_vace/.test(i.name) },
  { id: "wan22-s2v", label: "Wan 2.2 Speech-to-Video 14B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", test: (i) => /wan2\.2_s2v/.test(i.name) },
  { id: "wan-animate", label: "Wan Animate 2", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", test: (i) => /wan_animate/.test(i.name) },
  { id: "wan22-bernini", label: "Wan 2.2 Bernini", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", pair: true, test: (i) => /wan2\.2_bernini/.test(i.name) },
  { id: "wan22-dancer", label: "Wan 2.2 Dancer 14B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", test: (i) => /wan2\.2_dancer/.test(i.name) },
  { id: "wan21-i2v-14b", label: "Wan 2.1 Image-to-Video 14B", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", test: (i) => /wan2\.1_i2v/.test(i.name) },
  { id: "wan-nsfw-14b", label: "Wan 14B (NSFW-API fine-tune)", kind: "video", recipe: null, trainer: "musubi-tuner (v1 has no recipe for it yet)", test: (i) => /nsfw_wan/.test(i.name) },
  { id: "ltx25", label: "LTX-2.5", kind: "video", recipe: null, trainer: "the LTX-2 trainer (ltx-trainer), not installed", test: (i) => /ltx-?2/.test(i.name) || hasKey(i, /audio_embeddings_connector/) },
  { id: "minimax-h3", label: "MiniMax H3", kind: "video", recipe: null, why: "no open trainer found for MiniMax H3 (skipped by the owner 26-Nov)", test: (i) => /minimax.?h3/.test(i.name) || /minimax-h3/.test(i.rel) || hasKey(i, /^audio_patch_proj\./) },
  // audio
  { id: "ace-step", label: "ACE-Step 1.5", kind: "audio", recipe: "ace-lora", test: (i) => i.format === "folder" && /(^|\/)acestep-v15-[a-z-]+$/.test(i.rel) },
  { id: "ace-step-gguf", label: "ACE-Step 1.5 (audio.cpp GGUF)", kind: "audio", recipe: null, trainer: "ACE-Step trainer (train the ACE-Step checkpoint entry instead)", test: (i) => i.arch === "audiocpp" && /ace-?step/.test(i.name + i.rel) },
  { id: "seedvc-voice", label: "Trained voice (Seed-VC)", kind: "audio", recipe: null, why: "a voice is trained from the chat (train_voice); the portal has no recipe for it yet", test: (i) => i.format === "voice" },
  { id: "audiocpp", label: "audio.cpp model (GGUF)", kind: "audio", recipe: null, why: "an audio.cpp GGUF is a run-only copy; there is no trainer for it", test: (i) => i.arch === "audiocpp" },
];

export const UNKNOWN_FAMILY = Object.freeze({ id: "unknown", label: "Unknown", kind: null, recipe: null, why: "no recipe for this model yet" });

// Which kind (llm/image/video/audio) an unknown model is shown under: the root it was found in
export const mediaFamilyOf = (info) => MEDIA_FAMILIES.find((f) => { try { return f.test(info); } catch { return false; } }) || null;

// ---- parts: never dropdown entries ----
const PART_DIRS = [
  [/(^|\/)vae(\/|$)/, "vae"], [/(^|\/)(text_encoders?|clip|clip_vision|t5)(\/|$)/, "text-encoder"], [/(^|\/)loras?(\/|$)/, "lora"],
  [/(^|\/)(upscale_models|latent_upscale_models)(\/|$)/, "upscaler"], [/(^|\/)face(\/|$)/, "face"], [/(^|\/)controlnet(\/|$)/, "controlnet"],
  [/(^|\/)trainable weights(\/|$)/, "trainable-copy"],
];
const PART_NAMES = [
  [/seedvr|upscal|4x-|esrgan/, "upscaler"], [/(^|[^a-z])sam\d|segment/, "segmenter"], [/(^|[_-])vae([_.-]|$)|^ae\.safetensors$/, "vae"],
  [/clip_l|clip_g|clip_vision|siglip|t5xxl|umt5|text_encoder|qwen3vl_\d+b|mistral_3_small|gemma\d?[-_]?\w*[-_]with-proj|gemma\d_e\d?b/, "text-encoder"],
  [/adaface|glintr|hyperswap|inswapper|face/, "face"], [/^mmproj/, "mmproj"],
  [/muq|mulan|xlm-roberta|wav2vec|clap|panns|demucs|roformer|dereverb|beat_this|bge-|embedding|parakeet|asr|kokoro|acestep-5hz-lm|^(decoder|encoder|vocoder|quantizer)\./, "helper"],
];
export function partKindOf(info) {
  for (const [re, kind] of PART_DIRS) if (re.test(info.rel)) return kind;
  if (info.loraLike) return "lora";
  for (const [re, kind] of PART_NAMES) if (re.test(info.name)) return kind;
  return null;
}
export const PART_KINDS = ["lora", "vae", "text-encoder", "upscaler", "segmenter", "face", "controlnet", "mmproj", "trainable-copy", "helper"];
