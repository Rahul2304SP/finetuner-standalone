// The four ways of teaching a writing model you have, and what the full ones take on a card. The page and the server
// both read this.
export const TECHNIQUES = [
  ["lora", "LoRA add-on", "The model's own weights stay frozen and a small add-on learns your documents. Fits the biggest models. The usual choice."],
  ["fft", "Full fine-tuning", "Every weight is trained on your documents, and on your approved questions and answers. Needs far more card memory."],
  ["dapt", "Continued pretraining", "Every weight is trained on your raw documents only, so the field's facts sink in. Needs as much memory as full fine-tuning."],
  ["sft", "Questions and answers", "An add-on learns to answer, from question and answer pairs that you have approved. Good after continued pretraining."],
];
export const isFull = (technique) => technique === "fft" || technique === "dapt";

// Weights, their gradients and the optimiser's two running averages, all in bf16: 8 bytes a parameter (6 with the 8-bit
// optimiser), and about 4 GB for the working memory of a step.
const bytesPer = (optimizer) => (optimizer === "adamw8bit" ? 6 : 8);
export const fullNeedGB = (paramsB, optimizer) => paramsB * bytesPer(optimizer) + 4;
export const fullMaxB = (cardGB, optimizer) => Math.max(0, Math.floor(((cardGB - 4) / bytesPer(optimizer)) * 10) / 10);
