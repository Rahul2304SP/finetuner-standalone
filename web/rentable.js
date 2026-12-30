// Picture and video models that can be taught on a rented card (trainers/media/train.py), by the family the model list
// gives them. The page and the server both read this. card, ram and disk are in GB; signIn names the Hugging Face page
// whose terms have to be accepted, when the maker asks for that.
export const RENTABLE_MEDIA = {
  flux2: { trainer: "flux2-dev", kind: "image", name: "FLUX.2 dev", with: "musubi-tuner", card: 48, ram: 96, disk: 220, gb: 113, signIn: "black-forest-labs/FLUX.2-dev", steps: 1500, lr: 1e-4, rank: 32 },
  "wan22-i2v-14b": { trainer: "wan22-i2v-14b", kind: "video", name: "Wan 2.2 Image-to-Video 14B", with: "musubi-tuner", card: 32, ram: 64, disk: 130, steps: 240, lr: 2e-4, rank: 32 },
  "wan21-i2v-14b": { trainer: "wan21-i2v-14b", kind: "video", name: "Wan 2.1 Image-to-Video 14B", with: "musubi-tuner", card: 32, ram: 64, disk: 100, steps: 400, lr: 2e-4, rank: 32 },
  ltx25: { trainer: "ltx25", kind: "video", name: "LTX-2.5", with: "Lightricks' trainer", card: 32, ram: 64, disk: 180, signIn: "Lightricks/LTX-2.5", steps: 2000, lr: 1e-4, rank: 32 },
};

// video models a corpus of clips and captions is not enough for, and why
export const NEEDS_MORE = {
  "wan22-fun-control": "needs a control video (poses, depth) beside every clip",
  "wan22-fun-5b": "needs a control video (poses, depth) beside every clip",
  "wan22-fun-camera": "needs the camera's path for every clip",
  "wan22-vace": "needs reference pictures and masks for every clip",
  "wan22-s2v": "needs the speech track matched to every clip",
  "wan-animate": "needs a face and pose video for every clip",
  "wan22-dancer": "needs a music and pose track for every clip",
  "wan22-bernini": "has no public trainer",
  "wan22-ti2v-5b": "has no trainer set up here yet",
};
