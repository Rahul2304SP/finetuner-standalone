// This PC: what is ready, where the tools and model folders are, and (expert) the graphics card live.
import { el, set, api, post, toast, act, icon, pathField, expert } from "/ui.js";

const GROUPS = [
  ["Where finished models are saved", [["Default save folder", ["saveFolder"], "folder"]]],
  ["Model folders", [["Text", ["modelRoots", "llm"], "folder"], ["Pictures", ["modelRoots", "image"], "folder"], ["Video", ["modelRoots", "video"], "folder"], ["Sound", ["modelRoots", "audio"], "folder"], ["Other folders with text models", ["moreModelFolders"], "folder", "Searched too. Several: separate them with ;"]]],
  ["Training tools", [["Python for training", ["python", "train"], "file"], ["Python for Qwen 4", ["python", "qwen4"], "file"], ["llama.cpp folder (converters)", ["llamaCpp", "convertDir"], "folder"], ["llama-quantize program", ["llamaCpp", "quantize"], "file"], ["llama.cpp for Qwen 4", ["llamaCppQwen4", "convertDir"], "folder"], ["llama-quantize for Qwen 4", ["llamaCppQwen4", "quantize"], "file"], ["ffmpeg", ["ffmpeg"], "file"], ["ffprobe", ["ffprobe"], "file"], ["musubi trainer", ["trainers", "musubi"], "folder"], ["OneTrainer", ["trainers", "oneTrainer"], "folder"], ["ACE-Step", ["trainers", "aceStep"], "folder"]]],
  ["Page reading (PDFs and scans)", [["Python for reading pages", ["ocr", "python"], "file", "It needs pypdfium2, pillow, and surya-ocr or tesserocr."], ["llama-server program", ["ocr", "llamaServer"], "file"], ["Surya model folder", ["ocr", "modelDir"], "folder"], ["Tesseract language files", ["ocr", "tessdata"], "folder"]]],
  ["Seeing this page from another machine",[["Address the page listens on", ["listen"], null, "127.0.0.1 means this PC only. 0.0.0.0 lets other machines on your network in; set an access key."], ["Port", ["port"]], ["Access key", ["accessKey"], null, "At least 8 characters."]]],
  ["Runs made outside this program", [["Folders to show, one per line", ["watchRuns"]]]],
];

export default async function pcView({ root, every }) {
  const ready = el("section", { class: "panel" }, el("p", { class: "soft" }, "Checking. This takes up to half a minute, because it starts the training programs to look at them.")), live = el("section", { class: "panel" }), settingsBox = el("div", { class: "stack" });
  root.append(el("div", { class: "head" }, el("div", {}, el("h1", {}, "This PC"), el("p", {}, "What the program can use here. Move it to another PC and set these again."))), ready, ...(expert() ? [live] : []), settingsBox);

  const check = async () => {
    const d = await api("/api/app/check");
    const missing = d.items.filter((i) => !i.ok);
    set(ready, el("div", { class: "row between" }, el("h2", {}, missing.length ? `${missing.length} thing${missing.length === 1 ? "" : "s"} not set up` : "Everything is ready"), act("Check again", check, { class: "ghost" })),
      el("div", { class: "grid" }, d.items.map((i) => el("div", { class: "note", title: i.detail }, el("div", { class: "row", style: "flex-wrap:nowrap" }, el("span", { class: `dot ${i.ok ? "done" : "failed"}` }), el("b", { class: "grow" }, i.label)), el("div", { class: "soft small", style: "overflow-wrap:anywhere" }, i.ok ? i.detail : `${i.detail}. Needed for ${i.needFor}.`)))));
  };
  async function settings() {
    const d = await api("/api/app/settings");
    const get = (path) => path.reduce((o, k) => o?.[k], d.settings);
    const inputs = [];
    const groups = GROUPS.map(([title, fields], n) => el("details", { class: "panel flat", open: n === 0 }, el("summary", {}, title), el("div", { class: "grid", style: "grid-template-columns:repeat(auto-fill,minmax(320px,1fr))" }, fields.map(([label, path, pick, help]) => {
      const v = get(path);
      let input, node;
      if (pick) ({ node, input } = pathField(label, { value: v ?? "", want: pick === "file" ? "docs" : "folder", pick, help }));
      else {
        input = Array.isArray(v) ? el("textarea", { rows: 3, value: v.join("\n") }) : el("input", { type: "text", value: v ?? "" });
        node = el("label", { class: "field" }, label, input, help ? el("span", { class: "help" }, help) : null);
      }
      inputs.push({ path, input, was: input.value, array: Array.isArray(v) });
      return node;
    }))));
    set(settingsBox, el("h2", {}, "Settings"), el("p", { class: "soft small" }, `Program folder ${d.programFolder}. Your data is in ${d.dataDir}. Changes take effect the next time the program starts.`), groups,
      el("div", { class: "row" }, act([icon("check", 16), "Save the settings"], async () => {
        const body = {};
        for (const i of inputs) {
          if (i.input.value === i.was) continue;
          let v = i.array ? i.input.value.split("\n").map((x) => x.trim()).filter(Boolean) : i.input.value.trim();
          if (i.path[0] === "port") v = Number(v);
          let at = body;
          for (const k of i.path.slice(0, -1)) at = at[k] ||= {};
          at[i.path.at(-1)] = v;
        }
        if (!Object.keys(body).length) return toast("Nothing changed");
        toast((await post("/api/app/settings", body)).response);
      }, { class: "primary" })));
  }
  check().catch((e) => set(ready, el("div", { class: "note bad" }, e.message)));
  settings().catch((e) => set(settingsBox, el("div", { class: "note bad" }, e.message)));
  if (expert()) await every(async () => {
    const g = await api("/api/app/gpu");
    set(live, el("h2", {}, "Graphics card, live"), g.card ? el("div", { class: "stack tight" }, el("div", { class: "bignums" }, [[(g.card.usedMiB / 1024).toFixed(1), "GB in use"], [(g.card.freeMiB / 1024).toFixed(1), "GB free"], [(g.card.totalMiB / 1024).toFixed(0), "GB in all"]].map(([v, l]) => el("div", {}, el("b", {}, v), el("span", {}, l)))), el("p", { class: "soft small" }, `${g.card.name}. ${g.mode === "studio" ? "Shared with the studio: it is borrowed when a run needs it." : "Used directly by this program."}`),
      g.jobs.length ? el("div", { class: "stack tight" }, g.jobs.map((j) => el("div", {}, `${j.label}: ${j.status}`))) : null) : el("p", { class: "soft" }, "No NVIDIA card seen."));
  }, 3000);
}
