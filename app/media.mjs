// What the Finetuner needs for pictures, clips and sound, without the studio: ffmpeg for thumbnails, frames and lengths,
// and (for captions) any OpenAI-style chat server that can look at pictures. With no such server set up, captions are off
// and files without a caption train with the trigger word only, exactly as the Finetuner already says.
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const run = promisify(execFile);
const OPTS = { encoding: "buffer", maxBuffer: 64 * 1024 * 1024, timeout: 60_000, windowsHide: true };

export function createMedia({ settings, fetchFn = fetch }) {
  const { ffmpeg, ffprobe, vision } = settings;

  async function probe(file, signal) {
    const { stdout } = await run(ffprobe, ["-v", "error", "-print_format", "json", "-show_format", "-show_streams", file], { ...OPTS, signal });
    const j = JSON.parse(stdout.toString("utf8"));
    return { duration: Number(j.format?.duration) || 0, hasVideo: (j.streams || []).some((s) => s.codec_type === "video") };
  }
  const jpeg = async (file, { side, at = null, signal }) => {
    const args = ["-hide_banner", "-loglevel", "error", ...(at != null ? ["-ss", String(at)] : []), "-i", file, "-frames:v", "1",
      "-vf", `scale='if(gt(iw,ih),min(${side},iw),-2)':'if(gt(iw,ih),-2,min(${side},ih))'`, "-f", "image2", "-c:v", "mjpeg", "pipe:1"];
    const { stdout } = await run(ffmpeg, args, { ...OPTS, signal });
    return stdout;
  };
  const dataUrl = (buf) => `data:image/jpeg;base64,${buf.toString("base64")}`;

  return {
    probe,
    probeSeconds: async (file) => { try { return (await probe(file)).duration || null; } catch { return null; } },
    thumb: async (file, signal, kind) => jpeg(file, { side: 256, signal, at: kind === "videos" ? (await probe(file, signal)).duration * 0.1 : null }),
    pictureUrl: async (file, signal) => dataUrl(await jpeg(file, { side: 1536, signal })),
    frameUrls: async (file, signal, n) => {
      const info = await probe(file, signal);
      if (!info.hasVideo || !info.duration) return [];
      const urls = [];
      for (let i = 0; i < n; i++) urls.push(dataUrl(await jpeg(file, { side: 1024, signal, at: (info.duration * (i + 0.5)) / n })));
      return urls;
    },
    canSee: async () => {
      if (!vision.url) return { ok: false, reason: "no vision server is set up (Settings: vision.url)" };
      try {
        const r = await fetchFn(`${vision.url.replace(/\/+$/, "")}/v1/models`, { signal: AbortSignal.timeout(4000) });
        return r.ok ? { ok: true } : { ok: false, reason: `the vision server answered ${r.status}` };
      } catch { return { ok: false, reason: `the vision server at ${vision.url} is not answering` }; }
    },
    see: async (messages, { signal, maxTokens = 300 } = {}) => {
      const r = await fetchFn(`${vision.url.replace(/\/+$/, "")}/v1/chat/completions`, { method: "POST", signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: vision.model || undefined, messages, max_tokens: maxTokens }) });
      if (!r.ok) throw new Error(`the vision server answered ${r.status}`);
      const j = await r.json();
      return j.choices?.[0]?.message?.content || "";
    },
  };
}
