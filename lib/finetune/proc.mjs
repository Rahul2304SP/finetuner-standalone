// TASK-271: run one command and hand back its output line by line. BOTH streams are read and split on "\r" as well as "\n"
// (tqdm redraws its bar with "\r" on stderr). The spawn and the process-tree kill are injected, so a test runs it with fakes.

// A splitter that keeps the incomplete tail; "\r\n" is one break
export function lineSplitter(onLine) {
  let tail = "";
  return {
    push(chunk) {
      tail += String(chunk);
      let i;
      while ((i = tail.search(/[\r\n]/)) >= 0) {
        const line = tail.slice(0, i);
        let skip = 1;
        if (tail[i] === "\r" && tail[i + 1] === "\n") skip = 2;
        else if (tail[i] === "\r" && i + 1 >= tail.length) { // a lone "\r" at the end of a chunk may be the first half of "\r\n": wait for more
          if (line) onLine(line);
          tail = tail.slice(i + 1); return;
        }
        tail = tail.slice(i + skip);
        if (line) onLine(line);
      }
    },
    flush() { if (tail.trim()) onLine(tail); tail = ""; },
  };
}

// What the lease's crash recovery looks for in a PID's command line before it kills that tree: the script as it was passed (the first
// argument that is a .py file, else the exe). It was args[0], which is "-m" for musubi's accelerate launch (refuter F4, 27-Nov): after a
// crash, any process that reused the PID with "-m" anywhere in its command line would have been tree-killed.
export function signatureOf(cmd = {}) {
  const script = (cmd.args || []).map(String).find((a) => /\.py$/i.test(a));
  return script || String(cmd.exe || "");
}

// cmd: { exe, args, cwd, env }  -> { code, error? }
export function runProcess({ spawn, cmd, baseEnv = process.env, onLine = () => {}, signal = null, track = null, killTree = async () => {}, onPid = null }) {
  return new Promise((resolve) => {
    let child;
    try { child = spawn(cmd.exe, cmd.args || [], { cwd: cmd.cwd, env: { ...baseEnv, ...(cmd.env || {}) }, windowsHide: true }); }
    catch (e) { return resolve({ code: -1, error: e.message }); }
    try { track?.(child, { signature: signatureOf(cmd) }); } catch { /* the lease's own bookkeeping */ }
    try { onPid?.(child.pid); } catch { /* ignore */ }
    const out = lineSplitter(onLine), err = lineSplitter(onLine);
    child.stdout?.on("data", (c) => out.push(c));
    child.stderr?.on("data", (c) => err.push(c));
    const onAbort = () => { void Promise.resolve(killTree(child.pid)).catch(() => {}); };
    let done = false;
    const finish = (r) => { if (done) return; done = true; signal?.removeEventListener?.("abort", onAbort); out.flush(); err.flush(); resolve(r); };
    child.on("error", (e) => finish({ code: -1, error: e.message }));
    child.on("close", (code) => finish({ code: code ?? -1 }));
    if (signal) { if (signal.aborted) onAbort(); else signal.addEventListener("abort", onAbort, { once: true }); } // after the listeners above: a child that ends at once is still seen
  });
}
