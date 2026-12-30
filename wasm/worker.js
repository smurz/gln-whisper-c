/*
 * Web Worker running GLN Whisper-tiny completely client-side via WebAssembly.
 * Auto-selects WASM-SIMD128 when supported by the browser, with seamless
 * fallback to WASM-Scalar on older browsers.
 */
let Module = null;
let backendName = "unknown";
let loadedModelName = null;

function hasWasmSimd() {
  try {
    return WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10,
        1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
      ])
    );
  } catch (_) {
    return false;
  }
}

async function ensureModule() {
  if (Module) return Module;
  const useSimd = hasWasmSimd();
  const script = useSimd ? "./gln_whisper_simd.js" : "./gln_whisper_scalar.js";
  self.postMessage({ type: "status", message: `Initializing ${useSimd ? "WASM-SIMD128" : "WASM-Scalar"} runtime...` });
  importScripts(script);
  Module = await createGlnWhisper();
  backendName = Module.UTF8ToString(Module._gln_wasm_backend());
  self.postMessage({ type: "ready", backend: backendName });
  return Module;
}

function loadModelBytesIntoWasm(bytes, name, fromCache) {
  const t0 = performance.now();
  const ptr = Module._malloc(bytes.byteLength);
  if (!ptr) throw new Error("WASM out of memory allocating model buffer");
  try {
    Module.HEAPU8.set(bytes, ptr);
    const rc = Module._gln_wasm_load_model(ptr, bytes.byteLength);
    if (rc !== 0) throw new Error(`Invalid .glnc model (error code ${rc})`);
  } finally {
    Module._free(ptr);
  }
  loadedModelName = name;
  const loadMs = performance.now() - t0;
  self.postMessage({
    type: "loaded",
    name,
    sizeMb: +(bytes.byteLength / 1e6).toFixed(2),
    loadMs: +loadMs.toFixed(1),
    backend: backendName,
    fromCache: !!fromCache,
  });
}

async function fetchModelWithProgress(url, name) {
  const cacheName = "gln-whisper-models-v1";
  let cache = null;
  try {
    if ("caches" in self) cache = await caches.open(cacheName);
  } catch (_) {
    cache = null;
  }

  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        self.postMessage({ type: "status", message: `Loading ${name} from browser cache...` });
        const buf = new Uint8Array(await hit.arrayBuffer());
        loadModelBytesIntoWasm(buf, name, true);
        return;
      }
    } catch (_) {}
  }

  self.postMessage({ type: "status", message: `Downloading ${name}...` });
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);

  const total = Number(resp.headers.get("Content-Length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    loadModelBytesIntoWasm(buf, name, false);
    return;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    self.postMessage({ type: "progress", loaded, total });
  }

  const bytes = new Uint8Array(loaded);
  let off = 0;
  for (const ch of chunks) {
    bytes.set(ch, off);
    off += ch.byteLength;
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(bytes, {
          headers: { "Content-Type": "application/octet-stream", "Content-Length": String(bytes.byteLength) },
        })
      );
    } catch (_) {}
  }

  loadModelBytesIntoWasm(bytes, name, false);
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    await ensureModule();

    if (msg.type === "init") {
      return;
    }

    if (msg.type === "loadUrl") {
      await fetchModelWithProgress(msg.url, msg.name);
      return;
    }

    if (msg.type === "loadBuffer") {
      const bytes = new Uint8Array(msg.buffer);
      loadModelBytesIntoWasm(bytes, msg.name || "custom.glnc", false);
      return;
    }

    if (msg.type === "transcribe") {
      if (!loadedModelName) throw new Error("No model loaded yet.");
      const pcm = msg.pcm instanceof Float32Array ? msg.pcm : new Float32Array(msg.pcm);
      const lang = String(msg.lang || "auto");
      const maxTokens = Number(msg.maxTokens || 128);

      const pcmPtr = Module._malloc(pcm.length * 4);
      const langBytes = Module.lengthBytesUTF8(lang) + 1;
      const langPtr = Module._malloc(langBytes);
      if (!pcmPtr || !langPtr) {
        if (pcmPtr) Module._free(pcmPtr);
        if (langPtr) Module._free(langPtr);
        throw new Error("WASM out of memory allocating audio buffer");
      }

      let rawJson;
      try {
        Module.HEAPF32.set(pcm, pcmPtr >> 2);
        Module.stringToUTF8(lang, langPtr, langBytes);
        const resPtr = Module._gln_wasm_transcribe_pcm(pcmPtr, pcm.length, langPtr, maxTokens);
        rawJson = Module.UTF8ToString(resPtr);
      } finally {
        Module._free(pcmPtr);
        Module._free(langPtr);
      }

      const data = JSON.parse(rawJson);
      data.model = loadedModelName;
      self.postMessage({ type: "result", data });
      return;
    }
  } catch (err) {
    self.postMessage({ type: "error", message: err && err.message ? err.message : String(err) });
  }
};
