/* Neural Think (LFM edition) — the thin adapter between Sprite and
 * the model.
 *
 * Plain classic script, no build step. Include AFTER neural-loader.js:
 *   <script src="assets/neural-pack-lfm/neural-loader.js"></script>
 *   <script src="assets/neural-pack-lfm/neural-think.js"></script>
 *
 * THE MODEL
 *   LiquidAI/LFM2.5-1.2B-Instruct-ONNX, dtype 'q4f16' — the graph
 *   onnx/model_q4f16.onnx plus its single external weights file
 *   onnx/model_q4f16.onnx_data (config.json's transformers.js_config
 *   .use_external_data_format confirms exactly 1 data file, and
 *   kv_cache_dtype 'float16' for q4f16). The architecture is
 *   Lfm2ForCausalLM (model_type 'lfm2'), which Transformers.js has
 *   supported since v3.7.0.
 *
 * RUNTIME (pinned — see README.md for the full justification)
 *   @huggingface/transformers 4.3.2, loaded as an ES module from the
 *   pinned jsDelivr URL below — the same pin as the SmolLM2 pack's
 *   adapter. It owns the tokenizer (tokenizer.json), the chat
 *   template, the KV-cache loop, sampling and EOS stopping — all of
 *   which raw onnxruntime-web would make us hand-roll. Underneath it
 *   is still onnxruntime-web (4.3.2 bundles
 *   1.31.0-dev.20260914-8d85527a0). Its WASM files are NOT in the
 *   transformers dist: the runtime resolves them itself from the
 *   pinned onnxruntime-web dist on the same CDN —
 *   https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/
 *   (ort-wasm-simd-threaded.asyncify.wasm + .mjs factory). Both URLs
 *   are version-pinned; no unpinned "latest" anywhere. If the CDN
 *   is unreachable, think() fails closed and the mascot falls back
 *   to his hand brain.
 *
 * HOW THE MODEL REACHES THE RUNTIME
 *   The runtime never fetches from Hugging Face: env.allowRemoteModels
 *   is false. Instead env.fetch is overridden to serve the loader's
 *   reassembled files from memory (both model Blobs + tokenizer and
 *   config files), matched by URL suffix. No service worker, no
 *   extra server. The graph references its weights by the relative
 *   name 'model_q4f16.onnx_data'; the suffix map answers that too.
 *
 * PROMPTS — THE TOKENIZER'S OWN TEMPLATE, NEVER HAND-ROLLED
 *   think() passes chat MESSAGES ({role, content}) to the pipeline,
 *   and the runtime applies the tokenizer's chat template itself
 *   (tokenizer.apply_chat_template under the hood). The template
 *   ships in tokenizer_config.json (its 'chat_template' field) and,
 *   byte-equivalently, as the standalone chat_template.jinja — both
 *   are in the pack and both are served by the file map. No prompt
 *   string is ever assembled by hand in this file: LFM2.5's template
 *   has its own system-prompt handling and <|im_start|>/<|im_end|>
 *   framing, and hand-rolling it is exactly where drift would live.
 *
 * GENERATION DEFAULTS — FROM THE MODEL'S OWN CARD AND CONFIG
 *   generation_config.json states no sampling parameters (only
 *   bos 1 / eos 7 / pad 0), and the model card's own Transformers.js
 *   example generates with do_sample: false — greedy decoding — at
 *   max_new_tokens 256. This adapter follows the card: greedy,
 *   max_new_tokens defaults to 120 (the mascot wants short answers),
 *   hard cap 256 (the card's own figure). The pipeline stops on EOS
 *   (<|im_end|>, id 7) by itself, per generation_config.json.
 *
 * DEVICE
 *   The adapter is probed FIRST (navigator.gpu.requestAdapter()):
 *   an adapter means WebGPU, none means straight to WASM — never a
 *   blind webgpu-then-wasm retry, because transformers.js 4.3.2
 *   chains session creation through one module-internal promise in
 *   web pages: a failed WebGPU session poisons every later session
 *   creation in the page, so the WASM retry would die with the
 *   WebGPU error before starting (verified in the headless smoke
 *   test of the SmolLM2 pack, 2026-12-10). WASM is single-threaded
 *   (numThreads = 1): GitHub Pages cannot set COOP/COEP, so there is
 *   no SharedArrayBuffer and no multi-threaded WASM. Note the model
 *   card presents WebGPU as THE browser path for this model; the
 *   WASM fallback is our design (carried from the SmolLM2 pack, so
 *   the tool exists on devices without WebGPU), and its speed on
 *   this hybrid conv/attention architecture is unproven — see the
 *   README's honest-costs section.
 *
 * API
 *   NeuralThink.think(prompt, { onProgress, signal, maxNewTokens })
 *       -> Promise<{ text, device, ms }>
 *     text is the MODEL'S words. The caller (the mascot) must label
 *     them as such — see brain-v4-neural-snippet.json. Never present
 *     model output as Sprite's own hand-written lines.
 *   NeuralThink.getState() -> { loaded, loading, device, busy }
 *   NeuralThink.unload() — drops the pipeline + pack from memory.
 *     The Cache Storage copy stays (that is the download, not the
 *     memory); NeuralPack.clearNeuralCache() removes that too.
 *
 * SAFETY
 *   - Nothing loads until think() is called. No auto-load, no
 *     background download, no prefetch.
 *   - One think at a time; a second call rejects with
 *     'NeuralThinkBusy'. A cancelled signal aborts the load.
 *   - No network except the pinned runtime CDN (this file) and the
 *     same-origin shard/manifest paths (the loader).
 */
(function (global) {
  'use strict';

  var RUNTIME_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
  var RUNTIME_VERSION = '4.3.2';
  var MODEL_ID = 'LiquidAI/LFM2.5-1.2B-Instruct-ONNX';
  var MAX_NEW_TOKENS_DEFAULT = 120;
  var MAX_NEW_TOKENS_HARD_CAP = 256;

  var runtimePromise = null;   /* import() of the pinned runtime */
  var generator = null;        /* the text-generation pipeline */
  var generatorDevice = null;  /* 'webgpu' | 'wasm' */
  var loading = false;
  var busy = false;
  var fileMap = null;          /* suffix -> { blob|bytes, type } for env.fetch */

  function err(name, message) {
    var e = new Error(message);
    e.name = name;
    return e;
  }

  function loadRuntime() {
    if (!runtimePromise) {
      runtimePromise = import(RUNTIME_URL).catch(function (e) {
        runtimePromise = null;
        throw err('NeuralThinkRuntimeError',
          'the thinking runtime (transformers.js ' + RUNTIME_VERSION + ') could not be loaded from its pinned CDN — ' +
          (e && e.message ? e.message : e));
      });
    }
    return runtimePromise;
  }

  /* Build the in-memory file map the runtime's fetch will read from.
     Keys are URL suffixes; the override answers any request whose URL
     ends with one of them. BOTH model files are mapped — the graph
     under its full path and bare name, and the weights file likewise
     (the graph asks for it by bare relative name). */
  function buildFileMap(pack) {
    var map = {};
    function add(suffix, data, type) { map[suffix] = { data: data, type: type }; }
    add('onnx/model_q4f16.onnx', pack.modelBlob, 'application/octet-stream');
    add('model_q4f16.onnx', pack.modelBlob, 'application/octet-stream');
    add('onnx/model_q4f16.onnx_data', pack.modelDataBlob, 'application/octet-stream');
    add('model_q4f16.onnx_data', pack.modelDataBlob, 'application/octet-stream');
    add('config.json', new Blob([JSON.stringify(pack.files.config)], { type: 'application/json' }), 'application/json');
    add('generation_config.json', new Blob([JSON.stringify(pack.files.generationConfig)], { type: 'application/json' }), 'application/json');
    add('tokenizer.json', new Blob([pack.files.tokenizer], { type: 'application/json' }), 'application/json');
    add('tokenizer_config.json', new Blob([JSON.stringify(pack.files.tokenizerConfig)], { type: 'application/json' }), 'application/json');
    if (pack.files.chatTemplate) {
      add('chat_template.jinja', new Blob([pack.files.chatTemplate], { type: 'text/plain' }), 'text/plain');
    }
    return map;
  }

  function fetchFromMap(url, init) {
    var s = String(url);
    var best = null, bestLen = -1;
    for (var suffix in fileMap) {
      if (s.indexOf(suffix, s.length - suffix.length) !== -1 && suffix.length > bestLen) {
        best = suffix; bestLen = suffix.length;
      }
    }
    if (best) {
      var entry = fileMap[best];
      return Promise.resolve(new Response(entry.data, {
        status: 200, headers: { 'Content-Type': entry.type }
      }));
    }
    /* Anything else the runtime asks for is its own WASM binary/factory
       (pinned jsDelivr onnxruntime-web dist — see the header note).
       The model files can never come through here: allowRemoteModels
       is false, so the runtime has no other remote fetch to make.
       Delegate those to the real fetch; do not 404 them, or the
       WASM backend can never start. */
    return global.fetch(url, init);
  }

  function ensureGenerator(onProgress, signal) {
    if (generator) return Promise.resolve(generator);
    if (loading) return Promise.reject(err('NeuralThinkBusy', 'the model is already loading — one thing at a time.'));
    loading = true;

    var pack = null;
    var tf = null;
    var progress = typeof onProgress === 'function' ? onProgress : function () {};

    return global.NeuralPack.loadNeuralPack({
      signal: signal,
      onProgress: function (p) {
        /* Re-emit loader progress in think() terms: phases are
           'loading' until the model itself starts, then 'warming'. */
        progress({ phase: 'loading', loaded: p.loaded, total: p.total,
                   shardIndex: p.shardIndex, shardCount: p.shardCount, detail: p.phase });
      }
    }).then(function (loadedPack) {
      pack = loadedPack;
      fileMap = buildFileMap(pack);
      progress({ phase: 'warming', loaded: pack.totalBytes, total: pack.totalBytes, detail: 'runtime' });
      return loadRuntime();
    }).then(function (mod) {
      tf = mod;
      /* The runtime talks only to our in-memory files. */
      tf.env.allowRemoteModels = false;
      tf.env.allowLocalModels = true;
      tf.env.useBrowserCache = false;   /* the loader owns the cache */
      tf.env.fetch = fetchFromMap;
      try {
        if (tf.env.backends && tf.env.backends.onnx && tf.env.backends.onnx.wasm) {
          /* Single-threaded WASM: Pages cannot set COOP/COEP, so no
             SharedArrayBuffer, so no worker threads. Say so once. */
          tf.env.backends.onnx.wasm.numThreads = 1;
        }
      } catch (e) { /* older/newer runtime shape — the default is 1 thread anyway */ }

      /* DEVICE — probe, don't guess, and never retry a failed device.
         (Full reasoning in the header: a failed WebGPU session
         poisons the runtime's session chain in a page, so the probe
         decides once, before any session exists.) */
      var wantWebGpu = !!(global.navigator && global.navigator.gpu);
      var deviceProbe = Promise.resolve('wasm');
      if (wantWebGpu) {
        try {
          deviceProbe = global.navigator.gpu.requestAdapter().then(function (adapter) {
            return adapter ? 'webgpu' : 'wasm';
          }).catch(function () { return 'wasm'; });
        } catch (e) { deviceProbe = Promise.resolve('wasm'); }
      }
      return deviceProbe.then(function (device) {
        progress({ phase: 'warming', loaded: pack.totalBytes, total: pack.totalBytes, detail: 'device:' + device });
        return tf.pipeline('text-generation', MODEL_ID, { device: device, dtype: 'q4f16' })
          .then(function (gen) {
            generator = gen;
            generatorDevice = device;
            return gen;
          })
          .catch(function (e) {
            throw err('NeuralThinkLoadError',
              'the model would not start on ' + device + ' — ' +
              (e && e.message ? e.message : e));
          });
      });
    }).then(function (gen) {
      loading = false;
      return gen;
    }).catch(function (e) {
      loading = false;
      fileMap = null;
      throw e;
    });
  }

  function think(prompt, options) {
    options = options || {};
    var q = String(prompt == null ? '' : prompt).trim();
    if (!q) return Promise.reject(err('NeuralThinkEmpty', 'nothing to think about — give me a question first.'));
    if (busy) return Promise.reject(err('NeuralThinkBusy', 'already thinking — one question at a time.'));
    busy = true;
    var t0 = Date.now();
    var maxNew = Math.min(
      Math.max(1, parseInt(options.maxNewTokens, 10) || MAX_NEW_TOKENS_DEFAULT),
      MAX_NEW_TOKENS_HARD_CAP);
    var progress = typeof options.onProgress === 'function' ? options.onProgress : function () {};
    var signal = options.signal || null;

    return ensureGenerator(progress, signal).then(function (gen) {
      progress({ phase: 'thinking', detail: 'generating' });
      /* Chat messages in; the runtime applies the TOKENIZER'S OWN
         chat template (tokenizer_config.json / chat_template.jinja).
         No hand-assembled prompt string anywhere in this adapter. */
      var messages = [
        { role: 'system', content: 'You are a small on-device helper model. Answer briefly, plainly, and honestly in at most a short paragraph. If you do not know, say so — never invent facts.' },
        { role: 'user', content: q }
      ];
      return gen(messages, {
        max_new_tokens: maxNew,
        do_sample: false,   /* greedy — the model card's own example */
        return_full_text: false
      });
    }).then(function (out) {
      busy = false;
      var text = extractText(out).trim();
      if (!text) throw err('NeuralThinkEmpty', 'the model came back with nothing to say.');
      return { text: text, device: generatorDevice, ms: Date.now() - t0 };
    }).catch(function (e) {
      busy = false;
      throw e;
    });
  }

  /* Pull the model's words out of whatever shape the pipeline
     returns. transformers.js v4.3.2, given chat messages, returns
     [{ generated_text: [ {role, content}, ... ] }] — the whole
     conversation with the assistant's reply as the last message —
     NOT a plain string (that shape only appears for plain-string
     prompts). Take the last assistant message's content; fall back
     to the last message with any string content. */
  function extractText(out) {
    if (typeof out === 'string') return out;
    var g = null;
    if (Array.isArray(out) && out.length) g = out[0].generated_text;
    else if (out && typeof out === 'object') g = out.generated_text;
    if (typeof g === 'string') return g;
    if (Array.isArray(g)) {
      var i;
      for (i = g.length - 1; i >= 0; i--) {
        if (g[i] && g[i].role === 'assistant' && typeof g[i].content === 'string') return g[i].content;
      }
      for (i = g.length - 1; i >= 0; i--) {
        if (g[i] && typeof g[i].content === 'string') return g[i].content;
      }
    }
    return '';
  }

  function unload() {
    var p = Promise.resolve();
    if (generator && typeof generator.dispose === 'function') {
      try { p = Promise.resolve(generator.dispose()); } catch (e) { p = Promise.resolve(); }
    }
    return p.catch(function () {}).then(function () {
      generator = null;
      generatorDevice = null;
      fileMap = null;
      return global.NeuralPack.unloadNeuralPack();
    });
  }

  function getState() {
    return { loaded: !!generator, loading: loading, device: generatorDevice, busy: busy,
             runtime: 'transformers.js ' + RUNTIME_VERSION, runtimeUrl: RUNTIME_URL };
  }

  global.NeuralThink = {
    think: think,
    unload: unload,
    getState: getState,
    RUNTIME_URL: RUNTIME_URL,
    RUNTIME_VERSION: RUNTIME_VERSION,
    MODEL_ID: MODEL_ID
  };
})(typeof window !== 'undefined' ? window : globalThis);
