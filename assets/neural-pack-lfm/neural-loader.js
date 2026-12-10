/* Neural Pack loader (LFM edition) — Sprite's "thinking tool" supply line.
 *
 * Plain classic script, no build step, no dependencies. Include it in
 * the container page with:
 *   <script src="assets/neural-pack-lfm/neural-loader.js"></script>
 * (path is relative to the page; the page is served from the site root,
 *  so assets/neural-pack-lfm/ resolves. If the page ever moves, call
 *  NeuralPack.configure({ basePath: '...' }) first.)
 *
 * THE MODEL IS TWO FILES, NOT ONE
 *   LFM2.5-1.2B-Instruct ships its ONNX graph separately from its
 *   weights: onnx/model_q4f16.onnx (the graph, 182,795 bytes) and
 *   onnx/model_q4f16.onnx_data (the weights, 760,279,040 bytes —
 *   config.json's transformers.js_config.use_external_data_format
 *   confirms exactly 1 external data file for model_q4f16.onnx).
 *   The loader therefore treats BOTH manifest entries as "the model":
 *   it downloads, verifies and caches the pair together, all or
 *   nothing, and hands both Blobs to the caller.
 *
 * WHAT IT DOES
 *   Fetches manifest.json, then fetches the model shards SEQUENTIALLY
 *   (one at a time — kind to a phone radio and to Pages bandwidth),
 *   SHA-256-verifies EVERY shard with crypto.subtle, reassembles each
 *   model file, verifies each reassembled hash against the manifest,
 *   and caches the reassembled model pair + small files in Cache
 *   Storage under a versioned name keyed by the weights hash, so
 *   later loads skip the download. The cache is re-verified before
 *   reuse: a corrupt cache entry is thrown away and re-downloaded.
 *   Small files (config, tokenizer, chat template, LICENSE) are
 *   fetched through the same per-file hash verification.
 *
 * WHAT IT NEVER DOES
 *   - No auto-load on page load. Nothing happens until the mascot
 *     (or the user, deliberately) calls loadNeuralPack().
 *   - No network call except same-origin fetches of the manifest,
 *     shards and small files under basePath. (The runtime CDN call
 *     lives in neural-think.js, not here.)
 *   - No OPFS. iOS Safari's OPFS support is uneven, so this loader
 *     uses Cache Storage only and degrades honestly if even that is
 *     unavailable (it still works, it just re-downloads every time).
 *   - No tab, no navigation, no pop-up. Nothing here can open
 *     anything or move the top page. (Nothing-escapes law.)
 *
 * API
 *   NeuralPack.configure({ basePath })   — before first load.
 *   NeuralPack.loadNeuralPack({ onProgress, signal, forceReload })
 *       -> Promise<pack>
 *     pack = { manifest,
 *              modelBlob,        // the graph: onnx/model_q4f16.onnx
 *              modelDataBlob,    // the weights: onnx/model_q4f16.onnx_data
 *              modelObjectUrl,   // object URL for the graph blob
 *              files: { config, generationConfig, tokenizer,
 *                       tokenizerConfig,   // parsed JSON / bytes
 *                       chatTemplate,      // string (chat_template.jinja)
 *                       license },         // string (LICENSE)
 *              totalBytes, fromCache }
 *     onProgress({ phase, loaded, total, shardIndex, shardCount })
 *       phase: 'cache' | 'download' | 'verify' | 'assemble' | 'ready'
 *       shardIndex/shardCount count the MODEL pair's shards (38).
 *     signal: AbortSignal — cancelling aborts fetches and rejects
 *       with an error named 'NeuralPackCancelled'.
 *   NeuralPack.unloadNeuralPack({ deleteCache }) — frees memory
 *     (revokes the object URL, drops references). The Cache Storage
 *     copy stays unless deleteCache is true.
 *   NeuralPack.getStatus() -> { state, loadedBytes, totalBytes,
 *     shardIndex, shardCount, fromCache, error }
 *   NeuralPack.clearNeuralCache() -> Promise<void>
 *
 * ERRORS (error.name — check this, not the message text)
 *   NeuralPackShardHashMismatch  — a shard failed its hash check.
 *   NeuralPackModelHashMismatch  — a reassembled file failed its check.
 *   NeuralPackNetworkError       — a fetch failed.
 *   NeuralPackCancelled          — aborted via signal.
 *   NeuralPackCryptoUnavailable  — crypto.subtle missing (needs HTTPS).
 *   NeuralPackManifestError      — manifest missing or malformed.
 */
(function (global) {
  'use strict';

  var DEFAULT_BASE_PATH = 'assets/neural-pack-lfm/';
  var CACHE_PREFIX = 'sprite-neural-pack-lfm-v1-';
  var CACHE_DIR = '.cache/';
  /* The model, as manifest paths: graph + its external weights file. */
  var MODEL_PATHS = ['onnx/model_q4f16.onnx', 'onnx/model_q4f16.onnx_data'];
  var WEIGHTS_PATH = 'onnx/model_q4f16.onnx_data'; /* cache key + progress weight */

  var basePath = DEFAULT_BASE_PATH;
  var status = { state: 'idle', loadedBytes: 0, totalBytes: 0, shardIndex: 0, shardCount: 0, fromCache: false, error: null };
  var currentPack = null;      /* the loaded pack, while held in memory */
  var currentLoad = null;      /* in-flight load promise, so double taps share one load */

  function err(name, message) {
    var e = new Error(message);
    e.name = name;
    return e;
  }

  function hex(buf) {
    var bytes = new Uint8Array(buf);
    var out = '';
    for (var i = 0; i < bytes.length; i++) {
      var h = bytes[i].toString(16);
      out += h.length === 1 ? '0' + h : h;
    }
    return out;
  }

  function sha256Hex(data) {
    if (!global.crypto || !global.crypto.subtle) {
      return Promise.reject(err('NeuralPackCryptoUnavailable',
        'crypto.subtle is not available here — the page needs a secure context (https).'));
    }
    return global.crypto.subtle.digest('SHA-256', data).then(hex);
  }

  function cacheNameFor(manifest) {
    var weightsEntry = entryByPath(manifest, WEIGHTS_PATH);
    var key = weightsEntry ? weightsEntry.sha256.slice(0, 12) : 'unknown';
    return CACHE_PREFIX + key;
  }

  function cacheKey(path) { return basePath + CACHE_DIR + path; }

  function cacheAvailable() {
    try { return typeof global.caches !== 'undefined' && !!global.caches; }
    catch (e) { return false; }
  }

  function fetchText(url, signal) {
    return global.fetch(url, { signal: signal }).then(function (r) {
      if (!r.ok) throw err('NeuralPackNetworkError', 'fetch failed (' + r.status + '): ' + url);
      return r.text();
    }).catch(function (e) {
      if (e && e.name === 'NeuralPackNetworkError') throw e;
      if (e && e.name === 'AbortError') throw err('NeuralPackCancelled', 'load cancelled.');
      throw err('NeuralPackNetworkError', 'fetch failed: ' + url + ' — ' + (e && e.message ? e.message : e));
    });
  }

  function fetchBytes(url, signal) {
    return global.fetch(url, { signal: signal }).then(function (r) {
      if (!r.ok) throw err('NeuralPackNetworkError', 'fetch failed (' + r.status + '): ' + url);
      return r.arrayBuffer();
    }).catch(function (e) {
      if (e && e.name === 'NeuralPackNetworkError') throw e;
      if (e && e.name === 'AbortError') throw err('NeuralPackCancelled', 'load cancelled.');
      throw err('NeuralPackNetworkError', 'fetch failed: ' + url + ' — ' + (e && e.message ? e.message : e));
    });
  }

  function entryByPath(manifest, path) {
    for (var i = 0; i < manifest.files.length; i++) {
      if (manifest.files[i].path === path) return manifest.files[i];
    }
    return null;
  }

  function isModelPath(path) { return MODEL_PATHS.indexOf(path) !== -1; }

  /* Fetch one manifest entry by walking its shard list, verifying
     each shard's hash as it arrives, then verifying the joined
     whole-file hash. Shard files live under basePath + 'shards/'.
     `onShard(n, count, bytes)` is called after each shard verifies,
     where n counts across the whole model group when isModelGroup
     progress is being tracked by the caller. Returns the bytes. */
  function fetchEntry(entry, signal, onShard) {
    var parts = [];
    var chain = Promise.resolve();
    entry.shards.forEach(function (shard, idx) {
      chain = chain.then(function () {
        return fetchBytes(basePath + 'shards/' + shard.file, signal).then(function (buf) {
          if (buf.byteLength !== shard.size) {
            throw err('NeuralPackShardHashMismatch',
              'shard ' + shard.file + ' is ' + buf.byteLength + ' bytes, expected ' + shard.size + '.');
          }
          return sha256Hex(buf).then(function (got) {
            if (got !== shard.sha256) {
              throw err('NeuralPackShardHashMismatch',
                'shard ' + shard.file + ' failed its hash check — the download is corrupt, refusing to use it.');
            }
            parts.push(buf);
            if (onShard) onShard(idx + 1, entry.shards.length, buf.byteLength);
            return null;
          });
        });
      });
    });
    return chain.then(function () {
      var joined;
      if (parts.length === 1) {
        joined = parts[0];
      } else {
        var total = 0;
        parts.forEach(function (p) { total += p.byteLength; });
        var out = new Uint8Array(total);
        var off = 0;
        parts.forEach(function (p) { out.set(new Uint8Array(p), off); off += p.byteLength; });
        joined = out.buffer;
      }
      return sha256Hex(joined).then(function (got) {
        if (got !== entry.sha256) {
          throw err('NeuralPackModelHashMismatch',
            entry.path + ' failed its whole-file hash check after reassembly — the pieces did not join cleanly, refusing to use it.');
        }
        return joined;
      });
    });
  }

  function parseJsonBytes(buf, label) {
    try {
      var text = new TextDecoder('utf-8').decode(new Uint8Array(buf));
      return JSON.parse(text);
    } catch (e) {
      throw err('NeuralPackManifestError', 'could not parse ' + label + ': ' + e.message);
    }
  }

  function decodeText(buf) {
    return new TextDecoder('utf-8').decode(new Uint8Array(buf));
  }

  function loadNeuralPack(options) {
    options = options || {};
    if (currentLoad) return currentLoad; /* one load at a time; share it */
    var onProgress = typeof options.onProgress === 'function' ? options.onProgress : function () {};
    var signal = options.signal || null;
    var forceReload = !!options.forceReload;

    function progress(phase, extra) {
      var p = { phase: phase, loaded: status.loadedBytes, total: status.totalBytes,
                shardIndex: status.shardIndex, shardCount: status.shardCount };
      if (extra) for (var k in extra) p[k] = extra[k];
      try { onProgress(p); } catch (e) { /* a progress handler must never break the load */ }
    }

    function throwIfAborted() {
      if (signal && signal.aborted) throw err('NeuralPackCancelled', 'load cancelled.');
    }

    currentLoad = (function () {
      status = { state: 'loading', loadedBytes: 0, totalBytes: 0, shardIndex: 0, shardCount: 0, fromCache: false, error: null };
      var manifest, cacheName, cache = null;
      var totalBytes = 0;
      var modelEntries = [];
      var smallEntries = [];
      var modelShardTotal = 0;

      return fetchText(basePath + 'manifest.json', signal)
        .then(function (text) {
          try { manifest = JSON.parse(text); }
          catch (e) { throw err('NeuralPackManifestError', 'manifest.json did not parse: ' + e.message); }
          if (!manifest || !Array.isArray(manifest.files) || !manifest.files.length) {
            throw err('NeuralPackManifestError', 'manifest.json is missing its file list.');
          }
          MODEL_PATHS.forEach(function (p) {
            var e = entryByPath(manifest, p);
            if (!e) throw err('NeuralPackManifestError', 'manifest has no ' + p + ' entry.');
            modelEntries.push(e);
            modelShardTotal += e.shards.length;
          });
          manifest.files.forEach(function (f) {
            totalBytes += f.size;
            if (!isModelPath(f.path)) smallEntries.push(f);
          });
          status.totalBytes = totalBytes;
          status.shardCount = modelShardTotal;
          cacheName = cacheNameFor(manifest);
          if (cacheAvailable() && !forceReload) {
            return global.caches.open(cacheName).then(function (c) { cache = c; return c; })
              .catch(function () { cache = null; return null; });
          }
          return null;
        })
        .then(function () {
          throwIfAborted();
          /* --- try the cache first: BOTH model files, verified --- */
          if (cache && !forceReload) {
            status.state = 'loading';
            progress('cache');
            var bufs = {};
            var chain = Promise.resolve();
            modelEntries.forEach(function (entry) {
              chain = chain.then(function () {
                return cache.match(cacheKey(entry.path)).then(function (resp) {
                  if (!resp) return null;
                  return resp.arrayBuffer().then(function (buf) {
                    return sha256Hex(buf).then(function (got) {
                      if (got !== entry.sha256) {
                        /* Corrupt cache entry: drop the whole cache
                           and fall through to a clean download. */
                        return global.caches.delete(cacheName).then(function () {
                          cache = null;
                          bufs = null;
                          return null;
                        });
                      }
                      if (bufs) bufs[entry.path] = buf;
                      return null;
                    });
                  });
                });
              });
            });
            return chain.then(function () {
              if (bufs && modelEntries.every(function (e) { return bufs[e.path]; })) {
                status.fromCache = true;
                status.loadedBytes = totalBytes;
                status.shardIndex = modelShardTotal;
                progress('cache', { loaded: totalBytes });
                return { modelBufs: bufs, fromCache: true };
              }
              return null;
            }).catch(function (e) {
              if (e && e.name && e.name.indexOf('NeuralPack') === 0) throw e;
              return null; /* cache trouble is never fatal — just download */
            });
          }
          return null;
        })
        .then(function (cached) {
          throwIfAborted();
          if (cached) return cached;
          /* --- download the model pair, shard by shard ---------- */
          var modelBufs = {};
          var done = 0;
          var chain = Promise.resolve();
          modelEntries.forEach(function (entry) {
            chain = chain.then(function () {
              throwIfAborted();
              return fetchEntry(entry, signal, function (idx, count, bytes) {
                /* Per-shard progress: `loaded` counts only shards
                   that have passed their hash check. */
                done += 1;
                status.shardIndex = done;
                status.loadedBytes += bytes;
                progress('download');
              }).then(function (buf) {
                modelBufs[entry.path] = buf;
                progress('assemble');
                return null;
              });
            });
          });
          return chain.then(function () {
            return { modelBufs: modelBufs, fromCache: false };
          });
        })
        .then(function (res) {
          throwIfAborted();
          /* --- small files, each hash-verified -------------------- */
          var small = {};
          var chain = Promise.resolve();
          smallEntries.forEach(function (entry) {
            chain = chain.then(function () {
              throwIfAborted();
              if (res.fromCache && cache) {
                return cache.match(cacheKey(entry.path)).then(function (resp) {
                  if (resp) {
                    return resp.arrayBuffer().then(function (buf) {
                      return sha256Hex(buf).then(function (got) {
                        if (got === entry.sha256) return buf;
                        return fetchEntry(entry, signal, null);
                      });
                    });
                  }
                  return fetchEntry(entry, signal, null);
                });
              }
              return fetchEntry(entry, signal, null);
            }).then(function (buf) {
              small[entry.path] = buf;
              return null;
            });
          });
          return chain.then(function () { return { res: res, small: small }; });
        })
        .then(function (r) {
          throwIfAborted();
          progress('verify');
          var graphBuf = r.res.modelBufs['onnx/model_q4f16.onnx'];
          var dataBuf = r.res.modelBufs['onnx/model_q4f16.onnx_data'];
          var graphBlob = new Blob([graphBuf], { type: 'application/octet-stream' });
          var dataBlob = new Blob([dataBuf], { type: 'application/octet-stream' });
          var pack = {
            manifest: manifest,
            modelBlob: graphBlob,
            modelDataBlob: dataBlob,
            modelObjectUrl: URL.createObjectURL(graphBlob),
            files: {
              config: parseJsonBytes(r.small['config.json'], 'config.json'),
              generationConfig: parseJsonBytes(r.small['generation_config.json'], 'generation_config.json'),
              tokenizer: new Uint8Array(r.small['tokenizer.json']),
              tokenizerConfig: parseJsonBytes(r.small['tokenizer_config.json'], 'tokenizer_config.json'),
              chatTemplate: r.small['chat_template.jinja'] ? decodeText(r.small['chat_template.jinja']) : null,
              license: r.small['LICENSE'] ? decodeText(r.small['LICENSE']) : null
            },
            totalBytes: totalBytes,
            fromCache: !!r.res.fromCache
          };
          /* --- store in Cache Storage for next time --------------- */
          if (cacheAvailable() && !r.res.fromCache) {
            var name = cacheName;
            var toStore = [];
            modelEntries.forEach(function (entry) {
              toStore.push([cacheKey(entry.path),
                new Blob([r.res.modelBufs[entry.path]], { type: 'application/octet-stream' })]);
            });
            smallEntries.forEach(function (entry) {
              toStore.push([cacheKey(entry.path),
                new Blob([r.small[entry.path]], { type: 'application/octet-stream' })]);
            });
            global.caches.open(name).then(function (c) {
              var seq = Promise.resolve();
              toStore.forEach(function (pair) {
                seq = seq.then(function () { return c.put(pair[0], new Response(pair[1])); });
              });
              return seq;
            }).catch(function () { /* caching is a bonus, never a failure */ });
          }
          currentPack = pack;
          status.state = 'ready';
          status.loadedBytes = totalBytes;
          status.fromCache = pack.fromCache;
          progress('ready');
          return pack;
        })
        .catch(function (e) {
          status.state = 'error';
          status.error = e;
          throw e;
        })
        .finally(function () { currentLoad = null; });
    })();
    return currentLoad;
  }

  function unloadNeuralPack(options) {
    options = options || {};
    var done = Promise.resolve();
    if (options.deleteCache && cacheAvailable()) {
      done = global.caches.keys().then(function (names) {
        var seq = Promise.resolve();
        names.forEach(function (n) {
          if (n.indexOf(CACHE_PREFIX) === 0) {
            seq = seq.then(function () { return global.caches.delete(n); });
          }
        });
        return seq;
      }).catch(function () { /* cache cleanup is best-effort */ });
    }
    return done.then(function () {
      if (currentPack) {
        try { URL.revokeObjectURL(currentPack.modelObjectUrl); } catch (e) {}
        currentPack = null;
      }
      status = { state: 'idle', loadedBytes: 0, totalBytes: 0, shardIndex: 0, shardCount: 0, fromCache: false, error: null };
    });
  }

  function clearNeuralCache() {
    if (!cacheAvailable()) return Promise.resolve();
    return global.caches.keys().then(function (names) {
      var seq = Promise.resolve();
      names.forEach(function (n) {
        if (n.indexOf(CACHE_PREFIX) === 0) {
          seq = seq.then(function () { return global.caches.delete(n); });
        }
      });
      return seq;
    });
  }

  function getStatus() {
    return { state: status.state, loadedBytes: status.loadedBytes, totalBytes: status.totalBytes,
             shardIndex: status.shardIndex, shardCount: status.shardCount,
             fromCache: status.fromCache, error: status.error ? String(status.error) : null };
  }

  function configure(opts) {
    opts = opts || {};
    if (opts.basePath) {
      basePath = String(opts.basePath);
      if (basePath.slice(-1) !== '/') basePath += '/';
    }
  }

  global.NeuralPack = {
    configure: configure,
    loadNeuralPack: loadNeuralPack,
    unloadNeuralPack: unloadNeuralPack,
    clearNeuralCache: clearNeuralCache,
    getStatus: getStatus,
    /* Exposed for tests: the pure helpers, no DOM, no network. */
    _sha256Hex: sha256Hex,
    _cacheNameFor: cacheNameFor
  };
})(typeof window !== 'undefined' ? window : globalThis);
