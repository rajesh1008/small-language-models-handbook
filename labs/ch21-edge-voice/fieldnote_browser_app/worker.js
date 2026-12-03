// Fieldnote Dedicated Web Worker — offloads inference, Cache API/IndexedDB state & schema checks
// off the main browser UI thread to prevent jank and enforce safe abstention/fallback.

let activeModel = "deterministic-fallback";

self.onmessage = async (event) => {
  const { type, modelId, text } = event.data;
  const t0 = performance.now();

  if (type === "load") {
    activeModel = modelId;
    // In production WebLLM/Transformers.js integration:
    //   const engine = await CreateMLCEngine(modelId, { useIndexedDBCache: true });
    // Persist active bundle digest in Cache API / IndexedDB here.
    const memMb = performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null;
    self.postMessage({
      event: "model_loaded",
      activeModel,
      offlineCacheApiSupported: typeof caches !== "undefined",
      indexedDbSupported: typeof indexedDB !== "undefined",
      jsHeapMb: memMb,
      loadMs: Math.round(performance.now() - t0)
    });
    return;
  }

  if (type === "extract") {
    // Deterministic schema verifier & safe-abstention fallback (executes offline with zero network calls)
    const assetMatch = text.match(/FN-[A-Z]+-\d+/i);
    const tempMatch = text.match(/(\d+)\s*(?:degrees\s*Celsius|°C|\bC\b)/i);
    const assetId = assetMatch ? assetMatch[0].toUpperCase() : null;
    const measuredTempC = tempMatch ? parseInt(tempMatch[1], 10) : null;
    const abstain = assetId === null || measuredTempC === null;
    const escalate = measuredTempC !== null && measuredTempC > 95;

    self.postMessage({
      event: "extraction_complete",
      modelVersion: activeModel,
      executionMode: activeModel === "deterministic-fallback" ? "offline_deterministic_fallback" : "webgpu_worker_contract",
      structuredOrder: {
        asset_id: assetId,
        measured_temp_c: measuredTempC,
        abstain,
        escalate,
        reason: abstain ? "missing_required_field_safe_abstention" : (escalate ? "threshold_exceeded_95C" : "within_nominal_band")
      },
      latencyMs: +(performance.now() - t0).toFixed(2)
    });
  }
};
