// Runs Camber's Python code in the visitor's browser. The page sends a form; this worker sends back progress and the result.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const BUNDLE = new URL("BUNDLE_NAME", import.meta.url);
let solve;

async function start() {
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const [py, zip] = await Promise.all([
    loadPyodide({ indexURL: PYODIDE }),
    fetch(BUNDLE).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.arrayBuffer(); }),
  ]);
  await py.loadPackage("numpy", { messageCallback: () => {} });
  py.unpackArchive(zip, "zip", { extractDir: "/camber" });
  py.globals.set("report", n => postMessage({ type: "progress", n }));
  solve = py.runPython(`
import sys
sys.path.insert(0, "/camber")
import camber_web
camber_web.use_table("/camber/table.zip")
camber_web.on_check(report)
camber_web.run_json
`);
}

const ready = start();
ready.then(() => postMessage({ type: "ready" }), e => postMessage({ type: "failed", text: String(e?.message || e) }));

onmessage = async ({ data }) => {
  try {
    await ready;
  } catch {
    return; // the page already has the "failed" message
  }
  try {
    postMessage({ type: "result", id: data.id, result: JSON.parse(solve(JSON.stringify(data.form))) });
  } catch (e) {
    postMessage({ type: "result", id: data.id, result: { error: "Something went wrong in the solver. Change a limit and try again.", detail: String(e?.message || e) } });
  }
};
