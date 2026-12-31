// Compare the browser build with native Python on the benchmark goals.
//   npm install pyodide@314.0.8          (in any folder; run this script from that folder)
//   node .../demo/web/check.mjs BUNDLE.zip goals.json out.jsonl [part] [parts]
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const { loadPyodide } = await import(pathToFileURL(createRequire(`${process.cwd()}/`).resolve("pyodide")).href.replace(/pyodide\.js$/, "pyodide.mjs"));
const [bundle, goals, out, part = "0", parts = "1"] = process.argv.slice(2);
const t0 = performance.now();
const py = await loadPyodide();
await py.loadPackage("numpy", { messageCallback: () => {} });
py.unpackArchive(new Uint8Array(readFileSync(bundle)), "zip", { extractDir: "/camber" });
py.globals.set("goals_text", readFileSync(goals, "utf8"));
py.globals.set("part", +part);
py.globals.set("parts", +parts);
const rows = py.runPython(`
import sys, json, time
sys.path.insert(0, "/camber")
import camber_web
from camber import Goal, solve
camber_web.use_table("/camber/table.zip")
print("loaded")
rows = []
for it in json.loads(goals_text)["goals"][part::parts]:
    t = time.perf_counter()
    d = solve.design(Goal.from_dict(it["goal"]), max_calls=camber_web.WEB_CALLS)
    rows.append(json.dumps({"id": it["id"], "passed": d.passed, "calls": d.calls, "start": d.start, "changed": d.changed, "cst": [round(float(v), 7) for v in d.cst], "ms": round(1000 * (time.perf_counter() - t), 1)}))
"\\n".join(rows)
`);
writeFileSync(out, rows + "\n");
console.log(`part ${part}: ${rows.split("\n").length} goals in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
