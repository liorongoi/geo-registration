// Licence gate for the web app's shipped packages (SRS NFR-AUD-002), as
// tools/check_licenses.py is for Python's: every runtime package, and every package it
// pulls in, must carry a licence on the allow-list. Development tools are not shipped.
import { readFileSync } from "node:fs";

const ALLOWED =
  /^(MIT|ISC|BSD-2-Clause|BSD-3-Clause|0BSD|Apache-2\.0|OFL-1\.1|CC0-1\.0|Unlicense|Zlib)$/;
const lock = JSON.parse(readFileSync(new URL("../package-lock.json", import.meta.url)));
const failures = [];
let checked = 0;
for (const [path, pkg] of Object.entries(lock.packages)) {
  if (!path || pkg.dev) continue;
  checked += 1;
  const licence = pkg.license ?? "";
  // An SPDX expression: one of the OR choices must be allowed in all its AND parts. One
  // that groups an OR inside an AND is not read here: it fails, for a person to check.
  const flat = licence.replace(/^\((.*)\)$/, "$1");
  const ok =
    !/[()]/.test(flat) &&
    flat.split(/ OR /).some((choice) => choice.split(/ AND /).every((l) => ALLOWED.test(l.trim())));
  if (!ok) failures.push(`${path.replace(/^.*node_modules\//, "")}: ${licence || "no licence"}`);
}
if (failures.length) {
  console.error(`licences not on the allow-list:\n  ${failures.join("\n  ")}`);
  process.exit(1);
}
console.log(`${checked} shipped packages, all on the allow-list`);
