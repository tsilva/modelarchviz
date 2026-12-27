import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = file => JSON.parse(readFileSync(file, "utf8"));
const { config } = read(".next/required-server-files.json");
const routes = read(".next/server/app-paths-manifest.json");

assert.ok(routes["/api/chat/route"], "Missing chat API route");
assert.equal(config.experimental.runtimeServerDeploymentId, false,
  "The prebuilt chat function cannot read a deployment ID at runtime");
if (process.env.NEXT_R2 === "true") {
  const expected = process.env.VERCEL_DEPLOYMENT_ID;
  assert.match(expected ?? "", /^gha-\d+-\d+$/, "Missing delivery release ID");
  assert.equal(config.deploymentId, expected, "Chat build has the wrong release ID");
}

console.log("Verified chat route and build-time deployment ID configuration.");
