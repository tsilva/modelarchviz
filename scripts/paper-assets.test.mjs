import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { createHash } from "node:crypto";

test("the public paper index binds every PDF to its exact contents", async () => {
  const prior = process.env.NEXT_R2;
  try {
    process.env.NEXT_R2 = "true";
    const { default: config } = await import("../next.config.mjs?public-assets");
    const cdn = "https://assets-modelarchviz.tsilva.eu";
    assert.equal(config.assetPrefix, cdn + "/site-assets/next");
    assert.equal(config.env.NEXT_PUBLIC_PAPER_CDN, cdn);
    const hashes = JSON.parse(config.env.NEXT_PUBLIC_PAPER_HASHES);
    const names = readdirSync("public/papers").filter(name => name.endsWith(".pdf"));
    assert.ok(names.length);
    assert.deepEqual(Object.keys(hashes).sort(), names.sort());
    for (const name of names) {
      const digest = createHash("sha256").update(readFileSync("public/papers/" + name)).digest("hex");
      assert.equal(hashes[name], digest, name);
    }
    delete process.env.NEXT_R2;
    const { default: local } = await import("../next.config.mjs?local-assets");
    assert.ok(!local.assetPrefix);
    assert.equal(local.env.NEXT_PUBLIC_PAPER_CDN, "");
  } finally {
    if (prior === undefined) delete process.env.NEXT_R2;
    else process.env.NEXT_R2 = prior;
  }
});

test("the owner receipt is scoped to this repository and the successful storage attempt", () => {
  const workflow = readFileSync(".github/workflows/public-asset-receipt.yml", "utf8");
  assert.ok(workflow.includes('run-name: R2 ${{ inputs.run_id }}-${{ inputs.attempt }} ${{ inputs.manifest }}'));
  assert.ok(workflow.includes('"$GITHUB_REPOSITORY_ID" == 1253290016'));
  assert.ok(workflow.includes('api="repos/tsilva/modelarchviz/actions/runs/$RELEASE"'));
  assert.ok(workflow.includes('"$attempt" == "$EXPECTED_ATTEMPT"'));
  assert.match(workflow, /Publish and verify immutable storage"[\s\S]*?\.conclusion == "success"/);
  assert.ok(workflow.includes('name="public-assets-$RELEASE-$attempt-$DIGEST"'));
  assert.doesNotMatch(workflow, /actions\/checkout|id-token: write/);
});

test("CI generates model inputs once before reusing them for type checking and build", () => {
  const { scripts } = JSON.parse(readFileSync("package.json", "utf8"));
  assert.match(scripts.test, /\bpnpm test:highlights\b/);
  assert.match(scripts["test:highlights"], /^pnpm generate:model-artifacts && /);
  const ci = readFileSync(".github/actions/node-pnpm-checks/action.yml", "utf8");
  assert.match(ci, /run: pnpm test\n[\s\S]*run: pnpm exec tsc --noEmit\n[\s\S]*node --test scripts\/model-highlight-catalog\.test\.mjs\s+pnpm exec next build\n[\s\S]*git diff --exit-code/);
  assert.doesNotMatch(ci, /pnpm (?:run )?(?:generate:model-artifacts|build|typecheck)\b/);
});
