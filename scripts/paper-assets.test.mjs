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

test("the registered Next.js publisher runs without a local receipt", () => {
  const workflow = readFileSync(".github/workflows/production-delivery.yml", "utf8");
  assert.match(workflow, /uses: tsilva\/\.github\/\.github\/workflows\/broker-next\.yml@[a-f0-9]{40}\s/);
  assert.doesNotMatch(workflow, /VERCEL_TOKEN|secrets:\s*inherit/);
  assert.match(workflow, /project_name: modelarchviz\s/);
  assert.match(workflow, /cache-contract: true/);
  assert.match(workflow, /purge-homepage: true/);
  assert.equal(readdirSync(".github/workflows").includes("public-asset-receipt.yml"), false);
});

test("CI generates model inputs once before reusing them for type checking and build", () => {
  const { scripts } = JSON.parse(readFileSync("package.json", "utf8"));
  assert.match(scripts.test, /\bpnpm test:highlights\b/);
  assert.match(scripts["test:highlights"], /^pnpm generate:model-artifacts && /);
  const ci = readFileSync(".github/actions/node-pnpm-checks/action.yml", "utf8");
  assert.match(ci, /run: pnpm test\n[\s\S]*run: pnpm exec tsc --noEmit\n[\s\S]*node --test scripts\/model-highlight-catalog\.test\.mjs\s+pnpm exec next build\n[\s\S]*git diff --exit-code/);
  assert.doesNotMatch(ci, /pnpm (?:run )?(?:generate:model-artifacts|build|typecheck)\b/);
});

test("the published stylesheet bundles the local icons without separate SVG assets", async () => {
  const { iconCss } = await import("./generate-icon-css.mjs");
  const styles = readFileSync("app/globals.css", "utf8");
  const icons = readFileSync("app/icons/symbols.css", "utf8");
  assert.equal(icons, iconCss());
  assert.match(styles, /@import "\.\/icons\/symbols\.css"/);
  assert.doesNotMatch(styles, /url\([^)]*\.svg/);
  for (const [, name] of styles.matchAll(/var\((--(?:devicon|tabler)-[\w-]+)\)/g)) {
    assert.ok(icons.includes(name + ":"), name);
  }
});
