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
