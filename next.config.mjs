import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { isAbsolute, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { withSentryConfig } from "@sentry/nextjs/config";
/** @type {import('next').NextConfig} */
const handoffSourceMaps = process.env.SENTRY_MAP_HANDOFF === "true";

async function injectServerDebugIds({ distDir }) {
  const cli = process.env.SENTRY_HANDOFF_CLI;
  if (!cli || !isAbsolute(cli)) {
    throw new Error("Missing the verified Sentry CLI for the source-map handoff.");
  }
  execFileSync(cli, ["sourcemaps", "inject", "."], {
    cwd: resolve(distDir, "server"),
    env: { HOME: process.env.RUNNER_TEMP, NODE_ENV: "production" },
    stdio: "inherit",
  });
}

const papers = Object.fromEntries(readdirSync("public/papers")
  .filter(name => /^[a-z0-9-]+\.pdf$/.test(name))
  .map(name => [name, createHash("sha256").update(readFileSync("public/papers/" + name)).digest("hex")]));

const nextConfig = {
  env: {
    NEXT_PUBLIC_PAPER_HASHES: JSON.stringify(papers),
    NEXT_PUBLIC_PAPER_CDN: process.env.NEXT_R2 === "true" ? "https://assets-modelarchviz.tsilva.eu" : "",
  },
  ...(process.env.NEXT_R2 === "true"
    ? { assetPrefix: "https://assets-modelarchviz.tsilva.eu/site-assets/next" }
    : {}),
  // The prebuilt chat function must retain the build's release ID at startup.
  experimental: { runtimeServerDeploymentId: false },
  productionBrowserSourceMaps: handoffSourceMaps,
  ...(handoffSourceMaps ? { compiler: { runAfterProductionCompile: injectServerDebugIds } } : {}),
  ...(handoffSourceMaps ? { turbopack: { debugIds: true } } : {}),
};

const isHostedBuild = process.env.VERCEL === "1" && Boolean(process.env.VERCEL_DEPLOYMENT_ID);

export default withSentryConfig(nextConfig, {
  sourcemaps: { disable: handoffSourceMaps || !isHostedBuild },
  useRunAfterProductionCompileHook: isHostedBuild && !handoffSourceMaps ? undefined : false,
  // For all available options, see:
  // https://www.npmjs.com/package/@sentry/webpack-plugin#options

  org: "tsilva",

  project: "modelarchviz",

  // Only print logs for uploading source maps in CI
  silent: !process.env.CI,

  // For all available options, see:
  // https://docs.sentry.io/platforms/javascript/guides/nextjs/manual-setup/

  // Upload a larger set of source maps for prettier stack traces (increases build time)
  widenClientFileUpload: true,

  // Route browser requests to Sentry through a Next.js rewrite to circumvent ad-blockers.
  // This can increase your server load as well as your hosting bill.
  // Note: Check that the configured route will not match with your Next.js middleware, otherwise reporting of client-
  // side errors will fail.
  tunnelRoute: "/monitoring",

  webpack: {
    disableSentryConfig: !isHostedBuild,
    // Tree-shaking options for reducing bundle size
    treeshake: {
      // Automatically tree-shake Sentry logger statements to reduce bundle size
      removeDebugLogging: true,
    },
  },
});
