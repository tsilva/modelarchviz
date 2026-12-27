# Production delivery

A successful `CI` completion for a push to `main` triggers `.github/workflows/production-delivery.yml` through `workflow_run`. After secret scanning, it calls `vercel-fleet.yml` in public `tsilva/.github`. That entry point calls the trusted OIDC workflow at a reviewed full commit SHA. The privileged job checks out only the shared implementation, rechecks the same latest main commit's already successful CI, and syncs its fixed Production allowlist. The separate `broker-next.yml` entry point builds the exact commit, stages its prebuilt artifact on Vercel, verifies that deployment, then promotes it to production. Vercel's automatic Git deployments remain disabled so they cannot race synchronization.

On main pushes CI scans the exact file snapshot alongside application checks.
The shared eligibility workflow checks CI and compares changes concurrently.
Missing matching snapshot evidence requires a fresh scan before delivery.
Only setup can overlap configuration sync. Production settings, build and
submission require confirmed sync. Artifact processing can start during staging,
but promotion requires matching staged evidence and completed verification.
A failed stage can leave unused immutable artifacts.

Automatic delivery accepts only successful main-push CI from this repository,
for the same SHA as the delivery run and the current head of `main`. The CI
workflow path, immutable repository IDs, run ID and rerun attempt are checked
again against GitHub before secret access. Failed, cancelled, forked, stale or
superseded runs cannot deploy. Manual and secret-change relay dispatches remain
available, but fail immediately if the latest exact-commit CI is not already
successful. CI artifacts and caches are not imported into the trusted sync job.

Infisical remains the source of application secrets. The shared GitHub reader has Viewer access to the assigned production vaults, and the completed rollout requires its server-side OIDC policy to match the exact approved reusable workflow revision, caller repository IDs, owner ID, main branch and Production context. The trusted `apps.json` selects the source vault and destination from the immutable caller repository ID; app files and inputs cannot change that mapping. The reader itself can access all assigned vaults inside the trusted job. The Infisical reader token stays in the trusted job, which sends the allowlisted values only to their configured Production destination. The pinned deployment broker reads `VERCEL_TOKEN` through GitHub OIDC from the isolated `modelarchviz-vercel-broker` Infisical project (`prod`, root). Only trusted Vercel operations receive the credential. The build and Cloudflare asset publisher never receive it.

The shared [trust contract](https://github.com/tsilva/.github/blob/main/.github/actions/production-delivery/README.md) explains how the protected `main` entry points and the immutable OIDC workflow work together. Source/destination mappings, credential handling and boundary tests are maintained centrally; no app code executes in the privileged job.

The workflow does not run on pull requests or forks, export `.env` files, upload secret artifacts, delete secret variables, or change preview/development variables. All required source keys and destination targets are checked before writes. Failed CI or sync prevents deployment. Existing production remains live on failure.

Automatic secret-change delivery uses a standalone Cloudflare Worker with a private GitHub App, independent of application deployments. Each vault's signed General webhook is restricted to `prod`, `/`, and `secrets.modified`. The relay receives event metadata and never fetches application secrets. It verifies raw-body HMACs and timestamps, stores pending routing metadata durably, coalesces bursts and retries dispatches during GitHub outages. A per-repository installation token starts only the fixed entry workflow on `main`. The relay endpoint is `https://production-deployment-relay.tsilva-production-delivery.workers.dev/infisical`. Webhook activation and per-app live verification are required before calling the automatic path operational.

Use **Actions → Production delivery → Run workflow → main** to recover after fixing a failed workflow. A relay acknowledgement confirms durable acceptance, and a GitHub dispatch acknowledgement confirms only that the run was accepted. Neither confirms deployment success. There is no polling schedule. Deployment credentials expire after one year and need rotation before expiry.

Native Infisical syncs are disabled after this workflow has successfully replaced them. Rotate the deployment credential in its dedicated Infisical project independently of application keys.

Production chat calls OpenRouter directly using the production vault's `OPENROUTER_API_KEY`. AgentBridge is used only for local development and is not in the production delivery allowlist. The default production model is `deepseek/deepseek-v4.1-flash-1017`, with reasoning disabled and a 900-token response limit; `OPENROUTER_MODEL` can override it in the deployment environment. Vercel previews also require their own OpenRouter key, configured separately; this workflow does not modify preview variables.

A missing production key makes chat return HTTP 503 without falling back to a local gateway. Keep production credentials in the isolated `modelarchviz-production` vault and use the existing OIDC delivery flow to sync them to Vercel. No development credential is copied into production.

Production delivery classifies public settings through the pinned `configNames` list; all other allowlisted values remain write-only Secrets. Vercel’s Require Separate Values policy stays enabled: real Production secrets must differ from non-production values. Existing variables are updated by their exact Production IDs. A legacy Secret explicitly listed as public configuration is replaced only in Production because Vercel cannot convert it to Config in place; Preview and Development rows are preserved. Provider responses and credential values are never logged. A failed sync holds deployment; rerun delivery after fixing the named key at its source.

## Staging a prebuilt deployment

Use **Actions → Production delivery → Run workflow → main** with **stage_prebuilt** selected to build and verify a Vercel deployment while production domains keep serving the live release. Leave the option clear for a production delivery.

GitHub Actions seals the source maps from the exact Production build and removes them from the prebuilt deployment. The trusted shared upload job reads the central Sentry upload token from Infisical and confirms that Sentry processed the bundle before Production promotion. The build receives only public Sentry configuration.

## Automatic release filtering

CI still runs on `main`. Before automatic delivery, GitHub compares the candidate
with the last confirmed promotion. Changes limited to Markdown in `docs/`,
allowlisted root documents and recognized standalone tests skip deployment.
An explicitly skipped delivery cannot become the comparison baseline.
The check considers both names of a renamed file. Mixed changes, missing history,
divergent commits and comparisons of 300 or more files follow normal delivery.
Manual and secret-change dispatches still require successful CI and bypass this filter.

## Immutable public files

The pinned shared `broker-next.yml` sets `NEXT_R2=true` for staging.
After sealing source maps it extracts Next.js browser assets and the public paper PDFs.
The public origin is `https://assets-modelarchviz.tsilva.eu`. Keep the Worker matched
to the reviewed workflow revision and the site bucket. Only public assets
belong there. Keep browser workers and API routes on the site origin. Configure a
Cloudflare response rule for errors under the asset host’s public prefix
so premature requests receive no-store. Verify both anonymous and CORS
requests when changing delivery settings.

The full manifest and its digest identify the dependencies of each deployment.
Routine builds may omit unchanged upload bytes. Every missing local file must
already match in storage. The publisher passes its verified index
directly to promotion for checksum validation and caching. An unavailable
index falls back to the full handoff. Changes to delivery, asset generation or
storage also require a complete handoff. Both paths verify every stored object.

The hosted publisher verifies the public manifest, changed files and anonymous
Next.js responses after storage succeeds. Carry forward only unchanged files
from a verified promotion. Missing history requires a full check. An identified
Cloudflare challenge still requires a successful independent hosted read with
the same headers, byte and digest checks. No operator receipt is accepted.

A full rerun sends every file. Preserve older assets through rollback and
open-session coverage. After promotion the browser checks the canonical
homepage and its exact deployment IDs.

Lighthouse scores run daily and on manual request. Scheduled checks skip
a deployment that already has a successful audit. Delivery still verifies
the promoted version on every release.

## Public page freshness

Cloudflare caches anonymous HTML for the homepage and model detail pages
for 24 hours. The Cloudflare-only header in `vercel.json` opts pages in.
Browsers revalidate. Exclude queries, cookies, credentials, ranges, framework
payloads and Next.js router prefetch requests. Keep PURGE beside GET and HEAD in the rule.

Keep the publisher's homepage purge. After promotion, the pinned
`invalidate` job purges `modelarchviz.tsilva.eu`, including new and retired
routes. Pin it to the cache contract revision. Leave the separate asset
host untouched. On rollback, purge the same site hostname and verify the
restored release on the homepage and individual pages.

## Public HTML verification

Production delivery checks Cloudflare's ordered cache rules and the
registered purge targets while staging. Promotion requires a warm HIT on
the canonical homepage. After the targeted purge, prefer a cache hit
for the promoted release at the original Cloudflare location before expiry.
If routing changes completely, both browser contexts must return HITs for
that release in two consecutive rounds before expiry. This verifies freshness
at the new edge. A stale response blocks this fallback. The browser revalidates HTML. Query, cookie, authorization
and range requests and Next.js data and router prefetch requests must bypass shared caching.
Anonymous browser GETs with `Sec-Purpose: prefetch` can reuse warm HTML.
Cloudflare can return HTTP 503 for cold prefetches without contacting the origin.
Keep the separate live bundle check enabled.

For a read-only check, run **Production delivery** on main with only
`cache_audit` enabled. The scheduled check runs daily and validates the
last promoted version even after a documentation-only change. Neither
audit publishes or purges. Inspect the cache job summary for the release,
location, cache age and bypass checks. Review provider drift against all
affected hosts before updating the shared policy. Reuse an existing rule
when the scope and exclusions match.

## Early Hints

Keep the public asset origin in the HTML response’s preconnect `Link` header.
Cloudflare can send it in an HTTP 103 response while the page loads. A cached
response may arrive first.

## Static page packaging

The homepage and model detail pages are immutable within a release. The model catalog supplies the allowed route IDs. Preserve the separate chat API, canonical metadata, source bundles, notebooks and PDF resources.

The page entry points reject request-time rendering during the build. Production needs a reviewed shared packaging revision that also converts the Vercel prerenders to static HTML and React navigation files. A successful Next.js build alone does not establish that conversion. Verify the staged file inventory, canonical URLs, client navigation, missing-path behavior and Cloudflare cache bypasses before promotion. Preserve the previous deployment and its immutable assets for rollback.

After Next.js compiles, `pnpm build` runs `scripts/check-chat-build.mjs`.
It checks the generated manifests for the chat route and rejects builds that
expect `NEXT_DEPLOYMENT_ID` at runtime. For `NEXT_R2=true`, the embedded
deployment ID must match the delivery job's `VERCEL_DEPLOYMENT_ID`
(`gha-<run>-<attempt>`). A failed check stops the build before staging.

After promotion, verify that a GET to `/api/chat` returns 405 and an empty JSON POST returns 400 without contacting the model provider. Both responses must bypass shared caching.
