<p align="center">
  <img src="./logo.png" alt="ModelArchViz" width="420" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🧭 Explore model architectures beside the code that defines them 🧭</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/modelarchviz/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/modelarchviz/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/modelarchviz/actions/workflows/production-delivery.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/modelarchviz/production-delivery.yml?branch=main&amp;label=Deploy" alt="Production delivery workflow status on main" /></a>
  <a href="https://github.com/tsilva/modelarchviz/blob/main/.github/workflows/ci.yml"><img src="https://img.shields.io/badge/Node.js%20tested-24-blue" alt="Tested with Node.js 24" /></a>
  <a href="https://github.com/tsilva/modelarchviz/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

ModelArchViz shows how neural network architectures map to code. Select a
model and a layer to highlight its PyTorch or JAX implementation alongside
the architecture diagram and source paper or model card.

## Try it

Open [MLP in ModelArchViz](https://modelarchviz.tsilva.eu/models/mlp) and
select **Hidden 1**. The block expands and highlights the projection and
sigmoid in the code. Switch between **PyTorch** and **JAX** to compare them.
Select **MLP (1986)** at the bottom of the architecture pane to open the paper.

## Run locally

```bash
git clone https://github.com/tsilva/modelarchviz.git
cd modelarchviz
pnpm install --frozen-lockfile
pnpm dev --port auto
```

Open the local URL printed by the development server.

See [development](docs/development.md) for notebook generation, build
commands, and optional chat configuration. The
[EmbeddingGemma 2 example](docs/embeddinggemma2.md) documents its architecture
and fidelity checks.

## License

[MIT License](LICENSE).
