<p align="center">
  <img src="./logo.png" alt="ModelArchViz" width="420" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🧭 Explore model architectures beside the code that defines them 🧭</strong>
  <!-- repo-tagline:end -->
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
