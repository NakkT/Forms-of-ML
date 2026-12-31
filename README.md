# Forms of ML

An interactive guide to six neural networks: feedforward, convolutional, recurrent,
autoencoder, generative adversarial (GAN) and transformer. Each has a working diagram,
graphs and its Python code with every line explained. The networks are trained in Python
and then run in the browser.

Live page: https://nakkt.github.io/Forms-of-ML/ (or open `index.html` in a browser).

- `networks/` the six PyTorch programs, one per network. The page shows these files.
- `build.py` trains all six and writes `index.html` from `template.html`. Run it after
  changing a network or the template: `pip install torch scikit-learn`, then
  `python build.py` (about a minute). Don't edit `index.html` by hand.
- `app.js` the interactive diagrams and graphs.

## How it's built

`python how_its_built.py` explains the project piece by piece.
