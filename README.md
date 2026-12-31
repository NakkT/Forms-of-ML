# Forms of ML

An interactive guide to six neural networks: feedforward, convolutional, recurrent,
autoencoder, generative adversarial (GAN) and transformer. Each has a working diagram,
graphs and its Python code with every line explained. The networks are trained in Python
and then run in the browser, also in Python, with [MicroPython](https://micropython.org).

Live page: https://nakkt.github.io/Forms-of-ML/

- `networks/` the six PyTorch programs, one per network. The page shows these files.
- `build.py` trains all six and writes `index.html` from `template.html`. Run it after
  changing a network or the template: `pip install torch scikit-learn`, then
  `python build.py` (about a minute). Don't edit `index.html` by hand.
- `app.py` the interactive diagrams and graphs, and `run.py` the math that runs the networks.
- `boot.js` the one piece of JavaScript: it starts Python (MicroPython, copied into `vendor/`).

To try the page on your own computer, serve the folder (`python -m http.server`), since browsers
don't run the Python from a double-clicked file.

## How it's built

`python how_its_built.py` explains the project piece by piece.
