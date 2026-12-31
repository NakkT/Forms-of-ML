"""How Forms of ML is built, explained in plain words.

    python how_its_built.py

Each step names the files it talks about. The script stops if one has gone
missing, so the explanation can't quietly fall out of date.
"""

import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent

IDEA = """
Six small neural networks are written and trained in Python, then run again in
the browser so you can watch each part work.
"""

# (what this step is, the files that do it, how it works)
STEPS = [
    ('The six networks',
     ['networks/feedforward.py', 'networks/convolutional.py', 'networks/recurrent.py', 'networks/autoencoder.py', 'networks/gan.py', 'networks/transformer.py'],
     'Each file is a complete PyTorch program that makes its own data and trains one network, with every line commented. The page shows these exact files.'),
    ('Train and build the page',
     ['build.py', 'template.html', 'index.html'],
     'build.py runs all six, collects their weights, losses and snapshots, and puts them with the commented code into template.html to write index.html. Edit the template or a network, never index.html.'),
    ('Run them in the browser',
     ['run.py', 'app.py'],
     'run.py does the same math as PyTorch with the trained weights. app.py draws the diagrams and graphs, and lights up the matching code when a button is pressed. The two shaded maps are worked out by build.py, because doing that in the browser would be slow.'),
    ('Python in the browser',
     ['boot.js', 'vendor/micropython/micropython.wasm'],
     'Browsers only run JavaScript by themselves, so the page carries MicroPython, a small Python. boot.js starts it and hands it run.py and app.py.'),
]


def main():
    print("How Forms of ML is built")
    print()
    print(textwrap.fill(" ".join(IDEA.split()), 78))
    for number, (title, files, explanation) in enumerate(STEPS, 1):
        missing = [f for f in files if not (HERE / f).exists()]
        if missing:
            sys.exit(f"This explanation is out of date. Missing: {', '.join(missing)}")
        print(f"\n{number}. {title}")
        print(f"   Files: {', '.join(files)}")
        print(textwrap.fill(explanation, 78, initial_indent="   ", subsequent_indent="   "))


if __name__ == "__main__":
    main()
