"""Week 6 visual retrieval experiment: late-interaction page-image retrieval (ColQwen) against the text pipeline.

``subset`` and ``fusion`` are pure (main venv, tested). ``colqwen`` runs in the separate ``.venv-visual`` (CUDA torch +
colpali-engine; the main venv's torch is a CPU build and colpali-engine would change it). ``experiment`` (main venv)
builds the candidate pages, ranks them with the frozen text pipeline and writes ``results/w6-visual.json``.
"""
