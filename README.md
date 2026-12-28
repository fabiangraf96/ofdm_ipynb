# OFDM from scratch

An interactive Jupyter notebook that builds an OFDM (orthogonal frequency-division multiplexing) link from scratch, one idea at a time, with plots and sliders you can change.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fabiangraf96/ofdm_ipynb/blob/main/ofdm.ipynb)

Open it in Google Colab: <https://colab.research.google.com/github/fabiangraf96/ofdm_ipynb/blob/main/ofdm.ipynb>

## Chapters

1. **Why OFDM? The problem with short pulses** - why one fast carrier is a bad idea.
2. **IQ modulation and QAM** - mapping bits to complex symbols.
3. **From one carrier to many** - orthogonal subcarriers and their spectra.
4. **Doing it with an IFFT** - the efficient way to build the signal.
5. **A complete OFDM link** - transmitter, channel and receiver.
6. **Why OFDM wins: multipath and the cyclic prefix** - equalisation with one tap per subcarrier.
7. **Summary**

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook ofdm.ipynb
```

Run all cells once (Run > Run All Cells), then move the sliders.

## Source and regenerating `ofdm.ipynb`

`ofdm.py` ([jupytext](https://jupytext.readthedocs.io/) percent format) is the source of truth. It also contains hidden test cells (tag `hidden-test`) whose asserts check the maths. `ofdm.ipynb` is generated from it; do not edit it by hand:

```bash
source .venv/bin/activate
./make_notebook.sh      # jupytext -> execute -> strip hidden tests/widget state -> ofdm.ipynb
pytest -q               # checks the generated notebook
```

The setup cell installs `ipywidgets` only in the browser (Pyodide/JupyterLite); in Colab and local Jupyter nothing is installed.

## License

Code: [MIT](LICENSE). Text (the explanations in the notebook): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
