# STEP Conditioning with Machine Learning: worked examples

Class project for **ME 5774: Machine Learning for Mechanical Engineers** (Virginia Tech, Fall 2026), Nathan Fikes.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nfikes/STEP_Conditioning_ML_Project/blob/main/STEP_Conditioning_ML_Project_Examples.ipynb)

The project conditions vendor 3D models of PCB components (STEP files) through ten steps (repair, identity, seating, pins, front,
separate, hitboxes, pin functions, footprint, color), seven of them with trained machine-learning models. The notebook
**`STEP_Conditioning_ML_Project_Examples.ipynb`** loads 10 example models from this repository, shows each step's model parameters
and its result on the ten examples (marked right or wrong against a hand-checked answer), and ends with the test scores on the full
corpus. The step results come from one run of the real pipeline and are stored here, so the notebook needs only numpy, pandas,
matplotlib and scipy and runs in under a minute.

| Path | What |
|---|---|
| `STEP_Conditioning_ML_Project_Examples.ipynb` | the notebook (outputs included) |
| `stepviz.py` | helper: downloads the data and draws the 3D models with matplotlib |
| `models/blank/` | the 10 blank STEP models |
| `steps/` | per example: the mesh after every step (`.npz`) and what each step did, with its verdict (`.json`) |
| `topologies/` | structure of the shipped models: trees, nodes, hyperparameters, layer sizes (no weights) |
| `results/` | test scores on the corpus and the model bake-off table |

The examples are KiCad library parts from the project's corpus, turned into realistic blanks by the project's corruption generator.
The shipped models were retrained on all the data after testing, so they have seen these parts (not these blanks); the examples are
a demonstration, and the real accuracy is the test table at the end of the notebook.

## Credits and license

* The 3D models in `models/` and the meshes in `steps/` are derived from the [KiCad 3D library](https://gitlab.com/kicad/libraries/kicad-packages3D)
  (© KiCad library contributors) and are shared under **CC-BY-SA 4.0**, as that license requires (see `LICENSES/KiCad-LICENSE.md`).
* The conditioning editor, the training code, the training data and the trained weights are not part of this repository.
* Notebook and `stepviz.py` © 2026 Nathan Fikes.
