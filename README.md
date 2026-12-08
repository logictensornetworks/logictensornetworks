# Logic Tensor Networks (LTN)

[![tests](https://github.com/logictensornetworks/logictensornetworks/actions/workflows/tests.yml/badge.svg)](https://github.com/logictensornetworks/logictensornetworks/actions/workflows/tests.yml)

Logic Tensor Network (LTN) is a neurosymbolic framework that supports querying, learning and reasoning with both rich data and rich abstract knowledge about the world.
LTN uses a differentiable first-order logic language, called Real Logic, to incorporate data and logic. The figure below describes features of Real Logic.

This repository supports TensorFlow 2 and PyTorch through the same LTN API. TensorFlow remains the default backend. The [example page](https://github.com/logictensornetworks/logictensornetworks/tree/master/examples) gives a non-exhaustive list of projects that use LTN.
The separate [LTNtorch implementation](https://github.com/tommasocarraro/LTNtorch) by Tommaso Carraro offers an alternative PyTorch API.

## Description

![Grounding_illustration](./docs/img/framework_grounding.png)

LTN converts Real Logic formulas (e.g. `∀x(cat(x) → ∃y(partOf(x,y)∧tail(y)))`) into differentiable [TensorFlow](https://www.tensorflow.org/) or [PyTorch](https://pytorch.org/) computations.
Such formulas can express complex queries about the data, prior knowledge to satisfy during learning, statements to prove ... The next two figures describe how Real Logic sentences can represent computational graphs (inputs are on the left, outputs are on the right).

![Computational_graph_illustration](./docs/img/framework_computational_graph.png)

![Grounding_a_sentence](./docs/img/framework_sentence.png)

[[Paper]](https://www.sciencedirect.com/science/article/abs/pii/S0004370221002009) -- [[Preprint]](https://arxiv.org/pdf/2012.13635.pdf)

Cite as:
```
@article{badreddine2022logic,
title = {Logic Tensor Networks},
journal = {Artificial Intelligence},
volume = {303},
pages = {103649},
year = {2022},
issn = {0004-3702},
doi = {https://doi.org/10.1016/j.artint.2021.103649},
author = {Samy Badreddine and Artur {d'Avila Garcez} and Luciano Serafini and Michael Spranger},
keywords = {Neurosymbolic AI, Deep learning and reasoning, Many-valued logics}
}
```


## Installation

LTN requires Python 3.10+ and a backend: TensorFlow 2.15+ or PyTorch 2.4.1+. Install the backend explicitly: a plain `pip install ltn` installs no tensor framework, so it cannot evaluate formulas. Add `parser` to read logic written as text, as simple first-order rules or [TPTP](https://tptp.org) problems (see [ltn/parser](ltn/parser/README.md)):

```bash
pip install "ltn[tensorflow,parser]"
# Or use PyTorch without installing TensorFlow:
pip install "ltn[torch,parser]"
```

The `examples` extra adds plotting and data dependencies; existing notebooks use TensorFlow, so install `ltn[tensorflow,examples,parser]` to run them. On Apple Silicon Macs the regular `tensorflow` package is used. TensorFlow stopped publishing Intel macOS builds after 2.16.2, so on Intel Macs use Python 3.10–3.12 for TensorFlow.

Select PyTorch before accessing LTN runtime classes or importing its runtime modules:

```python
import ltn

ltn.set_backend("torch")
```

Alternatively, set `LTN_BACKEND=torch` before starting Python. TensorFlow is selected when neither setting is provided. The backend is fixed after the first runtime access; selecting the same backend again is allowed. LTN tensors, models and optimizers belong to the selected framework. Existing TensorFlow code can continue using `tf.GradientTape`; PyTorch code uses native tensors, `.backward()` and `torch.optim` optimizers. See [Using backends](docs/backends.md) for an executable example and training details.

For the development version, clone the repository and install a backend extra:

```bash
pip install -e ".[tensorflow,parser]"
```

To work on LTN itself, [uv](https://docs.astral.sh/uv/) installs the locked development environment, including pytest:

```bash
uv sync --extra tensorflow --extra parser
uv run pytest test
```

For Torch-only development, use `uv sync --extra torch --extra parser`, then `LTN_BACKEND=torch uv run pytest test/test_backend*.py test/test_tff.py`. Install both backend extras to run the cross-backend parity tests. The legacy test files use TensorFlow directly.

Building from source requires setuptools 77 or newer. pip fetches it automatically; if you build with `--no-build-isolation` (e.g. for distro or conda packaging), upgrade setuptools in that environment first.

## Repository structure

- `ltn/core.py` -- core system for defining constants, variables, predicates, functions and formulas,
- `ltn/fuzzy_ops.py` -- fuzzy logic operators shared by both backends,
- `ltn/ops/`, `ltn/nn/` and `ltn/training/` -- tensor, model and training adapters for each backend,
- `ltn/utils.py` -- a collection of useful functions,
- `ltn/parser/` -- reads logic written as text, as simple first-order rules or TPTP problems, into LTN objects,
- `tutorials/` -- tutorials to start with LTN,
- `examples/` -- various problems approached using LTN,
- `test/` -- tests, run with `uv run pytest test`.

## Getting Started

### Tutorials

`tutorials/` contains a walk-through of LTN. In order, the tutorials cover the following topics:
1. [Grounding in LTN part 1](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/1-grounding_non_logical_symbols.ipynb): Real Logic, constants, predicates, functions, variables,
2. [Grounding in LTN part 2](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/2-grounding_connectives.ipynb): connectives and quantifiers (+ [complement](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/2b-operators_and_gradients.ipynb): choosing appropriate operators for learning),
3. [Learning in LTN](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/3-knowledgebase_and_learning.ipynb): using satisfiability of LTN formulas as a training objective,
4. [Reasoning in LTN](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/4-reasoning.ipynb): measuring if a formula is the logical consequence of a knowledgebase.
5. [Writing rules as text](tutorials/5-simple_fol.ipynb): rules in a simple first-order syntax, with domains, custom groundings, training and queries.
6. [Writing LTN formulas with TPTP](tutorials/6-parser_and_tptp.ipynb): reading the format of theorem-proving benchmarks, with custom groundings, training and refutation.
7. [Typed formulas and separate domains](tutorials/7-typed_formulas.ipynb): typed formulas (TFF) with custom domains, gradients and learning.

The tutorials are implemented using Jupyter notebooks and TensorFlow. The [backend guide](docs/backends.md) shows the equivalent PyTorch workflow.

### Examples

`examples/` contains a series of experiments. Their objective is to show how the language of Real Logic can be used to specify a number of tasks that involve learning from data and reasoning about logical knowledge. Examples of such tasks are: classification, regression, clustering, link prediction.

- The [binary classification](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/binary_classification/binary_classification.ipynb) example illustrates in the simplest setting how to ground a binary classifier as a predicate in LTN, and how to feed batches of data during training,
- The multiclass classification examples ([single-label](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/multiclass_classification/multiclass-singlelabel.ipynb), [multi-label](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/multiclass_classification/multiclass-multilabel.ipynb)) illustrate how to ground predicates that can classify samples in several classes,
- The [MNIST digit addition](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/mnist/single_digits_addition.ipynb) example showcases the power of a neurosymbolic approach in a classification task that only provides groundtruth for some final labels (result of the addition), where LTN is used to provide prior knowledge about intermediate labels (possible digits used in the addition),
- The [regression](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/regression/regression.ipynb) example illustrates how to ground a regressor as a function symbol in LTN,
- The [clustering](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/clustering/clustering.ipynb) example illustrates how LTN can solve a task using first-order constraints only, without any label being given through supervision,
- The [Smokes Friends Cancer](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/examples/smokes_friends_cancer/smokes_friends_cancer.ipynb) example is a classical link prediction problem of Statistical Relational Learning where LTN learns embeddings for individuals based on fuzzy groundtruths and first-order constraints.

The examples are presented with both jupyter notebooks and Python scripts.

![Querying with LTN](./docs/img/framework_querying.png)

![Learning with LTN](./docs/img/framework_learning.png)


## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/logictensornetworks/logictensornetworks/blob/master/LICENSE) file for details.

## Acknowledgements

LTN has been developed thanks to active contributions and discussions with the following people (in alphabetical order):
- Alessandro Daniele (FBK)
- Artur d’Avila Garcez (City)
- Benedikt Wagner (City)
- Emile van Krieken (VU Amsterdam)
- Francesco Giannini (UniSiena)
- Giuseppe Marra (UniSiena)
- Ivan Donadello (FBK)
- Lucas Bechberger (UniOsnabruck)
- Luciano Serafini (FBK)
- Marco Gori (UniSiena)
- Michael Spranger (Sony AI)
- Michelangelo Diligenti (UniSiena)
- Samy Badreddine (Sony AI)
- Tommaso Carraro (FBK)
