# Tutorials on LTN Basics

This folder contain a walk-through of LTN via jupyter notebook tutorials. In order, the tutorials cover the following topics:
1. [Grounding in LTN part 1](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/1-grounding_non_logical_symbols.ipynb): Real Logic, constants, predicates, functions, variables,
2. [Grounding in LTN part 2](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/2-grounding_connectives.ipynb): connectives and quantifiers (+ [complement](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/2b-operators_and_gradients.ipynb): choosing appropriate operators for learning),
3. [Learning in LTN](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/3-knowledgebase_and_learning.ipynb): using satisfiability of LTN formulas as a training objective,
4. [Reasoning in LTN](https://nbviewer.jupyter.org/github/logictensornetworks/logictensornetworks/blob/master/tutorials/4-reasoning.ipynb): measuring if a formula is the logical consequence of a knowledgebase,
5. [Writing rules as text](5-simple_fol.ipynb): rules in a simple first-order syntax, for domain experts or LLMs, grounded with custom domains and predicates, then trained and queried.
6. [Writing LTN formulas with TPTP](6-parser_and_tptp.ipynb): an optional companion using textual formulas with the same custom groundings, learning and refutation. Covers where the parser differs from the native API.
7. [Typed formulas and separate domains](7-typed_formulas.ipynb): typed formulas (TFF), custom domains, native/text value and gradient comparisons, and learning domain individuals.
