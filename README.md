# ASL Alphabet Recognition — CS 131 Final Project

An academic computer-vision prototype for recognizing static ASL alphabet images with a convolutional neural network. This is the project's original training/evaluation code, not standard course-assignment solutions.

**Luca Wheeler, Joshua Martinez and Daniel Mottesi · Stanford, 2024**

## Contents

- `asl_model.py`: image preprocessing, model definition and dataset construction.
- `caller_for_aslmodel.py`: training entry point.
- `testing.py`: evaluation on a folder of individual test images.
- `testing_one.py`: one-image prediction example.

The training code uses TensorFlow/Keras and NumPy. Dataset images and trained weights are not included; obtain them separately under their original terms. Local paths in the historical scripts must be adapted to your dataset and model location before running.

## Important limitations

This is a historical research prototype, not a production sign-language interpreter. These scripts contain Luca’s early baseline; the report describes a later team model and game implementation that are not included in this repository. Static-image classification does not cover continuous signing or dynamic signs.

The original dataset splitter mixes batch-count and example-count units, so `test_split` does not reserve the intended fraction of examples. The code is preserved rather than silently changing the historical experiment. This repository does not claim that a historical accuracy number has been reproduced with a corrected split.

`testing.py` and `testing_one.py` are manual evaluation scripts, not an automated unit-test suite. The latter is preserved as an unfinished example. No current benchmark claim is made here.

See [the project report](report/project-report.pdf) for the academic context, contribution breakdown and original results.

[Current projects](https://github.com/lucatwheeler)
