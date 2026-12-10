# Week 1-2: First ML Models on Titanic

Predicting passenger survival on the Titanic with decision trees and random forests, and learning how overfitting shows up in real numbers.

## What I did
- Loaded the Titanic dataset from seaborn and cleaned it for modeling (dropped redundant columns, filled `embarked`, one-hot encoded `sex` and `embarked`).
- Split the data **before** filling missing ages, so the median came from the training set only (no leakage into the test set).
- Compared train and test accuracy for decision trees of different depths to see overfitting.
- Used 5-fold cross-validation on the training set to choose the depth.
- Compared a dummy baseline, a decision tree, and random forests.

## Results (5-fold cross-validation on the training set)

| Model | Mean accuracy | Std |
| --- | --- | --- |
| Dummy (always "did not survive") | 0.617 | 0.003 |
| Decision tree, max_depth=5 | 0.819 | 0.024 |
| Random forest (default) | 0.796 | 0.050 |
| Random forest, max_depth=5 | 0.819 | 0.027 |

Final model: decision tree with `max_depth=5`. Test accuracy: **0.76**.

## What I learned
- Deeper trees memorize the training data: the train-test gap grew from 0.045 (depth 2) to 0.151 (no limit).
- A single train/test split can mislead. It made the unlimited tree look best, but cross-validation showed depth 4-5 is better.
- A limited random forest and a limited tree tied here, and the default forest was worse because its trees overfit.

## Limitations
- The test set has only about 179 passengers, so small differences aren't reliable.
- One random split, and age was filled with a simple median.

## Run it
```bash
pip install pandas numpy seaborn scikit-learn jupyter
```
Then open `titanic_ml.ipynb` and run all cells. The dataset loads from seaborn, so you need an internet connection the first time.