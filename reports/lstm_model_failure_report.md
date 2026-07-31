# Why the LSTM Glucose Forecasting Model Performed Poorly

## Executive Summary
The LSTM model in this project did not fail because of a single coding mistake. It underperformed because the forecasting task itself is much harder than the current setup makes it appear. The model was asked to predict a long future horizon from a limited input signal, and the forecast strategy caused errors to accumulate quickly.

## Project Context
The current implementation in [notebooks/Kimiupgradedversion.py](../notebooks/Kimiupgradedversion.py) uses a univariate LSTM trained on glucose history only. It predicts the future by feeding each previous forecast back into the next step, which is a difficult setup for long-range forecasting.

## Main Reasons for Poor Performance

### 1. Long-horizon recursive forecasting amplifies error
The model is configured to hide a large portion of the future and then forecast many steps ahead in a recursive loop. This means:
- each prediction becomes the input for the next step,
- small mistakes become larger over time,
- the forecast gradually drifts away from the real trajectory.

This is especially problematic for glucose signals because the series is noisy and highly nonlinear.

### 2. The model uses only past glucose values
The network receives only historical glucose values as input. In real life, glucose is influenced by:
- meal intake,
- insulin dosing,
- exercise,
- stress and sleep,
- circadian patterns.

Without these factors, the model has limited information and cannot capture the true dynamics of the system.

### 3. The task is closer to a difficult sequence forecasting problem than a simple next-step prediction
The model is being asked to infer a future curve over a long period, not just the next few minutes. That is a much harder problem for a small recurrent network trained on one patient’s data.

### 4. The data is noisy and irregular
Even after resampling and interpolation, the data contains missing periods and variability. This can make training unstable and reduce the quality of the learned pattern.

### 5. The evaluation setup is very strict
The script compares the forecast against a hidden future segment. Because the forecast is generated recursively, any small inaccuracy is magnified. This makes the model appear much worse than a one-step or short-horizon model would.

## Why the Predictions Look Far from Reality
The predictions are far away from the real values because the model is not just predicting the next point. It is repeatedly using its own earlier predictions as future inputs. That creates a compounding error effect.

In simple terms:
- the first step may be reasonable,
- the second step is based on that imperfect first prediction,
- the third step is based on the second imperfect one,
- and so on.

This causes the forecast to flatten, overshoot, or drift away from the real glucose curve.

## What Would Improve the Result

### Better modeling choices
- Use shorter forecast horizons instead of a very long recursive rollout.
- Add input features such as insulin, carbohydrates, time of day, and activity.
- Consider direct multi-step forecasting instead of recursive forecasting.
- Use a stronger architecture or a more suitable forecasting approach for time series.

### Better training choices
- Tune the sequence length and hidden size carefully.
- Try smaller learning rates and more stable training setups.
- Use validation-based early stopping and compare against simple baselines.

## Conclusion
The LSTM model underperformed mainly because the forecasting task was too ambitious for the current input and forecasting strategy. Long-range recursive prediction, limited features, and noisy glucose dynamics together caused the model to drift far from the true signal.

This does not mean the model is useless. It means the current formulation is too challenging for a single univariate LSTM to solve well without stronger features and a more suitable forecasting approach.
