# Why the Chronos Glucose Forecasting Model Performed Poorly

## Executive Summary
The Chronos model used in this project did not fail because of a single coding bug. It underperformed mainly because it was used as a pretrained, zero-shot forecaster on a highly personalized and noisy physiological signal without being adapted to the patient-specific data. In the current evaluation setup, the model was asked to forecast a short but difficult future window from a single glucose history series, and the result was weak compared with a simple baseline.

In the latest hidden-window evaluation on participant 001, the model produced:
- MAE: 13.98
- RMSE: 16.84
- R2: -10.78

These values indicate that the forecast was not reliable enough for practical use in its current form.

## Project Context
The workflow in the notebook uses the pretrained Chronos2Pipeline from amazon/chronos-2 on the glucose time series of participant 001. The experiment was designed as follows:
- load the glucose measurements,
- sort them chronologically,
- keep the last short interval hidden from the model,
- use the earlier history as context,
- ask Chronos to predict the hidden future segment,
- compare the forecast against the real values.

This is a realistic forecasting evaluation, but it is also a demanding one because glucose is not a simple stationary time series.

## Main Reasons for Poor Performance

### 1. The model was not fine-tuned on the patient-specific data
Chronos is a general-purpose forecasting foundation model. It is strong at zero-shot forecasting for many standard time-series tasks, but glucose dynamics are highly individualized. A patient’s glucose pattern depends strongly on:
- meal timing and carbohydrate intake,
- insulin administration,
- exercise,
- stress and sleep,
- circadian rhythms and daily routines.

Because the model was not adapted to this patient’s behavior, it could not learn the specific pattern of this individual series.

### 2. The input features were too limited
The current setup uses only:
- past glucose values,
- timestamps.

That is not enough to explain the future evolution of glucose. For example, a glucose rise after a meal may not be visible in the past signal until after the event has already happened. Without external context, the model cannot understand why the trajectory changes.

### 3. The data is noisy and non-stationary
Glucose signals are not smooth, regular time-series like many benchmark datasets. They can change abruptly due to:
- meals,
- insulin,
- posture changes,
- sleep timing,
- measurement noise.

This makes forecasting harder because the future depends not only on previous glucose values but also on hidden events that are not encoded in the signal.

### 4. The evaluation is strict and realistic
The hidden-window test is useful, but it is also a harsh test. The model is asked to predict a segment that is not visible in the context window. If the real series changes quickly, the model will struggle even if it captures the general trend. In this setup, small deviations are amplified into larger errors.

### 5. The model was used without task-specific adaptation
Chronos is a strong general forecaster, but the current experiment did not adapt it to the glucose domain. Without patient-specific fine-tuning or feature enrichment, the forecast is likely to be overly generic.

### 6. The frequency and preprocessing assumptions may not be ideal
The notebook uses a fixed frequency of 5 minutes, but real glucose data may have variability in measurement timing and irregular gaps. If the series is not resampled or aligned carefully, the model can lose useful structure or receive inconsistent input.

## Why the Predictions Look Far from Reality
The predictions were far from the real values because the model was trying to infer a future segment from a limited and highly personal signal. In practice, this means:
- the model sees the past glucose trend but not the external drivers,
- the forecast becomes a generic approximation rather than a patient-specific trajectory,
- the future segment is heavily affected by events the model cannot observe.

This is especially important for glucose forecasting, where the future trajectory may change because of a meal or insulin event that occurs outside the observed history.

## What Should Be Improved

### 1. Fine-tune Chronos on patient-specific data
The most important improvement is to adapt the model to the target domain. A good strategy is:
- use historical data from the same patient,
- split the series into training and validation windows,
- fine-tune the model on several past segments,
- evaluate it on future held-out windows.

This is preferable to using the pretrained model in a purely zero-shot way.

### 2. Add more informative features
The model should not rely only on glucose values. Better inputs would include:
- insulin dose,
- carbohydrate intake,
- meal time,
- exercise activity,
- sleep information,
- time of day and day of week,
- previous glucose derivatives or rates of change.

These features can make the forecast much more realistic and clinically meaningful.

### 3. Use a better evaluation design
Instead of a single hidden window, use rolling-origin evaluation:
- train on an early segment,
- predict the next short horizon,
- move the window forward,
- repeat the process across many days.

This gives a more reliable estimate of how the model performs across time.

### 4. Compare against simple baselines
Every forecasting model should be compared with simple baselines such as:
- persistence: predict the last observed value,
- moving average,
- naive seasonal baseline,
- linear trend baseline.

If Chronos does not beat these simple methods on the target task, the model is not yet useful enough.

### 5. Tune the forecast horizon and sequence length
The current setup uses a short hidden window, but the model may perform differently for:
- 15-minute horizons,
- 30-minute horizons,
- 60-minute horizons,
- 2-hour horizons.

A shorter horizon is usually easier and often more useful clinically.

### 6. Improve preprocessing and frequency handling
Good preprocessing can make a large difference:
- resample the series consistently,
- fill missing values carefully,
- normalize or standardize the target,
- ensure timestamps are regular before calling the model,
- inspect whether the chosen frequency matches the actual data collection rate.

## How to Fine-Tune the Model
A practical fine-tuning workflow would be:

1. Collect several weeks of glucose history from the same patient.
2. Create overlapping training windows.
3. Use the earlier part of each window as context and the later part as the prediction target.
4. Fine-tune Chronos on those windows with patient-specific data.
5. Keep a validation set separate from the training set.
6. Evaluate on a future test window that was not used during training.

This approach is more realistic than evaluating a single hidden segment from one short series.

## Recommended Experimental Plan
A stronger experimental plan would be:

1. Build a persistence baseline and a simple statistical baseline.
2. Evaluate the pretrained Chronos model on rolling windows.
3. Add covariates such as insulin and meal information.
4. Fine-tune Chronos on the same patient’s historical data.
5. Compare the fine-tuned version against both the zero-shot version and the baseline models.
6. Report multiple metrics: MAE, RMSE, MAPE or SMAPE, and calibration of prediction intervals.

## Conclusion
The Chronos model did not fail because it is unusable in general. It failed mainly because the current setup used it as a generic zero-shot forecaster on a highly individualized and noisy physiological time series without adaptation. The biggest improvements will come from patient-specific fine-tuning, richer input features, more realistic evaluation, and better preprocessing.

If the goal is practical glucose forecasting, the next step should not be to trust the pretrained model blindly. The next step should be to adapt it to the patient’s own patterns and evaluate it in a more realistic and clinically meaningful way.
