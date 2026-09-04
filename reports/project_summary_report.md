# Project Summary Report: Continuous Glucose Monitoring Forecasting

## 1. Executive Summary

This project explores the challenge of forecasting future glucose values from continuous glucose monitoring (CGM) data and wearable physiology signals. The work is centered on participant 001 from the BIG IDEAs Lab glycemic variability dataset, which combines CGM measurements with wearable sensor streams such as accelerometer, heart rate, skin temperature, EDA, BVP, and IBI, along with nutrition and insulin-related event logs.

The project’s core goal was to evaluate whether modern forecasting approaches could predict glucose trajectories well enough to be useful in a realistic clinical setting. In practice, the project reveals that glucose forecasting is a difficult problem because the target depends on complex, partially observed drivers such as meals, insulin dose, stress, exercise, sleep, and daily routine. As a result, both the LSTM and Chronos experiments struggled under the current setup, and the project evolved into an analysis of why the modeling assumptions were too limited for the actual task.

The repository includes:
- exploratory data analysis,
- structured feature-table inspection,
- a richer multivariate LSTM pipeline,
- a Chronos foundation-model experiment,
- detailed failure reports for each modeling approach,
- and a feature report describing the most relevant signals for glucose forecasting.

Overall, the project is not just a model-building exercise. It is a realistic benchmark and diagnostic workflow that shows the gap between a generic forecasting approach and a clinically grounded glucose modeling pipeline.

---

## 2. Project Motivation and Context

The ability to forecast glucose is valuable in diabetes care because it can support early warning systems, personalized treatment planning, and better understanding of daily glycemic patterns. However, glucose levels are highly nonlinear, noisy, and affected by unobserved events. This means that a model that performs well on a generic time-series benchmark may still fail on CGM data if it does not account for patient behavior and external events.

This project addresses that challenge by building a benchmark around a real dataset and testing several types of forecasting models. The repository is designed as a research and experimentation framework rather than a finalized production system.

Key themes in the work include:
- using real-world CGM data,
- integrating rich physiological and contextual features,
- testing whether simpler regression/sequence models can learn useful patterns,
- assessing the limits of foundation-model forecasting on a personalized physiological signal,
- and identifying the methodological reasons why forecasting fails in practice.

---

## 3. Dataset and Data Sources

The project uses a dataset packaged as a zip archive stored under the data directory. The main dataset is the BIG IDEAs Lab glycemic variability and wearable device data for multiple patients. The project primarily focuses on participant 001 because it offers the richest and most interpretable combination of glucose and contextual signals.

### 3.1 CGM Data
The Dexcom table is the main glucose source. It includes:
- timestamps,
- glucose readings,
- glucose rate of change,
- insulin values,
- carbohydrate values,
- event metadata,
- and other device information.

This data is the primary target signal and also contains direct drivers of glucose dynamics.

### 3.2 Wearable Physiological Signals
The wearable streams include:
- ACC_001.csv: acceleration in x, y, and z directions,
- BVP_001.csv: blood volume pulse,
- EDA_001.csv: electrodermal activity,
- HR_001.csv: heart rate,
- IBI_001.csv: inter-beat interval,
- TEMP_001.csv: skin temperature.

These are dense time-series signals that capture movement, stress, physiology, and other contextual factors that can affect glucose behavior.

### 3.3 Meal and Nutrition Context
The Food_Log_001.csv file records meal timing and nutritional information, including calories and macronutrients. This is particularly important because food intake is one of the strongest natural drivers of glucose excursions.

### 3.4 Why These Features Matter
The feature report explains that the strongest predictors for glucose forecasting are likely to be:
- recent glucose history,
- insulin and carbohydrate inputs,
- activity and movement,
- heart-rate and stress-related features,
- meal timing and nutritional content.

This helps justify the direction of the project: glucose forecasting is not a purely univariate time-series problem, and the best-performing solution should ideally integrate multiple contextual variables.

---

## 4. Project Structure and Repository Contents

The repository is organized into a few major areas:

- [README.md](../README.md): project overview and setup notes.
- [data/](../data): raw and processed datasets.
- [notebooks/](../notebooks): experimental notebooks and scripts for exploration and modeling.
- [reports/](../reports): written reports documenting findings and limitations.
- [src/](../src): source code modules for data and modeling logic.
- [configs/](../configs): model configuration files and experimentation settings.

Important files and artifacts include:
- [notebooks/data_treating.ipynb](../notebooks/data_treating.ipynb): exploratory analysis and initial dataset cleaning.
- [notebooks/improvedLSTM.py](../notebooks/improvedLSTM.py): enhanced LSTM pipeline with multivariate feature engineering.
- [notebooks/Kimiupgradedversion.py](../notebooks/Kimiupgradedversion.py): an earlier recursive LSTM forecasting attempt.
- [notebooks/chronos.ipynb](../notebooks/chronos.ipynb): Chronos-based forecasting experiment.
- [reports/lstm_model_failure_report.md](../reports/lstm_model_failure_report.md): detailed analysis of why the LSTM underperformed.
- [reports/chronos_model_failure_report.md](../reports/chronos_model_failure_report.md): detailed analysis of the Chronos experiment.
- [reports/participant_001_feature_report.md](../reports/participant_001_feature_report.md): explanation of participant 001 features and their relevance.

---

## 5. Exploratory Data Analysis and Feature Understanding

The project begins with a careful inspection of the available tables. In the data treatment notebook, the authors:
- identify the file structure and participant data,
- inspect time stamps and missingness,
- map the available sensor and event tables,
- check glucose ranges and variability,
- and reason about which variables are likely to be useful for forecasting.

This exploratory stage is critical because it reveals that CGM forecasting is not just about a single time series. It is an integration problem combining dense physiological sensor data with sparse, event-based information about meals and insulin.

The feature report then explains each signal at a practical level:
- what the sensor measures,
- what physiological effect it is likely to capture,
- and why it may matter for forecasting.

This is one of the strongest parts of the project because it frames the modelling problem in domain terms instead of only using generic forecasting conventions.

---

## 6. LSTM Modeling Work

The project includes several LSTM-related attempts.

### 6.1 Early LSTM Experiments
The notebooks show an LSTM pipeline designed to forecast glucose values from historical glucose sequences. These early approaches are useful as initial baselines but they are structurally limited because they rely mostly on the glucose signal itself rather than external drivers.

### 6.2 Improved Multivariate LSTM
The enhanced LSTM script in [notebooks/improvedLSTM.py](../notebooks/improvedLSTM.py) is a much more serious attempt. It does the following:
- loads Dexcom and wearable signals,
- aligns all features onto a common 5-minute grid,
- combines CGM, physiological signals, and meal information,
- creates engineered time-based and lag-based features,
- prepares supervised sequences using a lookback window,
- scales input features using training statistics only,
- and builds a PyTorch LSTM regressor.

The implementation is designed to be more realistic than a single-variable LSTM because it uses multiple feature families. It also explicitly includes calendar features such as hour-of-day and day-of-week patterns, which are sensible for glucose because circadian cycles matter.

### 6.3 Why the LSTM Underperformed
The failure report in [reports/lstm_model_failure_report.md](../reports/lstm_model_failure_report.md) provides the clearest explanation. The main issues are:

1. Long-horizon recursive forecasting amplifies error.
2. The model uses too little information.
3. The task is harder than a simple next-step prediction.
4. The signal is noisy and irregular.
5. The evaluation setup is strict and accumulates errors over time.

In plain terms, the LSTM was asked to forecast far into the future using a weakified representation of the system. As soon as the model made an error, the next prediction was built on that error, which caused drift and instability.

This is one of the central lessons of the project: the model architecture alone is not enough. Forecasting quality depends heavily on the task definition, the feature set, and the evaluation design.

---

## 7. Chronos Foundation-Model Experiment

The project also tests a Chronos forecasting model, using a pretrained foundation model applied to the participant’s glucose signal.

### 7.1 What the Experiment Tries to Do
The Chronos notebook uses a pretrained Chronos pipeline to forecast the hidden future of the glucose time series. The setup is realistic: use historical data as context, hide a future segment, ask the model to predict it, and compare against the real values.

### 7.2 Why the Chronos Model Performed Poorly
The corresponding report in [reports/chronos_model_failure_report.md](../reports/chronos_model_failure_report.md) explains that the main problem was not a coding bug but a mismatch between the model and the domain.

The time series is highly individualized, patient-specific, and influenced by hidden drivers not captured in the observed glucose history. In a zero-shot setting, a general-purpose forecasting model cannot fully understand the physiological causes of a specific patient’s glucose dynamics.

The report identifies the following major contributors:
- lack of patient-specific fine-tuning,
- limited feature inputs,
- noisy and non-stationary glucose signals,
- a strict hidden-window evaluation,
- and weak alignment between frequency assumptions and the actual data process.

The reported quantitative metrics noted in the report are:
- MAE: 13.98,
- RMSE: 16.84,
- R2: -10.78.

These values indicate that the model was not credible as a practical forecasting system in its current configuration.

### 7.3 What Would Improve the Chronos Approach
The report recommends:
- patient-specific fine-tuning,
- adding covariates such as insulin, meals, exercise, and stress features,
- evaluating over multiple rolling windows instead of one hidden segment,
- comparing against baselines,
- and better preprocessing and frequency handling.

This makes the project more than a failed model test; it is a careful diagnosis of how to adapt foundation forecasting models to a real-world health domain.

---

## 8. Feature Engineering and Modeling Philosophy

A major contribution of the project is the focus on feature engineering and problem framing.

The repository’s approach emphasizes that glucose forecasting should not be treated as a bare time-series prediction task without context. Instead, the model should incorporate:
- lagged glucose values,
- rate-of-change features,
- meal and insulin events,
- wearable sensor context,
- time-of-day patterns,
- and multi-resolution signals aligned to a common 5-minute grid.

This is a strong reminder that in physiological time series, the value of a model depends on whether it is modeling the true causal and contextual drivers of the signal rather than just the pattern of the signal itself.

---

## 9. Key Lessons Learned

This project yields several important lessons:

### 9.1 Forecasting horizon matters
Long-horizon recursive forecasting is substantially harder than short-term prediction. Errors compound quickly, especially in a noisy signal like glucose.

### 9.2 Context matters more than raw signal complexity
Even a strong model struggles if it sees only historical glucose and not meals, insulin, stress, or activity.

### 9.3 General-purpose foundation models need adaptation
Chronos is not automatically useful for CGM forecasting without domain-specific tuning and feature enrichment.

### 9.4 A realistic evaluation is more informative than an optimistic one
Hidden future windows and rolling forecasts are more meaningful than simple one-shot fits because they reflect real deployment conditions.

### 9.5 Data quality and preprocessing are decisive
Resampling, alignment, interpolation, and missing-value handling have a large influence on model quality.

---

## 10. Practical Recommendations for the Next Phase

The project suggests several concrete next steps for improving the forecasting system:

1. Build a simple baseline first.
   - persistence model,
   - moving-average baseline,
   - trend-based baseline,
   - seasonal naive baseline.

2. Improve the feature set.
   - add meal timing and carb intake,
   - include insulin dose and duration,
   - incorporate activity and stress-related signals,
   - add time-of-day and weekly cycles.

3. Use rolling-origin validation.
   - train on earlier windows,
   - test on later windows,
   - move the forecast horizon forward repeatedly.

4. Use shorter clinically relevant horizons.
   - 15, 30, 60, or 120-minute targets are often more useful than very long recursive forecasts.

5. Adapt Chronos to the patient domain.
   - fine-tune on historical patient data,
   - evaluate using realistic patient-specific splits,
   - compare against strong baselines.

6. Prefer interpretable clinical features.
   - the biggest gains are likely to come from better data representation, not just a bigger model.

---

## 11. Overall Conclusion

This project provides a thoughtful and realistic benchmark for glucose forecasting using real CGM and wearable data. It demonstrates that the problem is difficult because glucose dynamics are shaped by both measurable physiological context and unobserved behavioral and environmental factors.

The work is valuable not because it produced a final, deployment-ready model, but because it demonstrates an honest and rigorous research workflow:
- explore the data,
- understand the biology and signals,
- engineer features,
- test model families,
- evaluate failures carefully,
- and identify what is required for a more realistic solution.

The strongest conclusion from the project is that future progress in glucose forecasting will likely come from a combination of:
- richer patient-specific features,
- realistic evaluation protocols,
- shorter forecast horizons,
- and proper domain adaptation rather than zero-shot generic modeling alone.

In this sense, the project is a strong foundation for a next-generation glucose forecasting pipeline built around clinical understanding, data quality, and robust evaluation.

---

## 12. Summary of Deliverables

The repository contains a complete research cycle with a clear narrative:
- Data inspection and feature identification,
- Exploratory analysis,
- Dataset preparation and alignment,
- LSTM modeling attempts,
- Chronos benchmarking,
- Failure diagnosis and recommendations,
- and documentation of the main signals relevant to glucose forecasting.

This makes the project suitable as both a technical benchmark and a learning resource for students or researchers working on time-series forecasting in healthcare applications.
