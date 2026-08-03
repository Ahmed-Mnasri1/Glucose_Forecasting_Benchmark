# Participant 001 feature report

This report summarizes the feature tables available for participant 001 and explains what each feature represents and why it may matter for glucose forecasting.

## 1. What the tables contain

From the archive inspection, participant 001 has the following tables:

- ACC_001.csv: accelerometer data
- BVP_001.csv: blood-volume pulse signal
- Dexcom_001.csv: CGM glucose and event metadata
- EDA_001.csv: electrodermal activity
- Food_Log_001.csv: meal and nutrition log
- HR_001.csv: heart-rate signal
- IBI_001.csv: inter-beat interval
- TEMP_001.csv: skin-temperature signal

Observed sizes:

- Wearable streams (ACC, BVP, EDA, HR, IBI, TEMP): about 20,000 rows each, high-frequency time series
- Dexcom: 2,573 rows, lower-frequency glucose trace with sparse event metadata
- Food log: 61 rows, sparse event-based nutrition entries

## 2. Table-by-table feature meaning

### ACC_001.csv

Columns:
- datetime: timestamp of the sample
- acc_x: acceleration on the x-axis
- acc_y: acceleration on the y-axis
- acc_z: acceleration on the z-axis

Meaning:
- These are tri-axial accelerometer measurements, usually expressed in gravitational units (g).
- They capture movement, posture, walking, exercise, and general physical activity.

Why they matter:
- Physical activity can strongly change glucose through increased energy expenditure and improved insulin sensitivity.
- Activity is often a very useful feature for predicting glucose trends, especially before or after meals.

### BVP_001.csv

Columns:
- datetime: timestamp
- bvp: blood volume pulse signal

Meaning:
- BVP comes from photoplethysmography (PPG) and reflects pulsatile blood flow.
- It is sensitive to heart rhythm and vascular dynamics.

Why it matters:
- It can help capture physiological arousal, stress response, and changes in cardiovascular state.
- It is often a useful auxiliary feature, especially when combined with HR and EDA.

### EDA_001.csv

Columns:
- datetime: timestamp
- eda: electrodermal activity

Meaning:
- EDA measures skin conductance and is strongly related to sympathetic nervous system activity.
- It is often used as a marker of stress or emotional arousal.

Why it matters:
- Stress and arousal can affect glucose through hormonal pathways.
- EDA can help explain sudden glucose changes that are not explained by meals or insulin alone.

### HR_001.csv

Columns:
- datetime: timestamp
- hr: heart rate

Meaning:
- Heart rate is the number of beats per minute.

Why it matters:
- HR often rises during activity, stress, illness, or other physiological demand.
- It can be a good simple proxy for exertion or stress when richer signals are unavailable.

### IBI_001.csv

Columns:
- datetime: timestamp
- ibi: inter-beat interval

Meaning:
- IBI is the time between successive heartbeats.
- It is the inverse of heart-rate variability information at a very local scale.

Why it matters:
- IBI can carry information about autonomic nervous system balance and recovery.
- It is often more informative than raw heart rate alone for stress and fatigue-related effects.

### TEMP_001.csv

Columns:
- datetime: timestamp
- temp: skin temperature

Meaning:
- Skin temperature reflects peripheral thermal response.

Why it matters:
- Temperature can shift with activity, stress, sleep, or physiological stressors.
- It is usually a weaker predictor than glucose, HR, or activity, but it can add useful context.

## 3. Glucose and event context

### Dexcom_001.csv

Columns:
- Timestamp: CGM sample timestamp
- Glucose Value (mg/dL): interstitial glucose concentration in mg/dL
- Glucose Rate of Change (mg/dL/min): short-term glucose trend
- Insulin Value (u): insulin dose recorded
- Carb Value (grams): carbohydrate intake recorded
- Duration (hh:mm:ss): duration associated with a logged event
- Event Type and Event Subtype: labels for events such as insulin or meal-related actions
- Patient Info, Device Info, Source Device ID, Transmitter Time: metadata

Meaning:
- This is the primary glucose monitoring table.
- It contains the most clinically relevant signal for forecasting because it directly reflects the target state of blood sugar.

Why it matters:
- The glucose value is the main target or supervision signal.
- Insulin and carbs are especially important because they directly drive glucose changes.
- Rate of change is useful for capturing momentum and short-term trend.
- The event fields are sparse, so they should be treated as auxiliary, not as dense features.

## 4. Meal and nutrition context

### Food_Log_001.csv

Columns:
- date, time, time_begin, time_end: meal timing
- logged_food, searched_food: food names or descriptions
- amount, unit: food portion size
- calorie, total_carb, dietary_fiber, sugar, protein, total_fat: nutrition values

Meaning:
- This table captures meal timing and nutritional content.
- It is directly relevant because meals are a large driver of glucose excursions.

Why it matters:
- Carbohydrates are one of the strongest drivers of glucose rise.
- Calories and macronutrients can help the model learn how different meals affect glucose.
- This table is sparse compared with the wearable streams, so it should be merged carefully and possibly encoded into meal events or summary features.

## 5. Practical interpretation for modeling

### Most informative features

For glucose forecasting, the most valuable features are likely to be:

1. Recent glucose history
2. Recent insulin and carb inputs
3. Activity from accelerometer
4. Heart rate and stress-related signals (EDA, BVP, IBI)
5. Meal timing and nutritional content

### Data quality notes

- The wearable signals are dense and mostly complete, making them strong candidates for time-series features.
- The Dexcom table is the core clinical source but contains sparse metadata fields.
- The food log is very sparse, so it is better used as an event feature or a summary feature rather than raw tabular input.
- Many features will need alignment to a shared time grid before model training.

### Recommended modeling strategy

- Resample or aggregate the high-frequency sensor data into fixed windows.
- Create lagged features from glucose, insulin, and meal events.
- Engineer rolling statistics such as moving averages, slopes, and variability metrics.
- Use activity and physiological signals as context features rather than only relying on raw values.

## 6. Bottom line

The strongest signals for glucose forecasting in these tables are:

- CGM glucose itself, especially its recent trend
- Insulin and carbohydrate events
- Activity and movement information
- Heart-rate and stress-related physiology

The wearable streams are rich context features, while the food log and Dexcom event fields provide the most interpretable cause-and-effect signals for glucose changes.
