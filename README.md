# Used Car Price Prediction using Random Forest Regressor

A machine learning project that estimates the listing price (`selling_price`) of a used car in India from its age, usage and specifications.

## 1. Problem Statement

The used car market in India is fragmented, so prices for similar cars vary widely. Overpricing leaves a car unsold for longer, and underpricing loses the seller money. This project builds a data-driven price benchmark as a supervised regression problem.

## 2. Dataset

CarDekho used car listings (`cardekho_imputated.csv`): 15,411 rows, 14 columns, 32 brands and 120 models. Prices run from ₹40,000 to ₹3.95 crore, with a median of ₹5.56 lakh.

| Column | Meaning |
|---|---|
| `car_name`, `brand`, `model` | Identity of the car |
| `vehicle_age` | Age in years |
| `km_driven` | Distance driven in km |
| `seller_type` | Individual, Dealer or Trustmark Dealer |
| `fuel_type` | Petrol, Diesel, CNG, LPG or Electric |
| `transmission_type` | Manual or Automatic |
| `mileage` | Fuel efficiency |
| `engine` | Engine capacity in cc |
| `max_power` | Maximum power in bhp |
| `seats` | Number of seats |
| `selling_price` | **Target** (₹) |

`Unnamed: 0` is a row index and is not used.

## 3. What I Did

1. **Imported libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SHAP and joblib.
2. **Loaded the data** and checked its shape, data types, summary statistics and missing values (none found).
3. **Explored the data:** category counts, the most common car names, brands and models, and histograms of the numerical features and price.
4. **Preprocessed the data:**
   - Dropped `car_name` and `Unnamed: 0`.
   - Split the data 80/20 into 12,328 training and 3,083 test rows (`random_state=42`).
   - Target-encoded `brand` and `model`.
   - One-hot encoded seller, fuel and transmission types.
   - Standardised the numerical features.
5. **Developed models:** compared six regressors, tuned the Random Forest with `RandomizedSearchCV`, and trained the final model.
6. **Explained the model** with tree plots, feature importance and SHAP.
7. **Built an inference pipeline** to price sample cars.

**Final model settings:** `n_estimators=500`, `max_depth=15`, `max_features=7`, `min_samples_split=2`.

## 4. What I Added Extra

| Addition | What it does |
|---|---|
| Feature experiment | Tests `km_per_year`, `power_per_litre` and a log-price target using cross-validation |
| Price range | Gives an approximate 80% range around each estimate |
| Deal checker | Says whether an asking price is below, within or above that range |
| What-if curve | Shows how the estimate changes with more age and kilometres |

**Result of the feature experiment:** none of the ideas improved cross-validation average error by at least 1% (the best was 0.29%), so the final model does not use them.

**Code improvements**
- Combined preprocessing and the model into one scikit-learn `Pipeline`.
- Moved brand and model encoding inside each cross-validation fold to prevent price leakage.
- Added handling for unseen brands and models.
- Added input validation to the prediction function.
- Saved everything needed for prediction in one file, `car_price_bundle.pkl`.

## 5. Results

### Baseline comparison (test set)

| Model | R² | MAE (₹) | RMSE (₹) |
|---|---|---|---|
| Random Forest | 0.944 | 95,638 | 204,754 |
| Decision Tree | 0.909 | 119,538 | 262,333 |
| K-Neighbors | 0.779 | 151,538 | 408,166 |
| Ridge | 0.742 | 229,664 | 440,608 |
| Lasso | 0.742 | 229,722 | 440,624 |
| Linear Regression | 0.742 | 229,726 | 440,625 |

### Final model

| Data | R² | MAE (₹) | RMSE (₹) |
|---|---|---|---|
| Training | 0.922 | 66,245 | 252,001 |
| Test | 0.953 | 92,318 | 188,315 |

My original setup scored R² 0.950 and MAE ₹91,472 on the same test cars, so accuracy is essentially unchanged.

**Most important features:** `max_power` (0.35), `model` (0.22), `vehicle_age` (0.11), `brand` (0.09) and `engine` (0.09).

The price range contained the actual price for 79.4% of test cars.

### Sample predictions

| Car | Estimate | Likely range |
|---|---|---|
| Maruti Swift, 5 years | ₹4,36,311 | ₹3,53,968 to ₹5,18,484 |
| Hyundai Creta, 3 years | ₹11,04,017 | ₹8,95,662 to ₹13,11,945 |
| Honda City, 7 years | ₹5,63,746 | ₹4,57,353 to ₹6,69,921 |
| BMW 5 Series, 4 years | ₹33,45,548 | ₹27,14,162 to ₹39,75,643 |

## 6. How to Run

1. Open `Used_Car_Price_Prediction.ipynb` in Google Colab.
2. Upload `cardekho_imputated.csv` to the session.
3. Select **Runtime → Run all**.

The notebook uses a lighter hyperparameter search by default (8 combinations, 3 folds). Set `FULL_SEARCH = True` for the full search (50 combinations, 5 folds), which takes much longer. The final model uses the settings in section 3 either way.

## 7. Limitations

- Prices are listing prices from this dataset, not confirmed sale prices or current market rates.
- Condition, accident history, number of owners and city are not included.
- The data has 167 repeated listings on the modelling columns, which may make test scores slightly optimistic.
- Rare and luxury cars have few examples, so their estimates are likely less reliable.
- The what-if curve compares different cars in the data and is not a forecast.

## 8. Future Scope

- Add condition, ownership history and location data.
- Remove repeated listings and re-evaluate.
- Compare with gradient boosting models such as XGBoost or LightGBM.
- Deploy the model as a web app.
- Retrain regularly with fresh listings.

## 9. Conclusion

This project shows that a Random Forest Regressor can estimate used car listing prices well on this dataset. It was the best of the six models compared, and the final model explains about 95% of the price variation in the test set, with an average error of about ₹92,000. That error matters more for cheaper cars than for expensive ones.

Engine power, car model and vehicle age had the most influence on the model's predictions. The extra engineered features did not add meaningful accuracy, which shows the value of testing an idea before keeping it. The price range and deal checker make the output more useful, since a buyer or seller can see how much uncertainty surrounds an estimate. The model is best used as a starting benchmark, alongside a physical inspection and a check of current listings.
