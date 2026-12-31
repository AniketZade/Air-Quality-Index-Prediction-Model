# Air Quality Index Prediction Model

A PyTorch neural network that predicts the Air Quality Index (AQI) in Pune, India, from pollutant and environmental sensor readings. The full workflow is in one notebook, `Pune_AQI_Predictor_Model.ipynb`.

## Data

The notebook uses a CSV of 2021 AQI readings from Pune (`AQI_Report Data for year 2021.csv`). **The dataset is not included in this repository.**

After identifier, timestamp and other unused columns are dropped and rows with missing values are removed, 890,791 rows remain.

The model uses 20 input features:

- **Pollutants (minimum and maximum):** NO2, ozone, PM10, PM2.5, SO2, CO and CO2
- **Environment:** temperature and UV (minimum and maximum), sound and air pressure

The target is the AQI divided by 10.

## Model

A feed-forward network with these layers:

| Layer | Output size | Activation |
|---|---|---|
| Linear | 20 | ReLU |
| Linear | 10 | ReLU |
| Linear | 5 | None |
| Linear | 1 | ReLU |

It is trained on 20,000 randomly shuffled rows for 10,000 full-batch epochs, using Adam with a learning rate of 0.001. The loss is mean squared error, scaled by a constant.

## Results

The scaled training loss fell from 4.23 to about 0.29. On 100 rows held out from training, predictions follow the overall AQI trend, with larger errors on some individual readings. The plots are in the notebook.

The held-out sample is small, and the scaling constant differs between training and testing, so the two loss values can't be compared directly.

## Running the notebook

The notebook was written for Google Colab.

1. Open `Pune_AQI_Predictor_Model.ipynb` in [Google Colab](https://colab.research.google.com).
2. Upload the dataset to your Google Drive.
3. Set `path` in the first cell to the location of your CSV file.
4. Run the `drive.mount` cell **before** the cell that reads the CSV, as it appears later in the notebook.
5. Update the other Drive paths, which are used to save the cleaned data and model weights, then run the remaining cells.

To run it outside Colab, remove the `google.colab` cell, use local paths, and install the dependencies:

```bash
pip install pandas numpy torch matplotlib notebook
```

## Possible improvements

- Evaluate on a larger test set and report MAE, RMSE and R²
- Scale the input features
- Train on more of the available data
