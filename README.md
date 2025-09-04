# Shopping Behavior Classifier

This project implements a **k-nearest neighbor (KNN) classifier** to predict whether a user will complete a purchase based on their online shopping behavior. 
## Files

- `shopping.py` — main program that:
  1. Loads and processes the CSV data
  2. Splits data into training and testing sets
  3. Trains a KNN classifier (`n=1`)
  4. Makes predictions and evaluates accuracy, sensitivity, and specificity

- `shopping.csv` — CSV file containing shopping session data provided by Sakar, C.O., Polat, S.O., Katircioglu, M. et al. Neural Comput & Applic (2018)

## Usage

```bash
python shopping.py data.csv
