# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
try:
    df = pd.read_csv('mobile_phone_pricing.zip/Mobile Phone Pricing/dataset.csv')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: The file 'mobile_phone_pricing.zip/Mobile Phone Pricing/dataset.csv' was not found.")
    print("Please make sure the file is in the correct directory.")
    exit()


# Separate features (X) and target (y)
X = df.drop('price_range', axis=1)
y = df['price_range']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test data
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f}")

# Display a more detailed classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))