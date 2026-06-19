import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("credit_data.csv")

# Features and Target
X = data[["Income", "LoanAmount", "CreditScore"]]
y = data["Risk"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Test model accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Credit Scoring Model")
print("--------------------")
print("Accuracy:", round(accuracy, 2))

# New customer prediction
new_customer = pd.DataFrame(
    [[40000, 7000, 670]],
    columns=["Income", "LoanAmount", "CreditScore"]
)

prediction = model.predict(new_customer)

print("Predicted Risk:", prediction[0])