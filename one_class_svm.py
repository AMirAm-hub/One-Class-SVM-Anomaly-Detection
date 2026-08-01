import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report, confusion_matrix

def load_data(path):
    ds = pd.read_csv(path).dropna()
    return ds

def prepare_data(ds):
    normal_data = ds[ds["Class"] == 0]
    X_train = normal_data.drop("Class", axis=1)
    X_test = ds.drop("Class", axis=1)
    y_test = ds["Class"]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_test

def train_model(X_train):
    model = OneClassSVM(
        kernel="rbf",
        nu=0.05,
        gamma="scale"
    )
    model.fit(X_train)
    return model


def evaluate_model(model, X_test, y_test):
    prediction = model.predict(X_test)

    # تبدیل خروجی مدل:
    # 1  --> Normal
    # -1 --> Outlier

    prediction = [0 if x == 1 else 1 for x in prediction]
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, prediction))
    print("\nReport:")
    print(classification_report(y_test, prediction))




ds = load_data("creditcard.csv")
X_train, X_test, y_test = prepare_data(ds)
model = train_model(X_train)
evaluate_model(model, X_test, y_test)