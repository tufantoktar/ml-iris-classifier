from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from src.data_loader import load_iris_dataset
from src.model import build_model, save_model

def main():
    X, y, target_names = load_iris_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = build_model()
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    print(f"Train accuracy: {train_acc:.2f}")
    print(f"Test accuracy: {test_acc:.2f}")
    save_model(model)

if __name__ == "__main__":
    main()
