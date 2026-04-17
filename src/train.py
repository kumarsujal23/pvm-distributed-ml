import sys
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def train(C, max_iter, result_file):
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = LogisticRegression(C=C, max_iter=max_iter, solver='lbfgs')
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    print(f"train.py: C={C:.4f}, max_iter={max_iter}, accuracy={accuracy:.4f}")

    with open(result_file, 'w') as f:
        f.write(f"{accuracy:.6f}\n")

if __name__ == "__main__":
    C        = float(sys.argv[1])
    max_iter = int(sys.argv[2])
    result_file = sys.argv[3]
    train(C, max_iter, result_file)
