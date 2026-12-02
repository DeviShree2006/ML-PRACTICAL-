# ML Lab Programs 1-20 (short versions)

Each program is self-contained. Save it as a .py file and run `python file.py`. Needs numpy, pandas, scikit-learn.

---

## 01_find_s.py

```python
# FIND-S: most specific hypothesis
data = [("Sunny","Warm","Normal","Strong","Warm","Same","Yes"),
        ("Sunny","Warm","High","Strong","Warm","Same","Yes"),
        ("Rainy","Cold","High","Strong","Warm","Change","No"),
        ("Sunny","Warm","High","Strong","Cool","Change","Yes")]
h = None
for *x, label in data:
    if label == "Yes":                      # only positive examples are used
        h = list(x) if h is None else [a if a == b else "?" for a, b in zip(h, x)]
    print(label, "->", h)
print("Most specific hypothesis:", h)
```

**Output**

```text
Yes -> ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']
Yes -> ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
No -> ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
Yes -> ['Sunny', 'Warm', '?', 'Strong', '?', '?']
Most specific hypothesis: ['Sunny', 'Warm', '?', 'Strong', '?', '?']
```

---

## 02_candidate_elimination.py

```python
# Candidate-Elimination (data read from a CSV file)
import pandas as pd
with open("enjoysport.csv", "w") as f:
    f.write("""Sky,AirTemp,Humidity,Wind,Water,Forecast,EnjoySport
Sunny,Warm,Normal,Strong,Warm,Same,Yes
Sunny,Warm,High,Strong,Warm,Same,Yes
Rainy,Cold,High,Strong,Warm,Change,No
Sunny,Warm,High,Strong,Cool,Change,Yes
""")
df = pd.read_csv("enjoysport.csv")
X, y = df.iloc[:, :-1].values.tolist(), df.iloc[:, -1].tolist()
n = len(X[0])
covers = lambda h, x: all(a in ("?", b) for a, b in zip(h, x))
S, G = X[0][:], [["?"] * n]                 # first example is positive
for x, label in zip(X[1:], y[1:]):
    if label == "Yes":
        G = [g for g in G if covers(g, x)]
        S = [a if a == b else "?" for a, b in zip(S, x)]
    else:
        new = []
        for g in G:
            if not covers(g, x): new.append(g); continue
            new += [g[:j] + [S[j]] + g[j+1:] for j in range(n) if g[j] == "?" and S[j] not in ("?", x[j])]
        G = [g for g in new if not any(o != g and covers(o, g) for o in new)]
print("S =", S)
print("G =", G)
```

**Output**

```text
S = ['Sunny', 'Warm', '?', 'Strong', '?', '?']
G = [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?']]
```

---

## 03_id3_decision_tree.py

```python
# ID3 decision tree (PlayTennis) + classify a new sample
import io, json
import numpy as np, pandas as pd
df = pd.read_csv(io.StringIO("""Outlook,Temperature,Humidity,Wind,PlayTennis
Sunny,Hot,High,Weak,No
Sunny,Hot,High,Strong,No
Overcast,Hot,High,Weak,Yes
Rain,Mild,High,Weak,Yes
Rain,Cool,Normal,Weak,Yes
Rain,Cool,Normal,Strong,No
Overcast,Cool,Normal,Strong,Yes
Sunny,Mild,High,Weak,No
Sunny,Cool,Normal,Weak,Yes
Rain,Mild,Normal,Weak,Yes
Sunny,Mild,Normal,Strong,Yes
Overcast,Mild,High,Strong,Yes
Overcast,Hot,Normal,Weak,Yes
Rain,Mild,High,Strong,No"""))
def entropy(s):
    p = s.value_counts(normalize=True); return -(p * np.log2(p)).sum()
def gain(d, a):
    return entropy(d.PlayTennis) - sum(len(s) / len(d) * entropy(s.PlayTennis) for _, s in d.groupby(a))
def id3(d, attrs):
    if d.PlayTennis.nunique() == 1 or not attrs: return d.PlayTennis.mode()[0]
    best = max(attrs, key=lambda a: gain(d, a))
    return {best: {v: id3(s, [a for a in attrs if a != best]) for v, s in d.groupby(best)}}
tree = id3(df, list(df.columns[:-1]))
print(json.dumps(tree, indent=2))
sample = {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}
t = tree
while isinstance(t, dict):
    a = next(iter(t)); t = t[a][sample[a]]
print("New sample", sample, "->", t)
```

**Output**

```text
{
  "Outlook": {
    "Overcast": "Yes",
    "Rain": {
      "Wind": {
        "Strong": "No",
        "Weak": "Yes"
      }
    },
    "Sunny": {
      "Humidity": {
        "High": "No",
        "Normal": "Yes"
      }
    }
  }
}
New sample {'Outlook': 'Sunny', 'Temperature': 'Cool', 'Humidity': 'High', 'Wind': 'Strong'} -> No
```

---

## 04_backpropagation_ann.py

```python
# Neural network trained with backpropagation (XOR and Iris)
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
np.random.seed(1)
sig = lambda z: 1 / (1 + np.exp(-z))
def train(X, Y, hidden, epochs, lr):
    W1, b1 = np.random.randn(X.shape[1], hidden) * .5, np.zeros(hidden)
    W2, b2 = np.random.randn(hidden, Y.shape[1]) * .5, np.zeros(Y.shape[1])
    for _ in range(epochs):
        h = sig(X @ W1 + b1); o = sig(h @ W2 + b2)           # forward pass
        d2 = (o - Y) * o * (1 - o); d1 = d2 @ W2.T * h * (1 - h)   # backward pass
        W2 -= lr * h.T @ d2 / len(X); b2 -= lr * d2.mean(0)
        W1 -= lr * X.T @ d1 / len(X); b1 -= lr * d1.mean(0)
    return lambda Z: sig(sig(Z @ W1 + b1) @ W2 + b2)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); Y = np.array([[0], [1], [1], [0]])
print("XOR outputs:", train(X, Y, 4, 10000, 2.0)(X).round(2).ravel())
iris = load_iris(); Xi = (iris.data - iris.data.mean(0)) / iris.data.std(0)
Xtr, Xte, ytr, yte = train_test_split(Xi, iris.target, test_size=0.2, random_state=42)
net = train(Xtr, np.eye(3)[ytr], 8, 3000, 0.5)
print("Iris test accuracy:", (net(Xte).argmax(1) == yte).mean())
```

**Output**

```text
XOR outputs: [0.01 0.99 0.98 0.02]
Iris test accuracy: 0.9666666666666667
```

---

## 05_knn.py

```python
# K-Nearest Neighbours from scratch (height, weight -> T-shirt size)
import numpy as np
from collections import Counter
X = np.array([[158,58],[160,59],[163,61],[165,62],[168,63],[170,64],[163,64],[165,66],[168,68],
              [170,70],[173,72],[175,74],[178,76],[180,78],[183,80],[168,59],[160,56],[185,84]])
y = ["M"]*6 + ["L"]*9 + ["M"]*2 + ["L"]
def knn(x, k=3):
    nearest = np.argsort(np.linalg.norm(X - x, axis=1))[:k]   # Euclidean distance
    return Counter(y[i] for i in nearest).most_common(1)[0][0]
for s in ([161, 60], [172, 71], [169, 65]):
    print(s, "-> size", knn(np.array(s)))
```

**Output**

```text
[161, 60] -> size M
[172, 71] -> size L
[169, 65] -> size M
```

---

## 06_naive_bayes_confusion_matrix.py

```python
# Naive Bayes with confusion matrix and accuracy
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
pred = GaussianNB().fit(Xtr, ytr).predict(Xte)
print("Confusion matrix:\n", confusion_matrix(yte, pred))
print("Accuracy:", round(accuracy_score(yte, pred), 4))
```

**Output**

```text
Confusion matrix:
 [[ 57   6]
 [  4 104]]
Accuracy: 0.9415
```

---

## 07_logistic_regression.py

```python
# Logistic Regression: hours studied -> pass/fail
import numpy as np
from sklearn.linear_model import LogisticRegression
hours = np.array([.5,.75,1,1.25,1.5,1.75,1.75,2,2.25,2.5,2.75,3,3.25,3.5,4,4.25,4.5,4.75,5,5.5]).reshape(-1, 1)
passed = np.array([0,0,0,0,0,0,1,0,1,0,1,0,1,0,1,1,1,1,1,1])
m = LogisticRegression().fit(hours, passed)
print("Training accuracy:", m.score(hours, passed))
for h in (1, 2.5, 3.5, 5):
    print(f"{h} hours -> P(pass) = {m.predict_proba([[h]])[0, 1]:.3f} -> {'Pass' if m.predict([[h]])[0] else 'Fail'}")
```

**Output**

```text
Training accuracy: 0.8
1 hours -> P(pass) = 0.120 -> Fail
2.5 hours -> P(pass) = 0.433 -> Fail
3.5 hours -> P(pass) = 0.707 -> Pass
5 hours -> P(pass) = 0.931 -> Pass
```

---

## 08_linear_regression.py

```python
# Linear Regression: years of experience -> salary
import numpy as np
from sklearn.linear_model import LinearRegression
x = np.array([1.1,1.3,1.5,2,2.2,2.9,3,3.2,3.2,3.7,3.9,4,4,4.1,4.5,4.9,5.1,5.3,5.9,6]).reshape(-1, 1)
y = np.array([39343,46205,37731,43525,39891,56642,60150,54445,64445,57189,
              63218,55794,56957,57081,61111,67938,66029,83088,81363,93940])
m = LinearRegression().fit(x, y)
print(f"salary = {m.intercept_:.0f} + {m.coef_[0]:.0f} * experience   (R2 = {m.score(x, y):.3f})")
print("Predicted salary for 8 years:", round(m.predict([[8]])[0]))
```

**Output**

```text
salary = 26577 + 9116 * experience   (R2 = 0.824)
Predicted salary for 8 years: 99506
```

---

## 09_linear_vs_polynomial.py

```python
# Linear vs Polynomial Regression
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
x = np.arange(1, 11).reshape(-1, 1)
y = np.array([45000, 50000, 60000, 80000, 110000, 150000, 200000, 300000, 500000, 1000000])
for d in (1, 2, 3, 4):
    m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x, y)
    print(f"degree {d}: R2 = {m.score(x, y):.4f}   prediction for level 6.5 = {m.predict([[6.5]])[0]:,.0f}")
```

**Output**

```text
degree 1: R2 = 0.6690   prediction for level 6.5 = 330,379
degree 2: R2 = 0.9162   prediction for level 6.5 = 189,498
degree 3: R2 = 0.9812   prediction for level 6.5 = 133,259
degree 4: R2 = 0.9974   prediction for level 6.5 = 158,862
```

---

## 10_em_algorithm.py

```python
# Expectation-Maximization for a mixture of two Gaussians
import numpy as np
rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(2, 1, 150), rng.normal(8, 1.5, 150)])
mu, var, pi = np.array([1., 5.]), np.ones(2), np.ones(2) / 2
for _ in range(50):
    # E-step: responsibility of each Gaussian for each point
    r = pi[:, None] * np.exp(-(x - mu[:, None])**2 / (2 * var[:, None])) / np.sqrt(2 * np.pi * var[:, None])
    r /= r.sum(0)
    # M-step: update parameters
    Nk = r.sum(1)
    mu = (r * x).sum(1) / Nk
    var = (r * (x - mu[:, None])**2).sum(1) / Nk
    pi = Nk / len(x)
print("means:", mu.round(2), " variances:", var.round(2), " weights:", pi.round(2))
```

**Output**

```text
means: [2.08 7.83]  variances: [0.95 2.43]  weights: [0.5 0.5]
```

---

## 11_credit_score_classification.py

```python
# Credit Score Classification (Poor / Standard / Good)
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
rng = np.random.default_rng(0); n = 600
df = pd.DataFrame({"Income": rng.integers(20000, 150000, n), "Utilization": rng.uniform(0, 100, n),
                   "LatePayments": rng.poisson(3, n), "Debt": rng.integers(0, 40000, n)})
pts = df.Income/20000 - df.Utilization/20 - df.LatePayments*.8 - df.Debt/10000 + rng.normal(0, .5, n)
y = pd.qcut(pts, 3, labels=["Poor", "Standard", "Good"])
Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.25, random_state=0)
m = RandomForestClassifier(random_state=0).fit(Xtr, ytr)
pred = m.predict(Xte)
print("Accuracy:", round(accuracy_score(yte, pred), 4))
print("Confusion matrix:\n", confusion_matrix(yte, pred, labels=["Poor", "Standard", "Good"]))
new = pd.DataFrame([[90000, 20, 0, 5000]], columns=df.columns)
print("New customer (income 90000, 20% utilization, 0 late, debt 5000) ->", m.predict(new)[0])
```

**Output**

```text
Accuracy: 0.84
Confusion matrix:
 [[42  9  0]
 [ 7 39  1]
 [ 0  7 45]]
New customer (income 90000, 20% utilization, 0 late, debt 5000) -> Good
```

---

## 12_iris_knn.py

```python
# Iris classification using KNN
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
iris = load_iris()
Xtr, Xte, ytr, yte = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
m = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
print("Accuracy:", round(m.score(Xte, yte), 4))
print("Prediction for [5.1, 3.5, 1.4, 0.2]:", iris.target_names[m.predict([[5.1, 3.5, 1.4, 0.2]])[0]])
```

**Output**

```text
Accuracy: 1.0
Prediction for [5.1, 3.5, 1.4, 0.2]: setosa
```

---

## 13_car_price_prediction.py

```python
# Car Price Prediction
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0); n = 300
X = pd.DataFrame({"Year": rng.integers(2010, 2025, n), "Mileage": rng.integers(5000, 150000, n),
                  "EngineCC": rng.integers(1000, 3000, n)})
y = 3000 + (X.Year - 2010)*700 + X.EngineCC*3 - X.Mileage*0.05 + rng.normal(0, 600, n)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
m = LinearRegression().fit(Xtr, ytr)
print("R2 score:", round(m.score(Xte, yte), 4))
print("Price of a 2020 car, 40000 km, 1600 cc:", round(m.predict(pd.DataFrame([[2020, 40000, 1600]], columns=X.columns))[0]))
```

**Output**

```text
R2 score: 0.9826
Price of a 2020 car, 40000 km, 1600 cc: 12812
```

---

## 14_house_price_prediction.py

```python
# House Price Prediction (Random Forest)
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0); n = 300
X = pd.DataFrame({"Area": rng.integers(600, 3500, n), "Bedrooms": rng.integers(1, 6, n),
                  "Bathrooms": rng.integers(1, 4, n), "Age": rng.integers(0, 40, n)})
y = 20000 + 100*X.Area + 10000*X.Bedrooms + 8000*X.Bathrooms - 800*X.Age + rng.normal(0, 15000, n)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
m = RandomForestRegressor(random_state=0).fit(Xtr, ytr)
print("R2 score:", round(m.score(Xte, yte), 4))
print("Price of 1800 sqft, 3 bed, 2 bath, 10 yrs old:", round(m.predict(pd.DataFrame([[1800, 3, 2, 10]], columns=X.columns))[0]))
```

**Output**

```text
R2 score: 0.9732
Price of 1800 sqft, 3 bed, 2 bath, 10 yrs old: 241896
```

---

## 15_iris_naive_bayes.py

```python
# Iris classification using Naive Bayes
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
iris = load_iris()
Xtr, Xte, ytr, yte = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
m = GaussianNB().fit(Xtr, ytr)
print("Accuracy:", round(m.score(Xte, yte), 4))
print("Prediction for [6.3, 2.9, 5.6, 1.8]:", iris.target_names[m.predict([[6.3, 2.9, 5.6, 1.8]])[0]])
```

**Output**

```text
Accuracy: 1.0
Prediction for [6.3, 2.9, 5.6, 1.8]: virginica
```

---

## 16_compare_classifiers.py

```python
# Compare classification algorithms (5-fold cross-validation accuracy)
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
X, y = load_breast_cancer(return_X_y=True)
models = {"Logistic Regression": LogisticRegression(max_iter=1000), "KNN": KNeighborsClassifier(),
          "Naive Bayes": GaussianNB(), "Decision Tree": DecisionTreeClassifier(random_state=0),
          "Random Forest": RandomForestClassifier(random_state=0), "SVM": SVC()}
for name, m in models.items():
    acc = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=5).mean()
    print(f"{name:20s} accuracy = {acc:.4f}")
```

**Output**

```text
Logistic Regression  accuracy = 0.9807
KNN                  accuracy = 0.9649
Naive Bayes          accuracy = 0.9279
Decision Tree        accuracy = 0.9174
Random Forest        accuracy = 0.9631
SVM                  accuracy = 0.9736
```

---

## 17_mobile_price_prediction.py

```python
# Mobile Price Range Prediction (0=Low, 1=Medium, 2=High, 3=Very High)
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0); n = 1000
X = pd.DataFrame({"battery": rng.integers(500, 2000, n), "ram": rng.integers(256, 4096, n),
                  "memory": rng.choice([8, 16, 32, 64, 128, 256], n), "camera": rng.integers(2, 48, n)})
y = pd.qcut(X.ram/4096*3 + X.battery/2000 + X.memory/256*1.5 + X.camera/48 + rng.normal(0, .1, n), 4, labels=False)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
m = RandomForestClassifier(random_state=0).fit(Xtr, ytr)
print("Accuracy:", round(m.score(Xte, yte), 4))
print("Phone (1800 mAh, 3500 MB RAM, 128 GB, 32 MP) -> price range", m.predict(pd.DataFrame([[1800, 3500, 128, 32]], columns=X.columns))[0])
```

**Output**

```text
Accuracy: 0.82
Phone (1800 mAh, 3500 MB RAM, 128 GB, 32 MP) -> price range 3
```

---

## 18_perceptron_iris.py

```python
# Perceptron based Iris classification
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
iris = load_iris()
Xtr, Xte, ytr, yte = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
m = make_pipeline(StandardScaler(), Perceptron(max_iter=1000, random_state=0)).fit(Xtr, ytr)
print("Accuracy:", round(m.score(Xte, yte), 4))
print("Prediction for [5.9, 3.0, 5.1, 1.8]:", iris.target_names[m.predict([[5.9, 3.0, 5.1, 1.8]])[0]])
```

**Output**

```text
Accuracy: 0.9667
Prediction for [5.9, 3.0, 5.1, 1.8]: virginica
```

---

## 19_naive_bayes_bank_loan.py

```python
# Bank Loan prediction using Naive Bayes (1 = approved, 0 = rejected)
import numpy as np, pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
rng = np.random.default_rng(0); n = 500
X = pd.DataFrame({"Income": rng.integers(20000, 150000, n), "LoanAmount": rng.integers(5000, 100000, n),
                  "CreditScore": rng.integers(300, 850, n), "Employed": rng.integers(0, 2, n)})
score = (X.CreditScore-575)/150 + (X.Income-85000)/40000 - (X.LoanAmount-52000)/30000 + X.Employed*.8 + rng.normal(0, .6, n)
y = (score > 0.3).astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
m = GaussianNB().fit(Xtr, ytr)
print("Accuracy:", round(m.score(Xte, yte), 4))
print("Confusion matrix:\n", confusion_matrix(yte, m.predict(Xte)))
a = pd.DataFrame([[95000, 30000, 720, 1]], columns=X.columns)
print("Applicant (income 95000, loan 30000, score 720, employed) ->", "Approved" if m.predict(a)[0] else "Rejected")
```

**Output**

```text
Accuracy: 0.864
Confusion matrix:
 [[45 11]
 [ 6 63]]
Applicant (income 95000, loan 30000, score 720, employed) -> Approved
```

---

## 20_future_sales_prediction.py

```python
# Future Sales Prediction from advertising spend
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0); n = 200
X = pd.DataFrame({"TV": rng.uniform(0, 300, n), "Radio": rng.uniform(0, 50, n), "Newspaper": rng.uniform(0, 100, n)})
y = 3 + 0.045*X.TV + 0.19*X.Radio + 0.002*X.Newspaper + rng.normal(0, .8, n)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
m = LinearRegression().fit(Xtr, ytr)
print("R2 score:", round(m.score(Xte, yte), 4))
future = pd.DataFrame({"TV": [150, 200, 250], "Radio": [20, 30, 40], "Newspaper": [30, 30, 30]})
future["Predicted_Sales"] = m.predict(future).round(2)
print(future)
```

**Output**

```text
R2 score: 0.9752
    TV  Radio  Newspaper  Predicted_Sales
0  150     20         30            13.68
1  200     30         30            17.80
2  250     40         30            21.91
```
