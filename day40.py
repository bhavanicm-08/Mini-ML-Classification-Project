import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
data = {
    'Hours_Studied': [1,2,3,4,5,6,7,8,9,10,2,3,6,7,8],
    'Sleep_Hours':   [9,8,7,7,6,6,5,5,4,4,8,7,6,5,5],
    'Attendance':    [50,55,60,65,70,75,80,85,90,95,60,65,78,82,88],
    'Pass':          [0,0,0,0,1,1,1,1,1,1,0,0,1,1,1] }
df = pd.DataFrame(data)

X = df[['Hours_Studied', 'Sleep_Hours', 'Attendance']]
y = df['Pass']

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42 )

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

new_student = pd.DataFrame([[6, 6, 80]],  columns=['Hours_Studied', 'Sleep_Hours', 'Attendance'])
new_student = scaler.transform(new_student)
prediction = knn.predict(new_student)
print("Prediction (0=Fail, 1=Pass):", prediction[0])
