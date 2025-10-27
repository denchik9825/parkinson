import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


df = pd.read_csv('parkinsons.data')
print(df.head(20))

print(df.describe())

print(df.info())

print(df.isnull().sum())

df.hist(figsize=(25,16))
plt.show()

df = df.drop(columns='name')

print(df.head())

df_corr = df.corr()

plt.figure(figsize=(20,20))
sns.heatmap(df_corr, annot=True, linewidths=1.3)
plt.show()

train_data = df.drop('status',axis=1)
label = df['status']

X_train, X_test, y_train, y_test = train_test_split(train_data, label, test_size=0.2)
print(X_test.shape)

model = XGBClassifier()
model.fit(X_train,y_train)

y_pred_test = model.predict(X_test)
acc_test = accuracy_score(y_test, y_pred_test)
print(f"Точность на тестовой выборке {acc_test:.3f}")

matrix = confusion_matrix(y_test, y_pred_test)
plt.figure()
sns.heatmap(matrix, annot=True,xticklabels=['Не болен', 'Болен'], yticklabels=['Не болен', 'Болен'])
plt.xlabel('Предскание модели')
plt.ylabel('Истинное значение')
plt.title('Матрица ошибок(Confusion matrix)')
plt.show()