#==========================================================================================================
# Project Title: Student Performance Prediction Using Decision Trees and Ensemble Learning Algorithms
#==========================================================================================================

# Install official UCI Machine Learning Repository library
!pip install ucimlrepo -q
!pip install lightgbm -q
!pip install xgboost -q

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Reset matplotlib parameters to default to avoid font/size conflicts
import matplotlib as mpl
mpl.rcParams.update(mpl.rcParamsDefault)

# Fetch dataset using its unique ID (320 for Student Performance)
student_performance = fetch_ucirepo(id=320)

# Extract features and targets as pandas DataFrames
X = student_performance.data.features
y = student_performance.data.targets

df = pd.concat([X, y], axis=1)
df.info()

df = df.fillna(df.median(numeric_only=True))
df = df.drop_duplicates()

sns.boxplot(data=df.select_dtypes(include='number'))
plt.title("boxplot")
plt.show()

df.select_dtypes(include='number').hist(figsize=(12, 8))
plt.tight_layout()
plt.show()

sns.heatmap(df.select_dtypes(include='number').corr(),
            annot=True, cmap='coolwarm')
plt.title("correlation heatmap")
plt.show()

y = (df['G3'] >= 10).astype(int)

X_features = df.drop(columns=['G1', 'G2', 'G3'])
X = pd.get_dummies(X_features, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Decision Tree Classifier
model = DecisionTreeClassifier(criterion='gini', max_depth=4, min_samples_split=10, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

normal_accuracy = accuracy_score(y_test, y_pred)
print("Baseline Accuracy:", normal_accuracy)

# Gini Index vs Entropy
model_gini = DecisionTreeClassifier(criterion="gini", random_state=42, max_depth=3)
model_gini.fit(X_train, y_train)
y_pred_gini = model_gini.predict(X_test)
accuracy_score_gini = accuracy_score(y_test, y_pred_gini)
print("Gini Accuracy:", accuracy_score_gini)

plt.figure(figsize=(14, 8))
plot_tree(model_gini, feature_names=X.columns, class_names=["Fail", "Pass"], filled=True, rounded=True)
plt.title("Gini Decision Tree")
plt.show()

model_entropy = DecisionTreeClassifier(criterion="entropy", random_state=42, max_depth=3)
model_entropy.fit(X_train, y_train)
y_pred_entropy = model_entropy.predict(X_test)
accuracy_score_entropy = accuracy_score(y_test, y_pred_entropy)
print("Entropy Accuracy:", accuracy_score_entropy)

plt.figure(figsize=(14, 8))
plot_tree(model_entropy, feature_names=X.columns, class_names=["Fail", "Pass"], filled=True, rounded=True)
plt.title("Entropy Decision Tree")
plt.show()

# INFORMATION GAIN
ig_tree = DecisionTreeClassifier(criterion="entropy")
ig_tree.fit(X_train, y_train)
print("Information Gain Tree Accuracy:", accuracy_score(y_test, ig_tree.predict(X_test)))

# SPLITTING CRITERIA & TREE DEPTH
shallow_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
deep_tree = DecisionTreeClassifier(max_depth=10, random_state=42)

shallow_tree.fit(X_train, y_train)
deep_tree.fit(X_train, y_train)

print("Shallow Tree Accuracy:", accuracy_score(y_test, shallow_tree.predict(X_test)))
print("Deep Tree Accuracy:", accuracy_score(y_test, deep_tree.predict(X_test)))

# OVERFITTING DEMONSTRATION
overfit = DecisionTreeClassifier(max_depth=None, random_state=42)
overfit.fit(X_train, y_train)
print("Overfit Accuracy:", accuracy_score(y_test, overfit.predict(X_test)))

# PRUNING TECHNIQUES
pruned_tree = DecisionTreeClassifier(max_depth=3, min_samples_split=10, random_state=42)
pruned_tree.fit(X_train, y_train)

pruned_pred = pruned_tree.predict(X_test)
pruned_accuracy = accuracy_score(y_test, pruned_pred)

print("Pruned Tree Accuracy:", pruned_accuracy)
print("Training Accuracy:", pruned_tree.score(X_train, y_train))
print("Tree Depth:", pruned_tree.get_depth())

plt.figure(figsize=(18, 10))
plot_tree(pruned_tree, feature_names=X.columns, class_names=["Fail", "Pass"], filled=True, rounded=True)
plt.title("Pruned Decision Tree")
plt.show()

comparison = pd.DataFrame({
    'Model': ['without Pruning', 'with Pruning'],
    'Training Accuracy': [model.score(X_train, y_train), pruned_tree.score(X_train, y_train)],
    'Testing Accuracy': [normal_accuracy, pruned_accuracy],
    'Tree Depth': [model.get_depth(), pruned_tree.get_depth()]
})
print(comparison)

post_tree = DecisionTreeClassifier(ccp_alpha=0.01, random_state=42)
post_tree.fit(X_train, y_train)

post_pred = post_tree.predict(X_test)
print("Post-Pruned Accuracy:", accuracy_score(y_test, post_pred))
print("Tree Depth:", post_tree.get_depth())

plt.figure(figsize=(18, 10))
plot_tree(post_tree, feature_names=X.columns, class_names=["Fail", "Pass"], filled=True, rounded=True)
plt.title("Post-Pruned Decision Tree")
plt.show()

# RandomForest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, rf_predictions))
print(classification_report(y_test, rf_predictions))
print(confusion_matrix(y_test, rf_predictions))

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, rf_predictions), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Random Forest Confusion Matrix')
plt.show()

# GradientBoost
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gb_model.fit(X_train, y_train)
gb_predictions = gb_model.predict(X_test)
print("Gradient Boosting Accuracy:", accuracy_score(y_test, gb_predictions))
print(classification_report(y_test, gb_predictions))
print(confusion_matrix(y_test, gb_predictions))

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, gb_predictions), annot=True, fmt='d', cmap='Purples')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Gradient Boosting Confusion Matrix')
plt.show()

# XGBclassifier
xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, eval_metric='logloss')
xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_predictions))
print(classification_report(y_test, xgb_predictions))
print(confusion_matrix(y_test, xgb_predictions))

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, xgb_predictions), annot=True, fmt='d', cmap='Oranges')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('XGBoost Confusion Matrix')
plt.show()

# LGBMclassifier
lgbm_model = LGBMClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, verbosity=-1)
lgbm_model.fit(X_train, y_train)
lgbm_predictions = lgbm_model.predict(X_test)
print("LightGBM Accuracy:", accuracy_score(y_test, lgbm_predictions))
print(classification_report(y_test, lgbm_predictions))
print(confusion_matrix(y_test, lgbm_predictions))

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, lgbm_predictions), annot=True, fmt='d', cmap='Greens')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('LightGBM Confusion Matrix')
plt.show()