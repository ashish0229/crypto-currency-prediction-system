import pandas as pd
import matplotlib.pyplot as plt

data = {
    'Aspect': ['Handling Missing Values', 'Feature Importance', 'Training Time', 'Memory Usage'],
    'XGBoost': ['Native implementation', 'Gain-based metrics', '42 min (GPU)', '1.2GB'],
    'Random Forest': ['Median imputation', 'Permutation importance', '68 min (CPU)', '2.8GB']
}

df = pd.DataFrame(data)
plt.figure(figsize=(10,4))
plt.axis('off')
plt.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
plt.savefig('model_comparison.jpg', dpi=300, bbox_inches='tight')