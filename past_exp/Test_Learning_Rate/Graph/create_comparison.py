import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

learning_rate = [0.01,0.001,0.0001,0.0005]
test_accuracy = [0.31667, 0.83333, 0.73333, 0.83333,]

heatmap_data = np.array([
    [0.24500, 0.31667],  
    [0.86500, 0.83333],     
    [0.65250, 0.73333],  
    [0.81000, 0.83333] 
])

metrics = ["Train","Test"]

plt.figure (figsize=(14,5))

plt.subplot(1,2,1)
plt.plot(learning_rate,test_accuracy,marker="x",linewidth=2)
plt.title("Learning Rate vs Test Accuracy")
plt.xlabel("Learning Rate")
plt.ylabel("Test Accuracy")
plt.grid(True)

plt.subplot(1,2,2)
sns.heatmap(heatmap_data, annot=True, cmap="YlGnBu",
            xticklabels=metrics, yticklabels=learning_rate, fmt=".2f")
plt.title("Learning Rate Performance Heatmap")
plt.xlabel("Metric")
plt.ylabel("Learning Rate")

plt.tight_layout()
plt.show()