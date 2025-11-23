
# 🧠 Health Behavior Clustering
K-Means Machine Learning Model for Grouping Individuals by Age & Health Consciousness

## 📘 Overview
This project demonstrates how to use **K-Means clustering** to segment individuals into meaningful behavioral groups based on:

* **Age**
* **Health Consciousness Score (1–10)**

The model creates synthetic data, preprocesses it using feature scaling, performs clustering, and outputs cluster centers that describe each group. This project is ideal for beginners learning **unsupervised machine learning**, customer segmentation, or behavioral analytics.

## 🚀 Features
✔ Generates synthetic demographic & behavioral data

✔ Applies `StandardScaler` to normalize features

✔ Uses `scikit-learn` KMeans to form clusters

✔ Prints cluster centers (in original scale)

✔ Assigns interpretive labels to each cluster

✔ Clean, beginner-friendly Python code

## 🧰 Technologies Used

| Tool/Library | Purpose |
| :--- | :--- |
| **Python 3.10+** | Core programming language |
| **Pandas** | Data storage & manipulation |
| **NumPy** | Numerical operations |
| **Scikit-learn** (KMeans, StandardScaler) | Machine learning |
| **Matplotlib** (optional) | Plotting |

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib
````

## 📁 Project Structure

```
health-behavior-clustering/
│
├── health-behavior-clustering.py      # Main clustering script
├── README.md                           # Project documentation
└── /assets (optional)                  # Plots, diagrams, images
```

## 🧪 How the Model Works

1️⃣ **Create Dataset**
A synthetic dataset is generated with Age and Health Consciousness scores.

2️⃣ **Scale Features**
`StandardScaler` is used to put both variables on the same scale—important for distance-based algorithms like K-Means.

3️⃣ **Apply K-Means**
The model is trained with:

```python
KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
```

4️⃣ **Interpret the Clusters**
Cluster centers are converted back to original values and interpreted as:

  * **Group 1**: Young, Health-Conscious
  * **Group 2**: Older, Low Health Conscious
  * **Group 3**: Students, Medium Health Conscious

(Labels may vary depending on center values.)

## ▶️ Running the Script

Open a terminal inside the project folder:

```bash
python health-behavior-clustering.py
```

Expected output includes:

  * Cluster centers
  * Group interpretations
  * Cluster assignment for each record

## 📊 Sample Output (Simplified)

```
--- Cluster Centers ---
   Age_Mean   Health_Consciousness_Mean       Group_Label
0   22.0                  8.0               Young, Health Conscious
1   70.0                  1.7               Older, Low Health Conscious
2   23.0                  6.0               Students, Medium Health Conscious
```

## 🏁 Conclusion

This repository provides a simple but meaningful walkthrough of unsupervised learning, demonstrating how clustering techniques can uncover hidden patterns in human behavior. It can be extended to:

  * Customer segmentation
  * Health-risk classification
  * Demographic clustering
  * Behavioral analytics for NGOs, health programs, or social sciences

## 🔗 Repository Link

GitHub: https://github.com/johnmicky1/health-behavior-clustering

## 🤝 Contributions

Pull requests, improvements, and forks are welcome\!

```
```
