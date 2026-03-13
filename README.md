# 🎓 Student Performance Predictor (AFSA++ Optimized)

![Project Banner](https://img.shields.io/badge/Optimization-AFSA%2B%2B-blueviolet?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn)

## 📌 Overview
This project is an advanced **Student Performance Prediction** system that utilizes the **Artificial Fish Swarm Algorithm (AFSA++)** for feature selection. By identifying the most influential academic and behavioral indicators, the system provides highly accurate predictions categorized into:
- **High (H)**: Excellent academic engagement.
- **Medium (M)**: Average performance.
- **Low (L)**: Student at risk; intervention recommended.

## 🚀 Key Features
- **AFSA++ Optimization**: Uses swarm intelligence to select the top 3 critical features, reducing model complexity and improving accuracy.
- **Multi-Model Support**: Compare results across **Decision Trees**, **K-Nearest Neighbors (KNN)**, and **Naive Bayes**.
- **Data Balancing**: Implements **ADASYN** (Adaptive Synthetic Sampling) to handle class imbalance in student data.
- **Real-time Interface**: Interactive **Streamlit** web application for instant performance analysis.

## 📊 Dataset: xAPI-Edu-Data
The system is trained on the **xAPI-Edu-Data** dataset, a massive collection of student academic records. After AFSA++ optimization, the model focuses on the three most impactful features:
1.  **Student Absence Days**: Correlation between attendance and performance.
2.  **Visited Resources**: Frequency of accessing educational materials.
3.  **Raised Hands**: Level of classroom participation.

## 🛠️ Technical Stack
- **Frontend**: Streamlit
- **Machine Learning**: Scikit-learn, Imbalanced-learn
- **Data Processing**: Pandas, NumPy
- **Optimization**: AFSA++ (Feature Selection)
- **Serialization**: Joblib

## ⚙️ Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone <repository-url>
   cd "Final year project"
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Models (Optional)**
   If you wish to re-train the models using the dataset:
   ```bash
   python train_model.py
   ```

4. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## 🖥️ Usage Guide
1. Launch the Streamlit app.
2. Choose your preferred ML Model (Decision Tree, KNN, or Naive Bayes) from the sidebar.
3. Input the required academic indicators (Absence Days, Resources Visited, Raised Hands).
4. Click **Predict Performance** to see the result instantly.

## 📈 Results
The integration of AFSA++ significantly optimizes the feature space, allowing traditional classifiers to achieve high precision and recall while focusing only on the most relevant behavioral patterns of students.

## 🤝 Contributing
Contributions are welcome! Feel free to open issues or submit pull requests to enhance the optimization algorithm or UI.

---
**Developed for Final Year Project - 2024**
