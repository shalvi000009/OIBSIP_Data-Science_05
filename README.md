# 📊 Sales Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-ff4b4b?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Linear%20Regression-F7931E?logo=scikitlearn)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4DFF?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A professional, beginner-friendly machine learning project that predicts product sales using advertising spend across TV, Radio, and Newspaper channels. This project is built with Python and Streamlit to provide an interactive dashboard for visual analysis and real-time prediction.

---

## 1. 🎯 Project Overview

This project demonstrates how machine learning can help businesses make smarter marketing decisions. By analyzing historical advertising data, the model learns relationships between marketing spend and sales performance and predicts expected sales for new budget inputs.

### Why this project matters
- Helps understand the impact of advertising channels on revenue
- Shows how data science can support business planning
- Provides an easy-to-use web interface for predictions and insights

---

## 2. ❓ Problem Statement

Many businesses struggle to estimate how much sales they can generate from different advertising investments. Without a data-driven approach, budget allocation becomes guesswork.

This project solves that by:
- using historical advertising data,
- training a machine learning model,
- and providing an interactive prediction tool that estimates sales from budget inputs.

---

## 3. ✨ Features

- Interactive Streamlit dashboard
- Sales prediction using Linear Regression
- Visual analytics for TV, Radio, and Newspaper spend
- Correlation and performance analysis
- Easy-to-understand prediction interface
- Beginner-friendly project structure for learning and portfolio use

---

## 4. 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn (Linear Regression)

---

## 5. 🔄 Machine Learning Workflow

1. Load the advertising dataset
2. Clean and preprocess the data
3. Split the dataset into training and testing sets
4. Train a Linear Regression model
5. Evaluate performance using R², MAE, and MSE
6. Deploy the model through a Streamlit interface

---

## 6. 📚 Dataset Description

The project uses the file `Advertising.csv`, which contains the following columns:

- `TV`: Advertising budget spent on TV
- `Radio`: Advertising budget spent on Radio
- `Newspaper`: Advertising budget spent on Newspaper
- `Sales`: Target variable (sales outcome)

### Dataset Summary
- Total samples: 200
- Features used for prediction: TV, Radio, Newspaper
- Target variable: Sales

---

## 7. 📁 Project Structure

```text
Sales-Prediction-ML/
│
├── Advertising.csv          # Dataset used for training and analysis
├── task5.py                 # Main Streamlit application
└── README.md                # Project documentation
```

---

## 8. ⚙️ Installation Guide

### Step 1: Clone the repository

```bash
git clone <your-repo-link>
cd Sales-Prediction-ML
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

#### Windows
```bash
venv\Scripts\activate
```

#### macOS/Linux
```bash
source venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn plotly
```

---

## 9. ▶️ How to Run the Project

Run the app using:

```bash
streamlit run task5.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

---

## 10. 📸 Screenshots Section

> Add your own screenshots here for a polished GitHub portfolio presentation.

### Dashboard Preview
![Dashboard Screenshot Placeholder](https://via.placeholder.com/800x450?text=Dashboard+Preview)

### Prediction Interface
![Prediction Screenshot Placeholder](https://via.placeholder.com/800x450?text=Prediction+Interface)

### Analytics View
![Analytics Screenshot Placeholder](https://via.placeholder.com/800x450?text=Analytics+View)

---

## 11. 🤖 Model Information

The current model uses Linear Regression, which is a simple but effective algorithm for predicting continuous values such as sales.

### Model Details
- Algorithm: Linear Regression
- Training approach: 80% training / 20% testing split
- Evaluation metric: R² Score

### Verified Project Result
During validation in this workspace, the model achieved an approximate R² score of 0.8994, which indicates strong predictive performance on the test set.

---

## 12. 🚀 Future Enhancements

- Add more advanced models such as Random Forest or XGBoost
- Include feature engineering for better accuracy
- Add user authentication and saved predictions
- Deploy the app on Streamlit Cloud or Render
- Improve visuals with custom charts and business insights

---

## 13. 🎓 Learning Outcomes

This project helps you learn:
- how machine learning works in a real application,
- how to train and evaluate a regression model,
- how to build an interactive dashboard with Streamlit,
- and how to connect data analysis with business decision-making.

---

## 14. 👩‍💻 Author

Created by: Your Name  
Project Type: Internship / Academic ML Project  
Focus Area: Sales Prediction, Data Science, Streamlit App Development

---

## 15. 📜 License

This project is licensed under the MIT License.

You are free to use, modify, and share this project for educational and personal purposes.

---

## ✅ Summary

This project is a strong addition to your GitHub portfolio because it combines:
- Python programming,
- machine learning,
- data visualization,
- and a polished user interface.

It is suitable for internship submissions, academic projects, and showcase portfolios.
