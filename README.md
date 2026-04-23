🚀 Startup Analyzer (ML-based Prediction System)
An intelligent web application that predicts the success of business startups based on investment volume and revenue growth rates using Machine Learning.

🛠 Tech Stack
Language: Python
Frontend/UI: Streamlit
Machine Learning: Random Forest Classifier (Scikit-Learn)
Database: SQLite
Visuals: Matplotlib, Seaborn

🧠 How it Works
Data Generation: The app simulates a dataset of 100 startups where success is defined by a specific business logic (High Capital + High Growth).
Machine Learning: A Random Forest model is trained on the collected data to identify patterns of successful vs. unsuccessful ventures.
Analytics: The system provides real-time predictions and visualizes data distributions through scatter plots and bar charts.
Persistence: All training data and user predictions are stored locally in an SQLite database.

📈 Features
Data Collection: Automated data generation and manual entry forms.
Model Training: Real-time training with accuracy metrics and Confusion Matrix visualization.
Predictive Analytics: Instant business forecasting for new projects.
History Tracking: View and analyze the history of previous predictions.