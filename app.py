import streamlit as st
import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random

DB_PATH = "final_project.db"

# ==========================================
# 1. БАЗА ДАННЫХ
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS train_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            investments REAL,
            growth_rate REAL,
            target TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            investments REAL,
            growth_rate REAL,
            prediction TEXT
        )
    """)
    conn.commit()
    conn.close()

def load_table(table_name: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df

def insert_train_data(investments, growth_rate, target):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO train_data (investments, growth_rate, target) VALUES (?, ?, ?)",
        (investments, growth_rate, target),
    )
    conn.commit()
    conn.close()

def insert_prediction(investments, growth_rate, prediction):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO predictions (investments, growth_rate, prediction) VALUES (?, ?, ?)",
        (investments, growth_rate, prediction),
    )
    conn.commit()
    conn.close()

init_db()

# ==========================================
# 2. ИНТЕРФЕЙС
# ==========================================
st.title("🚀 Startup Analyzer")
menu = ["1. Сбор данных", "2. Обучение модели", "3. Прогноз", "4. Аналитика"]
choice = st.sidebar.radio("Навигация:", menu)

# ==========================================
# 3. РАЗДЕЛЫ
# ==========================================

if choice == "1. Сбор данных":
    st.header("Шаг 1: Формирование датасета")
    
    if st.button("📊 Сгенерировать 100 стартапов"):
        for _ in range(100):
            f1_val = round(random.uniform(50, 1000), 1) 
            f2_val = round(random.uniform(0, 100), 1)   
            t_val = "Успешный" if f1_val > 250 and f2_val > 20 else "Неудачный"
            insert_train_data(f1_val, f2_val, t_val)
        st.success("Данные добавлены!")

    with st.form("data_form"):
        # 📝 Вернули обычный ввод числами
        f1 = st.number_input("Объем инвестиций (тыс. $)", value=100.0)
        f2 = st.number_input("Темп роста выручки (%)", value=10.0)
        target = st.selectbox("Итог", ["Успешный", "Неудачный"])
        submit = st.form_submit_button("Сохранить")

    if submit:
        insert_train_data(f1, f2, target)
        st.success("Добавлено!")

    st.dataframe(load_table("train_data"), use_container_width=True)

elif choice == "2. Обучение модели":
    st.header("Шаг 2: Обучение")
    df_train = load_table("train_data")

    if len(df_train) < 5:
        st.warning("Мало данных.")
    else:
        if st.button("Обучить модель", type="primary"):
            X = df_train[["investments", "growth_rate"]]
            y = df_train["target"]
            model = RandomForestClassifier(random_state=42)
            model.fit(X, y)
            st.session_state["trained_model"] = model
            
            y_pred = model.predict(X)
            st.success("Готово!")
            st.metric("Точность", f"{accuracy_score(y, y_pred) * 100:.1f}%")

            # Матрица ошибок
            cm = confusion_matrix(y, y_pred)
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                        xticklabels=model.classes_, yticklabels=model.classes_)
            st.pyplot(fig)

elif choice == "3. Прогноз":
    st.header("Шаг 3: Прогноз")

    if "trained_model" not in st.session_state:
        st.error("Обучите модель сначала.")
    else:
        model = st.session_state["trained_model"]
        with st.form("predict_form"):
            # 📝 Тут тоже вернули обычный ввод
            new_f1 = st.number_input("Инвестиции ($k)", value=300.0)
            new_f2 = st.number_input("Рост (%)", value=25.0)
            predict_submit = st.form_submit_button("Анализ")

        if predict_submit:
            new_data = pd.DataFrame({"investments": [new_f1], "growth_rate": [new_f2]})
            prediction = model.predict(new_data)[0]
            st.success(f"Прогноз: {prediction}")
            insert_prediction(new_f1, new_f2, prediction)

elif choice == "4. Аналитика":
    st.header("Шаг 4: Аналитика")
    df_train = load_table("train_data")
    df_preds = load_table("predictions")

    if not df_train.empty:
        # 1. Точечный график (оставляем, он база)
        st.subheader("1. Карта распределения стартапов")
        st.scatter_chart(df_train, x="investments", y="growth_rate", color="target")

        # 2. НОВЫЙ ГРАФИК: Сравнение средних инвестиций
        st.subheader("2. Средний объем инвестиций по группам")
        # Группируем данные и считаем среднее
        avg_invest = df_train.groupby('target')['investments'].mean().reset_index()
        
        fig_bar, ax_bar = plt.subplots(figsize=(7, 4))
        sns.barplot(data=avg_invest, x='target', y='investments', palette='coolwarm', ax=ax_bar)
        plt.ylabel("Средние инвестиции ($k)")
        plt.xlabel("Статус стартапа")
        # Добавляем подписи цифр над столбиками
        for i in ax_bar.containers:
            ax_bar.bar_label(i, fmt='%.1f')
        st.pyplot(fig_bar)
    
    st.divider() # Визуальная черта

    if not df_preds.empty:
        st.subheader("3. История и динамика прогнозов")
        st.dataframe(df_preds, use_container_width=True)
        
        # 3. НОВЫЙ ГРАФИК ДЛЯ ПРОГНОЗОВ: Линейный график сумм
        # Показывает, как менялись вводимые тобой суммы инвестиций от прогноза к прогнозу
        st.write("Динамика запрашиваемых инвестиций в прогнозах:")
        st.line_chart(df_preds["investments"])
    else:
        st.info("История прогнозов пока пуста.")

# cd C:\kstu\sem4\FFSS2\Labs\m2\task6
# py -3.14 -m streamlit run app.py
