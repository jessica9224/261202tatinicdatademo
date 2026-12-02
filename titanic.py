"""Titanic 生存預測 Streamlit 應用程式。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = Path(__file__).with_name("titanic_clean.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


@st.cache_data
def load_data():
    """讀取第一階段產生的清理資料。"""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model():
    """使用 CSV 的已知生存結果訓練隨機森林分類器。"""
    data = load_data()
    model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    model.fit(data[FEATURES], data["survived"])
    return model


def main():
    st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
    st.title("🚢 鐵達尼號生存預測")
    st.write("輸入乘客資訊，使用隨機森林模型預測生存機率。這是教學示範，並非實際風險評估。")

    if not DATA_PATH.exists():
        st.error("找不到 titanic_clean.csv。請先執行 `python preprocess_titanic.py` 產生資料檔。")
        st.stop()

    model = train_model()
    with st.form("passenger_form"):
        col1, col2 = st.columns(2)
        with col1:
            pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda x: f"{x} 等艙")
            sex_text = st.selectbox("性別", ["女性", "男性"])
            age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
            fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        with col2:
            sibsp = st.number_input("同行手足／配偶人數", min_value=0, max_value=10, value=0, step=1)
            parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
            port_text = st.selectbox("登船港口", ["南安普敦 (S)", "瑟堡 (C)", "皇后鎮 (Q)"])
        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        # 將介面上的中文選項轉成訓練資料使用的數值編碼。
        sex = 0 if sex_text == "女性" else 1
        embarked = {"瑟堡 (C)": 0, "皇后鎮 (Q)": 1, "南安普敦 (S)": 2}[port_text]
        passenger = pd.DataFrame([{
            "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
            "parch": parch, "fare": fare, "embarked": embarked,
        }], columns=FEATURES)
        prediction = int(model.predict(passenger)[0])
        probability = float(model.predict_proba(passenger)[0][1])
        if prediction == 1:
            st.success(f"模型預測：較可能生還（生還機率 {probability:.1%}）")
        else:
            st.warning(f"模型預測：較可能未生還（生還機率 {probability:.1%}）")


if __name__ == "__main__":
    main()
