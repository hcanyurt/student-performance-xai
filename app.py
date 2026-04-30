import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from PIL import Image

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #0056b3;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- HELPER FUNCTIONS ---
@st.cache_resource
def load_assets(course_type):
    if course_type == "Matematik":
        model = joblib.load("model.pkl")
        columns = joblib.load("columns.pkl")
    else:
        model = joblib.load("model_por.pkl")
        columns = joblib.load("columns_por.pkl")
    return model, columns

def get_input_form(key_prefix, columns):
    """
    Creates a form for student inputs based on common features.
    Matches the input to the trained columns (One-Hot Encoding handling).
    """
    st.subheader(f"📝 Öğrenci Bilgileri ({key_prefix})")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        school = st.selectbox("Okul", ["GP (Gabriel Pereira)", "MS (Mousinho da Silveira)"], key=f"{key_prefix}_school")
        sex = st.selectbox("Cinsiyet", ["F (Kadın)", "M (Erkek)"], key=f"{key_prefix}_sex")
        age = st.slider("Yaş", 15, 22, 18, key=f"{key_prefix}_age")
        address = st.selectbox("Adres Tipi", ["U (Kentsel)", "R (Kırsal)"], key=f"{key_prefix}_address")
        famsize = st.selectbox("Aile Boyutu", ["LE3 (<=3)", "GT3 (>3)"], key=f"{key_prefix}_famsize")
        Pstatus = st.selectbox("Anne-Baba Birliktelik", ["T (Birlikte)", "A (Ayrı)"], key=f"{key_prefix}_Pstatus")

    with col2:
        Medu = st.slider("Anne Eğitim (0-4)", 0, 4, 2, key=f"{key_prefix}_Medu")
        Fedu = st.slider("Baba Eğitim (0-4)", 0, 4, 2, key=f"{key_prefix}_Fedu")
        Mjob = st.selectbox("Anne Mesleği", ["teacher", "health", "services", "at_home", "other"], key=f"{key_prefix}_Mjob")
        Fjob = st.selectbox("Baba Mesleği", ["teacher", "health", "services", "at_home", "other"], key=f"{key_prefix}_Fjob")
        reason = st.selectbox("Okul Seçme Nedeni", ["home", "reputation", "course", "other"], key=f"{key_prefix}_reason")
        guardian = st.selectbox("Veli", ["mother", "father", "other"], key=f"{key_prefix}_guardian")

    with col3:
        traveltime = st.slider("Seyahat Süresi (1-4)", 1, 4, 1, key=f"{key_prefix}_traveltime")
        studytime = st.slider("Çalışma Süresi (1-4)", 1, 4, 2, key=f"{key_prefix}_studytime")
        failures = st.slider("Başarısızlık Sayısı (0-3)", 0, 3, 0, key=f"{key_prefix}_failures")
        absences = st.number_input("Devamsızlık", 0, 100, 0, key=f"{key_prefix}_absences")
        G1 = st.slider("1. Dönem Notu (0-20)", 0, 20, 10, key=f"{key_prefix}_G1")
        G2 = st.slider("2. Dönem Notu (0-20)", 0, 20, 10, key=f"{key_prefix}_G2")

    with st.expander("Ekstra Özellikler"):
        ec_col1, ec_col2 = st.columns(2)
        with ec_col1:
            schoolsup = st.selectbox("Okul Desteği", ["yes", "no"], index=1, key=f"{key_prefix}_schoolsup")
            famsup = st.selectbox("Aile Desteği", ["yes", "no"], index=0, key=f"{key_prefix}_famsup")
            paid = st.selectbox("Ekstra Ücretli Ders", ["yes", "no"], index=1, key=f"{key_prefix}_paid")
            activities = st.selectbox("Dışı Aktiviteler", ["yes", "no"], index=0, key=f"{key_prefix}_activities")
            higher = st.selectbox("Yükseköğretim İsteği", ["yes", "no"], index=0, key=f"{key_prefix}_higher")
        with ec_col2:
            internet = st.selectbox("İnternet Erişimi", ["yes", "no"], index=0, key=f"{key_prefix}_internet")
            romantic = st.selectbox("Romantik İlişki", ["yes", "no"], index=1, key=f"{key_prefix}_romantic")
            famrel = st.slider("Aile İlişkileri (1-5)", 1, 5, 4, key=f"{key_prefix}_famrel")
            freetime = st.slider("Boş Zaman (1-5)", 1, 5, 3, key=f"{key_prefix}_freetime")
            goout = st.slider("Dışarı Çıkma (1-5)", 1, 5, 3, key=f"{key_prefix}_goout")
            health = st.slider("Sağlık Durumu (1-5)", 1, 5, 5, key=f"{key_prefix}_health")

    # Construct internal DataFrame with Turkish keys to match columns.pkl
    input_dict = {
        "okul": school.split(" ")[0],
        "cinsiyet": sex.split(" ")[0],
        "yas": age,
        "adres": address.split(" ")[0],
        "aile_boyutu": famsize.split(" ")[0],
        "ebeveyn_durum": Pstatus.split(" ")[0],
        "anne_egitim": Medu,
        "baba_egitim": Fedu,
        "anne_meslek": Mjob,
        "baba_meslek": Fjob,
        "okul_sebep": reason,
        "veli": guardian,
        "ulasim_suresi": traveltime,
        "ders_calisma": studytime,
        "basarisizlik": failures,
        "okul_destek": schoolsup,
        "aile_destek": famsup,
        "ucretli_ders": paid,
        "aktivite": activities,
        "anaokulu": "yes",
        "universite_hedef": higher,
        "internet": internet,
        "iliski": romantic,
        "aile_iliski": famrel,
        "bos_zaman": freetime,
        "disari_cikma": goout,
        "haftaici_alkol": 1, # Varsayılan
        "haftasonu_alkol": 1, # Varsayılan
        "saglik": health,
        "devamsizlik": absences,
        "donem1": G1,
        "donem2": G2
    }
    
    df = pd.DataFrame([input_dict])
    # One-Hot Encoding
    df_encoded = pd.get_dummies(df)
    # Reindex to match training columns
    df_final = df_encoded.reindex(columns=columns, fill_value=0)
    
    return df_final, input_dict

# --- MAIN APP ---
def main():
    st.sidebar.title("🚀 Menü")
    app_mode = st.sidebar.selectbox("Uygulama Seçin", ["Tahmin Sistemi", "Öğrenci Karşılaştırma", "Proje Hakkında"])
    
    course_type = st.sidebar.radio("Ders Seçimi", ["Matematik", "Portekizce"])
    
    # Load Model & Columns
    try:
        model, columns = load_assets(course_type)
    except Exception as e:
        st.error(f"Model yüklenirken hata oluştu: {e}")
        return

    if app_mode == "Tahmin Sistemi":
        st.title("🎓 Student Performance Prediction AI")
        st.info(f"Seçilen Ders: **{course_type}**")
        
        input_df, raw_inputs = get_input_form("single", columns)
        
        if st.button("Tahmin Et"):
            prediction = model.predict(input_df)[0]
            
            st.divider()
            
            # Show Results
            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                st.markdown("### 📊 Tahmin Sonucu")
                st.metric("G3 (Final Notu) Tahmini", f"{prediction:.2f} / 20")
                
                # Simple progress bar for visualization
                st.progress(min(prediction/20.0, 1.0))
                
                if prediction >= 10:
                    st.success("✅ Öğrencinin dersi geçmesi öngörülüyor.")
                else:
                    st.error("❌ Öğrencinin dersi geçememesi öngörülüyor.")

            with res_col2:
                st.markdown("### 🔍 SHAP Açıklaması (Explainable AI)")
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(input_df)
                
                # SHAP base value handle
                base_val = explainer.expected_value
                if isinstance(base_val, (list, np.ndarray)):
                    base_val = base_val[0]

                fig, ax = plt.subplots(figsize=(10, 6))
                shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                                     base_values=float(base_val), 
                                                     data=input_df.iloc[0], 
                                                     feature_names=columns), show=False)
                st.pyplot(fig)
                st.caption("Bu grafik, hangi özelliklerin notu nasıl etkilediğini gösterir. Kırmızı: Artıran, Mavi: Azaltan etkiler.")

    elif app_mode == "Öğrenci Karşılaştırma":
        st.title("⚔️ Öğrenci Karşılaştırma Analizi")
        st.write("İki farklı öğrenci profili girerek başarı tahminlerini karşılaştırın.")
        
        comp_col1, comp_col2 = st.columns(2)
        
        with comp_col1:
            st.markdown("#### 👤 1. Öğrenci")
            input_df1, _ = get_input_form("s1", columns)
            
        with comp_col2:
            st.markdown("#### 👤 2. Öğrenci")
            input_df2, _ = get_input_form("s2", columns)
            
        if st.button("Karşılaştır"):
            p1 = model.predict(input_df1)[0]
            p2 = model.predict(input_df2)[0]
            
            st.divider()
            
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.metric("1. Öğrenci Tahmini", f"{p1:.2f}")
                if p1 > p2: st.success("Daha Yüksek Performans 🏆")
            
            with res_col2:
                st.metric("2. Öğrenci Tahmini", f"{p2:.2f}")
                if p2 > p1: st.success("Daha Yüksek Performans 🏆")
            
            # Difference visualization
            diff = p1 - p2
            if diff > 0:
                st.write(f"1. Öğrenci, 2. öğrenciden **{abs(diff):.2f}** puan daha yüksek not alabilir.")
            elif diff < 0:
                st.write(f"2. Öğrenci, 1. öğrenciden **{abs(diff):.2f}** puan daha yüksek not alabilir.")
            else:
                st.write("Her iki öğrencinin tahmini notu aynı.")

            # Dual SHAP analysis is complex, but we can show two waterfalls
            st.markdown("### 📊 Nedenlerden Dolayı Fark")
            exp_col1, exp_col2 = st.columns(2)
            base_val = explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                base_val = base_val[0]

            with exp_col1:
                sv1 = explainer.shap_values(input_df1)
                fig1, ax1 = plt.subplots()
                shap.waterfall_plot(shap.Explanation(values=sv1[0], base_values=float(base_val), data=input_df1.iloc[0], feature_names=columns), show=False)
                st.pyplot(fig1)
            
            with exp_col2:
                sv2 = explainer.shap_values(input_df2)
                fig2, ax2 = plt.subplots()
                shap.waterfall_plot(shap.Explanation(values=sv2[0], base_values=float(base_val), data=input_df2.iloc[0], feature_names=columns), show=False)
                st.pyplot(fig2)

    elif app_mode == "Proje Hakkında":
        st.title("ℹ️ Proje Hakkında")
        st.markdown("""
        Bu proje, öğrenci verileri üzerinden akademik başarıyı tahmin etmek amacıyla geliştirilmiş bir **Yapay Zeka** uygulamasıdır.
        
        **Kullanılan Teknolojiler:**
        - **Model:** RandomForestRegressor
        - **Açıklanabilirlik:** SHAP (Shapley Additive Explanations)
        - **Arayüz:** Streamlit
        
        **Veri Seti:**
        UCI Machine Learning Repository'den alınan *Student Performance Dataset* kullanılmıştır. 
        Bu veri seti, öğrencilerin sosyal, demografik ve okul-temelli özelliklerini içerir.
        
        ---
        *Hazırlayan: **Hatice CANYURT***
        """)

if __name__ == "__main__":
    main()
