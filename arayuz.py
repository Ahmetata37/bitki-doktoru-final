import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# --- AYARLAR ---
# GitHub'a yüklerken model dosyasını ana dizine veya 'models' klasörüne koyduğundan emin ol.
MODEL_YOLU = "models/en_iyi_model.keras" 
RESIM_BOYUTU = (128, 128)

# --- SINIF LİSTESİ (SABİT) ---
# Dataset klasörü bulutta olmayacağı için listeyi buraya sabitledik.
SINIFLAR = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# --- TÜRKÇE ÇEVİRİ SÖZLÜĞÜ ---
HASTALIK_CEVIRI = {
    "Apple___Apple_scab": "Elma - Leke Hastalığı (Scab)", "Apple___Black_rot": "Elma - Siyah Çürüklük",
    "Apple___Cedar_apple_rust": "Elma - Sedir Pası", "Apple___healthy": "Elma - Sağlıklı",
    "Blueberry___healthy": "Yaban Mersini - Sağlıklı", "Cherry_(including_sour)___Powdery_mildew": "Kiraz - Külleme",
    "Cherry_(including_sour)___healthy": "Kiraz - Sağlıklı",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Mısır - Yaprak Lekesi (Gri Leke)",
    "Corn_(maize)___Common_rust_": "Mısır - Yaygın Pas", "Corn_(maize)___Northern_Leaf_Blight": "Mısır - Kuzey Yaprak Yanıklığı",
    "Corn_(maize)___healthy": "Mısır - Sağlıklı", "Grape___Black_rot": "Üzüm - Siyah Çürüklük",
    "Grape___Esca_(Black_Measles)": "Üzüm - Kav Hastalığı (Esca)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Üzüm - Yaprak Yanıklığı", "Grape___healthy": "Üzüm - Sağlıklı",
    "Orange___Haunglongbing_(Citrus_greening)": "Portakal - Yeşillenme Hastalığı",
    "Peach___Bacterial_spot": "Şeftali - Bakteriyel Leke", "Peach___healthy": "Şeftali - Sağlıklı",
    "Pepper,_bell___Bacterial_spot": "Biber - Bakteriyel Leke", "Pepper,_bell___healthy": "Biber - Sağlıklı",
    "Potato___Early_blight": "Patates - Erken Yanıklık", "Potato___Late_blight": "Patates - Geç Yanıklık (Mildiyö)",
    "Potato___healthy": "Patates - Sağlıklı", "Raspberry___healthy": "Ahududu - Sağlıklı",
    "Soybean___healthy": "Soya Fasulyesi - Sağlıklı", "Squash___Powdery_mildew": "Kabak - Külleme",
    "Strawberry___Leaf_scorch": "Çilek - Yaprak Yanıklığı", "Strawberry___healthy": "Çilek - Sağlıklı",
    "Tomato___Bacterial_spot": "Domates - Bakteriyel Leke", "Tomato___Early_blight": "Domates - Erken Yanıklık",
    "Tomato___Late_blight": "Domates - Geç Yanıklık", "Tomato___Leaf_Mold": "Domates - Yaprak Küfü",
    "Tomato___Septoria_leaf_spot": "Domates - Septoria Lekesi",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Domates - Kırmızı Örümcek",
    "Tomato___Target_Spot": "Domates - Hedef Leke",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Domates - Sarı Yaprak Kıvırcıklığı Virüsü",
    "Tomato___Tomato_mosaic_virus": "Domates - Mozaik Virüsü", "Tomato___healthy": "Domates - Sağlıklı"
}

# --- MODEL YÜKLEME (CACHE İLE HIZLANDIRILMIŞ) ---
@st.cache_resource
def modeli_yukle():
    if os.path.exists(MODEL_YOLU):
        try:
            return load_model(MODEL_YOLU)
        except Exception as e:
            st.error(f"Model yüklenirken hata oluştu: {e}")
            return None
    else:
        st.error(f"Model dosyası bulunamadı: {MODEL_YOLU}")
        return None

# --- ARAYÜZ ---
st.set_page_config(page_title="Bitki Doktoru AI", page_icon="🌿", layout="centered")

st.title("🌿 Bitki Hastalık Tespiti Asistanı")
st.markdown("Bitki yaprağının fotoğrafını yükleyin, yapay zeka saniyeler içinde teşhis etsin.")
st.info("ℹ️ Desteklenen bitkiler: Domates, Biber, Patates, Üzüm, Elma, Mısır vb.")

# Dosya Yükleyici
yuklenen_dosya = st.file_uploader("Bir yaprak fotoğrafı yükleyin...", type=["jpg", "jpeg", "png"])

if yuklenen_dosya is not None:
    # Resmi Göster
    col1, col2 = st.columns([1, 2])
    
    with col1:
        try:
            image_pil = Image.open(yuklenen_dosya)
            st.image(image_pil, caption='Yüklenen Fotoğraf', use_container_width=True)
        except:
            st.error("Resim dosyası okunamadı.")

    with col2:
        st.write("🔍 **Analiz ediliyor...**")
        
        model = modeli_yukle()
        
        if model:
            # Resmi Modele Hazırla
            img = image_pil.resize(RESIM_BOYUTU)
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0  # Normalize et

            # Tahmin Yap
            predictions = model.predict(img_array)
            en_yuksek_index = np.argmax(predictions)
            guven_orani = predictions[0][en_yuksek_index] * 100
            
            # Sınıf ismini al
            try:
                ingilizce_sonuc = SINIFLAR[en_yuksek_index]
            except IndexError:
                ingilizce_sonuc = "Bilinmiyor"

            # --- SONUÇ VE FİLTRELEME ---
            if guven_orani < 60:
                st.warning("⚠️ Model bu fotoğraftan tam emin olamadı.")
                st.info("Lütfen daha net, düz arka planlı bir yaprak fotoğrafı deneyin.")
            else:
                # Türkçeye Çevir
                turkce_sonuc = HASTALIK_CEVIRI.get(ingilizce_sonuc, ingilizce_sonuc)

                st.success("✅ **Analiz Tamamlandı!**")
                st.subheader(f"🦠 Teşhis: {turkce_sonuc}")
                st.progress(int(guven_orani))
                st.write(f"Doğruluk Payı: **%{guven_orani:.2f}**")
                
                if "Sağlıklı" in turkce_sonuc:
                    st.balloons()
                    st.success("Bitkiniz gayet sağlıklı görünüyor! 🌱")
                else:
                    st.error("Hastalık tespit edildi.")
                    # Tarım Bakanlığı Linki
                    google_link = f"https://www.google.com/search?q={turkce_sonuc}+mücadelesi+tarım+bakanlığı"
                    st.markdown(f"👉 **[Tedavi Yöntemleri için Tıklayınız (Google & Tarım Bakanlığı)]({google_link})**")