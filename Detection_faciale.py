import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os

# Charger le modèle Haar Cascade (Viola-Jones)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ---------------------------
# Interface utilisateur
# ---------------------------

st.title("Détection de visages avec Viola-Jones")

# Instructions
st.markdown("""
### 📌 Instructions :
1. Téléchargez une image contenant un ou plusieurs visages.
2. Ajustez les paramètres si nécessaire :
   - **minNeighbors** : contrôle la précision de détection.
   - **scaleFactor** : contrôle le niveau de zoom de détection.
3. Choisissez la couleur des rectangles.
4. Cliquez sur **Détecter les visages**.
5. Téléchargez l'image avec les visages détectés.
""")

# Upload image
uploaded_file = st.file_uploader("📤 Télécharger une image", type=["jpg", "png", "jpeg"])

# Paramètres utilisateur
min_neighbors = st.slider("minNeighbors", 1, 10, 5)
scale_factor = st.slider("scaleFactor", 1.1, 2.0, 1.3)

# Choix couleur
color = st.color_picker("Choisir la couleur des rectangles", "#00FF00")

# Convertir couleur hex -> BGR
color_rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

# ---------------------------
# Traitement image
# ---------------------------

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_np = np.array(image)

    st.image(image, caption="Image originale", use_column_width=True)

    if st.button("🔍 Détecter les visages"):

        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors
        )

        # Dessiner les rectangles
        for (x, y, w, h) in faces:
            cv2.rectangle(image_np, (x, y), (x+w, y+h), color_bgr, 2)

        st.success(f"{len(faces)} visage(s) détecté(s)")

        st.image(image_np, caption="Résultat", use_column_width=True)

        # ---------------------------
        # Sauvegarde image
        # ---------------------------
        save_path = "resultat.jpg"
        cv2.imwrite(save_path, image_np)

        with open(save_path, "rb") as file:
            st.download_button(
                label="💾 Télécharger l'image",
                data=file,
                file_name="visages_detectes.jpg",
                mime="image/jpeg"
            )