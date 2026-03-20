import streamlit as st
from dotenv import load_dotenv
import os
from agent_logic import run_agent

# Carica variabili d'ambiente
load_dotenv()

st.set_page_config(page_title="JETOP Autonomous Agent", page_icon="🤖", layout="wide")

st.title("🤖 Unchained Agent Interface")
st.markdown("### L'AI che agisce, non che chiacchiera.")

# Sidebar per configurazione rapida
with st.sidebar:
    st.header("⚙️ Configurazione")
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Manca la GOOGLE_API_KEY nel file .env!")
    
    st.info("Status: Ready to deployments")

    # Uploader per file di input (Excel, PDF, CSV)
    uploaded_files = st.file_uploader("Carica i file della traccia", accept_multiple_files=True)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            # Salva il file nella cartella corrente così l'agente può leggerlo
            with open(uploaded_file.name, "wb") as f:
                f.write(uploaded_file.getbuffer())
        st.success(f"File caricati e pronti per l'analisi!")

# Area principale
user_input = st.chat_input("Descrivi l'obiettivo all'agente...")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Visualizza chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input:
    # 1. Visualizza input utente
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Esegui l'agente (Logica)
    with st.chat_message("assistant"):
        with st.spinner("L'agente sta pianificando ed eseguendo azioni..."):
            try:
                # Qui chiamiamo la logica vera che costruiremo sabato
                response = run_agent(user_input)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"Errore nell'esecuzione dell'agente: {e}")
