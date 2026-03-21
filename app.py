import streamlit as st
import os
import json
import time
from dotenv import load_dotenv
from innovation_board import build_innovation_graph, InnovationState

# --- CONFIGURAZIONE PAGINA ---
st.set_page_config(
    page_title="Innovation Board 2026",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Carica variabili d'ambiente
load_dotenv()

# --- STILI CSS CUSTOM PER LA DASHBOARD ---
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    .agent-card {
        background-color: #1e1e1e;
        border-radius: 10px;
        padding: 20px;
        border: 1px solid #333;
        margin-bottom: 20px;
    }
    .agent-title {
        font-size: 1.2em;
        font-weight: bold;
        margin-bottom: 10px;
    display: flex;
        align-items: center;
    }
    .metric-value {
        font-size: 1.5em;
        color: #00ff00;
    }
    .critique-text {
        color: #ff4b4b;
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=80)
    st.title("Board Control")
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        api_key = st.text_input("Inserisci GOOGLE_API_KEY", type="password")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
    
    st.markdown("---")
    st.markdown("### 👥 I Tuoi Agenti")
    st.markdown("- **Trend Seeker**: Analisi Mercato")
    st.markdown("- **CFO AI**: Analisi Finanziaria")
    st.markdown("- **Devil's Advocate**: Critico")
    st.markdown("- **Prototyper**: Design Finale")

# --- MAIN INTERFACE ---

st.title("🚀 Innovation Board: AI Co-Creation")
st.markdown("### Dal concetto al prototipo validato in secondi.")

# Stato Sessione
if "graph" not in st.session_state:
    st.session_state.graph = build_innovation_graph()
if "results" not in st.session_state:
    st.session_state.results = {}

# Input Utente (Il "Creative Director")
product_idea = st.text_area("La tua idea brillante:", 
    placeholder="Es. Uno zaino con pannelli solari flessibili per nomadi digitali...",
    height=100)

col1, col2 = st.columns([1, 5])
with col1:
    launch_btn = st.button("🚀 LANCIA IL BOARD", type="primary", use_container_width=True)

if launch_btn:
    if not product_idea:
        st.warning("Inserisci prima un'idea!")
    elif not os.getenv("GOOGLE_API_KEY"):
        st.error("Per favore inserisci la Google API Key nella sidebar!")
    else:
        # Reset results
        st.session_state.results = {}
        
        # Placeholder Container
        status_container = st.empty()
        
        # ESECUZIONE DEL GRAFO
        with st.status("I Dirigenti AI sono in riunione...", expanded=True) as status:
            
            inputs = {"product_idea": product_idea}
            
            # Eseguiamo il grafo invocando invoke (per semplicità demo)
            st.write("🔍 Trend Seeker sta analizzando il mercato...")
            try:
                result = st.session_state.graph.invoke(inputs)
                st.session_state.results = result
                st.write("✅ Analisi completata!")
                status.update(label="Board Meeting Concluso!", state="complete", expanded=False)
            except Exception as e:
                st.error(f"Errore durante l'esecuzione: {e}")
                status.update(label="Errore nel Board Meeting", state="error", expanded=False)

# --- VISUALIZZAZIONE RISULTATI (DASHBOARD) ---

if st.session_state.results:
    res = st.session_state.results
    
    try:    
        st.markdown("---")
        st.subheader("📊 Output del Board")
        
        # Colonne per i 3 Agenti Analitici
        col_trend, col_cfo, col_critic = st.columns(3)
        
        with col_trend:
            st.markdown('<div class="agent-card">', unsafe_allow_html=True)
            st.markdown('<div class="agent-title">📈 Trend Seeker</div>', unsafe_allow_html=True)
            with st.expander("Vedi Report", expanded=True):
                st.markdown(res.get("trend_report", "N/A"))
            st.markdown('</div>', unsafe_allow_html=True)

        with col_cfo:
            st.markdown('<div class="agent-card">', unsafe_allow_html=True)
            st.markdown('<div class="agent-title">💰 CFO Estimate</div>', unsafe_allow_html=True)
            
            cfo_data = res.get("cost_analysis", {})
            if isinstance(cfo_data, dict):
                st.metric("Costo Produzione", f"€ {cfo_data.get('costo_produzione', 0)}")
                st.metric("Prezzo Suggerito", f"€ {cfo_data.get('prezzo_vendita', 0)}")
                st.metric("Margine", cfo_data.get('margine_percentuale', "0%"))
                st.caption(f"Break-even: {cfo_data.get('break_even_point', 'N/A')}")
            else:
                st.write(cfo_data)
                
            st.markdown('</div>', unsafe_allow_html=True)

        with col_critic:
            st.markdown('<div class="agent-card">', unsafe_allow_html=True)
            st.markdown('<div class="agent-title">😡 Devil\'s Advocate</div>', unsafe_allow_html=True)
            with st.expander("Leggi Critiche", expanded=True):
                st.error(res.get("customer_critique", "Nessuna critica (impossibile!)"))
            st.markdown('</div>', unsafe_allow_html=True)

        # Area Prototipo Finale (Full Width)
        st.markdown("---")
        st.markdown('<div class="agent-card" style="background-color: #2b3e50;">', unsafe_allow_html=True)
        st.markdown('<div class="agent-title">✨ PROTOTYPER AI: CONCETTO FINALE</div>', unsafe_allow_html=True)
        
        col_proto_text, col_proto_img = st.columns([2, 1])
        
        with col_proto_text:
            st.markdown(res.get("prototype_description", "In attesa di dati..."))
            
        with col_proto_img:
            st.info("💡 Prompt per Generazione Immagine (Copia per Midjourney/DALL-E)")
            # Estraiamo una parte del testo come "prompt" simulato
            desc = res.get("prototype_description", "")
            # Semplice logica per estrarre la descrizione visiva se presente, o tutto il testo
            st.code(desc[:500] + "...", language="text")
            st.button("🎨 Genera Immagine (Simulazione)", disabled=True)
            
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Sezione "Human in the Loop"
        st.markdown("### 🧠 Tuo Feedback (Direttore Creativo)")
        feedback = st.text_input("Dai una direttiva al team per la V2 (es. 'Il prezzo è troppo alto, riduci materiali')", key="feedback_input")
        if st.button("🔄 Riavvia Board con Feedback"):
            if feedback:
                # Recupera la storia precedente se esiste
                history = res.get("feedback_history", [])
                if not isinstance(history, list): history = []
                history.append(feedback)
                
                inputs = {
                    "product_idea": product_idea,
                    "feedback_history": history
                }
                
                status_container = st.empty()
                with status_container.status("Il Board sta rielaborando con i tuoi feedback...", expanded=True):
                     try:
                        new_res = st.session_state.graph.invoke(inputs)
                        st.session_state.results = new_res
                        st.rerun()
                     except Exception as e:
                        st.error(f"Errore: {e}")
            else:
                st.warning("Scrivi un feedback prima di riavviare!")
            
    except Exception as e:
        st.error(f"Errore visualizzazione dashboard: {e}")
