import streamlit as st
import os
import time
from typing import TypedDict, List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import pandas as pd
import plotly.express as px
import requests
import base64
import urllib.parse
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# --- LANGCHAIN & LANGGRAPH IMPORTS ---
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

# Carica le variabili d'ambiente (es. GOOGLE_API_KEY)
load_dotenv()

# ==========================================
# 1. PYDANTIC SCHEMAS (IL CONTRATTO BLINDATO)
# ==========================================
# Queste classi costringono Gemini a restituire ESATTAMENTE questi campi. 
# Zero testo libero, zero errori di parsing JSON.

# -- CFO --
class VerdettoCFO(BaseModel):
    stato: str = Field(description="Es: APPROVATO, REVISIONE NECESSARIA, BOCCIATO")
    punteggio_fattibilita_finanziaria: float
    motivazione_principale: str

class EconomiaUnitaria(BaseModel):
    costo_materiali_eur: float
    costo_manodopera_eur: float
    costo_packaging_eur: float
    costo_logistica_e_dazi_eur: float
    cogs_totale_eur: float

class CFOAnalysis(BaseModel):
    verdetto_cfo: VerdettoCFO
    economia_unitaria_cogs: EconomiaUnitaria
    prezzo_vendita_consigliato_eur: float
    margine_lordo_percentuale: float
    unita_per_break_even: int
    leve_negoziali: List[str] = Field(description="Suggerimenti pratici per alzare i margini")

# -- CTO (Ingegnere Capo) --
class ValutazioneCTO(BaseModel):
    livello_fattibilita_1_10: float
    stato_tecnologia: str
    verdetto_tecnico: str

class ComponenteBOM(BaseModel):
    componente: str
    criticita_integrazione: str

class CTOAnalysis(BaseModel):
    valutazione_ingegneristica: ValutazioneCTO
    distinta_base_core_bom: List[ComponenteBOM]
    settimane_sviluppo_stimate: int
    colli_di_bottiglia_tecnici: List[str]
    trade_off_richiesto_all_umano: str = Field(description="Es: Per pesare meno, dobbiamo ridurre la batteria")

# -- TREND SEEKER --
class Competitor(BaseModel):
    nome_brand: str
    prezzo_medio_eur: float
    punto_debole_recensioni: str

class TrendAnalysis(BaseModel):
    livello_hype_globale_1_10: float
    target_primario: str
    competitor_principali: List[Competitor]
    spazio_vuoto_sul_mercato: str = Field(description="La strategia Oceano Blu")

# -- CUSTOMER (Frustrato) --
class AttritoUX(BaseModel):
    fase: str
    problema: str
    gravita: str = Field(description="ALTA, MEDIA, BASSA")

class CustomerAnalysis(BaseModel):
    punteggio_ux_1_10: float
    recensione_simulata_1_stella: str = Field(description="Una finta recensione brutale scritta in linguaggio informale")
    punti_di_attrito_ux: List[AttritoUX]
    richiesta_brutale_al_team: str

# -- PROTOTYPER --
class PrototyperAnalysis(BaseModel):
    nome_prodotto_catchy: str
    slogan: str
    prompt_per_generatore_immagini: str = Field(description="Prompt visivo iper-dettagliato IN INGLESE")
    materiali_chiave: List[str]
    colori_hex: List[str]


# ==========================================
# 2. LANGGRAPH STATE & LLM SETUP
# ==========================================

class InnovationState(TypedDict):
    product_idea: str
    feedback_history: List[str]
    # Dati strutturati dagli agenti
    cfo_data: dict
    cto_data: dict
    trend_data: dict
    customer_data: dict
    prototyper_data: dict
    prototype_image_b64: str # Immagine in Base64
    prototype_image_error: str # Per salvare l'errore

def get_llm():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY mancante!")
    # Utilizziamo gemini-1.5-flash che ha limiti Free Tier molto più alti (1500 RPD) rispetto al 2.5
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)


# ==========================================
# FUNZIONE HELPER GENERAZIONE IMMAGINI
# ==========================================

def generate_prototype_image(prompt: str, api_key: str) -> dict:
    """
    Usa il modello Gemini abilitato alla generazione di immagini.
    Restituisce un'immagine in formato Base64.
    """
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image-preview:generateContent?key={api_key}"
        
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"]}
        }
        
        response = requests.post(url, json=payload, timeout=30)
        
        if not response.ok:
            return {"error": f"HTTP {response.status_code}: {response.text}"}
            
        data = response.json()
        
        # Estrazione dell'immagine base64 dalla risposta
        parts = data.get('candidates', [{}])[0].get('content', {}).get('parts', [])
        for part in parts:
            if 'inlineData' in part:
                return {"image": part['inlineData']['data']}
                
        return {"error": "Nessuna immagine trovata nella risposta."}
    except Exception as e:
        return {"error": str(e)}

# ==========================================
# 3. NODI DEGLI AGENTI (CON STRUCTURED OUTPUT E RETRY)
# ==========================================

# Aggiungiamo il decoratore retry incrementato per tollerare lunghe code API
@retry(wait=wait_exponential(multiplier=2, min=5, max=60), stop=stop_after_attempt(4))
def call_agent(prompt: str, idea: str, feedback: str, schema: type[BaseModel]):
    """Funzione helper per chiamare Gemini forzando lo schema Pydantic"""
    llm = get_llm()
    structured_llm = llm.with_structured_output(schema)
    
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=f"Idea Originale: {idea}\n\nFeedback del Direttore: {feedback}")
    ]
    return structured_llm.invoke(messages)

# --- NODO 1: ESECUZIONE PARALLELA ---
def parallel_analysis_node(state: InnovationState):
    """Lancia gli agenti analitici in parallelo per la massima velocità"""
    idea = state['product_idea']
    feedback = "\n".join(state.get('feedback_history', []))
    
    prompts = {
        "cfo": "Sei il CFO. Calcola l'economia unitaria, i margini e i rischi finanziari.",
        "cto": "Sei il CTO (Ingegnere Capo). Valuta la fisica, i materiali e la fattibilità ingegneristica.",
        "trend": "Sei il Trend-Seeker. Analizza i competitor e trova un oceano blu sul mercato.",
        "customer": "Sei il Cliente Frustrato. Distruggi l'idea trovando difetti e punti di attrito UX."
    }
    
    # Funzione sicura che non crasha mai se l'API si rifiuta di rispondere
    def safe_invoke(prompt_text, schema_type, agent_name):
        try:
            print(f"Avvio {agent_name}...")
            return call_agent(prompt_text, idea, feedback, schema_type).model_dump()
        except Exception as e:
            print(f"Errore Agente {agent_name}: {e}")
            return {} # Fallback vuoto in caso di fallimento totale
            
    # Esecuzione PARALLELA reale con ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as executor:
        f_cfo = executor.submit(safe_invoke, prompts["cfo"], CFOAnalysis, "CFO")
        f_cto = executor.submit(safe_invoke, prompts["cto"], CTOAnalysis, "CTO")
        f_trend = executor.submit(safe_invoke, prompts["trend"], TrendAnalysis, "Trend Seeker")
        f_cust = executor.submit(safe_invoke, prompts["customer"], CustomerAnalysis, "Customer")
        
        cfo_res = f_cfo.result()
        cto_res = f_cto.result()
        trend_res = f_trend.result()
        cust_res = f_cust.result()
        
    return {
        "cfo_data": cfo_res,
        "cto_data": cto_res,
        "trend_data": trend_res,
        "customer_data": cust_res
    }

# --- NODO 2: PROTOTYPER (SINTESI & IMMAGINE) ---
def prototyper_node(state: InnovationState):
    """Il Prototipatore legge i dati dei 4 agenti, crea il design finale e genera l'immagine"""
    llm = get_llm()
    structured_llm = llm.with_structured_output(PrototyperAnalysis)
    
    prompt = "Sei il Lead Product Designer. Usa le analisi degli altri dipartimenti per definire un prodotto coerente, innovativo e risolvere i problemi sollevati dal cliente e dal CTO. Il 'prompt_per_generatore_immagini' DEVE essere in inglese descrittivo."
    
    context = f"""
    Idea Base: {state['product_idea']}
    Feedback Direttore: {state.get('feedback_history', [])}
    Dati CFO: {state.get('cfo_data', {})}
    Dati CTO: {state.get('cto_data', {})}
    Dati Trend: {state.get('trend_data', {})}
    Critiche UX: {state.get('customer_data', {})}
    """
    
    # 1. Genera specifiche strutturate in modo sicuro
    try:
        res = structured_llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=context)
        ])
        res_dict = res.model_dump()
    except Exception as e:
        res_dict = {
            "nome_prodotto_catchy": "Errore Generazione Prototipo",
            "slogan": "Sovraccarico API. Riprovare.",
            "prompt_per_generatore_immagini": "",
            "materiali_chiave": [],
            "colori_hex": []
        }
    
    # 2. Chiama l'API per ottenere l'immagine vera
    api_key = os.getenv("GOOGLE_API_KEY")
    image_b64 = None
    image_error = None
    
    if api_key and res_dict.get('prompt_per_generatore_immagini'):
        image_prompt = res_dict.get('prompt_per_generatore_immagini', '')
        img_result = generate_prototype_image(image_prompt, api_key)
        
        if "image" in img_result:
            image_b64 = img_result["image"]
        else:
            image_error = img_result.get("error", "Errore Sconosciuto API Immagine")
    else:
        image_error = "API Key o Prompt mancante."
    
    return {
        "prototyper_data": res_dict,
        "prototype_image_b64": image_b64,
        "prototype_image_error": image_error
    }


# ==========================================
# 4. COSTRUZIONE DEL GRAFO LANGGRAPH
# ==========================================

def build_innovation_graph():
    workflow = StateGraph(InnovationState)
    
    workflow.add_node("parallel_analysis", parallel_analysis_node)
    workflow.add_node("prototyper", prototyper_node)
    
    workflow.add_edge(START, "parallel_analysis")
    workflow.add_edge("parallel_analysis", "prototyper")
    workflow.add_edge("prototyper", END)
    
    return workflow.compile()


# ==========================================
# 5. STREAMLIT FRONTEND (LA WAR ROOM)
# ==========================================

st.set_page_config(page_title="Innovation Board 2026", layout="wide", page_icon="🚀")

# CSS per le Card
st.markdown("""
<style>
    .metric-box { background-color: #1e1e1e; padding: 15px; border-radius: 8px; border: 1px solid #333; height: 100%;}
    .red-text { color: #ff4b4b; }
    .green-text { color: #00ff00; }
    .title-agent { font-size: 1.1rem; font-weight: bold; margin-bottom: 10px; border-bottom: 1px solid #444; padding-bottom: 5px;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("⚙️ Control Room")
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        api_key = st.text_input("Inserisci GOOGLE_API_KEY", type="password")
        if api_key: os.environ["GOOGLE_API_KEY"] = api_key
    st.caption("Architettura: LangGraph + Pydantic + Gemini 1.5 Flash (Esecuzione Parallela)")

st.title("🚀 Omni-Agent Innovation Board")

if "graph" not in st.session_state:
    st.session_state.graph = build_innovation_graph()
if "results" not in st.session_state:
    st.session_state.results = None

# Input del CEO
product_idea = st.text_area("La tua idea:", placeholder="Es. Uno zaino con pannelli solari per nomadi digitali...")

if st.button("LANCIA WAR ROOM", type="primary"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Inserisci la API Key prima!")
    else:
        # Messaggio aggiornato per riflettere la natura parallela
        with st.spinner("🚀 Esecuzione Parallela & Creazione Immagine (La rete neurale sta lavorando)..."):
            inputs = {"product_idea": product_idea, "feedback_history": []}
            try:
                st.session_state.results = st.session_state.graph.invoke(inputs)
            except Exception as e:
                st.error(f"Errore irreversibile durante l'esecuzione: {e}")

# Mostra i Risultati
if st.session_state.results:
    res = st.session_state.results
    
    # GRIGLIA 2x2 PER GLI AGENTI ANALITICI
    st.markdown("### 📊 Analisi Dipartimentale")
    col1, col2 = st.columns(2)
    
    # --- TREND SEEKER ---
    with col1:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown('<div class="title-agent">🌐 Trend Seeker (Mercato)</div>', unsafe_allow_html=True)
        t_data = res.get('trend_data', {})
        if t_data:
            st.progress(t_data['livello_hype_globale_1_10'] / 10, text=f"Hype: {t_data['livello_hype_globale_1_10']}/10")
            st.markdown(f"**Target:** {t_data['target_primario']}")
            st.markdown(f"**Oceano Blu:** *{t_data['spazio_vuoto_sul_mercato']}*")
            with st.expander("Vedi Competitor"):
                for c in t_data['competitor_principali']:
                    st.write(f"- **{c['nome_brand']}** (€{c['prezzo_medio_eur']}): {c['punto_debole_recensioni']}")
        else:
            st.warning("⚠️ Agente offline (Rate Limit API di Google). L'agente non ha potuto completare l'analisi in tempo.")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- CFO ---
    with col2:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown('<div class="title-agent">💰 CFO (Finanza)</div>', unsafe_allow_html=True)
        c_data = res.get('cfo_data', {})
        if c_data:
            m1, m2, m3 = st.columns(3)
            m1.metric("COGS", f"€ {c_data['economia_unitaria_cogs']['cogs_totale_eur']}")
            m2.metric("Prezzo B2C", f"€ {c_data['prezzo_vendita_consigliato_eur']}")
            m3.metric("Margine", f"{c_data['margine_lordo_percentuale']}%")
            
            st.caption(f"🎯 **Obiettivo Break-Even:** {c_data['unita_per_break_even']} unità vendute")
            
            # Formattazione condizionale dello Status (Semaforo)
            stato = c_data['verdetto_cfo']['stato'].upper()
            motivazione = c_data['verdetto_cfo']['motivazione_principale']
            
            if "APPROVATO" in stato:
                st.success(f"**{stato}**: {motivazione}")
            elif "BOCCIATO" in stato:
                st.error(f"**{stato}**: {motivazione}")
            else:
                st.warning(f"**{stato}**: {motivazione}")
                
            # Grafico a ciambella (Donut Chart) per la scomposizione dei costi
            cogs_breakdown = {
                "Voce di Costo": ["Materiali", "Manodopera", "Packaging", "Logistica & Dazi"],
                "Valore (€)": [
                    c_data['economia_unitaria_cogs']['costo_materiali_eur'],
                    c_data['economia_unitaria_cogs']['costo_manodopera_eur'],
                    c_data['economia_unitaria_cogs']['costo_packaging_eur'],
                    c_data['economia_unitaria_cogs']['costo_logistica_e_dazi_eur']
                ]
            }
            df_cogs = pd.DataFrame(cogs_breakdown)
            
            fig = px.pie(
                df_cogs, 
                values='Valore (€)', 
                names='Voce di Costo', 
                hole=0.55,
                color_discrete_sequence=px.colors.sequential.Teal
            )
            fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=240, showlegend=True, legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.0))
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("Leve Negoziali (Come migliorare i margini)"):
                for l in c_data['leve_negoziali']: st.write(f"💡 {l}")
        else:
            st.warning("⚠️ Agente offline (Rate Limit API di Google). L'agente non ha potuto completare l'analisi in tempo.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("") # Spazio

    col3, col4 = st.columns(2)
    
    # --- CTO ---
    with col3:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown('<div class="title-agent">⚙️ CTO (Ingegneria)</div>', unsafe_allow_html=True)
        cto_data = res.get('cto_data', {})
        if cto_data:
            st.markdown(f"**Fattibilità:** {cto_data['valutazione_ingegneristica']['livello_fattibilita_1_10']}/10")
            st.markdown(f"**Tempo stimato:** {cto_data['settimane_sviluppo_stimate']} settimane")
            st.markdown(f"<span class='red-text'>**Trade-Off Richiesto:** {cto_data['trade_off_richiesto_all_umano']}</span>", unsafe_allow_html=True)
            with st.expander("Colli di bottiglia"):
                for b in cto_data['colli_di_bottiglia_tecnici']: st.write(f"⚠️ {b}")
        else:
            st.warning("⚠️ Agente offline (Rate Limit API di Google). L'agente non ha potuto completare l'analisi in tempo.")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- CUSTOMER ---
    with col4:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.markdown('<div class="title-agent">🤬 Cliente Frustrato (UX)</div>', unsafe_allow_html=True)
        cust_data = res.get('customer_data', {})
        if cust_data:
            st.markdown(f"**Voto UX:** {cust_data['punteggio_ux_1_10']}/10")
            st.error(f"⭐☆☆☆☆ \"{cust_data['recensione_simulata_1_stella']}\"")
            st.markdown(f"**Richiesta Brutale:** *{cust_data['richiesta_brutale_al_team']}*")
        else:
            st.warning("⚠️ Agente offline (Rate Limit API di Google). L'agente non ha potuto completare l'analisi in tempo.")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- PROTOTYPER ---
    st.markdown("---")
    st.markdown("### ✨ Output Prototipatore (Design Finale)")
    p_data = res.get('prototyper_data', {})
    
    if p_data and p_data.get('nome_prodotto_catchy') != "Errore Generazione Prototipo":
        st.info(f"**{p_data['nome_prodotto_catchy']}** - *{p_data['slogan']}*")
        
        c_img, c_desc = st.columns([1, 2])
        with c_img:
            # 🖼️ MOSTRA L'IMMAGINE SE DISPONIBILE
            img_b64 = res.get('prototype_image_b64')
            img_error = res.get('prototype_image_error')
            
            if img_b64:
                img_bytes = base64.b64decode(img_b64)
                st.image(img_bytes, caption="Prototipo generato da AI", use_container_width=True)
            else:
                st.warning("Immagine prototipo non generata.")
                if img_error:
                    st.error(f"Errore API Immagine:\n\n{img_error}")
            
            # Mostriamo i colori come blocchetti sotto l'immagine
            st.write("**Palette Colori:**")
            cols = st.columns(len(p_data['colori_hex']))
            for i, color in enumerate(p_data['colori_hex']):
                cols[i].markdown(f"<div style='background-color:{color}; width:100%; height:40px; border-radius:5px;'></div>", unsafe_allow_html=True)
                cols[i].caption(color)
                
        with c_desc:
            st.write("**Materiali Chiave:**", ", ".join(p_data['materiali_chiave']))
            st.write("**Prompt Generativo utilizzato:**")
            st.code(p_data['prompt_per_generatore_immagini'], language="text")
    else:
         st.warning("⚠️ Il Prototipatore non ha potuto completare l'operazione a causa dell'eccessivo carico API.")

    # --- HUMAN IN THE LOOP ---
    st.markdown("---")
    st.markdown("### 🧠 Modifica la Rotta (Human in the Loop)")
    new_feedback = st.text_input("Inserisci una direttiva (es. 'CTO, accetta il trade-off. CFO abbassa il prezzo a 120€')", key="feedback")
    
    if st.button("🔄 Applica Direttive & Ricalcola"):
        if new_feedback:
            with st.spinner("Rielaborazione Board..."):
                history = res.get('feedback_history', [])
                history.append(new_feedback)
                inputs = {"product_idea": product_idea, "feedback_history": history}
                try:
                    st.session_state.results = st.session_state.graph.invoke(inputs)
                except Exception as e:
                    st.error(f"Errore irreversibile: {e}")
                st.rerun()