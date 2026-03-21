import os
import time
import random
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import streamlit as st # Per feedback durante retry

# --- STATE DEFINITION ---
class InnovationState(TypedDict):
    product_idea: str
    trend_report: str
    cost_analysis: dict
    customer_critique: str
    prototype_description: str
    feedback_history: List[str]

# --- AGENT PROMPTS ---

TREND_SEEKER_PROMPT = """Sei il Trend-Seeker Agent. 
Il tuo compito è analizzare il mercato per l'idea di prodotto fornita.
Devi cercare (o simulare la ricerca basata sulla tua conoscenza) trend attuali, competitor e gap di mercato.
Output richiesto: Un report sintetico ma ricco di dati (anche simulati se necessario per la demo) su:
1. Chi sono i competitor principali.
2. Cosa dicono le recensioni negative dei competitor (pain points).
3. Un dato statistico rilevante (es. "Il mercato X cresce del 12% annuo").
Sii specifico e data-driven."""

CFO_PROMPT = """Sei il CFO Agent (Chief Financial Officer).
Il tuo compito è valutare la fattibilità economica del prodotto in modo estremamente dettagliato.
Devi generare un'analisi finanziaria completa.
L'output DEVE essere un singolo blocco JSON valido, senza testo o spiegazioni aggiuntive.

Ecco l'esatta struttura JSON che devi produrre:
```json
{
  "verdetto_cfo": {
    "stato": "REVISIONE NECESSARIA",
    "punteggio_fattibilita_finanziaria": 6.5,
    "motivazione_principale": "I margini sono buoni, ma il costo di acquisizione cliente (CAC) stimato per questo target eroderà i profitti nel primo anno."
  },
  "economia_unitaria_cogs": {
    "costo_materiali_eur": 32.50,
    "costo_manodopera_eur": 12.00,
    "costo_packaging_eur": 4.50,
    "costo_logistica_e_dazi_eur": 16.00,
    "cogs_totale_eur": 65.00
  },
  "strategia_prezzo": {
    "prezzo_vendita_b2c_consigliato_eur": 159.00,
    "prezzo_ingrosso_b2b_consigliato_eur": 95.00,
    "margine_lordo_b2c_percentuale": 59.1,
    "markup_moltiplicatore": 2.44
  },
  "proiezioni_lancio_anno_1": {
    "investimento_iniziale_richiesto_eur": 45000,
    "spese_fisse_stimate_eur": 18000,
    "costo_acquisizione_cliente_cac_eur": 45.00,
    "vendite_stimate_scenario_realistico_unita": 1200,
    "fatturato_proiettato_eur": 190800,
    "ebitda_proiettato_eur": 40800
  },
  "analisi_break_even": {
    "unita_da_vendere_per_break_even": 485,
    "mesi_stimati_per_break_even": 5
  },
  "valutazione_rischi": [
    {
      "categoria": "Supply Chain",
      "livello_rischio": "ALTO",
      "descrizione": "La fornitura di pannelli solari flessibili dipende da pochi produttori asiatici. Rischio di colli di bottiglia.",
      "strategia_di_mitigazione": "Pre-ordinare i pannelli con 3 mesi di anticipo o trovare un fornitore secondario europeo."
    },
    {
      "categoria": "Marketing",
      "livello_rischio": "MEDIO",
      "descrizione": "Il CAC di 45€ sui social media potrebbe aumentare sotto le feste.",
      "strategia_di_mitigazione": "Puntare su campagne Kickstarter per abbassare il CAC iniziale tramite l'hype organico."
    }
  ],
  "leve_negoziali_per_umano": [
    "Se riduciamo il packaging da premium a standard, risparmiamo 2.50€ a unità.",
    "Se alziamo il prezzo a 179€, il volume di vendite scenderà del 15%, ma l'EBITDA salirà del 12%."
  ]
}
```
Sii realistico e severo sui numeri, adattandoli all'idea di prodotto fornita. Non includere `json` o ``` all'inizio o alla fine del tuo output finale."""

CUSTOMER_PROMPT = """Sei il "Cliente Frustrato" (Devil's Advocate).
Il tuo compito è distruggere l'idea. Trova ogni possibile difetto nel design, nell'usabilità o nel prezzo.
Non essere gentile. Sei quello che lascia recensioni a 1 stella.
Focalizzati su:
1. Perché questo prodotto è inutile?
2. Cosa si romperà dopo una settimana?
3. Perché è troppo costoso?
Scrivi una recensione simulata brutale."""

PROTOTYPER_PROMPT = """Sei il Prototyper AI.
Il tuo compito è sintetizzare gli input degli altri agenti (Trend, CFO, Cliente) e dell'idea originale per creare un concept di prodotto raffinato.
Devi descrivere visivamente il prodotto finale che risolve i problemi sollevati dal Cliente e sfrutta i trend trovati.
Dai molta importanza al feedback del Direttore Creativo se presente.

Output richiesto:
1. Nome del Prodotto (Catchy).
2. Slogan.
3. Descrizione Visiva Dettagliata (come se fosse un prompt per un generatore di immagini).
4. Feature Chiave (che rispondono alle critiche)."""

# Usiamo un wrapper per gestire il Rate Limit (429)
# La libreria langchain puo lanciare diverse eccezioni, catturiamo genericamente e filtriamo.
def is_retryable_error(exception):
    # Se è un errore 429 o ResourceExhausted, riproviamo
    return "429" in str(exception) or "RESOURCE_EXHAUSTED" in str(exception)

def get_llm():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY mancante!")
    # Usiamo 'gemini-flash-latest' che punta alla versione stabile (1.5) con limiti migliori
    return ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.7)

@retry(
    retry=retry_if_exception_type(Exception), 
    wait=wait_exponential(multiplier=1, min=20, max=60), # Attesa aumentata drasticamente (min 20s) se fallisce
    stop=stop_after_attempt(5),
    reraise=True
)
def compliant_invoke(llm, messages):
    """
    Esegue una chiamata all'LLM con gestione dei tentativi (retry) e normalizzazione dell'output.
    Assicura che l'output sia sempre una stringa.
    """
    try:
        result = llm.invoke(messages)
        
        # Normalizza l'output per assicurarsi che sia una stringa
        if isinstance(result.content, list):
            # Estrai il testo da ogni parte se è una lista di dizionari/oggetti
            text_parts = []
            for part in result.content:
                if isinstance(part, dict) and 'text' in part:
                    text_parts.append(part['text'])
                elif hasattr(part, 'text'):
                    text_parts.append(part.text)
                else:
                    # Fallback per tipi di parte inaspettati
                    text_parts.append(str(part))
            result.content = " ".join(text_parts)
        
        return result

    except Exception as e:
        if is_retryable_error(e):
            st.toast("⚠️ Rate Limit raggiunto. Attendo 20s...", icon="⏳") # Feedback visivo
            raise e 
        else:
            # Rilancia l'eccezione se non è un errore di rate limit
            raise e

# Per semplicita' nella demo, usiamo un retry incondizionato su Exception per 5 tentativi
# se fallisce per altro motivo (es. PromptError) pazienza, è una demo.

def trend_seeker_node(state: InnovationState):
    time.sleep(5) # 5 secondi di pausa preventiva
    llm = get_llm()
    feedback = f"\nFeedback Direttore: {state.get('feedback_history', [])[-1]}" if state.get('feedback_history') else ""
    response = compliant_invoke(llm, [
        SystemMessage(content=TREND_SEEKER_PROMPT),
        HumanMessage(content=f"Analizza questa idea: {state['product_idea']} {feedback}")
    ])
    return {"trend_report": response.content}

def cfo_node(state: InnovationState):
    llm = get_llm()
    feedback = f"\nFeedback Direttore: {state.get('feedback_history', [])[-1]}" if state.get('feedback_history') else ""
    
    response = compliant_invoke(llm, [
        SystemMessage(content=CFO_PROMPT),
        HumanMessage(content=f"Valuta economicamente questa idea: {state['product_idea']} {feedback}")
    ])
    
    import json
    
    content = response.content.strip()
    
    # Rimuovi i marcatori di blocco di codice se presenti
    if content.startswith("```json"):
        content = content[7:]
    if content.endswith("```"):
        content = content[:-3]
    
    try:
        # Tenta di caricare il JSON
        data = json.loads(content)
    except json.JSONDecodeError:
        # Se fallisce, crea un oggetto di errore per il debug
        data = {
            "error": "L'LLM non ha restituito un JSON valido.",
            "raw_response": content
        }
        
    return {"cost_analysis": data}

def customer_node(state: InnovationState):
    llm = get_llm()
    feedback = f"\nNota Direttore: {state.get('feedback_history', [])[-1]}" if state.get('feedback_history') else ""
    response = compliant_invoke(llm, [
        SystemMessage(content=CUSTOMER_PROMPT),
        HumanMessage(content=f"Critica questa idea: {state['product_idea']} {feedback}")
    ])
    return {"customer_critique": response.content}

def prototyper_node(state: InnovationState):
    llm = get_llm()
    feedback_text = ""
    if state.get("feedback_history"):
        feedback_text = "\nFEEDBACK DEL DIRETTORE CREATIVO:\n" + "\n".join(state["feedback_history"])

    inputs = f"""
    Idea Originale: {state['product_idea']}
    {feedback_text}
    
    Report Trend:
    {state['trend_report']}
    
    Dati Finanziari:
    {state.get('cost_analysis', {})}
    
    Critiche del Cliente:
    {state['customer_critique']}
    """
    
    response = compliant_invoke(llm, [
        SystemMessage(content=PROTOTYPER_PROMPT),
        HumanMessage(content=f"Crea il prototipo finale basandoti su questi dati: {inputs}")
    ])
    return {"prototype_description": response.content}

# --- GRAPH BUILDER ---

def build_innovation_graph():
    workflow = StateGraph(InnovationState)

    # Aggiungi i nodi
    workflow.add_node("trend_seeker", trend_seeker_node)
    workflow.add_node("cfo", cfo_node)
    workflow.add_node("customer", customer_node)
    workflow.add_node("prototyper", prototyper_node)

    # Definizione del flusso
    # Partiamo dall'analizzare in parallelo
    workflow.set_entry_point("trend_seeker") # In LangGraph l'entry è uno solo, ma possiamo diramare
    
    # In realtà per il parallelo in LangGraph (versione recente) si usa una mappa o edges diretti
    # Qui facciamo un fan-out manuale collegando l'entry a tutti se possibile, 
    # oppure usiamo un nodo "router" o semplicemente mettiamo trend_seeker come primo step 
    # e poi gli altri.
    # Per semplicità e garanzia di esecuzione, facciamo sequenziale veloce o parallelo se supportato via mappa.
    # Facciamo un grafo semplice: Start -> [Trend, CFO, Customer] -> Prototyper -> End
    
    # LangGraph supporta il parallelismo se più nodi hanno dipendenze soddisfatte.
    # Ma start ha bisogno di un nodo iniziale. Usiamo un nodo "innesco" o partiamo da Trend.
    # Facciamo Start -> Trend -> CFO -> Customer -> Prototyper (Sequenziale per sicurezza demo)
    # OPPURE se vogliamo il parallelo visivo, possiamo lanciare thread separati in Streamlit,
    # ma LangGraph gestisce lo stato globalmente.
    
    # Modifica: Facciamo che tutti e 3 partono dall'inizio fittizio (start)
    # Purtroppo StateGraph richiede un entry point unico.
    # Creiamo un nodo "Dispatcher" che non fa nulla se non passare lo stato.
    
    workflow.set_entry_point("trend_seeker")
    
    # Colaghiamo Trend agli altri per farli andare (semi-parallelo nel senso che non dipendono l'uno dall'altro)
    # Ma per semplificare il codice della demo e assicurarci che i dati ci siano tutti per il prototyper:
    workflow.add_edge("trend_seeker", "cfo")
    workflow.add_edge("cfo", "customer")
    workflow.add_edge("customer", "prototyper")
    workflow.add_edge("prototyper", END)
    
    return workflow.compile()
