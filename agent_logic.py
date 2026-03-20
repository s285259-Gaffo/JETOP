from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage, SystemMessage
import os

# Setup strumenti base
def get_tools():
    # Strumento di ricerca web (CRUCIALE per agenti reali)
    if not os.getenv("TAVILY_API_KEY"):
        return []
    search = TavilySearchResults(max_results=2)
    return [search]

def initialize_agent():
    # Inizializza il modello Gemini
    # Assicurati di aver installato: pip install langchain-google-genai
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("Google API Key non trovata. Inseriscila nel file .env")
        
    # Uso 'gemini-2.5-flash' che è stabile, veloce e presente nella lista
    # Altri modelli disponibili: 'gemini-2.5-pro', 'gemini-3.1-pro-preview' (instabile)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools = get_tools()
    # Qui sabato configureremo il grafo o l'agente specifico
    return llm, tools

def run_agent(query: str):
    """
    Esegue una pipeline a due agenti:
    1. Generator (Flash): Crea una bozza veloce.
    2. Critic (Pro): Analizza e perfeziona la bozza.
    """
    if not os.getenv("GOOGLE_API_KEY"):
        return "Errore: Manca la GOOGLE_API_KEY nel file .env"

    # --- FASE 1: GENERAZIONE VELOCE (Gemini 2.5 Flash) ---
    # Questo modello è rapido ed economico, ideale per la prima stesura.
    llm_writer = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
    tools = get_tools()
    
    # Binding tools opzionale
    writer_model = llm_writer.bind_tools(tools) if tools else llm_writer

    messages_writer = [
        SystemMessage(content="Sei un assistente operativo veloce. Fornisci una prima risposta diretta e completa alla richiesta."),
        HumanMessage(content=query)
    ]
    
    try:
        res_writer = writer_model.invoke(messages_writer)
        draft = res_writer.content
        # Gestione semplice chiamate tool (per ora le ignoriamo nella demo multi-agente per semplicità visuale)
        if not draft and res_writer.tool_calls:
            draft = f"[L'agente ha tentato di usare un tool: {res_writer.tool_calls[0]['name']}]"
    except Exception as e:
        return f"Errore Agente 1: {e}"

    # --- FASE 2: REVISIONE CRITICA (Gemini 2.5 Flash - stessa potenza, ruolo diverso) ---
    # Usiamo lo stesso modello della fase 1 per evitare limiti di quota (Resource Exhausted).
    # Il trucco è cambiare il SYSTEM PROMPT per fargli fare il supervisore.
    llm_critic = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

    messages_critic = [
        SystemMessage(content="""Sei un Senior Editor e Supervisore esperto. 
Il tuo compito è analizzare la risposta prodotta da un modello Junior e migliorarla.
1. Controlla la correttezza e la completezza.
2. Se la risposta Junior è perfetta, copiala.
3. Se mancano dettagli unici o creativi, riscrivila rendendola eccezionale.
"""),
        HumanMessage(content=f"RICHIESTA UTENTE ORIGINALE: {query}\n\nBOZZA JUNIOR:\n{draft}")
    ]

    try:
        res_critic = llm_critic.invoke(messages_critic)
        final_review = res_critic.content
    except Exception as e:
        final_review = f"Errore Agente 2 (Fallback): {e}"

    # Output formattato per farti vedere il "dialogo"
    return f"""
### ⚡ Agente 1 (Flash) - Bozza
{draft}

---

### 🧠 Agente 2 (Pro) - Risultato Finale
{final_review}
"""
