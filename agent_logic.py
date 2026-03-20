from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
import pandas as pd
import os
import json

# --- DEFINIZIONE STRUMENTI PERSONALIZZATI (TOOLS) ---

@tool
def read_excel_file(file_path: str) -> str:
    """
    Legge un file Excel o CSV e restituisce un riepilogo in formato testo.
    Usa questo tool per capire i dati contenuti in un file.
    Input: file_path (percorso del file)
    Output: Prime 5 righe e nomi delle colonne.
    """
    try:
        # Se il percorso non è assoluto, assume sia nella cartella corrente
        if not os.path.exists(file_path):
            return f"Errore: Il file '{file_path}' non esiste nella cartella."

        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            # Excel richiede openpyxl
            df = pd.read_excel(file_path, engine='openpyxl')
        
        summary = f"--- CONTENUTO FILE: {file_path} ---\n"
        summary += f"Dimensioni: {df.shape[0]} righe, {df.shape[1]} colonne\n"
        summary += f"Colonne: {', '.join(df.columns.tolist())}\n"
        summary += "Prime 5 righe:\n"
        # Usiamo to_markdown se tabulate è installato, altrimenti to_string
        try:
            summary += df.head().to_markdown(index=False)
        except ImportError:
            summary += df.head().to_string(index=False)
        return summary
    except Exception as e:
        return f"Errore critico lettura file: {str(e)}"

@tool
def create_report_file(filename: str, content: str) -> str:
    """
    Crea un file di report (TXT, CSV o Excel semplice) con il contenuto fornito.
    Input:
    - filename: nome del file (es. 'report_vendite.txt')
    - content: il testo o i dati da scrivere
    """
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        return f"File '{filename}' creato con successo."
    except Exception as e:
        return f"Errore salvataggio file: {e}"

@tool
def send_email_simulation(recipient: str, subject: str, body: str) -> str:
    """
    Simula l'invio di una email.
    Usa questo tool per comunicare risultati finali.
    Input: recipient (email destinatario), subject (oggetto), body (testo email)
    """
    # In un caso reale qui useremmo smtplib.
    # Per la demo, stampiamo un log formattato.
    return f"""
    [EMAIL INIVATA CON SUCCESSO]
    A: {recipient}
    Oggetto: {subject}
    ---------------------------
    {body}
    ---------------------------
    """

def get_tools():
    """Definisce gli strumenti che l'agente può usare fisicamente."""
    tools = []
    
    # 1. Ricerca Web (Tavily)
    if os.getenv("TAVILY_API_KEY"):
        tools.append(TavilySearchResults(max_results=3))
    
    # 2. Strumenti Office/Business (Excel, File, Email)
    tools.append(read_excel_file)
    tools.append(create_report_file)
    tools.append(send_email_simulation)
    
    return tools

def run_agent(query: str):
    """
    Esegue un Agente Autonomo Business (ReAct).
    Capace di leggere file, creare report e mandare email.
    """
    if not os.getenv("GOOGLE_API_KEY"):
        return "Errore: Manca la GOOGLE_API_KEY nel file .env"

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools = get_tools()

    # Creiamo il Grafo ReAct
    agent_graph = create_react_agent(llm, tools)

    system_prompt = """Sei un Agente AI Aziendale Esperto (Business Automation Agent).
    Il tuo compito è automatizzare processi come: analisi bilanci, reportistica, invio email.
    
    ISTRUZIONI OPERATIVE:
    1. Se l'utente menziona un file (es. "bilancio.xlsx"), prova SUBITO a leggerlo con read_excel_file.
    2. Usa i dati letti per fare i calcoli richiesti.
    3. Se devi creare un output, usa create_report_file o send_email_simulation.
    4. Sii proattivo: se vedi un errore nei dati, segnalalo.
    """

    messages = [
        ("system", system_prompt),
        ("user", query)
    ]

    try:
        # invoke fa partire il ciclo.
        initial_state = {"messages": messages}
        final_state = agent_graph.invoke(initial_state)
        
        return final_state["messages"][-1].content
    except Exception as e:
        return f"Errore critico agente: {e}"
