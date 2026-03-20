import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("❌ ERRORE: Nessuna API Key trovata nel file .env")
else:
    print(f"✅ API Key trovata: {api_key[:5]}...")
    
    try:
        genai.configure(api_key=api_key)
        print("\n🔍 Cerco i modelli disponibili per la tua chiave...")
        
        found_any = False
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"   - {m.name}")
                found_any = True
        
        if not found_any:
            print("⚠️ Nessun modello per generare testo trovato. Controlla i permessi della chiave.")
        else:
            print("\n✅ Copia uno dei nomi qui sopra (es. 'models/gemini-pro') e dammelo!")
            
    except Exception as e:
        print(f"\n❌ ERRORE DI CONNESSIONE: {e}")
