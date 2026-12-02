
# TP5 — Agentic AI, LangChain, LangGraph et MCP

## 1. Présentation du projet

Ce travail pratique porte sur la conception et le développement
d'agents intelligents utilisant LangChain, LangGraph et le protocole MCP.

Le projet comprend quatre parties principales :

- Partie A : Développement d'agents avec LangChain.
- Partie B : Construction de workflows avec LangGraph.
- Partie C : Communication avec des serveurs MCP.
- Partie D : Réalisation d'un système multi-agents Smart SAV AI.

## 2. Technologies utilisées

- Python
- LangChain
- LangGraph
- Ollama
- Qwen3:1.7b
- Nomic Embed Text
- ChromaDB
- MCP (Model Context Protocol)
- MCP Inspector
- n8n
- Streamlit
- CLIP
- PyTorch
- Hugging Face Transformers
- uv
- Git et GitHub

## 3. Partie A — LangChain

Cette partie aborde les concepts suivants :

- Création d'un agent simple.
- Ajout d'une mémoire conversationnelle.
- Création et intégration d'outils.
- Utilisation de DuckDuckGo, Tavily et PythonREPLTool.
- Dynamic Model Middleware.
- Dynamic Prompt Middleware.
- Tool Error Handling.
- Guardrails.
- Human In The Loop.
- Chatbot basé sur un RAG agentique.

Notebook : `agentic_ai_with_langchain_V3.ipynb`

## 4. Partie B — LangGraph

Cette partie présente :

- Basic Graph.
- Conditional Edges.
- Graphes avec boucles.
- Agents avec outils.
- Streaming.
- Mémoire conversationnelle.
- Agentic RAG.
- Multi Agent System.
- Human In The Loop.
- Medical MAS.
- LangGraph Studio.
- Interface Streamlit.

Notebook : `demo_langgraph.ipynb`

Les exemples médicaux sont uniquement des simulations pédagogiques.

## 5. Partie C — MCP

Un serveur MCP a été développé avec deux outils :

- addition
- multiplication

Le serveur utilise le transport Streamable HTTP.

Il a été testé avec :

- MCP Inspector.
- Un client Python LangChain.
- Un workflow n8n utilisant Ollama.

### Architecture

Client IA → Client MCP → Serveur MCP → Outils

### Résultat validé

15 × 8 = 120

L'agent sélectionne automatiquement l'outil multiplication,
transmet les arguments et récupère le résultat du serveur MCP.

## 6. Partie D — Smart SAV AI

Smart SAV AI est une application intelligente de service
après-vente pour des appareils électroniques.

Elle traite deux catégories de demandes :

- Assistance documentaire.
- Vérification de garantie.

### Architecture du système

```mermaid
graph TD
    START --> O[Orchestrateur LangGraph]
    O -->|documentation| D[Agent documentaire]
    O -->|garantie| G[Agent garantie]
    D --> M[Client MCP]
    M --> R[Serveur RAG multimodal]
    R --> DB[Manuels et figures]
    G --> T[consulter_garantie]
    T --> B[Registre local JSON]
    D --> O
    G --> O
    O -->|Réponse disponible| END
```

### Agent documentaire

L'agent documentaire utilise un outil distant rag_multimodal
exposé par un serveur MCP.

Il récupère des passages documentaires et les descriptions
des figures afin de générer une réponse sourcée.

### Agent garantie

L'agent garantie utilise l'outil local consulter_garantie.

Il consulte un registre JSON en lecture seule et vérifie
la validité de la garantie à partir du numéro de série.

### Recherche visuelle avec CLIP

CLIP transforme les images en vecteurs numériques.

La similarité cosinus permet de comparer une image importée
avec les figures documentaires.

La référence de la figure la plus similaire est ensuite
transmise au RAG documentaire.

### Orchestrateur

L'orchestrateur LangGraph analyse la question,
sélectionne un agent spécialisé et termine le workflow
lorsqu'une réponse finale est disponible.

## 7. Structure du projet

```text
TP5-Agentic-AI-MCP/
├── agentic_ai_with_langchain_V3.ipynb
├── demo_langgraph.ipynb
├── app.py
├── main.py
├── langgraph.json
├── studio/
│   └── agent.py
├── mcp_demo/
│   ├── server.py
│   ├── client.py
│   └── n8n_workflow.json
├── sav/
│   ├── agents.py
│   ├── orchestrateur.py
│   ├── garantie.py
│   ├── rag_multimodal.py
│   ├── mcp_server.py
│   ├── vision.py
│   ├── create_images.py
│   ├── app_sav.py
│   └── data/
│       ├── manuels.json
│       ├── garanties.json
│       └── images/
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## 8. Installation

### Cloner le dépôt

```bash
git clone https://github.com/douaalakhsadi-star/TP5-Agentic-AI-MCP.git
cd TP5-Agentic-AI-MCP
```

### Installer les dépendances

```bash
uv sync
```

### Télécharger les modèles Ollama

```bash
ollama pull qwen3:1.7b
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

Ollama doit être installé et démarré.

Node.js est nécessaire pour MCP Inspector et n8n.

Le modèle CLIP est téléchargé automatiquement lors
de sa première utilisation.

Certains exemples des notebooks peuvent nécessiter
des clés API externes et le PDF du support de cours.
Les clés API doivent être configurées localement
et ne doivent jamais être publiées sur GitHub.

## 9. Exécution

### LangGraph Studio

```bash
uv run langgraph dev
```

### Chatbot Streamlit

```bash
uv run streamlit run app.py
```

Adresse : http://localhost:8501

### Serveur MCP mathématique

```bash
uv run python mcp_demo/server.py
```

Endpoint : http://127.0.0.1:8000/mcp

### Client MCP LangChain

```bash
uv run python mcp_demo/client.py
```

### MCP Inspector

```bash
npx -y @modelcontextprotocol/inspector
```

### n8n

```bash
npx -y n8n@2
```

Adresse : http://localhost:5678

### Serveur MCP documentaire SAV

```bash
uv run python sav/mcp_server.py
```

Endpoint : http://127.0.0.1:8001/mcp

### Test de l'orchestrateur SAV

Dans un autre terminal :

```bash
uv run python sav/orchestrateur.py
```

### Test de CLIP

```bash
uv run python sav/vision.py
```

### Application Smart SAV AI

En laissant le serveur MCP documentaire actif :

```bash
uv run streamlit run sav/app_sav.py --server.port 8502
```

Adresse : http://localhost:8502

## 10. Résultats obtenus

### Scénario 1 — Assistance documentaire

Question :

Mon imprimante PX-200 affiche un voyant clignotant.
Que signifie le pictogramme sur la photo jointe ?

Résultats :

- Catégorie : documentation
- Agent : agent_documentaire
- Image : img_px200_01
- Source : PX200-p4
- Réponse : problème d'alimentation du papier
- Statut : FINISH

### Scénario 2 — Vérification de garantie

Question :

Est-ce que mon imprimante est encore sous garantie ?
Son numéro de série est PX200-0042.

Résultats :

- Catégorie : garantie
- Agent : agent_garantie
- Garantie : active lors du test
- Date d'expiration : 10/06/2028
- Source : registre local des garanties
- Statut : FINISH

### Résultats CLIP

| Image | Similarité |
|---|---:|
| img_px200_01 | 0.9971 |
| img_px200_02 | 0.8624 |
| img_px200_03 | 0.8375 |

Ces résultats ont été obtenus avec une image de référence
redimensionnée.

La meilleure correspondance est img_px200_01.

Le test Streamlit avec l'image de référence originale
a obtenu une similarité de 1.0000.

## 11. Limites

- Les manuels, pictogrammes et garanties sont fictifs.
- Les scores CLIP représentent des similarités et non
  des probabilités de diagnostic.
- La recherche visuelle est réalisée dans l'interface SAV
  avant l'appel du RAG distant.
- Certains workflows utilisent un routage déterministe
  ou des mécanismes de secours pour améliorer leur stabilité.
- Certains tests secondaires des notebooks restent à confirmer.
 
 ### Validation du chatbot Agentic RAG

Le chatbot documentaire utilise LangGraph, Qwen3:1.7b, ChromaDB et Nomic Embed Text.

Il recherche les passages pertinents dans le support PDF du cours avant de générer une réponse.

Le graphe comprend trois nœuds :

- agent_recherche
- tools
- generer_reponse

Le chatbot a été testé avec succès dans LangGraph Studio et dans une interface Streamlit permettant également de consulter les passages documentaires récupérés.
## 12. Conclusion

Ce TP a permis de mettre en pratique les concepts
d'intelligence artificielle agentique, de RAG multimodal,
d'orchestration multi-agents et de communication MCP.

L'application Smart SAV AI démontre l'intégration
de ces technologies dans un cas d'utilisation concret,
avec une interface web permettant de traiter des demandes
documentaires et de vérifier les garanties des appareils.
