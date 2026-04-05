# 🙏 Gita Guru LLM

An AI-powered spiritual guide that helps resolve real-life problems using the timeless wisdom of the Bhagavad Gita.

## 🎯 What This Does

- **Listens** to your real-life problems (career, relationships, grief, anxiety, etc.)
- **Finds** relevant verses from all 700 shlokas of the Bhagavad Gita
- **Responds** like a wise guru, relating ancient wisdom to your modern situation
- **Cites** specific verses with Sanskrit text and translations

## 🏗️ Architecture

```
User Query → RAG Retrieval → Fine-tuned Gemma 4 → Guru Response
                  ↓
        Vector DB (700 verses + commentaries)
```

**Hybrid Approach:**
- **RAG** ensures accurate verse citations (no hallucination)
- **Fine-tuning** provides consistent guru persona and tone

## 📁 Project Structure

```
guruLLM/
├── data/
│   ├── raw/                    # Source data
│   │   ├── verses/             # Original Gita texts
│   │   ├── translations/       # Multiple translations
│   │   └── commentaries/       # Scholar commentaries
│   ├── processed/              # Cleaned, structured data
│   ├── training/               # Fine-tuning datasets
│   └── evaluation/             # Test sets
├── src/
│   ├── data_processing/        # Data collection & processing
│   ├── rag/                    # RAG pipeline components
│   ├── training/               # Fine-tuning scripts
│   └── inference/              # Model serving
├── app/                        # UI applications
├── tests/                      # Test suite
├── configs/                    # Configuration files
└── notebooks/                  # Development notebooks
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Collect Gita Data
```bash
python src/data_processing/collect_gita_data.py
```

### 3. Build RAG Pipeline
```bash
python src/rag/build_vector_store.py
```

### 4. Run the App (RAG-only mode)
```bash
python app/gradio_app.py
```

### 5. Fine-tune (Optional, requires GPU)
```bash
# On Lightning AI or with H100
python src/training/train_lora.py
```

## 📊 Models

| Component | Model | Purpose |
|-----------|-------|---------|
| Embeddings | `all-MiniLM-L6-v2` | Semantic search (CPU) |
| Generation | `google/gemma-4-31B-it` | Response generation |
| Fine-tuned | `gita-guru-lora` | Guru persona |

## 🧪 Example

**User:** "I'm 35 and still don't know what I want to do with my life. Everyone around me seems successful."

**Gita Guru:** 
> Your feeling is not weakness—it is the beginning of wisdom. Arjuna felt the same confusion.
>
> In Chapter 3, Verse 35, Krishna teaches:
>
> **श्रेयान्स्वधर्मो विगुणः परधर्मात्स्वनुष्ठितात्।**
>
> *"Better is one's own dharma, though imperfectly performed, than the dharma of another well performed."*
>
> Stop comparing your journey to others. Their dharma is not your dharma. At 35, you are not late—you are searching, and the one who searches, finds. 🙏

## ⚠️ Safety & Ethics

- Recommends professional help for serious mental health concerns
- Does not replace medical or psychological treatment
- Respects diverse interpretations of Gita
- Includes safety guardrails for sensitive topics

## 📄 License

MIT License - See LICENSE file

## 🙏 Acknowledgments

- Bhagavad Gita translations from IIT Kanpur Gita Supersite
- Commentaries from various scholars (Prabhupada, Chinmayananda, Easwaran)
- Built with Hugging Face Transformers, LangChain, and Gradio
