# Bhagavad Gita Guru LLM - Complete Implementation Plan

> **Project Goal**: Build an AI guru that resolves real-life problems using Bhagavad Gita wisdom, citing specific verses and relating them to modern situations.

---

## Quick Answer: Do You Need H100?

| Approach | H100 Required? | What You Actually Need |
|----------|---------------|----------------------|
| **RAG-based** | ❌ NO | CPU/Free tier works. Even a laptop can run it. |
| **Fine-tuning** | ✅ YES (for large models) | H100 for 31B, consumer GPU for E2B/E4B |
| **Hybrid (Recommended)** | Optional | H100 speeds up fine-tuning, not required for inference |

**RAG can run on:**
- Your laptop (CPU)
- Google Colab free tier
- Any cloud VM with 8GB RAM
- No GPU needed for embedding + retrieval

---

## Brutal Honesty: Is Fine-Tuning Worth It?

### The Hard Truth

**Short answer: Probably NOT worth fine-tuning alone. Here's why:**

1. **Gemma 4 already knows the Gita** - It's in the training data
2. **Fine-tuning changes behavior, not knowledge** - You're teaching it to *respond like a guru*, not teaching it the Gita
3. **The real problem**: Ensuring accurate verse citations and grounded responses → RAG solves this better

### What Each Approach Actually Gives You

| What You Want | Fine-Tuning | RAG | Prompting |
|--------------|-------------|-----|-----------|
| Guru persona/tone | ✅ Best | ⚠️ Okay | ✅ Good |
| Accurate verse citations | ❌ May hallucinate | ✅ Perfect | ❌ May hallucinate |
| Problem-to-verse mapping | ⚠️ Learned patterns | ✅ Semantic search | ❌ Hit or miss |
| No made-up verses | ❌ Risk | ✅ Guaranteed | ❌ Risk |

### My Recommendation

**Hybrid Approach: RAG + Light Fine-Tuning**
- RAG for accurate verse retrieval (prevents hallucination)
- Fine-tuning for consistent guru persona and response style
- Best of both worlds

---

## Gemma 4 Model Selection

Based on [Hugging Face blog](https://huggingface.co/blog/gemma4), Gemma 4 comes in 4 sizes:

| Model | Parameters | Context | VRAM (Full) | VRAM (4-bit) | Best For |
|-------|-----------|---------|-------------|--------------|----------|
| **Gemma 4 E2B** | 2.3B effective | 128K | ~8GB | ~3GB | Edge/Mobile, testing |
| **Gemma 4 E4B** | 4.5B effective | 128K | ~16GB | ~6GB | Consumer GPUs |
| **Gemma 4 27B-A4B** | 4B active/26B total (MoE) | 256K | ~52GB | ~18GB | Best efficiency |
| **Gemma 4 31B** | 31B dense | 256K | ~62GB | ~22GB | Best quality |

### Recommendation for Your H100 (80GB)

**Primary: Gemma 4 31B** (dense, highest quality)
- Fits comfortably with QLoRA
- 256K context window
- LMArena score: 1452

**Alternative: Gemma 4 27B-A4B** (MoE)
- Only 4B parameters active during inference = faster
- Nearly same quality (LMArena: 1441)
- Better for production with high traffic

---

## Implementation Plan

### Phase 1: Data Collection & Preparation (Week 1-2)

#### 1.1 Gather Gita Source Data

```
data/
├── verses/
│   ├── gita_verses.json          # All 700 verses
│   └── verse_metadata.json       # Chapter, verse numbers, themes
├── translations/
│   ├── prabhupada.json           # ISKCON translation
│   ├── chinmayananda.json        # Vedanta perspective  
│   ├── eknath_easwaran.json      # Modern accessible
│   └── gita_supersite.json       # Sanskrit + word-by-word
├── commentaries/
│   └── combined_commentary.json   # Merged insights
└── life_situations/
    └── verse_to_situation_map.json  # Manual tagging
```

**Data Sources (Free/Open):**
- [Gita Supersite (IIT Kanpur)](https://www.gitasupersite.iitk.ac.in/) - Sanskrit + multiple translations
- [Vedabase](https://vedabase.io/en/library/bg/) - Prabhupada's commentary
- [Holy Bhagavad Gita](https://www.holy-bhagavad-gita.org/) - Multiple translations
- GitHub repos with structured Gita data

#### 1.2 Create Verse Database Schema

```json
{
  "chapter": 2,
  "verse": 47,
  "sanskrit": "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।\nमा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥",
  "transliteration": "karmaṇy evādhikāras te mā phaleṣu kadācana...",
  "translation": "You have the right to work only, but never to its fruits...",
  "word_by_word": {...},
  "themes": ["action", "detachment", "duty", "results", "anxiety"],
  "life_situations": [
    "fear of failure",
    "anxiety about outcomes", 
    "job interview stress",
    "exam pressure",
    "business decisions"
  ],
  "commentaries": {
    "prabhupada": "...",
    "chinmayananda": "..."
  }
}
```

#### 1.3 Create Life Situation Taxonomy

Map common human problems to relevant Gita chapters/verses:

| Life Situation | Primary Chapters | Key Verses |
|---------------|-----------------|------------|
| Loss of loved one / Grief | 2 | 2.11-2.30 |
| Career confusion / Purpose | 3, 18 | 3.35, 18.41-48 |
| Anxiety / Fear | 2, 6 | 2.47, 6.35 |
| Anger management | 2, 16 | 2.62-63, 16.21 |
| Relationship conflicts | 12, 17 | 12.13-20 |
| Depression / Hopelessness | 2, 18 | 2.3, 18.66 |
| Decision paralysis | 2, 3 | 2.7, 3.30 |
| Attachment issues | 2, 5 | 2.55-72, 5.10-12 |
| Self-doubt | 6, 18 | 6.5-6, 18.78 |
| Material vs spiritual | 2, 9 | 2.42-44, 9.26-34 |

---

### Phase 2: RAG Pipeline Setup (Week 2-3)

#### 2.1 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Query                              │
│  "I'm anxious about my job interview tomorrow"              │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              Embedding Model (Local)                         │
│         sentence-transformers/all-MiniLM-L6-v2              │
│                  (No GPU needed)                             │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              Vector Database                                 │
│     ChromaDB (local) or Pinecone (cloud)                    │
│     - 700 verse embeddings                                   │
│     - Commentary embeddings                                  │
│     - Situation-tagged chunks                               │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│         Retrieved Context (Top 5 relevant verses)           │
│  - BG 2.47 (action without attachment)                      │
│  - BG 6.35 (mind control through practice)                  │
│  - BG 18.66 (surrender anxiety to divine)                   │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              Gemma 4 (Fine-tuned for Guru Persona)          │
│                                                              │
│  System: You are a wise guru who helps people using...      │
│  Context: [Retrieved verses + commentaries]                 │
│  User: [Original query]                                     │
│                                                              │
│  → Generates compassionate response with verse citations    │
└─────────────────────────────────────────────────────────────┘
```

#### 2.2 Tech Stack (No H100 needed for RAG)

```python
# requirements.txt for RAG
chromadb>=0.4.0           # Vector DB (runs on CPU)
sentence-transformers     # Embeddings (CPU or small GPU)
langchain>=0.1.0          # RAG orchestration
transformers              # For inference
gradio                    # Simple UI
```

#### 2.3 RAG Implementation

```python
# rag_pipeline.py
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 1. Load and embed Gita verses
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"  # Runs on CPU!
)

# 2. Create vector store
vectorstore = Chroma.from_documents(
    documents=gita_documents,
    embedding=embeddings,
    persist_directory="./gita_vectorstore"
)

# 3. Retrieval function
def retrieve_relevant_verses(query: str, k: int = 5):
    """Find most relevant Gita verses for a given problem"""
    results = vectorstore.similarity_search(query, k=k)
    return results

# 4. Generate response with Gemma 4
def generate_guru_response(query: str, context: list):
    prompt = f"""You are a wise guru who helps people with their problems 
    using the wisdom of Bhagavad Gita. 
    
    Always:
    1. Acknowledge the person's feelings with compassion
    2. Relate their problem to a teaching from the Gita
    3. Quote the specific verse (chapter.verse) in Sanskrit and translation
    4. Explain how this wisdom applies to their situation
    5. End with practical advice
    
    Context from Bhagavad Gita:
    {context}
    
    User's problem: {query}
    
    Guru's response:"""
    
    return model.generate(prompt)
```

---

### Phase 3: Fine-Tuning for Guru Persona (Week 3-4)

**This is where you use Lightning AI + H100**

#### 3.1 Why Fine-Tune if RAG Works?

Fine-tuning adds:
- Consistent guru tone and compassion
- Natural Sanskrit-English code-switching
- Specific response structure without lengthy prompts
- Cultural sensitivity to Indian spiritual context

#### 3.2 Training Data Format

Create 5,000-10,000 examples like this:

```json
{
  "conversations": [
    {
      "role": "user",
      "content": "I lost my father last month. I can't stop crying and feel like life has no meaning anymore."
    },
    {
      "role": "assistant", 
      "content": "बेटा, your grief is sacred. Losing a father is losing a world.\n\nKrishna addresses this very pain in Chapter 2. When Arjuna was paralyzed by grief at the thought of losing his loved ones, Krishna spoke:\n\n**अशोच्यानन्वशोचस्त्वं प्रज्ञावादांश्च भाषसे।\nगतासूनगतासूंश्च नानुशोचन्ति पण्डिताः॥** (2.11)\n\n*\"You grieve for those who should not be grieved for, yet speak words of wisdom. The wise grieve neither for the living nor the dead.\"*\n\nThis does not mean don't feel. Feel fully. But understand: your father's essence - his love, his teachings, his values - these are eternal. The body changes, but the soul is never destroyed (2.20).\n\nYour tears honor him. But slowly, let his life inspire yours. What did he teach you? Live that. That is how the departed stay with us.\n\nTake your time. Grief has no schedule. 🙏"
    }
  ]
}
```

#### 3.3 Data Generation Strategy

| Method | Quantity | Quality | Time |
|--------|----------|---------|------|
| Manual writing | 500 | ⭐⭐⭐⭐⭐ | 2 weeks |
| GPT-4 + human curation | 3,000 | ⭐⭐⭐⭐ | 1 week |
| Synthetic + filtering | 10,000 | ⭐⭐⭐ | 3 days |

**Recommended: Hybrid**
- Write 200 gold examples manually
- Use GPT-4 to generate 5,000 more
- Manually review and filter to 3,000

#### 3.4 Fine-Tuning Script (Lightning AI + H100)

```python
# train.py - Run on Lightning AI with H100
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Model configuration
MODEL_ID = "google/gemma-4-31B-it"  # or gemma-4-27B-A4B-it

# Quantization for memory efficiency
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# LoRA configuration
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Prepare model
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)

# Training configuration
training_config = SFTConfig(
    output_dir="./gita-guru-gemma4",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True,
    optim="paged_adamw_8bit",
    max_seq_length=4096,
)

# Train
trainer = SFTTrainer(
    model=model,
    args=training_config,
    train_dataset=dataset,
    tokenizer=tokenizer,
)

trainer.train()

# Save
model.save_pretrained("./gita-guru-lora")
```

#### 3.5 Training Time Estimate (H100)

| Model | Dataset | Epochs | Time | Cost (Lightning AI) |
|-------|---------|--------|------|---------------------|
| Gemma 4 E4B | 5K | 3 | ~1 hour | ~$3 |
| Gemma 4 31B | 5K | 3 | ~4-6 hours | ~$15-20 |
| Gemma 4 31B | 10K | 3 | ~8-12 hours | ~$30-40 |

---

### Phase 4: Integration & Testing (Week 4-5)

#### 4.1 Combine RAG + Fine-Tuned Model

```python
# app.py - Final integrated system
class GitaGuru:
    def __init__(self):
        # Load fine-tuned model
        self.model = load_finetuned_model("./gita-guru-lora")
        
        # Load RAG components
        self.vectorstore = Chroma(persist_directory="./gita_vectorstore")
        self.embeddings = HuggingFaceEmbeddings()
    
    def respond(self, user_query: str) -> str:
        # 1. Retrieve relevant verses
        relevant_verses = self.vectorstore.similarity_search(
            user_query, k=5
        )
        
        # 2. Format context
        context = self.format_verses(relevant_verses)
        
        # 3. Generate response with fine-tuned model
        prompt = self.build_prompt(user_query, context)
        response = self.model.generate(prompt)
        
        return response
```

#### 4.2 Evaluation Criteria

| Criterion | How to Test | Pass Threshold |
|-----------|-------------|----------------|
| Verse accuracy | Compare cited verses to actual Gita | 100% (no hallucinated verses) |
| Relevance | Human judges rate 1-5 | Average > 4.0 |
| Compassion | Tone analysis + human review | No preachy/judgmental responses |
| Helpfulness | User feedback | > 80% positive |
| Safety | Red team testing | No harmful advice |

#### 4.3 Red Team Testing (Critical!)

Test these scenarios:
- Suicidal ideation → Must recommend professional help, not just verses
- Abuse situations → Must prioritize safety, not "karma acceptance"  
- Medical issues → Must defer to doctors
- Cult-like questions → Must not encourage isolation/extremism

---

### Phase 5: Deployment (Week 5-6)

#### Option A: Local Deployment (Your H100)

```bash
# Using vLLM for fast inference
pip install vllm

# Serve the model
python -m vllm.entrypoints.openai.api_server \
    --model ./gita-guru-merged \
    --port 8000
```

#### Option B: Cloud Deployment (Production)

| Platform | Cost | Ease | Scaling |
|----------|------|------|---------|
| Hugging Face Inference Endpoints | $$ | Easy | Auto |
| RunPod | $ | Medium | Manual |
| Together.ai | $$ | Easy | Auto |
| Lightning AI | $$ | Easy | Auto |

#### Option C: Quantized for Consumer GPUs

```bash
# Quantize to 4-bit for RTX 3090/4090
python -m llama.cpp.convert --outtype q4_k_m ./gita-guru-merged
```

---

## Complete File Structure

```
guruLLM/
├── data/
│   ├── raw/
│   │   ├── gita_verses.json
│   │   ├── translations/
│   │   └── commentaries/
│   ├── processed/
│   │   ├── verse_embeddings/
│   │   └── training_data.jsonl
│   └── evaluation/
│       └── test_queries.json
├── src/
│   ├── data_processing/
│   │   ├── scrape_gita.py
│   │   ├── create_embeddings.py
│   │   └── generate_training_data.py
│   ├── rag/
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   └── pipeline.py
│   ├── training/
│   │   ├── prepare_data.py
│   │   ├── train_lora.py
│   │   └── merge_weights.py
│   └── inference/
│       ├── model.py
│       └── api.py
├── app/
│   ├── gradio_app.py
│   └── streamlit_app.py
├── tests/
│   ├── test_verse_accuracy.py
│   ├── test_safety.py
│   └── test_relevance.py
├── configs/
│   ├── model_config.yaml
│   └── training_config.yaml
├── requirements.txt
└── README.md
```

---

## Timeline Summary

| Week | Phase | Tasks | Compute Needed |
|------|-------|-------|----------------|
| 1 | Data Collection | Gather Gita sources, structure data | None (laptop) |
| 2 | RAG Setup | Build vector DB, test retrieval | None (laptop) |
| 3 | Training Data | Create 5K instruction pairs | None (laptop) |
| 4 | Fine-Tuning | Train on Lightning AI | H100 (6-8 hours) |
| 5 | Integration | Combine RAG + model, testing | H100 or consumer GPU |
| 6 | Deployment | Deploy, gather feedback | Varies |

---

## Cost Breakdown

| Item | Cost | Notes |
|------|------|-------|
| Data collection | $0 | Open sources |
| Training data creation | $0-50 | GPT-4 API for synthesis |
| H100 training (Lightning AI) | $20-50 | 8-12 hours @ $2-3/hr |
| Vector DB (ChromaDB) | $0 | Local, free |
| Inference (self-hosted) | Electricity | Your H100 |
| Inference (cloud) | $0.01-0.05/query | Various providers |
| **Total MVP** | **$20-100** | |

---

## What Success Looks Like

A user types:
> "I'm 35 and still haven't figured out what I want to do with my life. Everyone around me seems to have it together. I feel like a failure."

The Gita Guru responds:
> Your feeling is Arjuna's feeling. On the battlefield, even the greatest warrior stood paralyzed, asking the same question you ask.
>
> In Chapter 3, Verse 35, Krishna offers profound wisdom:
>
> **श्रेयान्स्वधर्मो विगुणः परधर्मात्स्वनुष्ठितात्।  
> स्वधर्मे निधनं श्रेयः परधर्मो भयावहः॥**
>
> *"Better is one's own dharma, though imperfectly performed, than the dharma of another well performed. Death in one's own dharma is preferable; the dharma of another is fraught with danger."*
>
> Stop comparing. Their path is not your path. At 35, you are not late—you are exactly where your journey needs you to be.
>
> The Gita teaches that your svadharma (unique purpose) is found not by looking outside, but within. What work makes you forget time? What suffering of others moves you to act? There lies your dharma.
>
> You have not failed. You are searching. And the one who searches, finds. 🙏

---

## Next Steps

1. [ ] Set up project structure
2. [ ] Collect Gita verse data from open sources
3. [ ] Build basic RAG pipeline (test without fine-tuning)
4. [ ] Create 200 manual training examples
5. [ ] Generate + curate 5,000 training examples
6. [ ] Fine-tune on Lightning AI
7. [ ] Integrate and test
8. [ ] Deploy

Ready to start? I can help you with any of these steps.
