"""
Gradio App for Gita Guru LLM
A web interface for interacting with the Gita Guru.

Run with: python app/gradio_app.py
"""

import sys
from pathlib import Path
import os
import gradio as gr
from typing import Any, Dict, Generator, List, Tuple

# Compat shim: gradio_client 1.3.0 (pinned by gradio 4.44) crashes with
# "argument of type 'bool' is not iterable" when a component's JSON schema
# contains a boolean (e.g. additionalProperties: true) while building API
# info on launch. Make the schema converter tolerate boolean sub-schemas.
import gradio_client.utils as _gcu  # noqa: E402

_orig_json_schema_to_python_type = _gcu._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gcu._json_schema_to_python_type = _safe_json_schema_to_python_type

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

USE_MOCK = os.environ.get("USE_MOCK", "false").lower() == "true"
DEFAULT_BACKEND = os.environ.get("GURU_BACKEND", "local").strip().lower()
if DEFAULT_BACKEND not in ("local", "ollama"):
    DEFAULT_BACKEND = "local"

# Import our modules
try:
    from src.rag.retriever import (
        format_context_for_prompt,
        retriever_from_env_or_defaults,
        verify_response_uses_retrieved_only,
    )
    RAG_AVAILABLE = True
except Exception as e:
    print(f"RAG not available: {e}")
    RAG_AVAILABLE = False

try:
    from src.inference.model import get_model
    MODEL_MODULE_AVAILABLE = True
except Exception as e:
    print(f"Local model module not available: {e}")
    MODEL_MODULE_AVAILABLE = False

try:
    from src.inference.ollama_guru import GitaGuruOllamaModel
    OLLAMA_MODULE_AVAILABLE = True
except Exception as e:
    print(f"Ollama LangChain module not available: {e}")
    OLLAMA_MODULE_AVAILABLE = False

# Lazy-loaded backends: "local" | "ollama"
_guru_backends: Dict[str, Any] = {}


def get_guru_backend(backend: str):
    """Load Hugging Face or Ollama Cloud model on first use."""
    if backend == "ollama":
        if not OLLAMA_MODULE_AVAILABLE:
            raise RuntimeError(
                "Ollama backend unavailable. Install: pip install langchain-ollama "
                "langchain-core ollama"
            )
        if "ollama" not in _guru_backends:
            _guru_backends["ollama"] = GitaGuruOllamaModel()
        return _guru_backends["ollama"]

    if not MODEL_MODULE_AVAILABLE:
        raise RuntimeError("Local model module not importable.")
    if "local" not in _guru_backends:
        _guru_backends["local"] = get_model(use_mock=USE_MOCK)
    return _guru_backends["local"]


# Initialize components
print("="*60)
print("🙏 GITA GURU LLM - Initializing")
print("="*60)

# Initialize RAG
retriever = None
if RAG_AVAILABLE:
    try:
        retriever = retriever_from_env_or_defaults()
        print("✓ RAG retriever loaded (see RAG_* env vars)")
    except Exception as e:
        print(f"✗ Could not load RAG retriever: {e}")
        print("  Run: python src/rag/build_vector_store.py first")

print("✓ Chat models: lazy-loaded (Local HF vs Ollama Cloud)")
print("="*60)


def _build_rag_context(
    message: str,
    use_rag: bool = True,
    num_verses: int = 3,
) -> Tuple[str, Any]:
    """Build RAG context text and return retrieval_result for verification."""
    context = ""
    retrieval_result = None

    if use_rag and retriever:
        try:
            use_rr = os.environ.get("RAG_USE_RERANKER", "false").lower() == "true"
            init_k = int(os.environ.get("RAG_INITIAL_K", "50"))
            retrieval_result = retriever.retrieve_with_context(
                message,
                k=num_verses,
                use_reranker=use_rr,
                initial_k=init_k,
            )
            context = format_context_for_prompt(
                retrieval_result, max_verses=max(1, int(num_verses))
            )
        except Exception as e:
            print(f"RAG retrieval error: {e}")
    return context, retrieval_result


def respond(
    message: str,
    history: List[Dict[str, str]],
    use_rag: bool = True,
    num_verses: int = 3,
    backend: str = "local",
) -> str:
    """Generate a full response to the user's message."""
    try:
        model = get_guru_backend(backend)
    except Exception as e:
        return f"❌ Could not load **{backend}** backend: {e}"

    context, retrieval_result = _build_rag_context(message, use_rag, num_verses)

    # Generate response
    try:
        response = model.generate(
            user_message=message,
            context=context,
            chat_history=history
        )
        if (
            use_rag
            and retrieval_result
            and os.environ.get("RAG_GROUNDING_VERIFY", "true").lower() == "true"
        ):
            _ok, bad = verify_response_uses_retrieved_only(
                response, retrieval_result
            )
            if bad:
                response = (
                    f"{response}\n\n---\n"
                    f"_Note: This reply cited verse(s) "
                    f"{', '.join(bad)} that were not in the retrieved passages "
                    f"(possible hallucination)._"
                )
        return response
    except Exception as e:
        return f"❌ Error generating response: {e}"


def respond_stream(
    message: str,
    history: List[Dict[str, str]],
    use_rag: bool = True,
    num_verses: int = 3,
    backend: str = "local",
) -> Generator[str, None, None]:
    """Generate a streaming response (token/chunk by chunk)."""
    try:
        model = get_guru_backend(backend)
    except Exception as e:
        yield f"❌ Could not load **{backend}** backend: {e}"
        return

    context, retrieval_result = _build_rag_context(message, use_rag, num_verses)

    # Prefer backend-native streaming if available.
    if hasattr(model, "generate_stream"):
        parts: List[str] = []
        try:
            for chunk in model.generate_stream(
                user_message=message,
                context=context,
                chat_history=history,
            ):
                if not chunk:
                    continue
                parts.append(str(chunk))
                yield "".join(parts)
        except Exception as e:
            yield f"❌ Error generating response: {e}"
            return
        response = "".join(parts).strip()
    else:
        response = respond(
            message=message,
            history=history,
            use_rag=use_rag,
            num_verses=num_verses,
            backend=backend,
        )
        yield response
        return

    # Post-check once final text is complete.
    if (
        use_rag
        and retrieval_result
        and os.environ.get("RAG_GROUNDING_VERIFY", "true").lower() == "true"
    ):
        _ok, bad = verify_response_uses_retrieved_only(response, retrieval_result)
        if bad:
            response = (
                f"{response}\n\n---\n"
                f"_Note: This reply cited verse(s) "
                f"{', '.join(bad)} that were not in the retrieved passages "
                f"(possible hallucination)._"
            )
            yield response


# Custom CSS for better appearance
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.main-title {
    text-align: center;
    color: #8B4513;
    margin-bottom: 10px;
}
.subtitle {
    text-align: center;
    color: #666;
    font-size: 14px;
    margin-bottom: 20px;
}
.message {
    font-size: 15px;
    line-height: 1.6;
}
.bot-message {
    background-color: #FFF8DC !important;
}
footer {
    display: none !important;
}
"""

# Example queries
example_queries = [
    ["I'm feeling anxious about my job interview tomorrow. How can I calm my mind?"],
    ["My father passed away recently and I can't stop grieving. How do I cope?"],
    ["I'm 35 and still don't know what I want to do with my life. Everyone seems successful but me."],
    ["I get so angry at small things. How do I control my temper?"],
    ["I'm torn between following my passion and taking a stable job for my family. What should I do?"],
    ["How do I deal with a toxic coworker who constantly undermines me?"],
    ["I feel like a failure because I didn't achieve my goals this year."],
    ["How can I find inner peace in this chaotic world?"]
]


# Build Gradio interface
with gr.Blocks(title="Gita Guru", css=custom_css) as app:
    gr.Markdown(
        """
        # 🙏 Gita Guru
        ### Your AI Spiritual Guide Powered by Bhagavad Gita Wisdom
        
        Share your life challenges and receive guidance rooted in the timeless teachings of the Bhagavad Gita.
        The guru will relate your situation to specific verses and offer compassionate advice.
        
        ---
        """
    )

    with gr.Row():
        with gr.Column(scale=4):
            chatbot = gr.Chatbot(
                label="Conversation",
                height=500,
                show_label=False,
                type="messages",
            )

            with gr.Row():
                msg = gr.Textbox(
                    label="Your message",
                    placeholder="Share what's on your mind... (Press Enter to send)",
                    lines=2,
                    scale=4,
                    show_label=False
                )
                submit_btn = gr.Button(
                    "🙏 Ask Guru", variant="primary", scale=1)

            with gr.Row():
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Settings")

            use_rag = gr.Checkbox(
                label="Use verse retrieval (RAG)",
                value=True,
                info="Retrieves relevant Gita verses for context"
            )

            num_verses = gr.Slider(
                minimum=1,
                maximum=7,
                value=3,
                step=1,
                label="Number of verses",
                info="How many verses to retrieve"
            )

            backend_choice = gr.Radio(
                choices=[
                    ("Local (Hugging Face or USE_MOCK)", "local"),
                    ("Ollama Cloud — gemma4:31b-cloud (LangChain)", "ollama"),
                ],
                value=DEFAULT_BACKEND if DEFAULT_BACKEND in ("local", "ollama") else "local",
                label="Model backend",
                info="Cloud: set OLLAMA_API_KEY (ollama.com/settings/keys). "
                "Local: GPU or USE_MOCK=true for demo templates.",
            )

            gr.Markdown("---")
            gr.Markdown("### 📖 Example Questions")
            gr.Examples(
                examples=example_queries,
                inputs=msg,
                label=""
            )

            gr.Markdown("---")
            gr.Markdown(
                """
                ### ℹ️ About
                
                This guru is powered by:
                - **RAG**: Retrieves relevant verses from all 700 shlokas
                - **Local**: Hugging Face Gemma (or mock if `USE_MOCK=true`)
                - **Ollama Cloud**: `gemma4:31b-cloud` via LangChain `ChatOllama`
                
                ⚠️ **Disclaimer**: This is an AI assistant for spiritual reflection.
                For serious mental health concerns, please consult a professional.
                """
            )

    # Event handlers - using messages format for newer Gradio versions
    def user_submit(message, history):
        """Handle user message submission."""
        if not message.strip():
            return "", history
        # Use messages format: list of dicts with role and content
        if history is None:
            history = []
        history = history + [{"role": "user", "content": message}]
        return "", history

    def bot_respond(history, use_rag_val, num_verses_val, backend_val):
        """Generate bot response (streaming)."""
        if not history:
            return []

        # Check if last message is from user (needs response)
        last_msg = history[-1]
        if isinstance(last_msg, dict) and last_msg.get("role") == "assistant":
            return history

        # Get user message - handle different formats
        if isinstance(last_msg, dict):
            user_message = last_msg.get("content", "")
        elif isinstance(last_msg, (list, tuple)) and len(last_msg) >= 1:
            user_message = str(last_msg[0]) if last_msg[0] else ""
        else:
            user_message = str(last_msg)

        # Ensure user_message is a string
        if not isinstance(user_message, str):
            user_message = str(user_message) if user_message else ""

        # Build chat history for model (exclude last user message)
        past_history = []
        for msg in history[:-1]:
            if isinstance(msg, dict):
                past_history.append(msg)

        # Add placeholder assistant message and stream updates into it.
        history = history + [{"role": "assistant", "content": ""}]
        for partial in respond_stream(
            user_message,
            past_history,
            use_rag_val,
            num_verses_val,
            backend=backend_val or "local",
        ):
            history[-1]["content"] = partial
            yield history

    def clear_chat():
        """Clear the chat history."""
        return [], ""

    # Wire up events
    msg.submit(
        user_submit,
        [msg, chatbot],
        [msg, chatbot],
        queue=False
    ).then(
        bot_respond,
        [chatbot, use_rag, num_verses, backend_choice],
        chatbot
    )

    submit_btn.click(
        user_submit,
        [msg, chatbot],
        [msg, chatbot],
        queue=False
    ).then(
        bot_respond,
        [chatbot, use_rag, num_verses, backend_choice],
        chatbot
    )

    clear_btn.click(
        clear_chat,
        outputs=[chatbot, msg]
    )


# Launch the app
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🙏 Starting Gita Guru Web App")
    print("="*60)
    print(f"\nRAG available: {RAG_AVAILABLE and retriever is not None}")
    print(f"Local HF module: {MODEL_MODULE_AVAILABLE} (USE_MOCK={USE_MOCK})")
    print(f"Ollama LangChain module: {OLLAMA_MODULE_AVAILABLE}")
    print(f"Default backend (GURU_BACKEND): {DEFAULT_BACKEND}")
    print("\nOpen http://localhost:7860 in your browser")
    print("="*60 + "\n")

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        show_api=False,
    )
