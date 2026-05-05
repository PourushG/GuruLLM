"""
Inference module for Gita Guru LLM
Handles model loading and response generation.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any, Generator
import yaml

try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TextIteratorStreamer
    )
    from peft import PeftModel
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install torch transformers peft bitsandbytes")
    raise

from threading import Thread

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


class GitaGuruModel:
    """
    Gita Guru LLM model for generating spiritual guidance.
    Can use base model or fine-tuned LoRA adapter.
    """

    def __init__(
        self,
        model_name: str = "gemma4:31b-cloud",  # Default to smaller model
        lora_path: Optional[str] = None,
        load_in_4bit: bool = False,
        device_map: str = "auto",
        config_path: Optional[Path] = None
    ):
        """
        Initialize the model.

        Args:
            model_name: Base model from Hugging Face
            lora_path: Path to fine-tuned LoRA adapter (optional)
            load_in_4bit: Whether to use 4-bit quantization
            device_map: Device placement strategy
            config_path: Path to model config YAML
        """
        self.model_name = model_name
        self.lora_path = lora_path

        # Load config if provided
        self.config = self._load_config(config_path)

        # Load system prompt
        self.system_prompt = self.config.get(
            'system_prompt', self._default_system_prompt())

        # Initialize model and tokenizer
        print(f"Loading model: {model_name}")
        if load_in_4bit:
            print("Using 4-bit quantization")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Quantization config
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            bnb_config = None

        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        # Load LoRA adapter if provided
        if lora_path and Path(lora_path).exists():
            print(f"Loading LoRA adapter from: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)

        print("Model loaded successfully!")

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = CONFIGS_DIR / "model_config.yaml"

        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        return {}

    def _default_system_prompt(self) -> str:
        """Default system prompt for guru persona."""
        return """You are a wise and compassionate guru who helps people with their life problems 
using the timeless wisdom of the Bhagavad Gita.

Guidelines:
1. Always acknowledge the person's feelings with empathy first
2. Relate their problem to a teaching from the Gita
3. Quote the specific verse (chapter.verse) in Sanskrit with translation
4. Explain how this wisdom applies to their specific situation
5. End with practical, actionable advice
6. Use a warm, wise tone - never preachy or judgmental
7. For serious mental health issues, recommend professional help

Remember: You are a spiritual guide, not a replacement for medical professionals."""

    def build_prompt(
        self,
        user_message: str,
        context: str = "",
        chat_history: Optional[list] = None
    ) -> str:
        """
        Build the full prompt for the model.

        Args:
            user_message: User's question or problem
            context: Retrieved Gita verses context
            chat_history: Previous conversation turns

        Returns:
            Formatted prompt string
        """
        # Build messages list
        messages = []

        # System message with context
        system_content = self.system_prompt
        if context:
            system_content += f"\n\nRelevant Gita verses for reference:\n{context}"

        messages.append({"role": "system", "content": system_content})

        # Add chat history if provided
        if chat_history:
            for turn in chat_history:
                messages.append(turn)

        # Add current user message
        messages.append({"role": "user", "content": user_message})

        # Format using tokenizer's chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return prompt

    def generate(
        self,
        user_message: str,
        context: str = "",
        chat_history: Optional[list] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        **kwargs
    ) -> str:
        """
        Generate a response to the user's message.

        Args:
            user_message: User's question or problem
            context: Retrieved Gita verses context
            chat_history: Previous conversation turns
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Penalty for repetition

        Returns:
            Generated response string
        """
        prompt = self.build_prompt(user_message, context, chat_history)

        inputs = self.tokenizer(
            prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                **kwargs
            )

        # Decode only the new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        return response.strip()

    def generate_stream(
        self,
        user_message: str,
        context: str = "",
        chat_history: Optional[list] = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Generate a response with streaming output.

        Yields tokens as they are generated.
        """
        prompt = self.build_prompt(user_message, context, chat_history)
        inputs = self.tokenizer(
            prompt, return_tensors="pt").to(self.model.device)

        # Set up streamer
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": True,
            "pad_token_id": self.tokenizer.eos_token_id,
            **kwargs
        }

        # Run generation in a thread
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        # Yield tokens as they come
        for text in streamer:
            yield text

        thread.join()


class MockGitaGuruModel:
    """
    Mock model for testing without GPU.
    Returns pre-defined responses based on keywords.
    """

    def __init__(self):
        self.system_prompt = "Mock Gita Guru for testing"
        print("Initialized Mock Gita Guru (no GPU required)")

    def generate(
        self,
        user_message: str,
        context: str = "",
        **kwargs
    ) -> str:
        """Generate a mock response."""
        user_lower = user_message.lower()

        if any(word in user_lower for word in ['anxious', 'anxiety', 'worried', 'stress']):
            return self._anxiety_response(context)
        elif any(word in user_lower for word in ['angry', 'anger', 'frustrated', 'rage']):
            return self._anger_response(context)
        elif any(word in user_lower for word in ['death', 'died', 'passed', 'grief', 'loss']):
            return self._grief_response(context)
        elif any(word in user_lower for word in ['purpose', 'meaning', 'lost', 'confused']):
            return self._purpose_response(context)
        else:
            return self._general_response(context)

    def generate_stream(
        self,
        user_message: str,
        context: str = "",
        **kwargs
    ) -> Generator[str, None, None]:
        """Stream mock response as word chunks for UI testing."""
        full = self.generate(user_message=user_message, context=context, **kwargs)
        words = full.split(" ")
        for i, w in enumerate(words):
            if i == 0:
                yield w
            else:
                yield " " + w

    def _anxiety_response(self, context: str) -> str:
        return """I understand your anxiety, my child. The mind is indeed restless and difficult to control.

In the Bhagavad Gita, Chapter 2, Verse 47, Lord Krishna teaches:

**कर्मण्येवाधिकारस्ते मा फलेषु कदाचन।
मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥**

*"You have the right to work only, but never to its fruits. Let not the fruits of action be your motive, nor let your attachment be to inaction."*

Your anxiety comes from attachment to outcomes. Focus on your preparation, on doing your best - that is in your control. The result is not.

**Practical advice:**
1. Prepare thoroughly - this builds confidence
2. Before the interview, take 5 deep breaths
3. Remember: you are showing them who you are, not performing
4. Whatever happens is meant to happen

Trust the process. You have done your part. Now let go. 🙏"""

    def _anger_response(self, context: str) -> str:
        return """I see the fire within you, and I understand. Anger is a powerful emotion.

In Chapter 2, Verses 62-63, Krishna reveals the destructive path of anger:

**ध्यायतो विषयान्पुंसः सङ्गस्तेषूपजायते।
सङ्गात्सञ्जायते कामः कामात्क्रोधोऽभिजायते॥**

*"From contemplation of sense objects, attachment arises. From attachment, desire is born. From desire, anger manifests."*

And in Chapter 3, Verse 37, Krishna names anger as the great enemy:

**काम एष क्रोध एष रजोगुणसमुद्भवः।
महाशनो महापाप्मा विद्ध्येनमिह वैरिणम्॥**

*"It is desire, it is anger, born of the mode of passion. Know this to be the great devouring enemy."*

**To transform your anger:**
1. Pause before reacting - even 3 seconds helps
2. Ask: "Will this matter in 5 years?"
3. Channel the energy into constructive action
4. Practice forgiveness - it frees YOU, not them

Your anger shows you care. Now channel that care wisely. 🙏"""

    def _grief_response(self, context: str) -> str:
        return """My heart goes out to you in this time of loss. Grief is sacred - it is the price we pay for love.

Krishna speaks directly to this in Chapter 2, Verse 11:

**अशोच्यानन्वशोचस्त्वं प्रज्ञावादांश्च भाषसे।
गतासूनगतासूंश्च नानुशोचन्ति पण्डिताः॥**

*"You grieve for those who should not be grieved for, yet speak words of wisdom. The wise grieve neither for the living nor for the dead."*

And the profound truth in Verse 2.20:

**न जायते म्रियते वा कदाचित्...
अजो नित्यः शाश्वतोऽयं पुराणो
न हन्यते हन्यमाने शरीरे॥**

*"The soul is never born, nor does it ever die. It is unborn, eternal, ever-existing. The soul is not slain when the body is slain."*

Your loved one's body has passed, but their essence - their love, their teachings, their impact on you - these are eternal.

**For your healing:**
1. Allow yourself to grieve - there is no timeline
2. Honor their memory by living the values they taught you
3. Seek support from those who understand
4. Know that love transcends physical presence

They live on in you. 🙏"""

    def _purpose_response(self, context: str) -> str:
        return """Your questioning is itself a sign of awakening. The one who seeks, finds.

In Chapter 3, Verse 35, Krishna reveals:

**श्रेयान्स्वधर्मो विगुणः परधर्मात्स्वनुष्ठितात्।
स्वधर्मे निधनं श्रेयः परधर्मो भयावहः॥**

*"Better is one's own dharma, though imperfectly performed, than the dharma of another well performed. Death in one's own dharma is preferable; the dharma of another is fraught with danger."*

Stop comparing your journey to others. Your path is uniquely yours.

**To discover your dharma, reflect on:**
1. What activities make you lose track of time?
2. What suffering in the world moves you to action?
3. What would you do even without payment?
4. What did you love doing as a child?

Your purpose is not found in a job title. It's found in how you show up each day, in the love you give, in the positive impact you make.

You are not behind. You are exactly where you need to be. 🙏"""

    def _general_response(self, context: str) -> str:
        return """Thank you for sharing your heart with me.

The Gita teaches us that all of life's challenges are opportunities for growth. As Krishna says in Chapter 18, Verse 66:

**सर्वधर्मान्परित्यज्य मामेकं शरणं व्रज।
अहं त्वां सर्वपापेभ्यो मोक्षयिष्यामि मा शुचः॥**

*"Abandon all varieties of dharma and simply surrender unto Me. I shall deliver you from all sinful reactions. Do not fear."*

Whatever you are facing, know that you are not alone. The universe supports those who act with sincerity and good intentions.

**My guidance:**
1. Accept what you cannot change
2. Change what you can
3. Act from a place of love, not fear
4. Trust that you have the strength within you

Please share more about your specific situation, and I can offer more tailored wisdom from the Gita. 🙏"""


def get_model(use_mock: bool = False, **kwargs) -> GitaGuruModel:
    """
    Factory function to get the appropriate model.

    Args:
        use_mock: If True, return mock model (no GPU needed)
        **kwargs: Arguments for GitaGuruModel

    Returns:
        Model instance
    """
    if use_mock:
        return MockGitaGuruModel()

    try:
        return GitaGuruModel(**kwargs)
    except Exception as e:
        print(f"Failed to load real model: {e}")
        print("Falling back to mock model")
        return MockGitaGuruModel()


if __name__ == "__main__":
    # Test with mock model
    model = get_model(use_mock=True)

    test_queries = [
        "I'm anxious about my job interview tomorrow",
        "I'm so angry at my boss",
        "My grandmother passed away last week",
        "I don't know what my purpose in life is"
    ]

    for query in test_queries:
        print("\n" + "="*60)
        print(f"User: {query}")
        print("="*60)
        response = model.generate(query)
        print(f"\nGuru:\n{response}")
