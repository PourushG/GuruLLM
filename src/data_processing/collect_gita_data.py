"""
Gita Data Collection Script
Downloads and processes Bhagavad Gita data from the gita/gita repository.
Source: https://github.com/gita/gita

This script downloads:
- All 700 verses with Sanskrit text and transliteration
- Multiple translations (English, Hindi, etc.)
- Commentaries from various scholars
- Chapter summaries

No API key required - uses raw GitHub URLs.
"""

import json
import os
import requests
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm
import time

# Base URLs for the gita/gita repository
BASE_RAW_URL = "https://raw.githubusercontent.com/gita/gita/main/data"

DATA_FILES = {
    "verse": f"{BASE_RAW_URL}/verse.json",
    "translation": f"{BASE_RAW_URL}/translation.json",
    "commentary": f"{BASE_RAW_URL}/commentary.json",
    "chapters": f"{BASE_RAW_URL}/chapters.json",
    "authors": f"{BASE_RAW_URL}/authors.json",
    "languages": f"{BASE_RAW_URL}/languages.json",
}

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def download_file(url: str, save_path: Path) -> bool:
    """Download a file from URL and save it locally."""
    try:
        print(f"Downloading: {url}")
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        
        size_kb = len(response.text) / 1024
        print(f"  ✓ Saved to {save_path} ({size_kb:.1f} KB)")
        return True
        
    except requests.RequestException as e:
        print(f"  ✗ Failed to download {url}: {e}")
        return False


def download_all_data() -> Dict[str, Path]:
    """Download all Gita data files from GitHub."""
    print("\n" + "="*60)
    print("DOWNLOADING BHAGAVAD GITA DATA")
    print("="*60 + "\n")
    
    downloaded = {}
    
    for name, url in DATA_FILES.items():
        save_path = RAW_DATA_DIR / "verses" / f"{name}.json"
        if download_file(url, save_path):
            downloaded[name] = save_path
        time.sleep(0.5)  # Be nice to GitHub
    
    print(f"\n✓ Downloaded {len(downloaded)}/{len(DATA_FILES)} files\n")
    return downloaded


def load_json(path: Path) -> Any:
    """Load JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def process_verses(raw_data_dir: Path) -> List[Dict]:
    """
    Process raw verse data into a structured format.
    Combines verses with their translations and commentaries.
    """
    print("\n" + "="*60)
    print("PROCESSING VERSE DATA")
    print("="*60 + "\n")
    
    # Load raw data
    verses = load_json(raw_data_dir / "verses" / "verse.json")
    translations = load_json(raw_data_dir / "verses" / "translation.json")
    
    # Try to load commentary (it's a large file)
    try:
        commentaries = load_json(raw_data_dir / "verses" / "commentary.json")
    except FileNotFoundError:
        print("  ⚠ Commentary file not found, proceeding without it")
        commentaries = []
    
    # Create lookup dictionaries
    translation_by_verse = {}
    for t in translations:
        verse_id = t.get('verse_id')
        if verse_id not in translation_by_verse:
            translation_by_verse[verse_id] = []
        translation_by_verse[verse_id].append(t)
    
    commentary_by_verse = {}
    for c in commentaries:
        verse_id = c.get('verse_id')
        if verse_id not in commentary_by_verse:
            commentary_by_verse[verse_id] = []
        commentary_by_verse[verse_id].append(c)
    
    # Process each verse
    processed_verses = []
    
    for verse in tqdm(verses, desc="Processing verses"):
        verse_id = verse.get('id')
        chapter = verse.get('chapter_number', verse.get('chapter_id'))
        verse_num = verse.get('verse_number')
        
        # Get translations for this verse
        verse_translations = translation_by_verse.get(verse_id, [])
        
        # Find English translations (prioritize certain authors)
        english_translations = [
            t for t in verse_translations 
            if t.get('language_id') == 1  # English
        ]
        
        # Get commentaries for this verse
        verse_commentaries = commentary_by_verse.get(verse_id, [])
        
        processed_verse = {
            "id": f"BG_{chapter}_{verse_num}",
            "chapter": chapter,
            "verse": verse_num,
            "sanskrit": verse.get('text', ''),
            "transliteration": verse.get('transliteration', ''),
            "word_meanings": verse.get('word_meanings', ''),
            "translations": {
                t.get('author_name', f"author_{t.get('author_id')}"): t.get('description', '')
                for t in english_translations
            },
            "commentaries": {
                c.get('author_name', f"author_{c.get('author_id')}"): c.get('description', '')
                for c in verse_commentaries
                if c.get('language_id') == 1  # English only
            },
            # Metadata for RAG
            "themes": [],  # To be filled manually or via analysis
            "life_situations": [],  # To be filled manually
        }
        
        processed_verses.append(processed_verse)
    
    print(f"\n✓ Processed {len(processed_verses)} verses")
    return processed_verses


def create_life_situation_mappings() -> Dict[str, Dict]:
    """
    Create mappings from life situations to relevant Gita verses.
    This is a curated list based on Gita teachings.
    """
    return {
        "grief_and_loss": {
            "description": "Dealing with death, loss of loved ones, mourning",
            "chapters": [2],
            "key_verses": ["2.11", "2.12", "2.13", "2.20", "2.22", "2.23", "2.25", "2.27"],
            "keywords": ["grief", "death", "loss", "mourning", "bereavement", "losing someone"]
        },
        "anxiety_and_fear": {
            "description": "Worry about future, fear of failure, stress",
            "chapters": [2, 6, 18],
            "key_verses": ["2.47", "2.48", "6.35", "18.66"],
            "keywords": ["anxiety", "fear", "worry", "stress", "nervous", "scared", "panic"]
        },
        "anger_management": {
            "description": "Controlling anger, resentment, frustration",
            "chapters": [2, 3, 16],
            "key_verses": ["2.62", "2.63", "3.37", "16.21"],
            "keywords": ["anger", "rage", "frustrated", "resentment", "hatred", "furious"]
        },
        "career_confusion": {
            "description": "Purpose, career decisions, finding calling",
            "chapters": [3, 18],
            "key_verses": ["3.35", "18.41", "18.42", "18.43", "18.44", "18.45", "18.47", "18.48"],
            "keywords": ["career", "job", "purpose", "calling", "confused", "direction", "profession"]
        },
        "decision_paralysis": {
            "description": "Unable to decide, confusion, dilemma",
            "chapters": [2, 3],
            "key_verses": ["2.7", "2.31", "3.30", "18.63"],
            "keywords": ["decision", "confused", "dilemma", "choice", "stuck", "paralyzed"]
        },
        "attachment_issues": {
            "description": "Over-attachment to outcomes, people, possessions",
            "chapters": [2, 5, 12],
            "key_verses": ["2.47", "2.48", "2.55", "2.56", "5.10", "5.11", "12.13", "12.14"],
            "keywords": ["attachment", "letting go", "possessive", "clingy", "obsessed"]
        },
        "depression_hopelessness": {
            "description": "Feeling hopeless, despair, giving up",
            "chapters": [2, 4, 18],
            "key_verses": ["2.3", "4.11", "18.66", "18.78"],
            "keywords": ["depressed", "hopeless", "despair", "giving up", "worthless", "empty"]
        },
        "relationship_conflicts": {
            "description": "Family issues, conflicts with others, forgiveness",
            "chapters": [12, 16, 17],
            "key_verses": ["12.13", "12.14", "12.15", "12.18", "12.19", "16.1", "16.2", "16.3"],
            "keywords": ["relationship", "conflict", "family", "forgiveness", "fight", "argument"]
        },
        "self_doubt": {
            "description": "Lack of confidence, imposter syndrome, insecurity",
            "chapters": [4, 6, 18],
            "key_verses": ["4.38", "6.5", "6.6", "18.78"],
            "keywords": ["self-doubt", "confidence", "imposter", "insecure", "not good enough"]
        },
        "material_vs_spiritual": {
            "description": "Balancing worldly life and spirituality",
            "chapters": [2, 3, 9],
            "key_verses": ["2.42", "2.43", "2.44", "3.19", "9.26", "9.27", "9.34"],
            "keywords": ["material", "spiritual", "worldly", "meditation", "balance", "wealth"]
        },
        "procrastination": {
            "description": "Laziness, avoiding action, inertia",
            "chapters": [3, 14, 18],
            "key_verses": ["3.4", "3.5", "3.8", "14.8", "18.39"],
            "keywords": ["lazy", "procrastinate", "avoiding", "inertia", "unmotivated"]
        },
        "ego_pride": {
            "description": "Excessive pride, arrogance, ego",
            "chapters": [13, 16, 18],
            "key_verses": ["13.8", "16.4", "16.13", "16.14", "18.26", "18.58"],
            "keywords": ["ego", "pride", "arrogant", "humble", "superiority"]
        },
        "envy_jealousy": {
            "description": "Jealousy of others' success, comparing",
            "chapters": [12, 16, 18],
            "key_verses": ["12.13", "16.19", "18.71"],
            "keywords": ["jealous", "envious", "comparing", "others success"]
        },
        "finding_peace": {
            "description": "Seeking inner peace, tranquility, calm",
            "chapters": [2, 5, 6],
            "key_verses": ["2.64", "2.65", "2.66", "5.29", "6.15", "6.27"],
            "keywords": ["peace", "calm", "tranquil", "serene", "stillness"]
        }
    }


def create_chapter_summaries() -> List[Dict]:
    """
    Create concise summaries of each Gita chapter.
    """
    return [
        {
            "chapter": 1,
            "name": "Arjuna Vishada Yoga",
            "translation": "The Yoga of Arjuna's Dejection",
            "summary": "Arjuna surveys the battlefield and sees friends, teachers, and family on both sides. Overwhelmed by grief and moral confusion, he drops his weapons, unable to fight. This sets the stage for Krishna's teachings.",
            "key_themes": ["moral dilemma", "grief", "duty vs emotion", "attachment"],
            "verses_count": 47
        },
        {
            "chapter": 2,
            "name": "Sankhya Yoga",
            "translation": "The Yoga of Knowledge",
            "summary": "Krishna begins his teaching with the immortality of the soul, the nature of the Self, and introduces key concepts: the body vs soul distinction, equanimity, karma yoga, and the characteristics of a wise person (sthitaprajna).",
            "key_themes": ["soul immortality", "detachment", "karma yoga", "equanimity", "wisdom"],
            "verses_count": 72
        },
        {
            "chapter": 3,
            "name": "Karma Yoga",
            "translation": "The Yoga of Action",
            "summary": "Krishna explains why action is necessary even for the wise, how to act without attachment, the cycle of sacrifice, and one's duty (svadharma). Desire and anger are identified as the enemies of knowledge.",
            "key_themes": ["selfless action", "duty", "desire as enemy", "sacrifice"],
            "verses_count": 43
        },
        {
            "chapter": 4,
            "name": "Jnana Karma Sanyasa Yoga",
            "translation": "The Yoga of Knowledge and Action",
            "summary": "Krishna reveals his divine incarnations, explains how knowledge destroys karma, describes various forms of sacrifice, and emphasizes seeking a guru. The wise see inaction in action.",
            "key_themes": ["divine incarnation", "knowledge", "sacrifice types", "guru importance"],
            "verses_count": 42
        },
        {
            "chapter": 5,
            "name": "Karma Sanyasa Yoga",
            "translation": "The Yoga of Renunciation",
            "summary": "Krishna reconciles action and renunciation, showing they lead to the same goal. One who acts without attachment attains peace. The wise see all beings equally.",
            "key_themes": ["action vs renunciation", "inner peace", "equality", "detachment"],
            "verses_count": 29
        },
        {
            "chapter": 6,
            "name": "Dhyana Yoga",
            "translation": "The Yoga of Meditation",
            "summary": "Detailed instructions on meditation practice, self-control, and the disciplined life. The mind is both friend and enemy. Even partial progress on this path is never lost.",
            "key_themes": ["meditation", "self-control", "mind discipline", "gradual progress"],
            "verses_count": 47
        },
        {
            "chapter": 7,
            "name": "Jnana Vijnana Yoga",
            "translation": "The Yoga of Knowledge and Wisdom",
            "summary": "Krishna describes his higher and lower nature, how he pervades the universe, and why some seek him while others don't. Four types of devotees approach the divine.",
            "key_themes": ["divine nature", "maya", "devotion types", "wisdom"],
            "verses_count": 30
        },
        {
            "chapter": 8,
            "name": "Aksara Brahma Yoga",
            "translation": "The Yoga of the Imperishable Absolute",
            "summary": "Krishna explains what happens at death, the importance of last thoughts, the cosmic cycles, and how to attain the supreme through constant remembrance.",
            "key_themes": ["death", "liberation", "remembrance", "cosmic cycles"],
            "verses_count": 28
        },
        {
            "chapter": 9,
            "name": "Raja Vidya Raja Guhya Yoga",
            "translation": "The Yoga of Royal Knowledge",
            "summary": "The most confidential knowledge: Krishna's relationship with the universe, how he accepts all offerings made with devotion, and that anyone can reach him through sincere devotion regardless of background.",
            "key_themes": ["devotion", "divine accessibility", "simple worship", "equality"],
            "verses_count": 34
        },
        {
            "chapter": 10,
            "name": "Vibhuti Yoga",
            "translation": "The Yoga of Divine Manifestations",
            "summary": "Krishna describes his divine glories and manifestations in the world. He is the best among all categories of beings - the essence of all excellence and power.",
            "key_themes": ["divine glory", "manifestations", "excellence", "infinite nature"],
            "verses_count": 42
        },
        {
            "chapter": 11,
            "name": "Visvarupa Darsana Yoga",
            "translation": "The Yoga of the Cosmic Vision",
            "summary": "Arjuna is granted divine vision to see Krishna's universal form (Vishvarupa). Terrifying and awe-inspiring, it reveals all creation, destruction, and time within Krishna.",
            "key_themes": ["cosmic vision", "divine form", "time", "surrender"],
            "verses_count": 55
        },
        {
            "chapter": 12,
            "name": "Bhakti Yoga",
            "translation": "The Yoga of Devotion",
            "summary": "Krishna describes the path of devotion as superior for most seekers. The qualities of a true devotee are listed - one who is free from ego, hatred, and attachment.",
            "key_themes": ["devotion", "devotee qualities", "love", "surrender"],
            "verses_count": 20
        },
        {
            "chapter": 13,
            "name": "Ksetra Ksetrajna Vibhaga Yoga",
            "translation": "The Yoga of the Field and Knower",
            "summary": "The body is the field; the soul is the knower. Krishna explains matter and spirit, the supreme Self, and how knowledge of this distinction leads to liberation.",
            "key_themes": ["body vs soul", "matter and spirit", "knowledge", "liberation"],
            "verses_count": 35
        },
        {
            "chapter": 14,
            "name": "Gunatraya Vibhaga Yoga",
            "translation": "The Yoga of the Three Gunas",
            "summary": "The three qualities of nature (sattva, rajas, tamas) bind the soul. Krishna explains how they manifest and how to transcend them through devotion.",
            "key_themes": ["gunas", "nature", "binding", "transcendence"],
            "verses_count": 27
        },
        {
            "chapter": 15,
            "name": "Purusottama Yoga",
            "translation": "The Yoga of the Supreme Person",
            "summary": "The world is compared to an inverted tree with roots above. Krishna is the Supreme Person beyond both the perishable and imperishable.",
            "key_themes": ["supreme being", "world as tree", "liberation", "devotion"],
            "verses_count": 20
        },
        {
            "chapter": 16,
            "name": "Daivasura Sampad Vibhaga Yoga",
            "translation": "The Yoga of Divine and Demonic Natures",
            "summary": "Two types of beings: divine (daiva) and demonic (asura). Divine qualities lead to liberation; demonic to bondage. Lust, anger, and greed are the three gates to hell.",
            "key_themes": ["divine vs demonic", "virtues", "vices", "self-assessment"],
            "verses_count": 24
        },
        {
            "chapter": 17,
            "name": "Sraddhatraya Vibhaga Yoga",
            "translation": "The Yoga of Three Types of Faith",
            "summary": "Faith itself has three types based on one's nature. Food, sacrifice, austerity, and charity also differ according to the gunas. Om Tat Sat sanctifies all actions.",
            "key_themes": ["faith types", "food", "sacrifice", "Om Tat Sat"],
            "verses_count": 28
        },
        {
            "chapter": 18,
            "name": "Moksa Sanyasa Yoga",
            "translation": "The Yoga of Liberation and Renunciation",
            "summary": "The grand summary: renunciation vs tyaga, actions according to gunas, the four varnas by quality, the culmination in devotion, and Krishna's final message of complete surrender.",
            "key_themes": ["summary", "surrender", "dharma", "liberation", "final teaching"],
            "verses_count": 78
        }
    ]


def save_processed_data(verses: List[Dict], output_dir: Path):
    """Save processed data to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save all verses
    verses_path = output_dir / "gita_verses.json"
    with open(verses_path, 'w', encoding='utf-8') as f:
        json.dump(verses, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved verses to {verses_path}")
    
    # Save life situation mappings
    situations = create_life_situation_mappings()
    situations_path = output_dir / "life_situations.json"
    with open(situations_path, 'w', encoding='utf-8') as f:
        json.dump(situations, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved life situations to {situations_path}")
    
    # Save chapter summaries
    chapters = create_chapter_summaries()
    chapters_path = output_dir / "chapter_summaries.json"
    with open(chapters_path, 'w', encoding='utf-8') as f:
        json.dump(chapters, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved chapter summaries to {chapters_path}")
    
    # Create a simple verse lookup by chapter.verse
    verse_lookup = {
        f"{v['chapter']}.{v['verse']}": v for v in verses
    }
    lookup_path = output_dir / "verse_lookup.json"
    with open(lookup_path, 'w', encoding='utf-8') as f:
        json.dump(verse_lookup, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved verse lookup to {lookup_path}")


def main():
    """Main function to collect and process all Gita data."""
    print("\n" + "="*60)
    print("🙏 GITA GURU LLM - DATA COLLECTION")
    print("="*60)
    print(f"\nSource: https://github.com/gita/gita")
    print(f"License: The Unlicense (Public Domain)\n")
    
    # Download data
    downloaded = download_all_data()
    
    if not downloaded:
        print("✗ No files downloaded. Check your internet connection.")
        return
    
    # Process verses
    processed_verses = process_verses(RAW_DATA_DIR)
    
    # Save processed data
    save_processed_data(processed_verses, PROCESSED_DATA_DIR)
    
    print("\n" + "="*60)
    print("✓ DATA COLLECTION COMPLETE!")
    print("="*60)
    print(f"\nTotal verses processed: {len(processed_verses)}")
    print(f"Data saved to: {PROCESSED_DATA_DIR}")
    print("\nNext steps:")
    print("  1. Run: python src/rag/build_vector_store.py")
    print("  2. Run: python app/gradio_app.py")


if __name__ == "__main__":
    main()
