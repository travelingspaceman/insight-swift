# Insight iOS App

A native iOS app for semantic search over Bahá'í religious writings using on-device machine learning.

## Features

- **Semantic Search**: Find relevant passages using natural language queries
- **On-Device ML**: Uses Core ML with `paraphrase-MiniLM-L6-v2` sentence transformer
- **Author Filtering**: Filter results by specific authors (Bahá'u'lláh, 'Abdu'l-Bahá, The Báb, etc.)
- **Privacy-First**: All processing happens on-device, no data leaves your phone
- **Offline Capable**: Works without internet connection

## Requirements

- iOS 16.0+ / macOS 13.0+
- Xcode 16.0+
- Swift 6.0+
- Python 3.10+ (for model conversion and embedding generation)

## Initial Setup (Required)

Before building the app, you must generate the Core ML model and embeddings database. These steps only need to be done once.

### Step 1: Install Python Dependencies

```bash
cd /path/to/insight_streamlit
pip install transformers coremltools torch sentence-transformers tqdm python-docx
```

### Step 2: Convert the Embedding Model to Core ML

This converts `paraphrase-MiniLM-L6-v2` from HuggingFace to Core ML format:

```bash
python convert_to_coreml.py
```

This creates:
- `InsightApp/Sources/InsightApp/Resources/MiniLM.mlpackage` (~22MB Core ML model)
- `InsightApp/Sources/InsightApp/Resources/vocab.txt` (tokenizer vocabulary)

### Step 3: Generate the Embeddings Database

First, export paragraphs from the source documents:

```bash
python ingest.py --export-json paragraphs.json
```

Then generate embeddings using the same model:

```bash
python generate_embeddings.py paragraphs.json InsightApp/Sources/InsightApp/Resources/embeddings.json
```

### Step 4: Build the App

```bash
cd InsightApp
open InsightApp.xcodeproj
```

Select your target device and build (Cmd+R).

## Project Structure

```
InsightApp/
├── InsightApp.xcodeproj/           # Xcode project
├── Sources/InsightApp/
│   ├── Models/
│   │   ├── Author.swift            # Author enumeration
│   │   ├── Paragraph.swift         # SwiftData model
│   │   └── EmbeddingVector.swift   # Vector storage model
│   ├── Services/
│   │   ├── BertTokenizer.swift     # WordPiece tokenizer for Core ML
│   │   ├── EmbeddingService.swift  # Core ML inference wrapper
│   │   ├── VectorStore.swift       # SwiftData vector database
│   │   └── SemanticSearchEngine.swift
│   ├── ViewModels/
│   │   └── SearchViewModel.swift
│   ├── Views/
│   │   ├── ContentView.swift       # Main search view
│   │   ├── FilterView.swift        # Author filters
│   │   ├── SettingsView.swift      # Settings & embedding sandbox
│   │   └── MainTabView.swift
│   ├── Resources/
│   │   ├── MiniLM.mlpackage        # Core ML model (generated)
│   │   ├── vocab.txt               # Tokenizer vocab (generated)
│   │   ├── embeddings.json         # Pre-computed embeddings (generated)
│   │   └── Assets.xcassets/
│   └── InsightApp.swift            # App entry point
└── Tests/
```

## Technology Stack

| Component | Technology |
|-----------|------------|
| Embeddings | Core ML + paraphrase-MiniLM-L6-v2 (384 dimensions) |
| Vector Storage | SwiftData with brute-force cosine similarity |
| UI Framework | SwiftUI |
| Tokenizer | Custom WordPiece (BertTokenizer.swift) |

## How It Works

### Embedding Pipeline

1. Text is tokenized using WordPiece algorithm (vocab.txt)
2. Tokens are converted to input_ids and attention_mask
3. Core ML model generates 384-dimensional embedding
4. Embeddings are L2-normalized for cosine similarity

### Search Flow

```
User Query
    ↓
BertTokenizer.encode()
    ↓
MiniLM.mlpackage (Core ML)
    ↓
384-dim embedding vector
    ↓
VectorStore.search() (cosine similarity)
    ↓
Ranked results
```

### Pre-computed Embeddings

The corpus embeddings are pre-computed in Python using the same `paraphrase-MiniLM-L6-v2` model. This ensures:
- Consistent embeddings between query and corpus
- Fast app startup (no embedding generation on device)
- Smaller app binary (only model weights, not training data)

## Embedding Sandbox

The Settings tab includes an "Embedding Sandbox" for testing:
1. Enter two text snippets
2. Tap "Calculate Similarity"
3. See cosine similarity score (0-1) and embedding dimension

This helps verify the Core ML model is working correctly.

## Updating the Corpus

To add new documents:

1. Add `.docx` files to `corpus_indexed/`
2. Re-run the export and embedding generation:
   ```bash
   python ingest.py --export-json paragraphs.json
   python generate_embeddings.py paragraphs.json InsightApp/Sources/InsightApp/Resources/embeddings.json
   ```
3. Rebuild the app

## Troubleshooting

### "MiniLM.mlmodelc not found"
Run `python convert_to_coreml.py` to generate the Core ML model.

### "vocab.txt not found"
Run `python convert_to_coreml.py` - it generates both the model and vocab file.

### "embeddings.json not found"
Run the embedding generation pipeline (Steps 3 in Initial Setup).

### Low similarity scores for related text
Verify the Core ML model is working using the Embedding Sandbox in Settings.

## Comparison with Streamlit Version

| Feature | Streamlit | iOS |
|---------|-----------|-----|
| Embeddings | OpenAI text-embedding-3-large (cloud, 3072D) | Core ML MiniLM (on-device, 384D) |
| Vector DB | Pinecone (cloud) | SwiftData (local) |
| Privacy | Cloud-based | Fully on-device |
| Offline | Requires internet | Works offline |

## License

This project is for educational and personal use with Bahá'í sacred writings.
