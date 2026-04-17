# 🤖 Coffee Bot - AI-Powered E-Commerce Chatbot

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![NLTK](https://img.shields.io/badge/NLTK-green)](https://www.nltk.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📖 Overview

**Coffee Bot** is a fully functional AI chatbot built in Python using a custom neural network. It simulates a virtual assistant for a coffee shop e-commerce store, handling customer inquiries about products (coffee beans, electronics, clothing, etc.), payments, delivery, returns, jokes, and more.

Powered by **PyTorch** for the neural network and **NLTK** for natural language processing, the bot recognizes intents from user input and responds intelligently with a confidence threshold of 50%.

Key highlights:
- Trained on 15 intents with hundreds of patterns and responses.
- Supports CPU/GPU inference.
- Easy to train/customize with `intents.json`.
- Production-ready chat interface.

**Watch it in action:**
```
You: Hi there!
Sam: Hello, thanks for visiting!

You: What items do you have?
Sam: We sell coffee beans, coffee equipment, electronics, clothing, bags, accessories, and home goods — all available online!

You: Tell me a joke
Sam: What do you call a pony with a cough? A little horse!
```

## ✨ Features

- **Intent Recognition**: Classifies user messages into 15 categories (e.g., greeting, payment, delivery).
- **Neural Network**: 3-layer feedforward net with ReLU activation and 15% dropout for regularization.
- **NLP Pipeline**: Tokenization, stemming, bag-of-words vectorization.
- **Training Script**: Automated training loop with accuracy/loss tracking (900 epochs by default).
- **Model Persistence**: Saves/loads trained state in `data.pth`.
- **Confidence Scoring**: Only responds if prediction probability > 50%; else, asks to rephrase.
- **Extensible**: Edit `intents.json` and retrain for new intents/products.

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Framework | PyTorch |
| NLP | NLTK (punkt tokenizer, Porter stemmer) |
| Data | JSON intents, NumPy arrays |
| Model | Custom `NeuralNet` (input → hidden → hidden → output) |
| Inference | TorchScript-ready, GPU/CPU auto-detect |

**Model Architecture:**
```
Input Size: len(all_words) ~50-100
Hidden Size: 8
Output Size: len(tags) = 15

Layers:
- Linear(input_size, 8) + ReLU + Dropout(0.15)
- Linear(8, 8) + ReLU + Dropout(0.15)
- Linear(8, 15)
```

Hyperparameters: batch_size=8, lr=0.001, epochs=900.

## 📦 Prerequisites

- Python 3.8+
- pip

No additional setup like virtualenv required for simplicity, but recommended.

## 🚀 Quick Start

1. **Clone/Download** the repo.

2. **Install Dependencies:**
   ```bash
   pip install torch nltk numpy
   ```

3. **Download NLTK Data:**
   ```
   Either use the premade script in the nltk_utils script or run the script normally and then remove it (it can stay to keep the nltk always up-to-date)
   ```
4. **Train the Model:**
   ```bash
   python train.py
   ```
   ```
   epoch 100/900, loss=0.1234, accuracy=92.50%
   ...
   TRAINING COMPLETE AND FILE SAVED TO: data.pth
   ```

5. **Run the Chatbot:**
   ```bash
   python chat.py
   ```
   ```
   Let's chat! type 'quit' to exit
   You: Hey, what do you sell?
   Sam: Our store carries coffee (beans, pods, and brewing gear), electronics, fashion items, bags, accessories, and home essentials!
   ```

## 🧠 Training Details

The `train.py` script:
- Loads `intents.json`.
- Builds vocabulary (`all_words`), tags.
- Creates bag-of-words dataset.
- Trains `NeuralNet` with CrossEntropyLoss + Adam optimizer.
- Tracks loss/accuracy every 100 epochs.
- Saves model state, vocab, tags to `data.pth`.

**Dataset Stats:**
| Intents | Patterns | Responses |
|---------|----------|-----------|
| 15      | ~300+    | ~500+     |

Example from `intents.json`:
```json
{
  "tag": "greeting",
  "patterns": ["Hi", "Hello", "Hey"],
  "responses": ["Hey :D", "Hello, thanks for visiting!"]
}
```

## 💬 Intents Overview

| Tag          | Purpose                          | Example Response |
|--------------|----------------------------------|------------------|
| greeting    | Welcome users                    | "Hey :D"        |
| items       | Product catalog                  | "We sell coffee..." |
| payment     | Accepted methods (VISA, MC, PayPal) | "VISA, MASTERCARD..." |
| delivery    | 2-3 days shipping                | "Around 2 to 3 days!" |
| funny       | Jokes                            | "What do you call..." |
| returns     | 14-day policy                    | "Contact support..." |
| ... (11 more) | ...                             | ...             |

Full list in `intents.json`.

## 🔧 Customization

1. Edit `intents.json` to add intents/products.
2. Retrain: `python train.py`.
3. Adjust confidence in `chat.py` (`if prob.item() > 0.5`).
4. Modify `model.py` for deeper nets.

## ❗ Troubleshooting

- **NLTK Download Error**: Run the download command manually.
- **CUDA Issues**: Falls back to CPU automatically.
- **Low Accuracy**: Increase epochs or add data.

**File Structure:**
```
.
├── chat.py          # Chat loop
├── train.py         # Training script
├── model.py         # NeuralNet class
├── nltk_utils.py    # NLP functions
├── intents.json     # Training data
├── data.pth         # Saved model
└── README.md
```

## 🤝 Contributing

1. Fork the repo.
2. Create branch: `git checkout -b feature/amazing-feature`.
3. Commit: `git commit -m "Add amazing feature"`.
4. Push: `git push origin feature/amazing-feature`.
5. Open PR.

## 👏 Credits

- **HUGE THANKS** to [Patric Loeber](https://www.youtube.com/@patloeber) for the tutorial inspiration!
- Original project by Pavel.
- Built with ❤️ using open-source tools.

---

⭐ **Star the repo if it helps!** Questions? Open an issue.

