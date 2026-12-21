<p align="center">
  <img src="./assets/thumbnail.svg" alt="FinVault AI" width="100%" />
</p>

# FinVault AI 💰
### Smart Personal Finance & Digital Receipt Vault

FinVault AI is an AI-powered personal finance management application that helps users track expenses, categorize transactions, manage digital receipts, and understand their spending patterns.

## 🌐 Live Demo

**Try it live: [finvault-ai-h564.onrender.com](https://finvault-ai-h564.onrender.com)**

The live demo runs the TF-IDF + Linear SVM categorisation model with sample transactions (free tier — first load may take ~1 minute to wake up). Receipt scanning with Apple Vision OCR + local Gemma runs in the local version.

## 🚀 Features

- **AI-Powered Expense Categorization:** Uses AI and machine learning to categorize transaction descriptions.
- **Receipt Scanning:** Extracts receipt information using Optical Character Recognition (OCR) and AI.
- **Transaction Management:** Stores and manages expense records.
- **Spending Insights:** Helps users understand their spending patterns.
- **Budget Monitoring:** Monitors spending against budget limits.
- **Security Alerts:** Identifies potentially unusual or duplicate transactions for review.
- **Digital Receipt Management:** Organizes receipt information for easier access.

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, Flask |
| Database | SQLite |
| AI | Ollama, Gemma 3 |
| Machine Learning | Scikit-learn, PyTorch, Transformers |
| Data Processing | Pandas, NumPy |
| Receipt OCR | Apple Vision Framework, Swift |
| Frontend | HTML, CSS, JavaScript |

## 📁 Project Structure

```text
FinVault-AI/
├── finvault_app.py
├── finvault_prototype.py
├── database.py
├── expense_categories.py
├── config.json
├── requirements.txt
├── vision_ocr.swift
├── finvault_train.csv
├── finvault_test.csv
├── finvault_final_ml.csv
├── train_*.py
├── evaluate_gemma.py
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sanjana-132/FinVault-AI.git
cd FinVault-AI
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/

Pull the model used by the application:

```bash
ollama pull gemma3:4b-it-qat
```

Make sure Ollama is running before launching the application.

### 5. Set up receipt OCR (macOS)

The receipt OCR component uses Apple's Vision framework.

Compile the Swift source:

```bash
swiftc vision_ocr.swift -o vision_ocr -framework Vision -framework AppKit
chmod +x vision_ocr
```

### 6. Run FinVault

```bash
python finvault_app.py
```

Open the local Flask URL displayed in your terminal.

## 🧠 Machine Learning

The project includes experiments with multiple machine learning and deep learning approaches for transaction categorization, including:

- Naive Bayes
- Random Forest
- Linear Support Vector Machine (SVM)
- Word and character TF-IDF with Linear SVM
- BiLSTM
- DistilBERT
- Gemma 3

## ⚠️ Notes and Limitations

- Receipt OCR currently requires macOS and Apple's Vision framework.
- AI-powered features require Ollama and the configured Gemma model.
- The application stores transaction data in a local SQLite database.
- Security alerts are heuristic indicators and do not confirm fraudulent activity.
- The fine-tuned DistilBERT model weights are not included in this repository.

## 👩‍💻 Author

**Sanjana Reddy**  
B.Tech – Computer Science and Engineering  
Woxsen University

## 🔗 GitHub Repository

https://github.com/sanjana-132/FinVault-AI