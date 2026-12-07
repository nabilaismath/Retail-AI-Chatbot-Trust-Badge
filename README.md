# Retail-AI-Chatbot-Trust-Badge

Multimodal AI chatbot for online retail customer support featuring slang normalization, CLIP visual product search, and a real-time confidence Trust Badge with human handover.

**Author:** Nabila Ismath  

---

## 1. Introduction

This comprehensive guide complements the research mapping by providing all reference details for the three baseline research papers, direct download sources for the datasets, 10 key test questions across core customer service scenarios, and step-by-step technical instructions to build the chatbot model from scratch.

---

## 2. Published Research Papers & Links

* **Paper 1: Siow et al. (2025)**  
  *Title:* The impact of AI chatbot adoption on customer experience in e-retailing  
  *Journal:* Issues and Perspectives in Business and Social Sciences (IPBiS), Vol. 5, No. 1, pp. 27–37.  
  *DOI / Link:* https://doi.org

* **Paper 2: Burbano et al. (2026)**  
  *Title:* Design and Evaluation of a Retrieval-Augmented Generation LLM Chatbot with Structured Database Access  
  *Journal:* Applied Sciences, Vol. 16, No. 7, Article 3147.  
  *DOI / Link:* https://doi.org

* **Paper 3: Wang et al. (2025) - ECom-Bench**  
  *Title:* ECom-Bench: Can LLM Agent Resolve Real-World E-commerce Customer Support Issues?  
  *Conference:* Proceedings of EMNLP 2025: Industry Track, pages 276–284. ACL.  
  *DOI / Link:* https://doi.org

---

## 3. Datasets & Download Sources

All data used in this project comes from public Kaggle repositories and is included in this repository's `data/` folder. No personal or confidential customer data was used.

* **Bitext Gen AI Chatbot Customer Support Dataset:** Contains 26,872 instruction-intent-response rows used to train intent classification and provide canonical policy responses. ([Kaggle Link](https://kaggle.com))
* **Fashion Product Images (Small):** Contains product metadata (`styles.csv`) and catalogue images used for visual product search and CLIP zero-shot classification. ([Kaggle Link](https://kaggle.com))
* **Customer Support on Twitter:** Contains customer service tweets (`twcs.csv`) used for verifying realistic chat slang and noisy text patterns. ([Kaggle Link](https://kaggle.com))

---

## 4. 10 Core Test Questions for Chatbot Scenarios

Below are 10 key questions covering every major retail scenario supported by the system. These can be typed directly into the chatbot interface to demonstrate its capability:

| # | Scenario Category | Sample Test Question | Expected System Action |
| :--- | :--- | :--- | :--- |
| 1 | **Order Tracking** | `"where is my order 1001?"` | Looks up order #1001 in database & returns shipping status + item name. |
| 2 | **Slang Handling** | `"yo wheres my stuff??"` | Cleans slang to standard text, detects `track_order` intent, asks for order ID. |
| 3 | **Order Cancellation** | `"gonna cancel my order 1002 lol"` | Normalizes text, retrieves cancellation rules, and matches simulated order #1002. |
| 4 | **Refund Inquiry** | `"how do i get my money back for a return"` | Detects `get_refund` intent & pulls verified policy from Bitext store. |
| 5 | **Payment Methods** | `"do u take apple pay or credit card"` | Detects `check_payment_methods` intent & returns store payment options. |
| 6 | **Account Recovery** | `"cant log in, forgot my pw pls help"` | Normalizes slang (`"pw"` -> `password`), detects `recover_password` intent, provides reset steps. |
| 7 | **Text Product Search** | `"do you have a blue cotton t-shirt"` | Triggers CLIP text-to-image encoding & returns top 3 matching catalogue product tiles. |
| 8 | **Photo Product Search** | `[Upload Photo of Shoes] + "find me something like this"` | Runs CLIP image encoder, classifies item type (e.g., Shoes), & displays top catalogue matches. |
| 9 | **Calm Mode / Complaint** | `"ur site is trash i wanna complain right now"` | Detects negative sentiment keywords, triggers Calm Mode, & flags for human agent handover. |
| 10 | **Out-of-Scope Safety** | `"tell me a joke about purple bananas"` | Detects low intent confidence (<60%), displays handover alert, & avoids inventing facts. |

---

## 5. Step-by-Step Guide to Build This Model

To recreate this exact retail chatbot model on your computer, follow these eight systematic steps:

### Step 1: Setup Environment and Folder Structure
Create a project folder structured as follows:

```text
chatbot_project/
├── retail_ai_chatbot.ipynb
└── data/
    ├── bitext/       <-- Place Bitext CSV here
    ├── fashion/      <-- Place styles.csv and images/ here
    └── twitter/      <-- Place twcs.csv here
```

Install required Python packages:
```bash
pip install pandas numpy scikit-learn pillow sentence-transformers transformers ipywidgets gradio
```

### Step 2: Load and Clean Datasets
Load the Bitext CSV file using `pandas`. Filter columns to keep `instruction`, `intent`, and `response`. Clean dataset headers and drop empty rows.

### Step 3: Build NLP Slang Cleaning & Text Normalization
Create a dictionary mapping common internet slang and typos to standard English words (e.g., `"u"` -> `"you"`, `"acct"` -> `"account"`, `"wheres"` -> `"where is"`). Write a `normalize(text)` function that converts text to lowercase, strips extra punctuation, replaces repeated letters (`"plsss"` -> `"pls"`), and maps slang terms.

### Step 4: Train Intent Classifier with Noise Augmentation
Split Bitext data into 80% training and 20% testing sets. Generate synthetic noisy/slang versions of training sentences to make the model robust to messy chat. Train a Scikit-Learn pipeline using `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))` and `LogisticRegression(C=100)`. Character n-grams allow the model to handle typos like `"adress"` or `"cancle"`.

### Step 5: Setup RAG Database & Policy Answer Retrieval
Create a simulated Python dictionary (or SQLite table) for `ORDERS` storing order IDs, product names, status, and estimated delivery dates. Build a `policy_answer()` function using TF-IDF similarity to select the exact store answer matching the user's detected intent and query.

### Step 6: Implement Computer Vision with CLIP Transformer
Initialize `SentenceTransformer` with model `clip-ViT-B-32`. Encode 1,500 fashion catalogue images into vector embeddings. When a user uploads a photo or searches visually, pass the image/text through CLIP, calculate cosine similarity against catalogue vectors, and return the top 3 most similar items.

### Step 7: Build Brain Function `respond(text, photo)` & Safety Handover
Combine NLP normalization, intent prediction, order lookup, and CLIP visual search inside one central function. Implement safety rules:
* Calculate confidence score $c$ from prediction probabilities.
* Assign Trust Level: **Verified (Green)** if $c \ge 90\%$, **Human Check (Amber)** if $60\% \le c < 90\%$, and **Handover (Red)** if $c < 60\%$.
* Trigger **Calm Mode** if negative sentiment words (e.g., `"trash"`, `"angry"`, `"terrible"`) are detected.

### Step 8: Deploy Interactive Web Interface
Wrap the `respond()` function in a Gradio or Jupyter IPyWidgets UI. Display user messages, assistant replies, Trust Badges with confidence percentages, visual product cards, and an expandable `"Why this answer?"` detail panel.

---

## 6. Conclusion

By bringing together peer-reviewed literature, open-source Kaggle datasets, a robust 10-scenario testing framework, and an 8-step build pipeline, this project delivers a fully testable, accurate, and safe AI chatbot prototype tailored for modern e-commerce customer support.

