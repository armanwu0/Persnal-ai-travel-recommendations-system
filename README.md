# ✈️ AI Travel Genius

> **A Content-Based Travel Recommendation Engine powering your next adventure.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

## 📖 Overview
**AI Travel Genius** is a machine learning-powered web application that helps users discover their perfect travel destination. Unlike traditional travel sites that rely on rigid filters, this app uses **Natural Language Processing (NLP)** to understand the "vibe" of your request and matches it with a curated database of global and Indian destinations.

It also features a smart budget enforcement system, ensuring that recommendations are financially realistic based on the number of travelers and trip duration.

## ✨ Key Features
* **🧠 NLP-Powered Search:** Describe your dream trip in plain English (e.g., *"I want a spiritual getaway with yoga and nature"*).
* **💰 Smart Budget Filter:** Automatically calculates total trip cost (Flights + Daily Expenses × Duration) and filters out unaffordable options.
* **📊 Cost Visualization:** Breakdowns expenses into "Travel" vs. "Living" costs using interactive charts.
* **🗺️ Hybrid Database:** Includes top international destinations (Paris, Tokyo) and detailed Indian tourism spots (Goa, Rishikesh, Kerala).
* **📝 Instant Itineraries:** Generates a micro-itinerary snapshot for every recommendation.

## 🛠️ Tech Stack
* **Frontend:** [Streamlit](https://streamlit.io/) (for the interactive web UI).
* **Data Processing:** Pandas & NumPy.
* **Machine Learning:** Scikit-Learn (TF-IDF Vectorization & Cosine Similarity).

## 🚀 How It Works
1.  **Vectorization:** The app converts destination tags (keywords) and your search query into mathematical vectors using **TF-IDF (Term Frequency-Inverse Document Frequency)**.
2.  **Similarity Check:** It calculates the **Cosine Similarity** between your query vector and every destination vector to find the closest match.
3.  **Budget Logic:** It applies a hard filter:
    $$Cost = (Flight \times Travelers) + (DailyCost \times Days \times Travelers)$$
    Only destinations where $Cost \le UserBudget$ are displayed.

## 💻 Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/ai-travel-genius.git](https://github.com/YOUR_USERNAME/ai-travel-genius.git)
    cd ai-travel-genius
    ```

2.  **Install dependencies:**
    ```bash
    pip install streamlit pandas numpy scikit-learn
    ```

3.  **Run the app:**
    ```bash
    streamlit run app.py
    ```

4.  **Open in Browser:**
    The app will automatically open at `http://localhost:8501`.


## 👨‍💻 The Team
This project was designed and developed by:

* Devvart Kumar - ML Logic & Backend
* Arman Ansari - UI/UX & Data Curation

## 📄 License
This project is licensed under the MIT License.
