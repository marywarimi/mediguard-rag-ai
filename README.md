# MediGuard AI — RAG-Grounded Clinical Triage Assistant

An AI-powered clinical symptom triage system built with **NVIDIA NIM**, a **3-Model Google Gemini Failover Cascade**, and **ChromaDB**[cite: 9]. MediGuard retrieves verified clinical guidelines and applies two-layer safety guardrails to classify patient symptom urgency (`LOW`, `MEDIUM`, `HIGH`) without diagnosing or prescribing[cite: 1].

---

## 🎯 Problem, Solution & Business Model

* **The Problem:** Walk-in outpatient clinics in Kenya face severe overcrowding from low-urgency cases, while patients with life-threatening emergencies—especially atypical cardiac presentations in women and the elderly—risk waiting in the same queue or relying on unverified internet searches that hallucinate dangerous advice[cite: 1].
* **The Solution:** A Retrieval-Augmented Generation (RAG) triage assistant that grounds every response strictly in verified clinical protocols (`cardiac.txt`, `respiratory.txt`, `fever.txt`)[cite: 1]. MediGuard **never diagnoses or prescribes**; it translates clinical rules into 3 plain sentences, triggers immediate emergency escalation for red-flag symptoms, and logs latency and USD cost per interaction[cite: 1].
* **Revenue Model (B2B SaaS):** Licensed to private outpatient clinics, telemedicine platforms, and health insurers as a white-label digital front door. Operating at **~$0.000064 per triage session**, licensing MediGuard at KES 15,000/month per clinic delivers >99% gross margin while reducing nurse triage bottlenecks.

---

## 🏗️ System Architecture & Safety Engineering

```text
Patient Query ──▶ [Deterministic Red-Flag Pre-Filter]
                        │
                        ▼
               [ChromaDB Vector Store] ◀── NVIDIA Embeddings (data/*.txt)
                        │
                        ▼
        [Hardened System Prompt v4 + Context]
                        │
                        ▼
      [NVIDIA NIM (temp=0.2)] ──(on timeout/error)──▶ [3-Model Gemini Failover]
                        │
                        ▼
         [Post-Processing Output Guard] ──▶ Guarantees URGENCY: LOW/MEDIUM/HIGH
                        │
                        ▼
           [Telemetry Logger] ──▶ logs/interactions.csv & Streamlit UI