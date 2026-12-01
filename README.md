# RAG-Based Document Question Answering System

## Project Overview

This project is an intelligent document question-answering system built using Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask questions based on their content. The system retrieves relevant information from the uploaded documents and generates context-aware responses using a Large Language Model (LLM).

## Key Features

- PDF document upload and text extraction
- Text chunking for efficient document processing
- Semantic embedding generation
- Similarity-based document retrieval
- Context-aware question answering
- Interactive Streamlit interface

## Technologies Used

- Python
- Streamlit
- FAISS
- Sentence Transformers
- Groq LLM
- NumPy

## Project Workflow

1. Upload a PDF document.
2. Extract text and divide it into smaller chunks.
3. Generate embeddings for the document chunks.
4. Retrieve relevant chunks based on the user's question.
5. Pass the retrieved context to the LLM.
6. Generate an answer based on the document content.

## Project Structure

```text
RAG-Document-QA/
├── app.py
├── ingest.py
├── embedding.py
├── search.py
├── llm.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

   `git clone <your-repository-url>`

2. Navigate to the project directory:

   `cd RAG-Document-QA`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Create a `.env` file and add your Groq API key:

   `GROQ_API_KEY=your_api_key`

5. Run the application:

   `streamlit run app.py`

## Objective

To simplify document-based information retrieval by combining semantic search and Large Language Models, enabling users to obtain relevant answers from their documents through natural language questions.
